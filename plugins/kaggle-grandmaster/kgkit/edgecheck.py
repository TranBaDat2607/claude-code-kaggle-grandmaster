"""Edge checks: what a run changed against its parent, read without a model, and how closely to audit it.

An edge of the experiment DAG (:mod:`kgkit.dag`) is a run and the run it was compared with. These checks read the
ledger records, the code each one ran (``git diff`` between their snapshots), the commands, and the stored OOF and
test predictions. They take seconds, so they can run on every edge. They never call a run clean or leaking: only
``validation-auditor``'s verdict does. What they decide is the **tier**:

- tier 0: nothing to audit (a benign kind of change, no check high);
- tier 1: an audit of the edge by ``validation-auditor`` from the dossier (a leak-prone change that is not
  discarded, any check high, or a blend step);
- tier 2: a full audit (a root, or a record with no exact code, so there is no diff to read).

The checks:

- ``one-change``: the options, params, features and files that changed, and the kinds they imply, against the
  declared kind. A change declared benign that touches a leak-prone kind is high.
- ``same-evaluation``: the same folds, holdout, metric, rows and fidelity on both sides; the metric's code unchanged.
- ``gain-size``: the gain in units of the parent's fold std (over 3 for a leak-prone or unstated kind, over 2 for a
  benign one is high), and a gain suspiciously even across folds.
- ``oof-vs-test``: a leak that does not exist at test time moves the OOF predictions far more than the test ones
  (``1 - corr`` against the parent's), and pulls the OOF and test distributions apart (KS, against the parent's).
- ``sibling-outlier``: a gain far above the other runs compared with the same parent (robust z).
- ``same-change``: siblings that ran the same code and options (the verdict counts them as tries).
- ``sibling-leak``: the run is built on a record audited LEAKING, or changes what such a record changed.
- ``decisions-on-folds``: many decisions on one split (the CV itself may be overfit: ``kgkit recheck``).

Calibration (synthetic binary task, logistic regression, 5 folds, 3 seeds; a gradient-boosting run agreed):

=========================================  ==================  ==================  ===================
change                                     gain / fold std     OOF-vs-test ratio   KS shift vs parent
=========================================  ==================  ==================  ===================
hyperparameter tweak                       0.0                 ~1                  0.000
legitimate new feature                     1.3 - 4.2           1.00 - 1.24         <= 0.011
legitimate out-of-fold target encoding     0.4 - 0.8           0.90 - 1.43         <= 0.004
column derived from the target (train)     5 - 11              5 - 700             +0.14 - +0.17
target encoding fitted on every row        3.5 - 7.2           ~0.85               ~0
=========================================  ==================  ==================  ===================

The last leak is invisible in the predictions (the test set gets the same encoding): only its gain routes it to
the auditor, who has to read the code. That is the division of labour.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from . import dag as D
from . import evalset as E
from . import snapshot as SN
from . import state as S
from .experiment import Ledger

LEVELS = ("none", "low", "high")
GAIN_HIGH_LEAK_PRONE, GAIN_HIGH_BENIGN = 3.0, 2.0
RATIO_HIGH, RATIO_LOW, MOVE_MIN = 3.0, 2.0, 0.02
KS_SHIFT_HIGH, KS_MIN = 0.10, 0.12
SIBLING_Z, MIN_SIBLINGS = 3.5, 3
DECISIONS_RECHECK = 20
KS_SAMPLE = 20000
DIFF_LINES = 400
# not code: what a run reads or writes, and the docs around it
NOT_CODE = ("data/", "artifacts/", "work/", "reports/", ".kaggle-gm/", "subs/", "journey/", "solution/")
# how a run is run, not what it changes
RUNTIME = {"folds", "fold", "device", "smoke", "bench", "checkpoint_every", "resume", "resume_from", "assemble",
           "out", "verbose", "quiet"}
# the kinds a name implies, most specific first; a keyword of 3 letters or fewer matches a whole word of the name
KIND_WORDS = (
    ("seed", ("seed",)),
    ("speed", ("amp", "compile", "fp16", "bf16", "precision", "workers", "channels_last", "cache", "threads")),
    ("postproc", ("thresh", "round", "calib", "postproc", "post_proc", "clip")),
    ("inference", ("tta", "infer", "predict", "submission")),
    ("features", ("feat", "encod", "lag", "rolling", "agg", "interact", "window")),
    ("data", ("pseudo", "extern", "sampl", "dedup", "data")),
    ("training", ("loss", "optim", "sched", "epoch", "augment", "mixup", "cutmix", "batch", "warmup", "ema", "accum",
                  "early", "select")),
    ("hparams", ("lr", "learning_rate", "depth", "leaves", "alpha", "lambda", "reg", "dropout", "estimators",
                 "max_iter", "iterations", "weight_decay", "min_child", "subsample", "colsample", "l2", "c", "gamma",
                 "eta", "pos_weight", "smoothing")),
    ("preprocessing", ("preproc", "scal", "normal", "impute", "token", "pca", "svd", "tfidf", "resize", "max_len",
                       "clean")),
    ("model", ("model", "backbone", "arch", "layer", "head", "pool", "hidden")),
)
LEAK_PATTERNS = (
    (r"\.(groupby|rolling|expanding|shift|ewm)\(", "an aggregate or lag: does it see the validation fold, or the future?"),
    (r"\.fit(_transform)?\(", "a fit: on which rows (inside the fold)?"),
    (r"\b(StandardScaler|MinMaxScaler|RobustScaler|QuantileTransformer|PCA|TruncatedSVD|TfidfVectorizer|"
     r"CountVectorizer|SimpleImputer|KNNImputer|TargetEncoder)\b", "a fitted transform: fitted inside each fold?"),
    (r"(threshold|OptimizedRounder|minimize\()", "tuned: on which predictions?"),
    (r"pseudo", "pseudo-labels: made by models that saw this validation fold?"),
    (r"concat\(\s*\[\s*(train\w*\s*,\s*test|test\w*\s*,\s*train)", "train and test together: is anything fitted on test?"),
)
FOCUS = {
    "features": "step 2 (features): what each new feature is fitted on; target, group or time leakage",
    "preprocessing": "step 3 (preprocessing): fitted inside each fold, or legitimately unsupervised?",
    "data": "steps 2 and 4: external data or pseudo-labels from models that saw this fold; duplicates across folds",
    "postproc": "step 4: thresholds, rounding or weights tuned on the same OOF that is reported",
    "inference": "step 6 (inference parity): the test pipeline identical to the validation one",
    "model": "step 4: early stopping or checkpoint selection on the scored fold",
    "training": "step 4: early stopping or checkpoint selection on the scored fold; sampling before the split",
    "hparams": "step 4: anything chosen on the scored fold",
    "blend": "step 4: weights or a stacker fitted on the OOF that is reported (is the score nested?)",
}


# ---------------------------------------------------------------------------------------------- small pieces
def ks(a, b) -> float:
    """The two-sample Kolmogorov-Smirnov distance between two samples."""
    a, b = np.sort(np.asarray(a, float).ravel()), np.sort(np.asarray(b, float).ravel())
    if not len(a) or not len(b):
        return 0.0
    z = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, z, "right") / len(a) - np.searchsorted(b, z, "right") / len(b))))


def _tokens(name: str) -> list[str]:
    """A name as the words a kind is read from: an option's name, a param key, or a file's folders and stem."""
    if "/" in name or name.endswith(".py") or name.endswith(".ipynb"):
        p = Path(name)
        parts = [*p.parent.parts[1:], p.stem] if len(p.parts) > 1 else [p.stem]
        return [re.sub(r"[^a-z0-9]+", "_", x.lower()).strip("_") for x in parts]
    return [re.sub(r"[^a-z0-9]+", "_", name.lower().lstrip("-")).strip("_")]


def _hit(token: str, kw: str) -> bool:
    if len(kw) > 3:
        return kw in token
    return (token == kw or token.startswith(kw + "_") or token.endswith("_" + kw) or f"_{kw}_" in token
            or (token.startswith(kw) and token[len(kw):] in ("s", "es")))


def infer_kinds(names) -> list[str]:
    """The kinds of change the names imply (options, param keys, file paths), in ``kgkit.dag.KINDS`` order. Options
    about how a run runs (folds, device, smoke...) imply none, nor does a file named like the pipeline itself."""
    found = set()
    for name in names:
        for tok in _tokens(str(name)):
            if not tok or tok in RUNTIME:
                continue
            for kind, words in KIND_WORDS:
                if any(_hit(tok, w) for w in words):
                    found.add(kind)
                    break
    return [k for k in D.KINDS if k in found]


def leak_lines(diff: str, target: str | None = None) -> list[dict]:
    """Added lines of a unified diff worth reading first: ``{"file", "line", "text", "why"}`` (line numbers in the
    new file)."""
    pats = [(re.compile(p), why) for p, why in LEAK_PATTERNS]
    if target:
        pats.insert(0, (re.compile(r"['\"]" + re.escape(target) + r"['\"]"), "uses the target column"))
    out, cur, line = [], None, 0
    for raw in diff.splitlines():
        if raw.startswith("+++ "):
            cur = raw[4:].strip()
            cur = cur[2:] if cur.startswith("b/") else cur
            continue
        m = re.match(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@", raw)
        if m:
            line = int(m.group(1))
            continue
        if cur is None or raw.startswith("---") or raw.startswith("diff --git"):
            continue
        if raw.startswith("+"):
            text = raw[1:]
            whys = [why for p, why in pats if p.search(text)]
            if whys:
                out.append({"file": cur, "line": line, "text": text.strip(), "why": "; ".join(whys)})
            line += 1
        elif raw.startswith(" "):
            line += 1
    return out


def _is_code(path: str) -> bool:
    return not path.startswith(NOT_CODE) and not path.endswith(".md")


def _code_diff(root: Path, a: str | None, b: str | None) -> tuple[list[str] | None, str]:
    """(the code files that differ, the diff of those files) between two commits; (None, "") when git cannot tell."""
    if not a or not b:
        return None, ""
    names = SN._out(root, "diff", "--name-only", a, b)
    if names is None:
        return None, ""
    files = [f for f in names.splitlines() if f and _is_code(f)]
    if not files:
        return [], ""
    return files, SN._out(root, "diff", "--unified=3", a, b, "--", *files) or ""


def _flat(params: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in (params or {}).items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def _fold_std(rec: dict) -> float | None:
    if isinstance(rec.get("cv_std"), (int, float)):
        return float(rec["cv_std"])
    fs = rec.get("fold_scores")
    return float(np.std(fs)) if fs else None


def _check(name: str, level: str = "none", detail: str = "") -> dict:
    return {"check": name, "level": level, "detail": detail}


def _top(levels) -> str:
    return max(levels, key=LEVELS.index, default="none")


# ---------------------------------------------------------------------------------------------- the edge
class _Edge:
    """Everything the checks read about one run and the run it is compared with."""

    def __init__(self, root: Path, ref: str, against: str | None):
        self.root = root
        self.led = Ledger(root)
        self.g = D.load(root)
        self.id = self.g.resolve(ref)
        self.rec = self.led.get(self.id)
        self.parent_id = self.g.resolve(against) if against else self.g.parent(self.id)
        self.parent = self.led.get(self.parent_id) if self.parent_id else None
        st = S.load(root)
        self.st = st
        self.gib = st.greater_is_better if st is not None else True
        self.holdout = st is not None and st.holdout
        self.code = D.code_of(self.rec)
        self.parent_code = D.code_of(self.parent) if self.parent else None
        self.options = self._options()
        self.params = self._params()
        self.features = self._features()
        self.files, self.diff = (_code_diff(root, self.parent_code, self.code) if self.parent else (None, ""))
        script = (D._split_cmd(self.rec.get("cmd")) or ([], []))[0]
        self.scripts = {w for w in script if w.endswith((".py", ".ipynb"))}
        names = [*self.options, *self.params, *(self.files or [])]
        kinds = infer_kinds([n for n in names if n not in self.scripts])
        if self.features["added"] or self.features["removed"]:
            kinds = [k for k in D.KINDS if k in {*kinds, "features"}]
        self.inferred = kinds
        self.declared = (self.rec.get("change") or {}).get("kind")
        self.gain = self._gain()

    def _options(self) -> dict[str, tuple[str | None, str | None]]:
        if self.parent is None:
            return {}
        new, old = D.cmd_options(self.rec.get("cmd")), D.cmd_options(self.parent.get("cmd"))
        return {k: (old.get(k), new.get(k)) for k in sorted(set(new) | set(old)) if new.get(k) != old.get(k)}

    def _params(self) -> dict:
        if self.parent is None:
            return {}
        new, old = _flat(self.rec.get("params") or {}), _flat(self.parent.get("params") or {})
        return {k: (old.get(k), new.get(k)) for k in sorted(set(new) | set(old)) if new.get(k) != old.get(k)}

    def _features(self) -> dict:
        a, b = (self.parent or {}).get("features"), self.rec.get("features")
        if not isinstance(a, list) or not isinstance(b, list):
            return {"added": [], "removed": []}
        return {"added": [f for f in b if f not in set(a)], "removed": [f for f in a if f not in set(b)]}

    def _gain(self) -> float | None:
        if self.parent is None:
            return None
        a, b = self.rec.get("cv"), self.parent.get("cv")
        if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            return None
        return float(a - b) if self.gib else float(b - a)

    def leak_prone(self) -> list[str]:
        kinds = [self.declared] if self.declared else []
        return [k for k in D.LEAK_PRONE if k in {*kinds, *self.inferred}]

    def preds(self, rec: dict, kind: str) -> np.ndarray | None:
        key = {"eval": "holdout_path" if self.holdout else "oof_path", "test": "test_path"}[kind]
        if not rec.get(key):
            return None
        try:
            return np.asarray(np.load(self.root / rec[key]), dtype=float).ravel()
        except (OSError, ValueError):
            return None


# ---------------------------------------------------------------------------------------------- the checks
def _one_change(e: _Edge) -> dict:
    name = "one-change"
    what = [*e.options, *e.params]
    if e.features["added"] or e.features["removed"]:
        what.append(f"features +{len(e.features['added'])} -{len(e.features['removed'])}")
    what += [f for f in (e.files or []) if f not in e.scripts]
    if e.files is None and e.parent_code and e.code:
        what.append("(the code diff is not available here)")
    hidden = [k for k in e.leak_prone() if k != e.declared]
    if e.declared and e.declared not in D.LEAK_PRONE and hidden:
        return _check(name, "high", f"declared {e.declared}, but it changes {', '.join(hidden)}: "
                                    f"{', '.join(what) or 'see the diff'}")
    real = [k for k in e.inferred if k not in ("seed", "speed")]
    if len(real) > 1:
        return _check(name, "low", f"more than one kind of change ({', '.join(real)}): {', '.join(what)}")
    if not e.declared:
        return _check(name, "low", f"kind not stated (`kgkit ledger change {e.id} --change-kind <kind>`); it "
                                   f"changes {', '.join(what) or 'nothing found'}"
                                   + (f" (looks like {', '.join(e.inferred)})" if e.inferred else ""))
    if not what and not e.files and not e.rec.get("replica_of"):
        return _check(name, "low", "no change found against its parent (options, params, features and code are "
                                   "the same): a change outside the code (data, environment)?")
    return _check(name, "none", ", ".join(what))


def _same_evaluation(e: _Edge) -> dict:
    a, b, why = e.rec, e.parent, []
    if a.get("folds_hash") and b.get("folds_hash") and a["folds_hash"] != b["folds_hash"]:
        why.append("scored on other folds")
    if a.get("eval_hash") and b.get("eval_hash") and a["eval_hash"] != b["eval_hash"]:
        why.append("scored on another holdout")
    if a.get("metric") and b.get("metric") and a["metric"] != b["metric"]:
        why.append(f"another metric ({b['metric']} -> {a['metric']})")
    if E.partial(a) != E.partial(b) and not a.get("control_of"):
        why.append("a screen against a full run")
    if a.get("recheck") or b.get("recheck"):
        why.append("one side ran on re-drawn folds (kgkit recheck)")
    pa, pb = e.preds(a, "eval"), e.preds(b, "eval")
    if pa is not None and pb is not None and pa.shape != pb.shape:
        why.append(f"other rows ({pb.size} -> {pa.size} predictions)")
    metric_files = [f for f in (e.files or []) if "metric" in Path(f).stem.lower()]
    if metric_files:
        why.append(f"the metric's code changed ({', '.join(metric_files)})")
    if why:
        return _check("same-evaluation", "high", "not comparable: " + "; ".join(why))
    return _check("same-evaluation")


def _gain_size(e: _Edge) -> tuple[dict, float | None]:
    std = _fold_std(e.parent)
    if e.gain is None or not std:
        return _check("gain-size", "none", "no fold spread to measure the gain against"), None
    r = e.gain / std
    benign = e.declared is not None and e.declared not in D.LEAK_PRONE and not e.leak_prone()
    limit = GAIN_HIGH_BENIGN if benign else GAIN_HIGH_LEAK_PRONE
    detail = f"gain {e.gain:+.5g} = {r:.1f}x the parent's fold std ({std:.3g})"
    if r > limit:
        return _check("gain-size", "high", detail + f": over {limit:g}x is a leak suspect until the code says "
                                                    "otherwise"), r
    fa, fb = e.rec.get("fold_scores"), e.parent.get("fold_scores")
    if fa and fb and len(fa) == len(fb) >= 3 and r > 1:
        d = (np.asarray(fa) - np.asarray(fb)) * (1 if e.gib else -1)
        if (d > 0).all() and np.std(d) < 0.1 * np.mean(d):
            return _check("gain-size", "low", detail + "; the same gain on every fold"), r
    return _check("gain-size", "none", detail), r


def _oof_vs_test(e: _Edge) -> dict:
    name = "oof-vs-test"
    oa, ob = e.preds(e.rec, "eval"), e.preds(e.parent, "eval")
    ta, tb = e.preds(e.rec, "test"), e.preds(e.parent, "test")
    if any(x is None for x in (oa, ob, ta, tb)) or oa.shape != ob.shape or ta.shape != tb.shape:
        return _check(name, "none", "not applicable: OOF and test predictions on both sides are needed")

    def moved(x, y):
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < 3 or np.std(x[m]) == 0 or np.std(y[m]) == 0:
            return None
        return float(1 - np.corrcoef(x[m], y[m])[0, 1])

    d_oof, d_test = moved(oa, ob), moved(ta, tb)
    level, why = "none", []
    if d_oof is not None and d_test is not None and d_oof >= MOVE_MIN:
        ratio = d_oof / max(d_test, 1e-4)
        if ratio >= RATIO_LOW:
            level = "high" if ratio >= RATIO_HIGH else "low"
            why.append(f"OOF moved {ratio:.1f}x more than test against the parent (1-corr {d_oof:.3g} vs "
                       f"{d_test:.3g}): a gain that may not exist at test time")

    def sample(x):
        x = x[np.isfinite(x)]
        return x[:: max(1, len(x) // KS_SAMPLE)]

    k_new, k_old = ks(sample(oa), sample(ta)), ks(sample(ob), sample(tb))
    if k_new - k_old >= KS_SHIFT_HIGH and k_new >= KS_MIN:
        level = "high"
        why.append(f"OOF and test predictions drift apart (KS {k_new:.3f}, the parent's {k_old:.3f}): something "
                   "the model sees in train is not there at test time")
    return _check(name, level, "; ".join(why))


def _siblings(e: _Edge) -> tuple[dict, dict]:
    sibs = [e.led.get(s) for s in e.g.siblings(e.id)] if e.parent_id == e.g.parent(e.id) else []
    gains = []
    for s in sibs:
        if s.get("folds_hash") != e.rec.get("folds_hash") or E.partial(s) != E.partial(e.rec):
            continue
        if isinstance(s.get("cv"), (int, float)) and isinstance(e.parent.get("cv"), (int, float)):
            gains.append((s["cv"] - e.parent["cv"]) * (1 if e.gib else -1))
    out = _check("sibling-outlier")
    if e.gain is not None and len(gains) >= MIN_SIBLINGS:
        g = np.asarray(gains)
        med = float(np.median(g))
        scale = 1.4826 * float(np.median(np.abs(g - med))) or float(np.std(g))
        if scale > 0:
            z = (e.gain - med) / scale
            if z >= SIBLING_Z:
                level = "high" if e.leak_prone() else "low"
                out = _check("sibling-outlier", level, f"gain {e.gain:+.5g} is z={z:.1f} above its {len(g)} "
                                                       f"siblings' (median {med:+.5g})")
    same = [s["id"] for s in sibs if D.code_of(s) == e.code and e.code
            and D.cmd_key(s.get("cmd")) == D.cmd_key(e.rec.get("cmd"))]
    dup = _check("same-change", "low" if same else "none",
                 f"the same code and options as {', '.join(same)}: the verdict counts them as tries" if same else "")
    return out, dup


def _sibling_leak(e: _Edge) -> dict:
    name = "sibling-leak"
    built_on = [t for t in e.g.tainted(e.id) if t != e.id]
    if built_on:
        return _check(name, "high", f"built on {', '.join(built_on)}, audited LEAKING")
    mine_opts = set(e.options)
    mine_files = {f for f in (e.files or []) if f not in e.scripts}
    hits = []
    for other in e.g.ids():
        if other == e.id:
            continue
        v = e.g.own_verdict(other)
        if not v or v["verdict"] != "LEAKING" or not e.g.parent(other):
            continue
        o = _Edge(e.root, other, None) if (mine_opts or mine_files) else None
        if o is None:
            continue
        common = sorted(mine_opts & set(o.options)) + sorted(mine_files & {f for f in (o.files or [])
                                                                           if f not in o.scripts})
        if common:
            hits.append(f"{other} (changed {', '.join(common)})")
    if hits:
        return _check(name, "high", "changes what a run audited LEAKING changed: " + "; ".join(hits))
    return _check(name)


def _decisions(e: _Edge) -> dict:
    n = e.led.decisions_on_folds(e.rec.get("folds_hash")) if e.rec.get("folds_hash") else 0
    if n >= DECISIONS_RECHECK:
        return _check("decisions-on-folds", "low", f"{n} decisions on these folds: the CV itself may be overfit; "
                                                   "re-check the lineage on a fresh split "
                                                   f"(`kgkit recheck --chain {e.rec.get('id')} --seed 7`)")
    return _check("decisions-on-folds")


def _tier(e: _Edge, checks: list[dict]) -> tuple[int, str, list[str]]:
    if e.parent is None:
        if e.g.is_blend(e.id):
            return 1, "blend", ["a blend: its weights or stacker are fitted on the OOF it reports"]
        return 2, "full", ["a root: no parent to diff against, so the whole pipeline is audited"]
    if e.code is None or e.parent_code is None:
        return 2, "full", [f"no exact code for {e.id if e.code is None else e.parent_id} (no snapshot, and the tree "
                           "was not clean): there is no diff to read, so the whole pipeline is audited"]
    reasons = [f"{c['check']} is high" for c in checks if c["level"] == "high"]
    lp = e.leak_prone()
    if lp and e.rec.get("decision") != "discard":
        reasons.append(f"a {', '.join(lp)} change (leak-prone), not discarded")
    if e.g.is_blend(e.id):
        return 1, "blend", ["a blend: its weights or stacker are fitted on the OOF it reports", *reasons]
    return (1 if reasons else 0), "edge", reasons


def check(root: str | Path, ref: str, against: str | None = None) -> dict:
    """Run every check on one edge (a root or a blend: the checks that apply) and decide its tier."""
    root = Path(root)
    e = _Edge(root, ref, against)
    checks: list[dict] = []
    ratio = None
    if e.parent is not None:
        checks.append(_one_change(e))
        checks.append(_same_evaluation(e))
        gs, ratio = _gain_size(e)
        checks.append(gs)
        checks.append(_oof_vs_test(e))
        checks.extend(_siblings(e))
    checks.append(_sibling_leak(e))
    checks.append(_decisions(e))
    tier, scope, reasons = _tier(e, checks)
    return {"id": e.id, "against": e.parent_id, "scope": scope, "tier": tier, "reasons": reasons,
            "risk": _top(c["level"] for c in checks), "checks": checks, "gain": e.gain, "ratio": ratio,
            "kinds": {"declared": e.declared, "inferred": e.inferred}, "files": e.files,
            "options": {k: list(v) for k, v in e.options.items()}}


def record(root: str | Path, res: dict) -> dict:
    """Append a check's facts to the audit log (no verdict: facts are no audit). Returns ``res``."""
    scope = "edge" if res["against"] and res["scope"] == "edge" else res["scope"]
    D.append_audit(root, res["id"], verdict=None, scope=scope, against=res["against"] if scope == "edge" else None,
                   by=D.CHECKS_BY, checks=res["checks"], risk=res["risk"], tier=res["tier"],
                   reasons=res["reasons"], kinds=res["kinds"], gain=res["gain"])
    return res


# ---------------------------------------------------------------------------------------------- reports
def _needs(res: dict) -> str:
    if res["tier"] == 0:
        return "no audit needed (tier 0)"
    what = {"edge": f"an edge audit against {res['against']}", "full": "a full audit",
            "blend": "an audit of the blend step"}[res["scope"]]
    return f"tier {res['tier']}: {what} by validation-auditor"


def format_check(res: dict) -> str:
    head = f"{res['id']}" + (f" against {res['against']}" if res["against"] else "")
    k = res["kinds"]
    lines = [f"{head}: risk {res['risk']}, {_needs(res)}",
             f"  change: {k['declared'] or 'kind not stated'}" + (f" (inferred: {', '.join(k['inferred'])})"
                                                                 if k["inferred"] else "")]
    for c in res["checks"]:
        if c["level"] != "none":
            lines.append(f"  [{c['level']}] {c['check']}: {c['detail']}")
    for r in res["reasons"]:
        lines.append(f"  because: {r}")
    return "\n".join(lines)


def _verdict_text(g: D.Graph, node: str) -> str:
    v = g.own_verdict(node)
    return f"{v['scope']} {v['verdict']}" if v else "not audited"


def _latest_facts(root: Path, node: str) -> dict | None:
    facts = [e for e in D.load(root).audits(node) if e.get("by") == D.CHECKS_BY]
    return facts[-1] if facts else None


def _dossier_cmd(node: str) -> str:
    return f"`kgkit audit dossier {node} --out work/audit/{node}.md`"


def settle(root: str | Path, ref: str) -> D.Graph:
    """Run the edge checks on every edge on ``ref``'s way to the root that has no verdict and no facts for the code
    it ran, so an edge they put at tier 0 counts as covered. Returns the graph read afresh."""
    root = Path(root)
    g = D.load(root)
    for node, against, scope in g.coverage(ref).missing:
        if scope == "edge" and g.facts(node, against) is None:
            record(root, check(root, node, against))
    return D.load(root)


def external_lines(external: list[tuple[str, str]]) -> list[str]:
    """One line per blend for its members no ledger record holds (``Coverage.external``): they have no code and no
    dossier of their own, so the blend's audit judges them (#180)."""
    from . import provenance as P

    by_blend: dict[str, list[str]] = {}
    for member, blend in external:
        by_blend.setdefault(blend, []).append(member)
    return [f"{len(ms)} member{'s' if len(ms) > 1 else ''} with no ledger record, judged in the blend audit of "
            f"{blend} and never on {'their' if len(ms) > 1 else 'its'} own: {', '.join(P._grouped(ms))}"
            for blend, ms in by_blend.items()]


def status(root: str | Path, refs=None) -> str:
    """For each record named: covered, or the audits it still needs on its way to the root (the edges not checked
    yet are checked now), each with the call that starts it. With none named: one line per record from the checks
    already logged."""
    root = Path(root)
    if isinstance(refs, str):
        refs = [refs]
    if refs:
        out = []
        for ref in refs:
            g = settle(root, ref)
            node = g.resolve(ref)
            cov = g.coverage(node)
            rec = g.node(node)
            if cov.leaking:
                on = ("audited LEAKING" if cov.leaking == [node] else
                      f"built on {', '.join(n for n in cov.leaking if n != node)}, audited LEAKING")
                out.append(f"{node}: LEAKING - {on}: never a final pick, never kept")
            elif cov.covered:
                out.append(f"{node}: covered - every audit on its way to the root is recorded"
                           + (f" (SUSPICIOUS: {', '.join(cov.suspicious)})" if cov.suspicious else ""))
            else:
                out.append(f"{node}: missing {len(cov.missing)} audit{'s' if len(cov.missing) > 1 else ''}, root "
                           "first:")
            for n, against, scope in cov.missing:
                what = {"edge": f"edge audit of {n} against {against}", "full": f"full audit of {n}",
                        "blend": f"audit of the blend step of {n}"}[scope]
                out.append(f"  {what}: {_dossier_cmd(n)}, then validation-auditor on that file")
            out += [f"  {line}" for line in external_lines(cov.external)]
            if rec.get("unaudited"):
                out.append(f"  (decided without its audit: {rec['unaudited']})")
        return "\n".join(out)
    g = D.load(root)
    out = []
    for node in g.ids():
        rec = g.node(node)
        facts = _latest_facts(root, node)
        if facts is not None:
            need = f"tier {facts['tier']}  risk {facts['risk']}"
        elif rec.get("parent") is None and not g.is_blend(node) or D.code_of(rec) is None:
            need = "tier 2  (no parent or no exact code: a full audit)"
        else:
            need = f"not checked: `kgkit audit check {node}`"
        out.append(f"{node:32s} {rec.get('decision') or '-':12s} {need:52s} audit: {_verdict_text(g, node)}")
    return "\n".join(out) if out else "(ledger is empty)"


# ---------------------------------------------------------------------------------------------- the gate
KEEPING = ("keep", "baseline")


def in_git(root: str | Path) -> bool:
    return SN._out(Path(root), "rev-parse", "--is-inside-work-tree") == "true"


def gate(root: str | Path, ref: str, decision: str, member: bool = False,
         unaudited: str | None = None) -> tuple[bool, list[str]]:
    """May ``ref`` be recorded ``decision``? ``(ok, lines to print)``. keep, baseline and --member wait for the
    audit the edge checks ask for (tier 1 or 2), unless ``unaudited`` gives the reason; discard and inconclusive
    never wait. A LEAKING verdict on the run or anything it is built on leaves only discard."""
    if decision not in KEEPING and not member:
        return True, []
    root = Path(root)
    g = D.load(root)
    node = g.resolve(ref)
    leaking = g.tainted(node)
    if leaking:
        on = "it was audited LEAKING" if leaking == [node] else f"it is built on {', '.join(leaking)}, audited LEAKING"
        return False, [f"{node} cannot be kept: {on}. Only discard: `kgkit exp finish {node} discard \"<the leak>\"`;"
                       " fix the leak and log a new run"]
    if not in_git(root):
        return True, [f"note: not a git repository: the audit gate cannot tie an audit to the code a run ran, so "
                      f"{node} is recorded without one (`git init` and commit, so runs are audited)"]
    res = record(root, check(root, node))
    if res["tier"] == 0:
        return True, []
    g = D.load(root)
    v = g.verdict(node, None, "full") or (g.verdict(node, res["against"], "edge") if res["scope"] == "edge" else
                                          g.verdict(node, None, "blend") if res["scope"] == "blend" else None)
    what = _needs(res).split(": ", 1)[1].replace(" by validation-auditor", "")
    if v is None:
        if unaudited is not None:
            if not unaudited.strip():
                return False, ["--unaudited needs the reason the run is decided without its audit"]
            return True, [f"WARNING: {node} recorded {decision if not member else 'as a member'} WITHOUT {what} "
                          f"({'; '.join(res['reasons'])}). The reason is in the record; /kg-final asks for the audit."]
        verb = "the baseline" if decision == "baseline" else "kept as a member" if member else "kept"
        return False, [f"{node} needs {what} before it is {verb} (tier {res['tier']}: {'; '.join(res['reasons'])}):",
                       f"  {_dossier_cmd(node)}",
                       "  then the validation-auditor agent on that file: its verdict is recorded when it ends, and "
                       "this decision then goes through (CLEAN or SUSPICIOUS; LEAKING leaves only discard).",
                       "  Without the audit: add --unaudited \"<why>\" (written into the record; /kg-final asks for it "
                       "again). discard and inconclusive never wait."]
    if v["verdict"] == "SUSPICIOUS":
        return True, [f"WARNING: {node} was audited SUSPICIOUS ({v['scope']}, by {v.get('by') or '?'}); the note says "
                      "why it is kept:", *[f"  {f}" for f in v.get("findings") or []]]
    return True, [f"audit: {node} {v['scope']} {v['verdict']} (by {v.get('by') or '?'})"]


def after_log(root: str | Path, rec: dict) -> str | None:
    """Right after a run is logged: run the edge checks, log their facts, and say the tier in one line (the training
    output then ends with whether, and how, the run is audited before it is kept). Never raises."""
    try:
        res = record(root, check(root, rec["id"]))
    except Exception as e:  # noqa: BLE001  - a run that trained is never failed by its bookkeeping
        return f"audit: not checked ({type(e).__name__}: {e}); `kgkit audit check {rec.get('id')}`"
    if res["tier"] == 0:
        return f"audit: tier 0 - nothing to audit before it is kept (risk {res['risk']})"
    what = _needs(res).split(": ", 1)[1]
    return (f"audit: tier {res['tier']} - {what} before it is kept ({'; '.join(res['reasons'])}): "
            f"{_dossier_cmd(res['id'])}")


def _table(rows: list[list[str]], head: list[str]) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |" for r in rows]
    return out


EXTERNAL_FOCUS = ("step 4, the {n} member{s} with no ledger record (listed above): no audit of their own can be "
                  "recorded, so judge them here, from the stack script and what their source shows: the fold split "
                  "they were trained on (OOF rows that saw other rows), stacks or blends among them (their OOF fitted "
                  "on the rows it scores), early stopping on the scored fold, and that their OOF and test rows line "
                  "up with ours (ids and order). Say what could not be checked")
EXTERNAL_ROWS = 40


def _external_table(root: Path, rec: dict, external: list[str]) -> list[str]:
    """One row per blend member no ledger record holds: its weight, source, fold split against the stack's and how
    its early stopping was chosen, from the stack's member entries (``kgkit.provenance``); "not stated" otherwise."""
    from . import evalset as E
    from . import provenance as P

    entries, reg = E.member_entries(rec), P.registry(root)
    weights = (rec.get("params") or {}).get("weights")
    split = rec.get("folds_hash")
    rows = []
    for m in external[:EXTERNAL_ROWS]:
        entry = entries.get(m) or {}
        src = P.of_entry(entry) if entry else None
        src = src or P.of_path(str(entry.get("path") or m), reg)
        w = weights.get(m) if isinstance(weights, dict) else entry.get("weight")
        folds = entry.get("folds_hash")
        rows.append([m, f"{w:.4g}" if isinstance(w, (int, float)) else "-",
                     f"{src['kind']} {src['ref'] or ''}".strip() if src else "not stated",
                     "not stated" if not folds else "the stack's" if folds == split else
                     "another split" if split else "stated; the stack's not known",
                     entry.get("oof_selection") or "not stated"])
    out = _table(rows, ["member", "weight", "source", "fold split", "early stopping"])
    if len(external) > EXTERNAL_ROWS:
        out.append(f"({len(external) - EXTERNAL_ROWS} more: `kgkit ledger members {rec['id']}` lists every source)")
    return out


def dossier(root: str | Path, ref: str, against: str | None = None, max_lines: int = DIFF_LINES) -> str:
    """The audit dossier for one edge: what changed, the checks, the siblings, the lines to read first and the diff,
    with the lines validation-auditor ends its report with."""
    root = Path(root)
    res = check(root, ref, against)
    e = _Edge(root, ref, against)
    ch = e.rec.get("change") or {}
    title = f"{e.id} against {e.parent_id}" if e.parent_id else f"{e.id} ({res['scope']})"
    lines = [f"# Audit dossier: {title}", ""]
    lines.append(f"- change: {ch.get('kind') or 'kind not stated'} - {ch.get('summary') or '(no summary)'}"
                 + (f"; inferred from the diff: {', '.join(e.inferred)}" if e.inferred else ""))
    if e.parent is not None:
        def fmt(v):
            return f"{v:.5g}" if isinstance(v, (int, float)) else "-"

        lines.append(f"- scores: CV {fmt(e.rec.get('cv'))} vs {fmt(e.parent.get('cv'))}" + (
            f", gain {e.gain:+.5g}" + (f" ({res['ratio']:.1f}x the parent's fold std)" if res["ratio"] else "")
            if e.gain is not None else ""))
    lines.append(f"- needs: {_needs(res)}")
    lines += ["", "## Checks", ""]
    lines += _table([[c["check"], c["level"], c["detail"]] for c in res["checks"]], ["check", "level", "finding"])
    if e.parent_id:
        lines += ["", f"## Siblings (other runs compared with {e.parent_id})", ""]
        sib = []
        for s in e.g.siblings(e.id):
            r = e.led.get(s)
            gain = (r["cv"] - e.parent["cv"]) * (1 if e.gib else -1) if isinstance(r.get("cv"), (int, float)) \
                and isinstance(e.parent.get("cv"), (int, float)) else None
            sib.append([s, (r.get("change") or {}).get("kind") or "-", f"{gain:+.5g}" if gain is not None else "-",
                        r.get("decision") or "-", _verdict_text(e.g, s)])
        lines += _table(sib, ["run", "kind", "gain", "decision", "audit"]) if sib else ["(none)"]
        lines += ["", "## What changed", ""]
        for k, (old, new) in e.options.items():
            lines.append(f"- option {k}: {old if old is not None else '(absent)'} -> "
                         f"{new if new is not None else '(absent)'}")
        for k, (old, new) in e.params.items():
            lines.append(f"- param {k}: {old!r} -> {new!r}")
        if e.features["added"] or e.features["removed"]:
            lines.append(f"- features added: {', '.join(e.features['added'][:30]) or '-'}; removed: "
                         f"{', '.join(e.features['removed'][:30]) or '-'}")
        lines.append(f"- code: {', '.join(e.files) if e.files else ('unchanged' if e.files == [] else 'no diff')}")
        hits = leak_lines(e.diff, e.st.target if e.st is not None else None)
        if hits:
            lines += ["", "## Lines to read first", ""]
            lines += [f"- {h['file']}:{h['line']} `{h['text'][:120]}` - {h['why']}" for h in hits[:40]]
        if e.diff:
            diff = e.diff.splitlines()
            lines += ["", "## Diff", "", "```diff", *diff[:max_lines], "```"]
            if len(diff) > max_lines:
                lines.append(f"({len(diff) - max_lines} more lines: `git diff {e.parent_code} {e.code}`)")
    kinds = dict.fromkeys([*([e.declared] if e.declared else []), *e.inferred])
    focus = [FOCUS[k] for k in sorted(kinds, key=lambda k: k not in D.LEAK_PRONE) if k in FOCUS]
    if res["scope"] == "blend":
        external = [m for m in e.g.members(e.id) if m not in e.g.ids()]
        if external:
            lines += ["", f"## Members with no ledger record ({len(external)})", "",
                      "No record, code or audit of their own: this audit is the only one they get. What their "
                      "entries in the stack's `params.members` say:", ""]
            lines += _external_table(root, e.rec, external)
            focus.insert(0, EXTERNAL_FOCUS.format(n=len(external), s="s" if len(external) > 1 else ""))
        focus.insert(0, FOCUS["blend"])
    for c in res["checks"]:
        if c["level"] == "high" and c["check"] == "oof-vs-test":
            focus.insert(0, "steps 2 and 6: a feature or input present in train but not at test time")
    from . import findings as FD

    leads = [i for i in FD.items(root) if i.get("status") != "refuted"
             and {"validation", "audit"} & set(i.get("implication") or [])]
    if leads:
        lines += ["", "## Findings (data-detective's, on validation and audits: leads to check)", ""]
        lines += [f"- {FD.line(i)}" for i in leads[:20]]
    lines += ["", "## Your report", ""]
    if res["scope"] == "edge":
        lines.append(f"Audit what changed between {e.parent_id} and {e.id}: the diff and options above, not the "
                     f"whole pipeline ({e.parent_id}'s side is audited on its own edge).")
    else:
        lines.append("Audit the whole pipeline as this run ran it (all eight steps).")
    if focus:
        lines += ["Focus:", *[f"- {f}" for f in dict.fromkeys(focus)]]
    marker = f"{e.id} against {e.parent_id}" if res["scope"] == "edge" and e.parent_id else f"{e.id} {res['scope']}"
    lines += ["", "End the report with these two lines:", "", "```", f"AUDITED: {marker}",
              "VERDICT: CLEAN | SUSPICIOUS | LEAKING", "```"]
    return "\n".join(lines) + "\n"
