"""The experiment ledger: one JSON line per experiment in ``.kaggle-gm/ledger.jsonl``.

Grandmasters win by running many small, well-recorded experiments. Every training run
should end with ``Ledger().log(...)`` so that CV, fold scores, params, the git commit,
and the OOF / test predictions needed for ensembling are never lost::

    from kgkit.experiment import Ledger, seed_everything
    seed_everything(42)
    ...
    exp = Ledger().log("lgbm_te_v3", cv=0.8123, fold_scores=scores, params=params,
                       features=feature_cols, oof=oof, test_pred=test_pred,
                       notes="added OOF target encoding of city x month")
    # after submitting:  kgkit ledger lb <exp_id> 0.8150

The ledger also remembers *decisions*: each experiment can name its ``parent`` (the baseline it
was compared against) and carry a ``decision`` (baseline / keep / discard / inconclusive). The
*accepted baseline* is the latest kept experiment, not simply the highest CV, so a lucky seed
or a leaky run never silently becomes the thing every new idea is measured against::

    rec = Ledger().log(..., parent="0009")
    report_comparison(rec, truth="data/train.csv:target")   # the paired verdict vs 0009, printed by the run
    kgkit exp finish 0012 keep "focal loss, +0.0021, 5/5 folds" --backlog 4   # decision + backlog in one call

Each record also says where its code is: ``git_commit`` and, when the workspace's code differed from that commit,
``git_snapshot`` (a commit of the code as it ran, kept under ``refs/kg/<id>``: :mod:`kgkit.snapshot`), the command
that ran it (``cmd``) and the ``phase`` of the competition it belongs to (``kgkit ledger phase``), so that the
journey of a finished competition can be written from the ledger (``kgkit ledger journey``).

Only the ledger (not the artefacts) should be committed to git.
"""

from __future__ import annotations

import functools
import json
import os
import random
import re
import shlex
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import evalset as E
from . import filelock as FL
from . import snapshot as SN
from . import state as S


SEED_ENV = "KG_SEED"  # a seed re-run: the seed(s) it trains with (`kgkit ledger seed-noise`)
REPLICA_ENV = "KG_REPLICA_OF"  # ...and the record it re-runs, which it is grouped with for the seed noise


def run_seeds(seeds):
    """The seed(s) a run trains with: ``seeds`` (an int or a list) as configured, or under KG_SEED, a seed re-run,
    as many new ones from KG_SEED on (KG_SEED, KG_SEED + 1, ...), so the re-run averages as many seeds as the
    record it re-runs."""
    s = os.environ.get(SEED_ENV, "").strip()
    if not s.lstrip("-").isdigit():
        return seeds
    if isinstance(seeds, (list, tuple)):
        return [int(s) + i for i in range(max(1, len(seeds)))]
    return int(s)


def seed_everything(seed: int = 42, deterministic_torch: bool = False) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except (ImportError, OSError):  # OSError: a torch whose DLLs fail to load (Windows) must not stop a GBDT run
        pass


def _git_info(cwd: Path, name: str | None = None) -> dict[str, Any]:
    """``git_commit``, ``git_dirty`` and, for a tree with changes, ``git_snapshot`` (:func:`kgkit.snapshot.git_info`).
    ``KG_NO_SNAPSHOT=1`` turns the snapshot off."""
    return SN.git_info(cwd, None if os.environ.get("KG_NO_SNAPSHOT") else name)


def _command(root: Path) -> str | None:
    """The command line that is running, as it could be typed again from the workspace: ``python <script> <args>``.
    None inside kgkit's own CLI (a record logged by hand: its command says nothing about how the result was made) and
    in a notebook kernel."""
    argv = list(sys.argv or ())
    if not argv or argv[0] in ("", "-c", "-"):  # python -c / stdin: no script to run again
        return None
    script = Path(argv[0])
    if (script.name == "__main__.py" and script.parent.name == "kgkit") or "ipykernel" in script.name:
        return None
    try:
        shown = script.resolve().relative_to(Path(root).resolve()).as_posix()
    except (OSError, ValueError):
        shown = argv[0]
    words = " ".join(shlex.quote(a) for a in [shown, *argv[1:]])
    return f"python {words}" if script.suffix == ".py" else words


ID_RANGE_RE = re.compile(r"^\s*(\d+)\s*\.\.\s*(\d+)\s*$")


DECISIONS = ("baseline", "keep", "discard", "inconclusive")
ACCEPTED = E.ACCEPTED
LB_ONLY_TAGS = E.LB_ONLY_TAGS  # LB score only: blends with public files, forks of public inference notebooks
MIN_DISTINCT_CV = 4
KEY_FIELDS = ("folds_hash", "eval_hash")  # fingerprints of the evaluation set a record was scored on


class NoControl(LookupError):
    """A screen whose baseline has no control at the screen's fidelity: there is nothing honest to compare it with."""


def has_own_cv(r: dict, holdout: bool = False) -> bool:
    """A score of its own on the evaluation set (see ``kgkit.evalset.own_score``)."""
    return E.own_score(r, holdout)


def score_preds(metric: str, y_true, pred, folds=None) -> tuple[float, list[float] | None]:
    """(score, per-fold scores) of predictions on the evaluation set, with the registered metric."""
    from . import metrics as M

    m = M.get(metric)
    y, pred = np.asarray(y_true), np.asarray(pred)
    if len(y) != len(pred):
        raise ValueError(f"predictions have {len(pred)} rows but the target has {len(y)}")
    if folds is None:
        return m(y, pred), None
    f = np.asarray(folds)
    return m(y[f >= 0], pred[f >= 0]), [m(y[f == k], pred[f == k]) for k in sorted(set(f[f >= 0].tolist()))]


def fmt_cv(r: dict, digits: int = 5) -> str:
    return f"{r['cv']:.{digits}f}" if isinstance(r.get("cv"), (int, float)) else "LB-only"


def selection_note(new: dict, base: dict) -> str | None:
    """Why two records' OOF scores are not like for like, or None. ``oof_selection`` says whether anything about a
    model (stopping round, epoch, checkpoint) was chosen on the fold it then predicts ("scored-fold": an optimistic
    OOF) or not ("independent"); the training templates record it (#109). Older records do not say."""
    a, b = new.get("oof_selection"), base.get("oof_selection")
    if a == b or (a is None and b is None):
        return None
    if "scored-fold" in (a, b):
        biased = new if a == "scored-fold" else base
        return (f"{biased['id']} chose its stopping round / epoch on the scored fold: its OOF is optimistic, so the "
                f"gain is biased {'up' if biased is new else 'down'}. Re-run it with selection off the scored fold "
                f"(the templates' default) before deciding a small gain.")
    old = new if a is None else base
    return (f"{old['id']} was logged before kgkit recorded how an OOF was selected. If its template early-stopped "
            f"or picked its best epoch on the scored fold, its OOF is optimistic: re-run it with this kgkit's "
            f"template before deciding a small gain.")


def report_comparison(rec: dict, parent: str | None = None, truth: str | None = None, folds: str | None = None,
                      fallback: bool = True, root: str | Path | None = None) -> dict | None:
    """Right after ``Ledger.log``: print the paired comparison of ``rec`` with ``parent`` (else its own parent, else
    the accepted baseline) and the `kgkit exp finish` call that records the decision, so the training output ends
    with the verdict (#127). ``truth`` (FILE:COL[,COL...], default eval_truth or the target in data/train.csv)
    adds the OOF bootstrap; with ``fallback`` a truth that does not fit gives way to the per-fold scores. Then the edge
    checks (``kgkit.edgecheck.after_log``): one line with the audit tier. Returns the verdict, or None. Never raises: a run that trained is not failed by its bookkeeping. A re-check on
    re-drawn folds (``KG_RECHECK``) is not compared: its split is not the baseline's."""
    if os.environ.get("KG_RECHECK"):
        return None
    res = None
    try:
        from . import cli_experiments as cli

        res = cli.compare_logged(rec, parent=parent, truth=truth, folds=folds, fallback=fallback, root=root)
    except SystemExit as e:
        print(f"not compared: {e}")
    except Exception as e:  # noqa: BLE001
        print(f"not compared ({type(e).__name__}: {e})")
    cur = rec.get("curves") or {}
    if cur.get("line"):  # L0 of its training curves; the digest is one command away
        print(f"{cur['line']} (digest: `kgkit curves {rec['id']}`)")
    try:  # the edge checks: whether, and how, the run is audited before it is kept (a decided record: already was)
        if rec.get("decision"):
            return res
        from . import edgecheck as EC
        from . import state as S

        line = EC.after_log(Path(root) if root else (S.find_root() or Path.cwd()), rec)
        if line:
            print(line)
    except Exception:  # noqa: BLE001
        pass
    return res


def _check_decision(d: str) -> str:
    d = d.lower()
    if d not in DECISIONS:
        raise ValueError(f"decision must be one of {DECISIONS}, got {d!r}")
    return d


def _slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", s).strip("-").lower()[:60] or "exp"


def _jsonable(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


def _locked(method):
    """Run a Ledger method that writes while holding the ledger's lock file (#126): ids are allocated and rewrites
    made against the file as it is now, not as another process last saw it. Re-entrant: ``decide`` -> ``update``."""
    @functools.wraps(method)
    def run(self, *args, **kwargs):
        with FL.locked(self.path):
            return method(self, *args, **kwargs)
    return run


class Ledger:
    def __init__(self, root: str | Path | None = None):
        if root is None:
            root = S.find_root() or Path.cwd()
        self.root = Path(root)
        self.dir = self.root / S.STATE_DIR
        self.path = self.dir / "ledger.jsonl"
        self.artifacts = self.root / "artifacts"
        self._upgrades: dict[str, str] = {}
        self._checked: set[str] = set()

    # ------------------------------------------------------------------ io
    def records(self) -> list[dict]:
        if not self.path.is_file():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return self._upgraded(out)

    def _upgraded(self, recs: list[dict]) -> list[dict]:
        """Fingerprints kgkit <= 1.7.1 took of the bytes of the current split file (or holdout labels) become the
        content fingerprint (``kgkit.evalset.upgrades``); the next ``update`` writes them back."""
        keys = {r.get(k) for r in recs for k in KEY_FIELDS if isinstance(r.get(k), str)} - self._checked
        if keys:
            self._upgrades.update(E.upgrades(self.root, keys))
            self._checked |= keys
        if self._upgrades:
            for r in recs:
                for k in KEY_FIELDS:
                    if isinstance(r.get(k), str) and r[k] in self._upgrades:
                        r[k] = self._upgrades[r[k]]
        return recs

    def _write_all(self, recs: list[dict]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
        FL.replace(tmp, self.path)

    def get(self, exp_id: str) -> dict:
        """The record with id ``exp_id``, else the first named ``exp_id``, else the one numbered ``exp_id``. A number
        two records share (two runs logged at once before #126) is refused, naming both: use the full id."""
        recs = self.records()
        exact = next((r for r in recs if r["id"] == exp_id), None) or next(
            (r for r in recs if r.get("name") == exp_id), None)
        if exact is not None:
            return exact
        if exp_id.isdigit():
            same = [r for r in recs if r["id"].split("_")[0].isdigit() and int(r["id"].split("_")[0]) == int(exp_id)]
            if len(same) > 1:
                raise KeyError(f"experiment number {exp_id} is ambiguous: {', '.join(r['id'] for r in same)} share it; "
                               "give the full id")
            if same:
                return same[0]
        raise KeyError(f"experiment {exp_id!r} not found in {self.path}")

    def ids(self, spec: str) -> list[str]:
        """Record ids for ``spec``: one id or name, a comma-separated list, or a range of numbers ``27..35`` (the
        records numbered 27 to 35 that exist). KeyError when a single ref is unknown or a range matches nothing."""
        out: list[str] = []
        for part in [p.strip() for p in str(spec).split(",") if p.strip()]:
            m = ID_RANGE_RE.match(part)
            if m:
                lo, hi = sorted((int(m.group(1)), int(m.group(2))))
                found = [r["id"] for r in self.records()
                         if r["id"].split("_")[0].isdigit() and lo <= int(r["id"].split("_")[0]) <= hi]
                if not found:
                    raise KeyError(f"no record numbered {lo}..{hi} in {self.path}")
                out += found
            else:
                out.append(self.get(part)["id"])
        return list(dict.fromkeys(out))

    def phases(self) -> list[dict]:
        """The phases records carry, in the order they first appear: ``{"name", "n", "first", "last"}`` (times of the
        first and last record). Records with no phase are counted under ``""``."""
        out: dict[str, dict] = {}
        for r in self.records():
            name = r.get("phase") or ""
            p = out.setdefault(name, {"name": name, "n": 0, "first": r.get("time"), "last": r.get("time")})
            p["n"] += 1
            p["last"] = r.get("time") or p["last"]
        return list(out.values())

    @_locked
    def set_phase(self, exp_ids: Sequence[str], phase: str) -> int:
        """Put existing records in a phase (records logged before a phase was named, or in the wrong one)."""
        want = set(exp_ids)
        recs = self.records()
        n = 0
        for r in recs:
            if r["id"] in want:
                r["phase"] = phase or None
                n += 1
        if n:
            self._write_all(recs)
        return n

    # ------------------------------------------------------------------ write
    @_locked
    def log(
        self,
        name: str,
        cv: float | None,
        fold_scores: Sequence[float] | None = None,
        params: dict | None = None,
        features: Sequence[str] | None = None,
        model: str | None = None,
        notes: str = "",
        oof: np.ndarray | None = None,
        test_pred: np.ndarray | None = None,
        tags: Sequence[str] = (),
        metric: str | None = None,
        folds: Sequence[int] | None = None,
        parent: str | None = None,
        decision: str | None = None,
        holdout_pred: np.ndarray | None = None,
        track: str | None = None,
        units=None,
        vault_pred: np.ndarray | None = None,
        change: dict | str | None = None,
        curves: str | Path | None = None,
        **extra,
    ) -> dict:
        """Append an experiment. ``folds_hash`` fingerprints the CV split (``folds`` if given, else the fold
        column of ``data/folds.csv``: the same digest) so blends can detect members trained on different splits.
        ``cv=None`` logs an LB-only record (tagged ``lb-only``): something that cannot be cross-validated,
        such as a blend with public submission files. ``holdout_pred`` stores per-row predictions on the
        workspace's labelled holdout (``eval_truth``), fingerprinted by ``eval_hash``, so two records can be
        compared paired on it. ``track``: the model line it starts (gbdt, cnn, ...); left out, it is its parent's
        line (a blend's: ``ensemble``; no parent: ``main``). ``units``: a ``kgkit.units.Units`` table, stored
        beside the arrays (see :meth:`log_units`). ``vault_pred``: predictions on the sealed vault's rows
        (``data/vault.csv``, ``kgkit.vault``), fingerprinted by ``vault_hash``; only ``kgkit vault check`` scores
        them. ``change``: the one change the run tests, ``{"summary", "kind"}`` or a summary (else KG_CHANGE and
        KG_CHANGE_KIND), the kind one of ``kgkit.dag.KINDS``: it decides how closely the run is audited.
        ``curves``: the run's output directory, whose training curves (``kgkit.curves``: ``curves/*.jsonl``, else the
        legacy ``curve_fold<k>.json``) are copied beside the record with their digest and ``curves.png``; the
        record's ``curves`` field holds the diagnosis (``log_curves``)."""
        if track:
            E.check_track(track)
        from . import dag as D
        from . import screen as SC

        if change is None and (os.environ.get(D.CHANGE_ENV) or os.environ.get(D.CHANGE_KIND_ENV)):
            change = {"summary": os.environ.get(D.CHANGE_ENV), "kind": os.environ.get(D.CHANGE_KIND_ENV) or None}
        change = D.check_change(change)
        from . import sweep as SW

        fidelity = extra.pop("fidelity", None) or SC.current_fidelity(self.root)
        control = extra.pop("control_of", None) or SC.control_of()
        sweep = extra.pop("sweep", None) or SW.tag()
        replica = extra.pop("replica_of", None) or os.environ.get(REPLICA_ENV, "").strip() or None
        seed_env = os.environ.get(SEED_ENV, "").strip()
        recs = self.records()
        if cv is None and not set(tags) & set(LB_ONLY_TAGS):
            tags = [*tags, "lb-only"]
        num = 1 + max([int(r["id"].split("_")[0]) for r in recs if r["id"].split("_")[0].isdigit()] or [0])
        exp_id = f"{num:04d}_{_slug(name)}"
        st = S.load(self.root)
        rec = {
            "id": exp_id,
            "name": name,
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "metric": metric or (st.metric if st else None),
            "cv": float(cv) if cv is not None else None,
            "cv_std": float(np.std(fold_scores)) if fold_scores is not None and len(fold_scores) else None,
            "fold_scores": [float(s) for s in fold_scores] if fold_scores is not None else None,
            "model": model,
            "params": _jsonable(params or {}),
            "n_features": len(features) if features is not None else None,
            "features": list(features) if features is not None else None,
            "tags": list(tags),
            "notes": notes,
            "lb_public": None,
            "lb_private": None,
            "submission": None,
            "folds_hash": self._folds_hash(folds),
            "recheck": os.environ.get("KG_RECHECK") or None,  # set by `kgkit recheck`: not on the frozen folds
            "parent": self._resolve_id(parent) if parent else None,
            **({"track": track} if track else {}),
            **({"fidelity": _jsonable(fidelity)} if fidelity else {}),  # a screen (KG_SCREEN / KG_FIDELITY)
            **({"control_of": self._resolve_id(control)} if control else {}),  # the baseline it is the control of
            **({"sweep": sweep} if sweep else {}),  # {name, variant, rung} of a `kgkit sweep` run
            **(self._replica_fields(replica, cv, seed_env) if replica else {}),  # a seed re-run (KG_REPLICA_OF)
            "decision": _check_decision(decision) if decision else None,
            **({"decision_seq": self._next_decision_seq()} if decision else {}),
            **({"change": change} if change else {}),
            "phase": (st.phase or None) if st else None,
            "cmd": _command(self.root),
            **_git_info(self.root, exp_id),
            **_jsonable(extra),
        }
        arrays = {"oof": oof, "test": test_pred, "holdout": holdout_pred, "vault": vault_pred}
        if vault_pred is not None:
            from . import vault as V

            rec["vault_hash"] = V.current_hash(self.root)
        if any(v is not None for v in arrays.values()):
            d = self.artifacts / exp_id
            d.mkdir(parents=True, exist_ok=True)
            for kind, arr in arrays.items():
                if arr is not None:
                    np.save(d / f"{kind}.npy", np.asarray(arr))
                    rec[f"{kind}_path"] = str((d / f"{kind}.npy").relative_to(self.root)).replace("\\", "/")
        if holdout_pred is not None:
            rec["eval_hash"] = E.spec_hash(self.root, st.eval_truth) if st is not None and st.eval_truth else None
        if units is not None:
            path = self.artifacts / exp_id / "units.npz"
            rec["units"] = {**units.save(path),
                            "path": str(path.relative_to(self.root)).replace("\\", "/")}
        if curves is not None:
            summary = self.log_curves(exp_id, curves, rec)
            if summary:
                rec["curves"] = summary
        self.dir.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    # ------------------------------------------------------------------ training curves
    CURVE_KEYS = ("unit", "total", "folds", "series", "select", "source", "status", "shape", "agree", "peak_frac",
                  "plateau_from", "kept_frac", "gap", "health", "select_tracks_val", "fold_disagree", "seed_sd", "hint_key",
                  "hint", "line")

    def curves_dir(self, rec: dict) -> Path | None:
        """Where a record's training curves are: its own copy (``curves.path``), else the template's output folder
        ``artifacts/<name>`` when that holds curve files (a record logged before traces were kept)."""
        path = (rec.get("curves") or {}).get("path")
        if path and (self.root / path).is_dir():
            return self.root / path
        old = self.artifacts / str(rec.get("name") or "")
        if rec.get("name") and ((old / "curves").is_dir() or any(old.glob("curve_fold*.json"))):
            return old
        return None

    def load_curves(self, exp_id: str) -> list[dict]:
        """The training curves (``kgkit.curves`` traces) of a record; [] when it has none."""
        from . import curves as C

        rec = exp_id if isinstance(exp_id, dict) else self.get(exp_id)
        d = self.curves_dir(rec)
        return C.find(d, metric=rec.get("metric")) if d is not None else []

    def log_curves(self, exp_id: str, source: str | Path, rec: dict) -> dict | None:
        """Copy the traces of ``source`` (a run's output folder) to ``artifacts/<exp_id>/curves``, diagnose them
        against the parent's, write ``digest.txt`` and ``curves.png`` there, and return the summary the record keeps.
        Never raises: a run that trained is not failed by its curves."""
        from . import curves as C

        try:
            src = Path(source)
            # a folder of traces, or the log (or notebook) of code that writes none: parsed (`kgkit.curves.parse_log`)
            traces = (C.parse_log(C.log_text(src)) if src.is_file() else C.find(src, metric=rec.get("metric")))
            if not traces:
                return None
            dest = self.artifacts / exp_id / "curves"
            C.save_run(traces, dest)
            traces = C.find(dest, metric=rec.get("metric"))
            parent, parent_id = [], rec.get("parent")
            if parent_id:
                try:
                    parent = self.load_curves(parent_id)
                except KeyError:
                    parent = []
            d = C.diagnose(traces, parent or None)
            rel = str(dest.relative_to(self.root)).replace("\\", "/")
            try:
                from . import curveplot as CP

                png, why = CP.run_figure(traces, dest / "curves.png", parent or None, title=exp_id, diag=d)
            except Exception as e:  # noqa: BLE001
                png, why = None, f"{type(e).__name__}: {e}"
            d["plot"] = f"{rel}/curves.png" if png else f"skipped ({why}); `kgkit curves {exp_id} --plot` draws it"
            (dest / "digest.txt").write_text(C.digest(traces, d, parent or None, title=exp_id,
                                                      parent_id=parent_id if parent else None), encoding="utf-8")
            out = {k: d[k] for k in self.CURVE_KEYS if d.get(k) is not None}
            vs = d.get("vs_parent")
            if vs:
                out["vs_parent"] = {"id": parent_id, **{k: vs[k] for k in ("folds", "leads_from",
                                                                           "reaches_parent_final_at", "end_gain",
                                                                           "time_ratio") if k in vs}}
            return {"path": rel, **out, "plot": d["plot"]}
        except Exception as e:  # noqa: BLE001
            print(f"note: training curves not kept ({type(e).__name__}: {e})")
            return None

    def log_units(self, name: str, units, fold_scores: Sequence[float] | None = None, **kw) -> dict:
        """Log a run scored on a unit table (``kgkit.units``): a custom pipeline (segmentation, detection, a
        multi-stage or 3D model, an LLM problem set, matches) whose metric is not one array of row predictions. The
        CV is the table's aggregate, the fold scores come from its ``fold`` column, and later runs on the same units
        are compared with it paired (``ledger compare``, ``report_comparison``). A ``mean`` table that does not say
        its direction takes the competition metric's."""
        if units.agg == "mean" and units.greater_is_better is None:
            units.greater_is_better = self._gib()
        if fold_scores is None:
            fold_scores = units.fold_scores()
        return self.log(name, units.score(), fold_scores=fold_scores, units=units, **kw)

    def load_units(self, exp_id: str):
        """The unit table of a record (``kgkit.units.Units``); ValueError when it has none."""
        from . import units as U

        r = self.get(exp_id)
        spec = r.get("units")
        if not spec:
            raise ValueError(f"{r['id']} has no unit table: log it with `Ledger.log_units` or "
                             "`kgkit ledger add <name> auto --units FILE`")
        return U.load(self.root / spec["path"], spec)

    def _replica_fields(self, replica: str, cv, seed_env: str) -> dict:
        """A re-run of record ``replica`` with another seed: grouped with it for the seed noise
        (``compare.seed_variance``). The same score again means the pipeline ignored KG_SEED (or has no randomness):
        flagged, it measures nothing."""
        try:
            base = self.get(replica)
            base = self.get(base["replica_of"]) if base.get("replica_of") else base  # a re-run of a re-run
        except KeyError:
            base = None
        out = {"replica_of": base["id"] if base else self._resolve_id(replica),
               "replica_seed": int(seed_env) if seed_env.lstrip("-").isdigit() else None}
        base_cv = base.get("cv") if base else None
        if isinstance(cv, (int, float)) and isinstance(base_cv, (int, float)) and \
                abs(float(cv) - base_cv) <= 1e-12 * max(1.0, abs(base_cv)):
            out["replica_identical"] = True
        return out

    def replica_seed(self, exp_id: str) -> int:
        """A seed for a re-run of ``exp_id`` that none of its runs used: past the largest seed it and its replicas
        averaged, so a run of several seeds gets as many new ones (KG_SEED, KG_SEED + 1, ...)."""
        rec = self.get(exp_id)
        used = []
        for r in [rec, *(x for x in self.records() if x.get("replica_of") == rec["id"])]:
            used += [int(s) for s in r.get("seeds") or () if isinstance(s, (int, float))]
            for k in ("replica_seed", "seed"):
                v = r.get(k) if k == "replica_seed" else (r.get("params") or {}).get(k)
                if isinstance(v, (int, float)):
                    used.append(int(v))
        return max(used or [41]) + 1

    def _resolve_id(self, ref: str) -> str:
        """Canonical id for a ref; unknown refs are kept verbatim (e.g. a local id named inside a remote
        Kaggle run, whose own ledger starts empty)."""
        try:
            return self.get(ref)["id"]
        except KeyError:
            return str(ref)

    def _folds_hash(self, folds: Sequence[int] | None) -> str | None:
        if folds is not None:
            return E.split_digest([np.asarray(folds, dtype="<i8").tobytes()])
        return E.folds_file_hash(self.root)  # recheck runs use a re-drawn split (KG_FOLDS_FILE)

    @_locked
    def update(self, exp_id: str, **fields) -> dict:
        recs = self.records()
        target = self.get(exp_id)["id"]
        for r in recs:
            if r["id"] == target:
                r.update(_jsonable(fields))
                self._write_all(recs)
                return r
        raise KeyError(exp_id)

    @_locked
    def mark(self, exp_ids: Sequence[str], **fields) -> int:
        """Set ``fields`` on several records in one rewrite; returns how many changed."""
        want = set(exp_ids)
        recs = self.records()
        n = 0
        for r in recs:
            if r["id"] in want:
                r.update(_jsonable(fields))
                n += 1
        if n:
            self._write_all(recs)
        return n

    def attach_lb(self, exp_id: str, public: float | None = None, private: float | None = None,
                  submission: str | None = None) -> dict:
        fields: dict[str, Any] = {}
        if public is not None:
            fields["lb_public"] = float(public)
        if private is not None:
            fields["lb_private"] = float(private)
        if submission is not None:
            fields["submission"] = submission
        return self.update(exp_id, **fields)

    @_locked
    def tag(self, exp_id: str, *tags: str, remove: bool = False) -> dict:
        """Add tags to a record (or remove them): the way to mark a record already logged, e.g. as
        ``public-lb-fitted``."""
        have = list(self.get(exp_id).get("tags") or ())
        new = [t for t in have if t not in tags] if remove else have + [t for t in dict.fromkeys(tags) if t not in have]
        return self.update(exp_id, tags=new)

    @_locked
    def decide(self, exp_id: str, decision: str, note: str = "", parent: str | None = None,
               member: bool = False, track: str | None = None, accept_bias: str | None = None) -> dict:
        """Record the keep/discard decision (and optionally the baseline it was compared against). The accepted
        decision made last sets the baseline, whatever the ledger order. ``member``: kept as an ensemble member,
        without becoming the baseline. A ``public-lb-fitted`` record can be discarded but never accepted: it would
        become the baseline new ideas are compared against. ``track``: put the record in that model line (with
        ``baseline``: start the line). A stack, or a keep as a member, that carries bias flags (``kgkit.bias``) is
        refused unless ``accept_bias`` gives the reason."""
        from . import bias as B

        decision, rec = _check_decision(decision), self.get(exp_id)
        if track:
            E.check_track(track)
        if member and decision != "keep":
            raise ValueError(f"--member keeps a record as an ensemble member without making it the baseline: it goes "
                             f"with keep, not {decision}")
        if decision in ACCEPTED and E.lb_fitted(rec):
            raise ValueError(f"{rec['id']} is tagged public-lb-fitted (tilted toward the public labels): it is display "
                             f"only and cannot be {decision}; decide discard, or remove the tag with "
                             f"`ledger tag {rec['id']} public-lb-fitted --remove` if it is not fitted")
        if decision in ACCEPTED and E.partial(rec):
            from . import screen as SC

            raise ValueError(f"{rec['id']} is a screen ({SC.describe(rec['fidelity'])}): its score is no estimate of "
                             f"the full pipeline's, so it is never {decision}. Promote it: run it at the next fidelity "
                             "(the full run), and decide that run; a screen is recorded discard or inconclusive")
        found = B.flags(rec, self.records()) if decision in ACCEPTED and B.gated(rec, member) else []
        accept_bias = (accept_bias or "").strip()
        if found and not accept_bias:
            raise ValueError(B.refusal(rec["id"], found, decision))
        fields: dict[str, Any] = {"decision": decision, "decided_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                  "decision_seq": self._next_decision_seq()}
        if found:
            fields["bias_accepted"] = B.labels(found)
            note = f"{note} (bias accepted: {accept_bias})" if note else f"bias accepted: {accept_bias}"
        if member or rec.get("member"):
            fields["member"] = bool(member)
        if note:
            fields["decision_note"] = note
        if parent:
            fields["parent"] = self.get(parent)["id"]  # locally the baseline must exist
        if track:
            fields["track"] = track
        return self.update(exp_id, **fields)

    def _next_decision_seq(self) -> int:
        """A counter that orders decisions: clocks tie within a second (a script, a sweep) and differ across
        machines."""
        return 1 + max([int(r.get("decision_seq") or 0) for r in self.records()] or [0])

    @_locked
    def import_preds(self, name: str, oof: np.ndarray, test_pred: np.ndarray | None, y_true=None,
                     folds: Sequence[int] | None = None, metric: str | None = None, cv: float | None = None,
                     notes: str = "", source: str = "external", tags: Sequence[str] = (), **extra) -> dict:
        """Log predictions produced elsewhere (a teammate, a reproduced public notebook) so they can be
        compared and blended like any other experiment. With ``y_true`` and ``folds`` the CV and fold
        scores are recomputed here, on *our* folds, instead of trusting a reported number."""
        st = S.load(self.root)
        metric = metric or (st.metric if st else None)
        fold_scores = None
        oof = np.asarray(oof)
        if y_true is not None and metric:
            if len(y_true) != len(oof):
                raise ValueError(f"OOF has {len(oof)} rows but the target has {len(y_true)}")
            cv, fold_scores = score_preds(metric, y_true, oof, folds)
        if cv is None:
            raise ValueError("pass cv, or y_true (+ folds) so it can be computed")
        return self.log(name, cv, fold_scores=fold_scores, oof=oof, test_pred=test_pred, notes=notes,
                        tags=list(dict.fromkeys([source, *tags])), metric=metric, model=source, **extra)

    # ------------------------------------------------------------------ read
    def baseline(self, fallback: bool = True, track: str | None = None) -> dict | None:
        """The accepted baseline of ``track`` (default: the primary one, the main line's): the experiment of that
        line decided ``keep`` or ``baseline`` most recently (not the last one in the ledger), leaving out members
        kept with ``--member`` (``evalset.accepted_baseline``). Falls back to the highest CV only when nothing has
        been accepted yet."""
        recs = self.records()
        r = E.accepted_baseline(recs, track)
        if track is not None:
            return r
        if r is not None:
            return r
        if fallback:
            best = self.best(1)
            return best[0] if best else None
        return None

    def heads(self) -> dict[str, dict]:
        """The accepted baseline of each model line, ``{track: record}`` (``evalset.track_heads``)."""
        return E.track_heads(self.records())

    def track(self, rec: dict) -> str:
        """The model line of a record (``evalset.track_of``)."""
        return E.track_of(rec, {r["id"]: r for r in self.records()})

    def base_for(self, rec: dict) -> dict | None:
        """What ``rec`` is compared with when no baseline is named (``evalset.base_for``): its nearest kept
        ancestor, else its parent; without a parent, its track's accepted baseline. A screen is compared with that
        baseline's control at its own fidelity (``NoControl`` when there is none). KeyError on a parent this
        ledger does not have."""
        rec = self.get(rec["id"]) if rec.get("id") else rec
        base = E.base_for(rec, self.records())
        if base is None or E.fidelity_key(base) == E.fidelity_key(rec):
            return base
        ctl = self.control(base["id"], rec)
        if ctl is None:
            from . import screen as SC

            name = (rec.get("fidelity") or {}).get("screen")
            how = (f"`kgkit screen control {base['id']} {name}` prints the command" if name else
                   f"run {base['id']}'s pipeline with the same KG_FIDELITY and KG_CONTROL_OF={base['id']}")
            raise NoControl(f"{rec['id']} is a screen ({SC.describe(rec.get('fidelity'))}) and {base['id']} is "
                            f"{SC.describe(base.get('fidelity'))}: it is compared with a control, {base['id']}'s "
                            f"pipeline run at the same fidelity, and there is none yet: {how}"
                            " (`kgkit sweep` runs it for you)")
        return ctl

    def control(self, base_id: str, like: dict) -> dict | None:
        """The newest control of ``base_id`` at the fidelity of ``like``, None when there is none."""
        key = E.fidelity_key(like)
        hits = [r for r in self.records() if r.get("control_of") == base_id and E.fidelity_key(r) == key
                and r["id"] != like.get("id") and not r.get("recheck")]
        return hits[-1] if hits else None

    def lineage(self, exp_id: str) -> list[dict]:
        """Chain of parents back to the root, oldest first — the list of changes a reverse ablation
        should re-test (each kept step that was only marginally significant is a suspect)."""
        chain, seen = [], set()
        rec: dict | None = self.get(exp_id)
        while rec is not None and rec["id"] not in seen:
            chain.append(rec)
            seen.add(rec["id"])
            try:
                rec = self.get(rec["parent"]) if rec.get("parent") else None
            except KeyError:
                rec = None
        return chain[::-1]

    def tries(self, exp_id: str, base_id: str | None = None) -> int:
        """How many candidates ``exp_id`` was picked from, for the best-of-N correction of its comparison (#134):
        the children of its parent (without a parent: of ``base_id``, the baseline it is compared with), itself
        included. A sweep's runs share their parent, and ideas tried one after another against one baseline count
        as much: each was a chance for noise to pass. Only runs with their own score on the same evaluation set
        count; re-checks on re-drawn folds do not, and re-runs of one pipeline with other seeds
        (``compare.replica_key``) count once, as does one variant of a sweep at each of its rungs. A screen counts
        (each was a chance for noise to promote a variant), the control of a rung does not."""
        from .compare import replica_key

        def one(r):
            sw = r.get("sweep") or {}
            return f"sweep:{sw['name']}:{sw['variant']}" if sw.get("name") and sw.get("variant") else (
                replica_key(r) or r["id"])

        rec = self.get(exp_id)
        parent = rec.get("parent") or (self._resolve_id(base_id) if base_id else None)
        family = [r for r in self.records() if parent and r.get("parent") == parent]
        holdout, key = self._holdout(), self.eval_record_key(rec)
        family = [r for r in family if not r.get("recheck") and not r.get("control_of") and not r.get("replica_of")
                  and (E.own_score(r, holdout) or (E.partial(r) and isinstance(r.get("cv"), (int, float))))
                  and self.eval_record_key(r) == key]
        return max(1, len({one(r) for r in [*family, rec]}))

    def decisions_on_folds(self, folds_hash: str | None) -> int:
        """How many keep/discard decisions were taken on one fold split — every decision spends a
        little of the split's ability to give unbiased estimates."""
        return E.decisions_on(self.records(), folds_hash, holdout=False)

    def _holdout(self) -> bool:
        st = S.load(self.root)
        return st is not None and st.holdout

    def eval_key(self) -> str | None:
        """Fingerprint of the evaluation set scores are compared on (the holdout labels or the fold split)."""
        return E.current_key(self.root, S.load(self.root))

    def decisions_on_evalset(self) -> int:
        return E.decisions_on(self.records(), self.eval_key(), self._holdout())

    def load_oof(self, exp_id: str) -> np.ndarray:
        return np.load(self.root / self.get(exp_id)["oof_path"])

    def load_eval_pred(self, exp_id: str) -> np.ndarray:
        """Per-row predictions on the evaluation set: the holdout predictions in a ``holdout+lb`` workspace, the
        OOF otherwise."""
        r = self.get(exp_id)
        key = "holdout_path" if self._holdout() else "oof_path"
        if not r.get(key):
            what = "holdout predictions" if key == "holdout_path" else "OOF predictions"
            raise ValueError(f"{r['id']} has no {what} on file: log them with "
                             f"`kgkit ledger add <name> auto --pred FILE:COLS` (or `ledger import`)")
        return np.load(self.root / r[key])

    def eval_record_key(self, r: dict) -> str | None:
        return E.record_key(r, self._holdout())

    def load_test(self, exp_id: str) -> np.ndarray:
        return np.load(self.root / self.get(exp_id)["test_path"])

    def load_vault(self, exp_id: str) -> np.ndarray:
        """Predictions on the sealed vault's rows (``kgkit.vault``); KeyError when the record has none."""
        return np.load(self.root / self.get(exp_id)["vault_path"])

    def _gib(self) -> bool:
        st = S.load(self.root)
        if st is not None:
            return st.greater_is_better
        return True

    def best(self, n: int = 5, key: str = "cv") -> list[dict]:
        holdout = self._holdout()
        recs = [r for r in self.records() if r.get(key) is not None and not r.get("recheck")
                and not r.get("replica_of")  # a seed re-run measures noise: its luckier score is no best CV
                and not r.get("pre_vault")  # scored rows that the vault took since (kgkit.vault)
                and (key != "cv" or has_own_cv(r, holdout))]
        return sorted(recs, key=lambda r: r[key], reverse=self._gib())[:n]

    def borrowed_scores(self) -> list[dict]:
        """Records with a CV that is not their own (e.g. a K-fold blend with public files logged with a component's
        CV): left out of best CV and the CV-LB correlation."""
        holdout = self._holdout()
        return [r for r in self.records() if isinstance(r.get("cv"), (int, float)) and not r.get("recheck")
                and not E.partial(r) and not has_own_cv(r, holdout)]

    def cv_lb_pairs(self) -> list[tuple[float, float]]:
        """(CV, public LB) of submissions that have a cross-validated score of their own."""
        holdout = self._holdout()
        return [(r["cv"], r["lb_public"]) for r in self.records()
                if r.get("lb_public") is not None and has_own_cv(r, holdout) and not r.get("recheck")]

    def cv_lb_correlation(self) -> dict | None:
        """None unless >= MIN_DISTINCT_CV submissions with distinct own CVs: with fewer, a correlation of
        1.00 is an artefact (two LB-only blends logged with their base stack's CV gave exactly that)."""
        pairs = self.cv_lb_pairs()
        if len(pairs) < 3 or len({round(c, 12) for c, _ in pairs}) < MIN_DISTINCT_CV:
            return None
        cv, lb = np.array(pairs).T
        if np.ptp(lb) == 0:
            return None
        from scipy.stats import pearsonr, spearmanr

        return {"n": len(pairs), "pearson": float(pearsonr(cv, lb)[0]), "spearman": float(spearmanr(cv, lb)[0])}

    def noise_note(self) -> str:
        """What is known about the noise of differences between scores on the evaluation set: the paired SE
        measured by recent `ledger compare` runs (read from .kaggle-gm/comparisons.jsonl, never re-computed here).

        Never a formula of n and the score: two models scored on the same rows are strongly correlated, so the
        noise of their *difference* is far below the SE of one absolute score, and only a paired comparison on
        stored predictions measures it."""
        st = S.load(self.root)
        if st is None:
            return ""
        noise = E.recent_noise(self.root, self.eval_key())
        measured = (f"{E.format_noise(noise)}: gains under ~{E.fmt_se(2 * noise['se'])} are within noise"
                    if noise else "")
        if not st.holdout:
            return f"noise: {measured}" if noise else ""
        n = st.holdout_n or (noise or {}).get("n_units")
        body = f"; {measured}" if noise else ("; noise of differences not measured yet: store holdout predictions "
                                              "(`kgkit ledger add <name> auto --pred FILE:COLS`) and run "
                                              "`kgkit ledger compare` (paired)")
        if st.holdout_se:
            body += (f"; holdout_se {E.fmt_se(st.holdout_se)} is the SE of one absolute score, not a threshold for "
                     "differences between models")
        size = f"n={n}" if n else "size unknown"
        return f"CV here is a fixed holdout ({size}{body}); the public LB is the second opinion"

    def cv_lb_summary(self) -> str:
        """One line on CV-LB agreement, or why it is not reported."""
        corr = self.cv_lb_correlation()
        pairs = self.cv_lb_pairs()
        holdout = self._holdout()
        lb_only = sum(1 for r in self.records() if r.get("lb_public") is not None and not has_own_cv(r, holdout))
        skipped = f"; {lb_only} LB-only submission(s) left out" if lb_only else ""
        if corr:
            line = (f"CV-LB correlation over {corr['n']} subs: pearson {corr['pearson']:.2f}, "
                    f"spearman {corr['spearman']:.2f}{skipped}")
        elif pairs:
            line = (f"CV-LB correlation: not reported ({len(pairs)} subs with their own CV, "
                    f"{len({round(c, 12) for c, _ in pairs})} distinct CVs; needs >= {MIN_DISTINCT_CV}){skipped}")
        else:
            return ""
        note = self.noise_note()
        return line + (f"\n  {note}" if note else "")

    def table(self, n: int = 15, sort: str = "time") -> str:
        recs = self.records()
        if sort == "cv":
            recs = self.best(n)
        else:
            recs = recs[-n:]
        if not recs:
            return "(ledger is empty)"
        lines = ["| id | cv | ±std | LB | decision | model | notes |", "|---|---|---|---|---|---|---|"]
        for r in recs:
            std = E.fmt_se(r["cv_std"]) if r.get("cv_std") is not None else ""
            lb = f"{r['lb_public']:.5f}" if r.get("lb_public") is not None else ""
            lb += " (fitted)" if lb and E.lb_fitted(r) else ""
            note = (r.get("notes") or "").replace("|", "/").replace("\n", " ")[:70]
            lines.append(f"| {r['id']} | {fmt_cv(r)} | {std} | {lb} | {r.get('decision') or ''} | "
                         f"{r.get('model') or ''} | {note} |")
        return "\n".join(lines)
