"""Scans: broad, cheap checks that return *anomalies*, ranked, for the data-detective to explain.

A checklist finds what someone already thought of; a scan flags what is surprising, and the detective then has to
explain each high anomaly or record it as an open question (``kgkit findings add``). Each anomaly is a dict
``{scan, what, level (high | medium), score (0-1, for ranking), evidence, do}``.

- ``order``: the target follows the row order or the id (ids handed out after sorting, files appended by class).
- ``dupes``: duplicate feature rows with conflicting labels, duplicates inside train, test rows that copy train rows.
- ``entities``: a column (or pair) whose values repeat and whose rows share the target: a hidden group that random
  folds split, and how many test rows belong to groups seen in train.
- ``missing``: missingness that predicts the target, and columns missing far more (or less) often in test.
- ``stability``: a feature whose relation to the target changes sign or size across folds (or time buckets).
- ``slices``: where the model's out-of-fold loss is high beyond its own uncertainty. Searching many slices finds
  chance patterns, so each slice is *found* on half the folds and only reported when the other half *confirms* it.

Every signal is put on a 0-1 scale: 2 x |AUC - 0.5| for a binary target, |Spearman| for a numeric one. A signal is
an anomaly only beyond NOISE_Z / sqrt(n) of the rows it rests on.

    kgkit scan all data/train.csv --test data/test.csv            # target, id and folds from the workspace
    kgkit scan slices data/train.csv --oof 0007                   # a ledger record's out-of-fold predictions
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SCANS = ("order", "dupes", "entities", "missing", "stability", "slices")
NOISE_Z = 4.0       # a signal counts beyond NOISE_Z / sqrt(n): random data stays under it
HIGH = 0.3          # a signal (0-1) from here on is high
LEVELS = {"high": 0, "medium": 1, "info": 2}


def _anom(scan, what, score, level, evidence, do=""):
    return {"scan": scan, "what": what, "score": round(float(min(max(score, 0.0), 1.0)), 3), "level": level,
            "evidence": evidence, "do": do}


def _rank(anoms: list[dict]) -> list[dict]:
    return sorted(anoms, key=lambda a: (LEVELS.get(a["level"], 3), -a["score"]))


def _binary(y: pd.Series) -> bool:
    return y.dropna().nunique() == 2


def _signed(x, y) -> float:
    """Signed signal of x for y on a -1..1 scale (2 AUC - 1 for a binary y, Spearman otherwise); NaN when it cannot
    be computed."""
    x, y = pd.Series(np.asarray(x, dtype=float)), pd.Series(np.asarray(y))
    m = x.notna() & y.notna()
    x, y = x[m], y[m]
    if len(x) < 10 or x.nunique() < 2 or y.nunique() < 2:
        return np.nan
    if y.nunique() == 2:
        from sklearn.metrics import roc_auc_score

        return float(2 * roc_auc_score(pd.factorize(y, sort=True)[0], x) - 1)
    if not pd.api.types.is_numeric_dtype(y):
        return np.nan
    from scipy import stats

    with np.errstate(all="ignore"):
        c = stats.spearmanr(x, y)[0]
    return float(c) if pd.notna(c) else np.nan


def _noise(n) -> float:
    return NOISE_Z / np.sqrt(max(n, 1))


def _level(signal: float, n: int) -> str | None:
    if not np.isfinite(signal) or abs(signal) <= _noise(n):
        return None
    return "high" if abs(signal) >= HIGH else "medium"


def _target_num(y: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y):
        return y.astype(float)
    return pd.Series(pd.factorize(y, sort=True)[0], index=y.index).astype(float).where(y.notna())


def _features(df: pd.DataFrame, target: str | None, id_col: str | None) -> list[str]:
    return [c for c in df.columns if c not in (target, id_col)]


def _num(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def _idlike(df: pd.DataFrame, cols) -> list[str]:
    """Integer columns with a different value on every row: ids, running numbers, record numbers."""
    out = []
    for c in cols:
        s = df[c]
        if _num(s) and len(s) > 20 and s.notna().all() and s.is_unique:
            v = s.to_numpy(dtype=float)
            if np.all(np.equal(np.mod(v, 1), 0)):
                out.append(c)
    return out


# ---------------------------------------------------------------------------------------------------------- order
def order(train: pd.DataFrame, target: str, id_col: str | None = None) -> list[dict]:
    y = _target_num(train[target])
    n = int(y.notna().sum())
    out = []
    pos = np.arange(len(train), dtype=float)
    same = id_col in train.columns and _num(train[id_col]) and np.array_equal(train[id_col].to_numpy(dtype=float), pos)
    cands = [("row order (= `%s`)" % id_col if same else "row order", pos)]
    if id_col in train.columns and _num(train[id_col]) and not same:
        cands.append((f"`{id_col}`", train[id_col].to_numpy(dtype=float)))
    for c in _idlike(train, [c for c in train.columns if c not in (target, id_col)]):
        cands.append((f"`{c}` (a running number)", train[c].to_numpy(dtype=float)))
    for name, x in cands:
        s = _signed(x, y)
        lvl = _level(s, n)
        if lvl:
            out.append(_anom("order", f"the target follows {name}", abs(s), lvl,
                             f"signal {s:+.2f} over {n} rows (noise {_noise(n):.2f})",
                             "is the file sorted, appended by class or by time, or were ids given after the label? "
                             "Drop the column, and check the test ids follow the same rule (a leak if they do)"))
    yy = y.to_numpy()
    if n > 20 and np.nanstd(yy) > 0:
        a, b = yy[:-1], yy[1:]
        m = ~(np.isnan(a) | np.isnan(b))
        with np.errstate(all="ignore"):
            acf = float(np.corrcoef(a[m], b[m])[0, 1])
        lvl = _level(acf, n) if np.isfinite(acf) else None
        if lvl:
            out.append(_anom("order", "neighbouring rows share the target (lag-1 autocorrelation in file order)",
                             abs(acf), lvl, f"autocorrelation {acf:+.2f} over {n} rows",
                             "rows come in blocks (an entity, a session, a time window): random folds put a block on "
                             "both sides; group or time folds"))
    return _rank(out)


# ---------------------------------------------------------------------------------------------------------- dupes
def _hash(df: pd.DataFrame) -> pd.Series:
    return pd.util.hash_pandas_object(df.astype(str), index=False)


def dupes(train: pd.DataFrame, test: pd.DataFrame | None = None, target: str | None = None,
          id_col: str | None = None, decimals: int = 2) -> list[dict]:
    feats = _features(train, target, id_col)
    feats = [c for c in feats if c not in _idlike(train, feats)]  # a copy keeps its own running number
    if not feats:
        return []
    out = []
    n = len(train)
    h = _hash(train[feats])
    dup = h.duplicated(keep=False)
    if target in train.columns and dup.any():
        k = pd.DataFrame({"h": h[dup], "y": train.loc[dup, target].astype(str)})
        nun = k.groupby("h")["y"].nunique()
        bad = nun[nun > 1].index
        rows = int(k["h"].isin(bad).sum())
        if rows:
            share = rows / n
            out.append(_anom("dupes", "duplicate feature rows with conflicting labels", 10 * share,
                             "high" if share >= 0.005 or rows >= 10 else "medium",
                             f"{len(bad)} groups, {rows} rows ({share:.1%} of train)",
                             "label noise or a missing feature that tells them apart: look at a few groups; the "
                             "metric caps what any model can reach on them"))
        same = int(dup.sum()) - (rows if rows else 0)
    else:
        same = int(dup.sum())
    if same:
        share = same / n
        out.append(_anom("dupes", "duplicate feature rows inside train", 2 * share,
                         "high" if share >= 0.05 else "medium", f"{same} rows ({share:.1%} of train)",
                         "copies in different folds score as memorised: deduplicate or keep copies in one fold"))
    num = [c for c in feats if _num(train[c]) and train[c].nunique() > 20]
    if num:
        near = train[feats].copy()
        for c in num:
            sd = float(train[c].std()) or 1.0
            near[c] = (train[c] / sd).round(decimals)
        extra = int(_hash(near).duplicated(keep=False).sum()) - int(dup.sum())
        if extra > 0:
            share = extra / n
            out.append(_anom("dupes", "near-duplicate rows (equal after rounding to 0.01 sd)", 2 * share,
                             "high" if share >= 0.05 else "medium", f"{extra} rows beyond the exact copies "
                             f"({share:.1%} of train)",
                             "the same entity measured twice, or augmented copies: group them for the folds"))
    if test is not None:
        both = [c for c in feats if c in test.columns]
        if both:
            seen = set(_hash(train[both]))
            k = int(_hash(test[both]).isin(seen).sum())
            if k:
                share = k / len(test)
                out.append(_anom("dupes", "test rows that copy a train row", 10 * share,
                                 "high" if share >= 0.01 and k >= 5 else "medium",
                                 f"{k} of {len(test)} test rows ({share:.1%}) equal a train row on {len(both)} "
                                 "columns",
                                 "their train labels may be their test labels (check on the copies inside train); "
                                 "the CV should hold the same share of copies"))
    return _rank(out)


# ------------------------------------------------------------------------------------------------------- entities
def _keys(train: pd.DataFrame, feats: list[str]) -> list[tuple[str, pd.Series]]:
    n = len(train)
    disc = [c for c in feats if not pd.api.types.is_float_dtype(train[c]) or train[c].nunique() <= n / 2]
    out = []
    for c in disc:
        k = train[c].nunique()
        if 20 <= k <= n / 2:
            out.append((f"`{c}`", train[c].astype(str)))
    small = [c for c in disc if 2 <= train[c].nunique() < 20 or not pd.api.types.is_float_dtype(train[c])]
    for i, a in enumerate(small):
        for b in small[i + 1:]:
            key = train[a].astype(str) + "|" + train[b].astype(str)
            k = key.nunique()
            if 20 <= k <= n / 2 and train[a].nunique() < k and train[b].nunique() < k:
                out.append((f"`{a}` x `{b}`", key))
    return out


def entities(train: pd.DataFrame, test: pd.DataFrame | None = None, target: str | None = None,
             id_col: str | None = None) -> list[dict]:
    if target not in train.columns:
        return []
    y = _target_num(train[target])
    out = []
    for name, key in _keys(train, _features(train, target, id_col)):
        cnt = key.map(key.value_counts())
        s = y.groupby(key).transform("sum")
        m = (cnt >= 2) & y.notna()
        loo = ((s - y) / (cnt - 1)).where(m)
        sig = _signed(loo[m], y[m])
        nm = int(m.sum())
        lvl = _level(sig, nm)
        if not lvl or sig < 0:
            continue
        ev = f"{key.nunique()} values, {len(key) / key.nunique():.1f} rows each; the other rows' mean target " \
             f"predicts a row's target (signal {sig:.2f})"
        if test is not None:
            cols = [c.strip("`") for c in name.split(" x ")]
            if all(c in test.columns for c in cols):
                tkey = test[cols[0]].astype(str)
                for c in cols[1:]:
                    tkey = tkey + "|" + test[c].astype(str)
                k = int(tkey.isin(set(key)).sum())
                ev += f"; {k} of {len(test)} test rows ({k / max(len(test), 1):.0%}) belong to values seen in train"
        out.append(_anom("entities", f"{name} acts as a hidden group: rows sharing it share the target", sig, lvl, ev,
                         "random folds put one entity on both sides: fold by it (`kgkit folds --group`) when test "
                         "entities are new; when they are seen in train, an entity's history is a feature"))
    return _rank(out)


# -------------------------------------------------------------------------------------------------------- missing
def missing(train: pd.DataFrame, test: pd.DataFrame | None = None, target: str | None = None,
            id_col: str | None = None) -> list[dict]:
    out = []
    feats = _features(train, target, id_col)
    y = _target_num(train[target]) if target in train.columns else None
    n = len(train)
    for c in feats:
        na = train[c].isna()
        rate = float(na.mean())
        if y is not None and 0.005 <= rate <= 0.995:
            sig = _signed(na.astype(float), y)
            k = int(min(na.sum(), n - na.sum()))
            lvl = _level(sig, k)
            if lvl:
                out.append(_anom("missing", f"missingness of `{c}` predicts the target", abs(sig), lvl,
                                 f"missing in {rate:.1%} of train rows; signal {sig:+.2f} (noise {_noise(k):.2f})",
                                 "why is it missing? A value recorded only after the outcome is a leak; a real "
                                 "pattern is a feature (an is-missing flag), if test is missing the same way"))
        if test is not None and c in test.columns and len(test):
            te = float(test[c].isna().mean())
            diff = abs(te - rate)
            p = (rate * n + te * len(test)) / (n + len(test))
            se = np.sqrt(max(p * (1 - p), 1e-12) * (1 / n + 1 / len(test)))
            if diff >= 0.05 and diff > NOISE_Z * se:
                out.append(_anom("missing", f"`{c}` is missing in {te:.0%} of test rows, {rate:.0%} of train", diff,
                                 "high" if diff >= 0.2 else "medium",
                                 f"{te:.1%} of {len(test)} test rows vs {rate:.1%} of {n} train rows",
                                 "test was collected differently: a model leaning on this column meets other "
                                 "inputs at test time; validate on test-like rows or impute the same way"))
    return _rank(out)


# ------------------------------------------------------------------------------------------------------ stability
def stability(train: pd.DataFrame, target: str, folds=None, id_col: str | None = None,
              time_col: str | None = None, buckets: int = 5) -> list[dict]:
    y = _target_num(train[target])
    if time_col and time_col in train.columns:
        t = pd.to_datetime(train[time_col], errors="coerce") if not _num(train[time_col]) else train[time_col]
        groups = pd.qcut(t.rank(method="first"), buckets, labels=False).to_numpy()
        label = f"{time_col} buckets"
    elif folds is not None:
        groups = np.asarray(folds)
        label = "folds"
    else:
        return []
    ids = sorted(g for g in pd.unique(groups[~pd.isna(groups)]) if g >= 0)
    if len(ids) < 2:
        return []
    out = []
    for c in _features(train, target, id_col):
        if c == time_col or not _num(train[c]) or train[c].nunique() < 3:
            continue
        sig, ns = [], []
        for g in ids:
            m = groups == g
            sig.append(_signed(train.loc[m, c], y[m]))
            ns.append(int(m.sum()))
        s = np.array(sig, dtype=float)
        if np.isnan(s).all():
            continue
        noise = _noise(min(ns)) * 0.75
        lo, hi = np.nanmin(s), np.nanmax(s)
        flip = hi > noise and lo < -noise
        spread = hi - lo
        if not flip and spread < 2 * HIGH:
            continue
        what = f"`{c}` relates to the target differently across {label}"
        ev = "signal per " + label.rstrip("s") + ": " + ", ".join(f"{g}: {v:+.2f}" for g, v in zip(ids, s))
        out.append(_anom("stability", what + (" (the sign flips)" if flip else ""), spread / 2,
                         "high" if flip else "medium", ev,
                         "a relation that holds in some folds only is fitted noise or a shift: find what the folds "
                         "differ by (time, source, group) before building on the feature"))
    return _rank(out)


# --------------------------------------------------------------------------------------------------------- slices
def discovery_folds(folds) -> list:
    """The folds slices are found on (every other fold, from the first); the rest confirm them."""
    ids = sorted(int(f) for f in pd.unique(np.asarray(folds)) if f >= 0)
    return ids[::2]


def _row_loss(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
    """``(excess, loss, kind)`` per row. For a binary target the loss is log loss and the excess is log loss minus
    the entropy of the prediction: 0 on average in every slice of a calibrated model, so slices of genuinely
    uncertain rows are not flagged. Otherwise both are the squared error."""
    if set(np.unique(y[~np.isnan(y)])) <= {0.0, 1.0} and np.nanmin(p) >= 0 and np.nanmax(p) <= 1:
        q = np.clip(p, 1e-6, 1 - 1e-6)
        ll = -(y * np.log(q) + (1 - y) * np.log(1 - q))
        ent = -(q * np.log(q) + (1 - q) * np.log(1 - q))
        return ll - ent, ll, "log loss beyond the prediction's own entropy"
    se = (y - p) ** 2
    return se, se, "squared error"


def _candidates(train: pd.DataFrame, feats: list[str], max_cats: int = 30) -> list[tuple[str, np.ndarray]]:
    out = []
    for c in feats:
        s = train[c]
        if _num(s) and s.nunique() > 10:
            try:
                b = pd.qcut(s, 5, duplicates="drop")
            except ValueError:
                continue
            for iv in b.cat.categories:
                out.append((f"`{c}` in [{iv.left:.3g}, {iv.right:.3g}]", (b == iv).to_numpy()))
        else:
            for v in s.astype(str).value_counts().index[:max_cats]:
                out.append((f"`{c}` = {v}", (s.astype(str) == v).to_numpy()))
            if s.isna().any():
                out.append((f"`{c}` missing", s.isna().to_numpy()))
    return out


def slices(train: pd.DataFrame, target: str, oof, folds=None, id_col: str | None = None, seed: int = 0,
           top: int = 10, z_min: float = 3.0) -> list[dict]:
    y = _target_num(train[target]).to_numpy()
    p = np.asarray(oof, dtype=float)
    if p.ndim != 1 or len(p) != len(train):
        raise ValueError(f"slices needs one out-of-fold prediction per train row ({len(train)}), got shape {p.shape}")
    ok = ~(np.isnan(y) | np.isnan(p))
    if folds is None:
        folds = np.random.default_rng(seed).integers(0, 2, len(train))
    folds = np.asarray(folds)
    disc = discovery_folds(folds)
    a = ok & np.isin(folds, disc)
    b = ok & (folds >= 0) & ~np.isin(folds, disc)
    if a.sum() < 50 or b.sum() < 50:
        return []
    excess, loss, kind = _row_loss(y, p)
    raw = np.where(ok, excess, np.nan)
    base_a, sd_a = np.nanmean(raw[a]), np.nanstd(raw[a]) or 1e-12
    base_b, sd_b = np.nanmean(raw[b]), np.nanstd(raw[b]) or 1e-12
    scale = float(np.nanmean(loss[b]))
    min_n = max(30, int(0.01 * ok.sum()))
    found = []
    for name, m in _candidates(train, _features(train, target, id_col)):
        ma, mb = m & a, m & b
        if ma.sum() < min_n or mb.sum() < min_n:
            continue
        za = (np.nanmean(raw[ma]) - base_a) / (sd_a / np.sqrt(ma.sum()))
        if za >= z_min:
            found.append((za, name, mb))
    out = []
    for za, name, mb in sorted(found, key=lambda t: -t[0])[:top]:
        eff = np.nanmean(raw[mb]) - base_b
        zb = eff / (sd_b / np.sqrt(mb.sum()))
        if zb < z_min:
            continue
        score = eff / max(scale, 1e-12)
        out.append(_anom("slices", f"the model fails on {name}", score, "high" if score >= 0.25 else "medium",
                         f"{kind} +{eff:.3g} per row over {int(mb.sum())} rows of folds "
                         f"{sorted(set(folds[b].tolist()))} ({score:.0%} of the mean loss); found on folds {disc} "
                         f"(z {za:.1f}), confirmed on the others (z {zb:.1f})",
                         "what do these rows have that the model does not see? A missing feature, another "
                         "population, noisy labels: look at the worst rows of the slice"))
    return _rank(out)


# -------------------------------------------------------------------------------------------------------- running
def run(names, train: pd.DataFrame, test: pd.DataFrame | None = None, target: str | None = None,
        id_col: str | None = None, folds=None, oof=None, time_col: str | None = None) -> list[dict]:
    """The named scans (``SCANS`` for all) over what is given; a scan missing an input says so as an ``info`` line."""
    out = []
    has_y = bool(target) and target in train.columns
    for name in names:
        if name not in SCANS:
            raise ValueError(f"unknown scan {name!r}: {', '.join(SCANS)} or all")
        need = {"order": has_y, "entities": has_y, "stability": has_y and (folds is not None or bool(time_col)),
                "slices": has_y and oof is not None}.get(name, True)
        if not need:
            out.append(_anom(name, "skipped: needs " + {"order": "the target", "entities": "the target",
                                                         "stability": "the target and folds (or --time-col)",
                                                         "slices": "the target and --oof"}[name],
                             0, "info", ""))
            continue
        if name == "order":
            out += order(train, target, id_col)
        elif name == "dupes":
            out += dupes(train, test, target if has_y else None, id_col)
        elif name == "entities":
            out += entities(train, test, target, id_col)
        elif name == "missing":
            out += missing(train, test, target if has_y else None, id_col)
        elif name == "stability":
            out += stability(train, target, folds, id_col, time_col)
        elif name == "slices":
            out += slices(train, target, oof, folds, id_col)
    return _rank(out)


def report(anoms: list[dict], title: str = "Scan") -> str:
    found = [a for a in anoms if a["level"] != "info"]
    lines = [f"# {title}", ""]
    if found:
        lines += ["| level | scan | what | evidence |", "|---|---|---|---|"]
        lines += [f"| {a['level']} | {a['scan']} | {a['what']} | {a['evidence']} |" for a in found]
        lines += ["", "What to ask next:"]
        lines += [f"- {a['what']}: {a['do']}" for a in found if a["do"]]
    else:
        lines.append("No anomaly beyond the noise.")
    skipped = [a for a in anoms if a["level"] == "info"]
    if skipped:
        lines += [""] + [f"- {a['scan']}: {a['what']}" for a in skipped]
    lines += ["", "Explain each high anomaly or record it as an open question: `kgkit findings add \"<question>\" "
              "--lens scan --evidence \"<the numbers>\"`; an anomaly explained by a check is a finding (`--kind "
              "finding --status confirmed --script src/eda/<check>.py`)."]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------- the command
def folds_spec(spec: str) -> tuple[str, str]:
    """``FILE[:COL]`` -> (file, column; default ``fold``). A Windows drive (``C:\\...``) stays in the path."""
    path, sep, col = spec.rpartition(":")
    if not sep or len(path) == 1 or "/" in col or "\\" in col:
        return spec, "fold"
    return path, col or "fold"


def _scan_folds(spec: str | None, train, id_col: str | None):
    """Fold ids aligned to the train rows: ``FILE[:COL]`` (default column ``fold``), matched on the id column when
    both files have it (folds.csv also lists vault rows that train.csv no longer holds)."""
    import numpy as np

    if not spec:
        return None
    path, col = folds_spec(spec)
    from .cli_common import _read

    df = _read(path)
    if col not in df.columns:
        raise SystemExit(f"{path} has no column {col}")
    if id_col and id_col in df.columns and id_col in train.columns:
        pos = df.set_index(id_col)[col]
        f = train[id_col].map(pos)
        if f.isna().any():
            raise SystemExit(f"{path}: {int(f.isna().sum())} train rows have no fold")
        return f.to_numpy(dtype=int)
    if len(df) != len(train):
        raise SystemExit(f"{path} has {len(df)} rows, train has {len(train)}, and no shared id column to align them")
    return np.asarray(df[col], dtype=int)


def cli_scan(a):
    from pathlib import Path

    from . import state as S
    from .cli_common import _load_pred, _preds, _read

    which = list(SCANS) if a.which == "all" else [a.which]
    if a.which != "all" and a.which not in SCANS:
        raise SystemExit(f"unknown scan {a.which!r}: {', '.join(SCANS)} or all")
    root = S.find_root() or Path.cwd()
    st = S.load(root) if S.find_root() else None
    target = a.target or (st.target if st else None)
    id_col = a.id_col or (st.id_col if st else None)
    train = _read(a.train)
    test = _read(a.test) if a.test else None
    folds_spec = a.folds
    if folds_spec is None and (root / "data" / "folds.csv").is_file():
        folds_spec = str(root / "data" / "folds.csv")
    folds = _scan_folds(folds_spec, train, id_col)
    oof = None
    if a.oof:
        if a.oof.endswith(".npy") or ":" in a.oof:
            oof = _preds(a.oof, f"{a.train}:{target}" if target else None, id_col or "")
        else:
            from .experiment import Ledger

            oof, _ = _load_pred(Ledger(root), a.oof, len(train))
    try:
        anoms = run(which, train, test, target=target, id_col=id_col, folds=folds, oof=oof, time_col=a.time_col)
    except ValueError as e:
        raise SystemExit(f"scan: {e}")
    rep = report(anoms, title="Scan: " + ", ".join(which))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(rep, encoding="utf-8")
        print(f"wrote {a.out}")
    print(rep)
