"""EDA that surfaces what matters for *winning*, not for pretty plots, in two layers.

- **The profile** (:func:`quick_eda`): leaks, ID-like columns, train/test drift, unseen categories, target shape and
  anything that will make a naive CV lie.
- **The signal** (:func:`signal`, #177): how the target depends on the features. The target across each feature's
  bins (non-monotonic shapes, spikes at single values, target rates per category with intervals), the shape of the
  signal (a linear model against depth-1, depth-2 and deep boosted trees: additive, pairwise or deeper), the pairs
  that interact beyond their own shapes, equations between columns and whether their residuals predict the target,
  and, given the dataset the rows were made from (``original``), clipping, value grids, copied rows and whether
  its label rule transfers.

Every score of the signal layer is out of sample: fitted on one half of the rows, scored on the other, and its z
comes from the paired row-level errors, so a pattern found by searching many columns has to hold on unseen rows.
Large data is sampled (``sample`` rows) so the report takes minutes. The leads at the end are questions for the
data-detective, not answers: each is explained or recorded (``kgkit findings add ... --lens signal``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def _is_num(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def _univariate_strength(x: pd.Series, y: pd.Series) -> float:
    """max(AUC, 1-AUC) for binary targets, |spearman| for numeric targets (1.0 = perfect)."""
    m = x.notna() & y.notna()
    x, y = x[m], y[m]
    if len(x) < 10 or x.nunique() < 2:
        return np.nan
    if y.nunique() == 2:
        from sklearn.metrics import roc_auc_score

        auc = roc_auc_score(pd.factorize(y, sort=True)[0], x)
        return round(float(max(auc, 1 - auc)), 3)
    if _is_num(y):
        with np.errstate(all="ignore"):
            c = stats.spearmanr(x, y)[0]
        return round(float(abs(c)), 3) if pd.notna(c) else np.nan
    return np.nan


def column_profile(train: pd.DataFrame, test: pd.DataFrame | None = None, target: str | None = None,
                   id_col: str | None = None) -> pd.DataFrame:
    rows = []
    for c in train.columns:
        if c in (target, id_col):
            continue
        s = train[c]
        r = {
            "column": c,
            "dtype": str(s.dtype),
            "n_unique": int(s.nunique(dropna=True)),
            "missing%": round(100 * s.isna().mean(), 2),
            "top_share": round(float(s.value_counts(normalize=True, dropna=False).iloc[0]), 3) if len(s) else np.nan,
        }
        if test is not None and c in test.columns:
            t = test[c]
            r["test_missing%"] = round(100 * t.isna().mean(), 2)
            if _is_num(s) and _is_num(t):
                a, b = s.dropna(), t.dropna()
                r["drift_ks"] = round(float(stats.ks_2samp(a, b).statistic), 3) if len(a) and len(b) else np.nan
                r["unseen_in_test%"] = np.nan
            else:
                seen = set(s.dropna().unique())
                r["drift_ks"] = np.nan
                r["unseen_in_test%"] = round(100 * float((~t.dropna().isin(seen)).mean()), 2) if t.notna().any() else 0.0
        if target is not None and _is_num(s):
            r["univariate"] = _univariate_strength(s, train[target])
        rows.append(r)
    return pd.DataFrame(rows)


def _md_table(df: pd.DataFrame, max_rows: int = 60) -> str:
    df = df.head(max_rows)
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r.values) + " |")
    return "\n".join(lines)


def quick_eda(train: pd.DataFrame, test: pd.DataFrame | None = None, target: str | None = None,
              id_col: str | None = None, title: str = "Quick EDA") -> str:
    """Return a markdown EDA report with an explicit list of red flags."""
    out = [f"# {title}", ""]
    out.append(f"- train: {train.shape[0]:,} rows x {train.shape[1]} cols "
               f"({train.memory_usage(deep=True).sum() / 1e6:.1f} MB)")
    if test is not None:
        out.append(f"- test: {test.shape[0]:,} rows x {test.shape[1]} cols (test/train ratio {len(test) / max(1, len(train)):.2f})")
        only_train = [c for c in train.columns if c not in test.columns and c != target]
        if only_train:
            out.append(f"- columns only in train (besides target): {only_train} — not usable as features unless reconstructable")
    flags: list[str] = []

    if target is not None and target in train.columns:
        y = train[target]
        out += ["", "## Target", ""]
        if _is_num(y) and y.nunique() > 20:
            out.append(f"- continuous: mean {y.mean():.4g}, std {y.std():.4g}, min {y.min():.4g}, "
                       f"median {y.median():.4g}, max {y.max():.4g}, skew {y.skew():.2f}")
            if y.min() >= 0 and y.skew() > 2:
                flags.append("target is heavily right-skewed and non-negative — try log1p transform / RMSLE-style training")
        else:
            vc = y.value_counts(normalize=True)
            out.append("- classes: " + ", ".join(f"{k}: {v:.3f}" for k, v in vc.head(20).items()))
            if vc.iloc[-1] < 0.05:
                flags.append(f"class imbalance: rarest class share {vc.iloc[-1]:.4f} — stratify folds, check metric sensitivity, consider thresholds")
        if y.isna().any():
            flags.append(f"target has {int(y.isna().sum())} missing values")

    prof = column_profile(train, test, target, id_col)
    out += ["", "## Columns", "", _md_table(prof)]

    n = len(train)
    for _, r in prof.iterrows():
        c = r["column"]
        if r["n_unique"] <= 1:
            flags.append(f"`{c}` is constant — drop")
        if r["n_unique"] == n and c != id_col:
            flags.append(f"`{c}` is unique per row (ID-like) — drop as a feature unless it encodes order/time (check vs target)")
        if r["missing%"] > 50:
            flags.append(f"`{c}` is {r['missing%']}% missing — missingness itself may be predictive")
        if "test_missing%" in r and pd.notna(r.get("test_missing%")) and abs(r["test_missing%"] - r["missing%"]) > 10:
            flags.append(f"`{c}` missing rate differs train {r['missing%']}% vs test {r['test_missing%']}%")
        if pd.notna(r.get("drift_ks", np.nan)) and r["drift_ks"] > 0.1:
            flags.append(f"`{c}` drifts between train and test (KS {r['drift_ks']}) — run adversarial validation")
        if pd.notna(r.get("unseen_in_test%", np.nan)) and r["unseen_in_test%"] > 5:
            flags.append(f"`{c}` has {r['unseen_in_test%']}% test values unseen in train — target encodings will fall back to prior")
        if pd.notna(r.get("univariate", np.nan)) and r["univariate"] > 0.97:
            flags.append(f"`{c}` alone predicts the target almost perfectly (univariate {r['univariate']}) — possible LEAK, investigate")

    feats = [c for c in train.columns if c not in (target, id_col)]
    dup = int(train.duplicated(subset=feats).sum()) if feats else 0
    if dup:
        msg = f"{dup} duplicated feature rows in train"
        if target is not None:
            conflicting = train[train.duplicated(subset=feats, keep=False)].groupby(feats, dropna=False)[target].nunique()
            msg += f" ({int((conflicting > 1).sum())} groups with conflicting targets — label noise ceiling)"
        flags.append(msg + " — duplicates across folds inflate CV; consider grouping them")
    if test is not None and feats:
        common = [c for c in feats if c in test.columns]
        if common:
            merged = test[common].merge(train[common].drop_duplicates(), on=common, how="inner")
            if len(merged):
                flags.append(f"{len(merged)} test rows exactly match a train row on all features — possible leak to exploit (lookup)")

    if target is not None and target in train.columns and _is_num(train[target]):
        with np.errstate(all="ignore"):
            rc = stats.spearmanr(np.arange(n), train[target].to_numpy(), nan_policy="omit")[0]
        if pd.notna(rc) and abs(rc) > 0.1:
            flags.append(f"row order correlates with target (spearman {rc:.2f}) — data is sorted/time-ordered; random KFold may leak")

    out += ["", "## Red flags", ""]
    out += [f"- {f}" for f in flags] if flags else ["- none detected (still run adversarial validation)"]
    return "\n".join(out)


# ================================================================================================== the signal layer
SAMPLE = 100_000    # rows for the signal layer: binned shapes and models take minutes at most
BINS = 10           # quantile bins of a numeric feature
LEVELS = 15         # category levels kept per feature (the rest pooled as "other")
DETAIL = 8          # features whose bins the report shows
PAIR_FEATURES = 10  # the strongest features whose pairs are tested
Z_SIG = 3.0         # an out-of-sample gain counts from this z
Z_CELL = 4.0        # a single bin, value or level stands out from this z (many are looked at)
MIN_DELTA = 0.002   # a model step must remove this share of the target's variance to count
STEP_SHARE = 0.10   # a deeper model carries the signal when it adds this share of what the shallower one explains;
MINOR_SHARE = 0.02  # a smaller step beyond noise is a minor gain (shallow boosting approximates a smooth pair or a
                    # product only roughly, so a deep model always edges ahead a little on strong signal)
RELATION_R2 = 0.98  # out-of-sample R2 from which a column is a function of the others
MAX_RELATION_COLS = 40


def target_kind(y: pd.Series, kind: str | None = None) -> str:
    """binary | multiclass | regression: two values are binary, a number with more than 20 values a regression."""
    if kind:
        return kind
    v = y.dropna()
    if v.nunique() <= 2:
        return "binary"
    return "regression" if _is_num(v) and v.nunique() > 20 else "multiclass"


def _target_matrix(y: pd.Series, kind: str) -> tuple[np.ndarray, list[str], np.ndarray]:
    """``(Y, names, codes)``: Y holds one column per statistic shown (the rate of the second class; one rate per
    class for a multiclass target, the 10 most common and the rest pooled; the value for a regression), codes are
    the class codes the models fit (the value for a regression)."""
    name = y.name
    if kind == "regression":
        v = y.to_numpy(float)
        return v[:, None], [f"mean {name}"], v
    codes, uniq = pd.factorize(y, sort=True)
    if kind == "binary":
        pos = uniq[-1]
        return (codes == len(uniq) - 1).astype(float)[:, None], [f"P({name}={pos})"], codes
    top = y.value_counts().index[:10]
    cols = [(y == c).to_numpy(float) for c in top]
    names = [f"P({name}={c})" for c in top]
    if y.nunique() > len(top):
        cols.append((~y.isin(top)).to_numpy(float))
        names.append(f"P({name}=other)")
    return np.column_stack(cols), names, codes


def _fmt(v) -> str:
    if isinstance(v, (float, np.floating)):
        return f"{v:.4g}"
    return str(v)


def _codes(x: pd.Series, bins: int = BINS, levels: int = LEVELS) -> tuple[np.ndarray, list[str], bool]:
    """``(codes, labels, numeric)``: quantile bins of a numeric feature with more than 20 values, every value of one
    with fewer (in order), else the most common levels (the rest pooled as "other"); missing values get a code of
    their own."""
    if _is_num(x) and x.nunique() > 20:
        q = pd.qcut(x, bins, duplicates="drop")
        codes = np.asarray(q.cat.codes, dtype=int).copy()
        labels = [f"{_fmt(iv.left)} to {_fmt(iv.right)}" for iv in q.cat.categories]
        numeric = True
    else:
        top = sorted(x.dropna().unique()) if _is_num(x) else list(x.value_counts().index[:levels])
        codes = np.asarray(pd.Index(top).get_indexer(x), dtype=int).copy()
        labels = [_fmt(v) for v in top]
        rest = (codes == -1) & x.notna().to_numpy()
        if rest.any():
            codes[rest] = len(labels)
            labels.append("other")
        numeric = False
    miss = x.isna().to_numpy()
    if miss.any():
        codes[miss] = len(labels)
        labels.append("missing")
    return codes, labels, numeric


def _cell_means(codes: np.ndarray, y: np.ndarray, k: int) -> tuple[np.ndarray, float]:
    """Empirical-Bayes cell means of ``y``: each cell shrunk toward the mean by ``sigma2 / tau2`` rows (the within-cell
    variance over the variance of the true cell means, by the method of moments), so cells with no real difference
    fall back to the mean and many small cells do not add noise."""
    n = len(y)
    mu = float(y.mean())
    cnt = np.bincount(codes, minlength=k).astype(float)
    sums = np.bincount(codes, weights=y, minlength=k)
    means = np.divide(sums, cnt, out=np.full(k, mu), where=cnt > 0)
    used = int((cnt > 0).sum())
    within = float(((y - means[codes]) ** 2).sum()) / max(n - used, 1)
    between = float((cnt * (means - mu) ** 2).sum())
    tau2 = (between - (used - 1) * within) / max(n - (cnt ** 2).sum() / n, 1e-12)
    if tau2 <= 0 or used < 2:
        return np.full(k, mu), mu
    m = within / tau2
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt + m > 0, (sums + m * mu) / (cnt + m), mu), mu


def _oos(codes: np.ndarray, Y: np.ndarray, half: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row-level squared errors out of sample, each half predicted from the other: ``(cell means, constant)``, the
    cell means shrunk by empirical Bayes (:func:`_cell_means`)."""
    k = int(codes.max()) + 1
    e_cell, e_const = np.zeros(len(codes)), np.zeros(len(codes))
    for fit in (half, ~half):
        ev = ~fit
        for j in range(Y.shape[1]):
            means, mu = _cell_means(codes[fit], Y[fit, j], k)
            e_cell[ev] += (Y[ev, j] - means[codes[ev]]) ** 2
            e_const[ev] += (Y[ev, j] - mu) ** 2
    return e_cell, e_const


def _paired(e_new: np.ndarray, e_old: np.ndarray, scale: float) -> tuple[float, float]:
    """``(delta, z)``: the error ``e_new`` removes from ``e_old`` as a share of ``scale`` (the constant's total error),
    and the z of the paired row-level difference."""
    d = e_old - e_new
    sd = d.std()
    z = float(d.mean() / (sd / np.sqrt(len(d)))) if sd > 0 else 0.0
    return float(d.sum() / scale) if scale > 0 else 0.0, z


def _interval(stat, sd, n, rate: bool):
    """95% interval of a bin's mean: Wilson for a rate, normal otherwise."""
    n = np.maximum(n, 1)
    if rate:
        zz = 1.96 ** 2
        d = 1 + zz / n
        mid = (stat + zz / (2 * n)) / d
        half = 1.96 * np.sqrt(stat * (1 - stat) / n + zz / (4 * n * n)) / d
        return np.clip(mid - half, 0, 1), np.clip(mid + half, 0, 1)
    half = 1.96 * sd / np.sqrt(n)
    return stat - half, stat + half


def _spikes(x: pd.Series, y: np.ndarray, top: int = 10) -> list[dict]:
    """Single values of a numeric feature, each holding 0.5% of the rows or more, whose target differs from the rows
    just around them (the 5% of rows on either side by rank): a fill value, a clipping bound, a generator artefact."""
    v = x.to_numpy(float)
    ok = ~np.isnan(v)
    n = int(ok.sum())
    if n < 100:
        return []
    vc = x.value_counts()
    cand = vc[vc >= max(30, 0.005 * n)].index[:top]
    s = np.sort(v[ok])
    w = max(int(0.05 * n), 30)
    sd = float(np.std(y[ok]))
    out = []
    for val in cand:
        m = v == val
        i0, i1 = np.searchsorted(s, val, "left"), np.searchsorted(s, val, "right")
        lo, hi = s[max(i0 - w, 0)], s[min(i1 + w, n) - 1]
        nb = ok & (v >= lo) & (v <= hi) & ~m
        if nb.sum() < 30:
            continue
        yi, yo = y[m], y[nb]
        diff = yi.mean() - yo.mean()
        se = np.sqrt(yi.var() / len(yi) + yo.var() / len(yo))
        z = diff / se if se > 0 else 0.0
        if abs(z) >= Z_CELL and abs(diff) >= 0.1 * sd:
            out.append({"value": float(val), "share": float(m.sum() / len(v)), "n": int(m.sum()),
                        "inside": float(yi.mean()), "around": float(yo.mean()), "z": round(float(z), 1),
                        "edge": "min" if val == s[0] else "max" if val == s[-1] else ""})
    return out


def _shape(bins: list[dict], ordered: bool, z: float, signed: float) -> str:
    """flat | increasing | decreasing | non-monotonic | levels (unordered): the steps between neighbouring bins that
    stand out."""
    if z < Z_SIG:
        return "flat"
    if not ordered:
        return "levels"
    b = [r for r in bins if r["bin"] != "missing"]
    ups = downs = 0
    for a, c in zip(b, b[1:]):
        se = np.hypot(a["se"], c["se"])
        if se > 0 and abs(c["stat"] - a["stat"]) / se >= Z_SIG:
            ups += c["stat"] > a["stat"]
            downs += c["stat"] < a["stat"]
    if ups and downs:
        return "non-monotonic"
    if ups or downs:
        return "increasing" if ups else "decreasing"
    first, last = b[0], b[-1]
    se = np.hypot(first["se"], last["se"])
    if se > 0 and abs(last["stat"] - first["stat"]) / se >= Z_SIG:
        return "increasing" if last["stat"] > first["stat"] else "decreasing"
    if np.isfinite(signed) and abs(signed) > 0:
        return "weak, " + ("increasing" if signed > 0 else "decreasing")
    return "weak"


def _feature(x: pd.Series, Y: np.ndarray, half: np.ndarray, kind: str, scale: float) -> dict:
    from .scans import _signed

    codes, labels, numeric = _codes(x)
    e_cell, e_const = _oos(codes, Y, half)
    gain, z = _paired(e_cell, e_const, scale)
    k = len(labels)
    cnt = np.bincount(codes, minlength=k).astype(float)
    means = np.column_stack([np.bincount(codes, weights=Y[:, j], minlength=k) for j in range(Y.shape[1])])
    means = means / np.maximum(cnt, 1)[:, None]
    overall = Y.mean(0)
    col = int(np.argmax((cnt[:, None] * (means - overall) ** 2).sum(0)))
    y = Y[:, col]
    sq = np.bincount(codes, weights=y ** 2, minlength=k) / np.maximum(cnt, 1)
    sd = np.sqrt(np.maximum(sq - means[:, col] ** 2, 0))
    stat = means[:, col]
    rate = kind != "regression"
    lo, hi = _interval(stat, sd, cnt, rate)
    se = sd / np.sqrt(np.maximum(cnt, 1))
    bins = []
    for i, lab in enumerate(labels):
        if not cnt[i]:
            continue
        zc = (stat[i] - overall[col]) / se[i] if se[i] > 0 else 0.0
        bins.append({"bin": lab, "n": int(cnt[i]), "stat": float(stat[i]), "lo": float(lo[i]), "hi": float(hi[i]),
                     "se": float(se[i]), "significant": bool(abs(zc) >= Z_CELL)})
    ordered = _is_num(x)
    signed = _signed(x, y) if ordered else np.nan
    out = {"feature": x.name, "type": "numeric" if ordered else "category", "gain": round(gain, 4),
           "z": round(z, 1), "signed": round(signed, 3) if np.isfinite(signed) else np.nan, "stat": col,
           "overall": float(overall[col]), "bins": bins, "spikes": _spikes(x, y) if numeric else []}
    out["shape"] = _shape(bins, ordered, z, signed)
    return out


def _usable(df: pd.DataFrame, feats: list[str]) -> list[str]:
    """Features the signal layer can bin: not text and not a different string on (nearly) every row."""
    out = []
    for c in feats:
        s = df[c]
        if s.notna().sum() < 20 or s.nunique() < 2:
            continue
        if not _is_num(s) and (s.nunique() > 0.5 * len(s) or s.dropna().astype(str).str.len().mean() > 50):
            continue
        out.append(c)
    return out


def _halves(n: int, codes: np.ndarray | None, folds, rng) -> tuple[np.ndarray, str]:
    """Two halves of the rows: the frozen folds' even and odd folds when given, else random (stratified by class)."""
    if folds is not None:
        f = np.asarray(folds)
        ids = sorted(int(v) for v in pd.unique(f) if v >= 0)
        if len(ids) >= 2:
            disc = ids[::2]
            return np.isin(f, disc), f"folds {disc} vs {[i for i in ids if i not in disc]}"
    order = np.lexsort((rng.random(n), codes)) if codes is not None else rng.permutation(n)
    half = np.zeros(n, bool)
    half[order[::2]] = True
    return half, "random halves" + (" (stratified by class)" if codes is not None else "")


def _design(frames: list[pd.DataFrame], feats: list[str]) -> tuple[list[np.ndarray], list[bool]]:
    """Model inputs for each frame, coded alike: numbers as floats, categories as codes shared by all frames (one
    with more than 250 levels as its frequency), missing as NaN."""
    Xs = [np.full((len(f), len(feats)), np.nan) for f in frames]
    cat = []
    for j, c in enumerate(feats):
        cols = [f[c] if c in f.columns else pd.Series(np.nan, index=f.index) for f in frames]
        if all(_is_num(s) or s.isna().all() for s in cols):
            for X, s in zip(Xs, cols):
                X[:, j] = s.to_numpy(float)
            cat.append(False)
            continue
        allv = pd.concat(cols, ignore_index=True)
        codes, uniq = pd.factorize(allv.astype(str).where(allv.notna()))
        codes = codes.astype(float)
        is_cat = len(uniq) <= 250
        if not is_cat:
            freq = pd.Series(codes).map(pd.Series(codes).value_counts()).to_numpy(float)
            codes = freq
        codes[allv.isna().to_numpy()] = np.nan
        start = 0
        for X, s in zip(Xs, cols):
            X[:, j] = codes[start:start + len(s)]
            start += len(s)
        cat.append(is_cat)
    return Xs, cat


def _probs(model, X, n_classes: int) -> np.ndarray:
    p = model.predict_proba(X)
    out = np.full((len(X), n_classes), 1e-6)
    out[:, np.asarray(model.classes_, dtype=int)] = p
    return out / out.sum(1, keepdims=True)


def _row_loss(kind: str, y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Squared error for a regression, log loss otherwise (``p``: one column per class)."""
    if kind == "regression":
        return (y - p) ** 2
    q = np.clip(p[np.arange(len(y)), y.astype(int)], 1e-6, 1)
    return -np.log(q)


def _model(kind: str, which: str, cat: list[bool]):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    if which == "linear":
        num = [j for j, c in enumerate(cat) if not c]
        cats = [j for j, c in enumerate(cat) if c]
        parts = []
        if num:
            parts.append(("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True,
                                                             keep_empty_features=True), StandardScaler()), num))
        if cats:
            parts.append(("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value=-1),
                                               OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=30)),
                          cats))
        est = Ridge(alpha=1.0) if kind == "regression" else LogisticRegression(max_iter=2000)
        return make_pipeline(ColumnTransformer(parts), est)
    depth = {"depth 1": 1, "depth 2": 2, "deep": None}[which]
    cls = HistGradientBoostingRegressor if kind == "regression" else HistGradientBoostingClassifier
    # shallow trees need a high rate to approximate a product in few rounds; deep ones overfit fast (a rare class in
    # log loss most of all), so they get a lower rate, bigger leaves and an L2 penalty
    deep = depth is None
    return cls(max_depth=depth, max_leaf_nodes=31 if deep else None, learning_rate=0.1 if deep else 0.2,
               min_samples_leaf=50 if deep else 20, l2_regularization=1.0 if deep else 0.0, max_iter=3000,
               early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, random_state=0,
               categorical_features=np.asarray(cat) if any(cat) else None)


MODELS = ("linear", "depth 1", "depth 2", "deep")


def _fit_predict(kind, which, cat, X_fit, y_fit, X_ev, n_classes):
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # convergence and dtype notices of a quick, fixed model
        m = _model(kind, which, cat).fit(X_fit, y_fit)
    return m.predict(X_ev) if kind == "regression" else _probs(m, X_ev, n_classes)


def _signal_shape(X, cat, y, kind, half, n_classes) -> tuple[dict, dict, np.ndarray]:
    """Out-of-fold row losses of the constant and of each model (each half predicted from the other), the
    comparison, and the depth-1 model's out-of-fold predictions (the additive fit the pairs are measured against)."""
    n = len(y)
    losses = {}
    preds = {}
    for which in ("constant",) + MODELS:
        e = np.empty(n)
        p_all = np.empty(n) if kind == "regression" else np.empty((n, n_classes))
        for fit in (half, ~half):
            ev = ~fit
            if which == "constant":
                if kind == "regression":
                    p = np.full(ev.sum(), y[fit].mean())
                else:
                    pr = np.bincount(y[fit].astype(int), minlength=n_classes) + 1.0
                    p = np.tile(pr / pr.sum(), (ev.sum(), 1))
            else:
                p = _fit_predict(kind, which, cat, X[fit], y[fit], X[ev], n_classes)
            p_all[ev] = p
            e[ev] = _row_loss(kind, y[ev], p)
        losses[which], preds[which] = e, p_all
    scale = losses["constant"].sum()
    rows, prev = [], "constant"
    for which in MODELS:
        explained, z_const = _paired(losses[which], losses["constant"], scale)
        r = {"model": which, "explained": round(explained, 4), "z": round(z_const, 1)}
        if which != "linear":
            d, z = _paired(losses[which], losses[prev], scale)
            r["vs"], r["delta"], r["z_step"] = prev, round(d, 4), round(z, 1)
        rows.append(r)
        prev = which
    # depth 1 is measured against the linear model, depth 2 against depth 1, deep against depth 2
    step = {r["model"]: r for r in rows}

    def size(name) -> str:
        r = step[name]
        if r.get("z_step", 0) < Z_SIG or r.get("delta", 0) < MIN_DELTA:
            return ""
        base = max(step[r["vs"]]["explained"], 0.0)
        return "major" if r["delta"] >= STEP_SHARE * base else "minor" if r["delta"] >= MINOR_SHARE * base else ""

    best = max(rows, key=lambda r: r["explained"])
    if best["z"] < Z_SIG or best["explained"] <= 0:
        verdict = "none"
    elif size("deep") == "major":
        verdict = "higher-order"
    elif size("depth 2") == "major":
        verdict = "pairwise"
    else:
        verdict = "additive"
    minor = [m for m in ("depth 2", "deep") if size(m) == "minor"] if verdict != "none" else []
    return ({"models": rows, "verdict": verdict, "minor": minor, "nonlinear": size("depth 1") == "major"},
            losses, preds["depth 1"])


def _pairs(s: pd.DataFrame, feats: list[str], R: np.ndarray, half: np.ndarray, scale: float, top: int = 8) -> list:
    """Pairs whose joint cells explain the additive model's out-of-fold residual beyond either feature alone."""
    from itertools import combinations

    coded = {c: _codes(s[c], bins=4, levels=5) for c in feats}
    out = []
    for a, b in combinations(feats, 2):
        ca, la, _ = coded[a]
        cb, lb, _ = coded[b]
        pc = ca * len(lb) + cb
        e_pair, _ = _oos(pc, R, half)
        e_a, _ = _oos(ca, R, half)
        e_b, _ = _oos(cb, R, half)
        e_one = e_a if e_a.sum() <= e_b.sum() else e_b
        delta, z = _paired(e_pair, e_one, scale)
        if z < Z_SIG or delta <= 0:
            continue
        cnt = np.bincount(pc, minlength=len(la) * len(lb))
        mean_r = np.column_stack([np.bincount(pc, weights=R[:, j], minlength=len(cnt)) for j in range(R.shape[1])])
        mean_r = mean_r / np.maximum(cnt, 1)[:, None]
        score = np.where(cnt[:, None] >= 30, np.abs(mean_r) * np.sqrt(cnt)[:, None], 0)
        i, j = np.unravel_index(int(np.argmax(score)), score.shape)
        out.append({"a": a, "b": b, "delta": round(delta, 4), "z": round(z, 1),
                    "where": f"`{a}` {la[i // len(lb)]} and `{b}` {lb[i % len(lb)]}", "residual": float(mean_r[i, j]),
                    "n": int(cnt[i])})
    return sorted(out, key=lambda r: -r["delta"])[:top]


def _decimals(v: np.ndarray) -> int | None:
    """Decimal places the values are written with (0-3), None when they are not on such a grid."""
    v = v[np.isfinite(v)][:20_000]
    for d in range(4):
        w = v * 10 ** d
        if np.mean(np.abs(w - np.round(w)) < 1e-6) >= 0.99:
            return d
    return None


def _values(s: pd.DataFrame, feats: list[str], R: np.ndarray, half: np.ndarray, scale: float, top: int = 10) -> list:
    """What the depth-1 model leaves at the level of single values: per-value means of its out-of-fold residual
    (values a smooth shape averages away: a generator's value tokens, rounding, codes), and the last digit of the
    written value; each fitted on one half, scored on the other."""
    out = []
    for c in feats:
        x = s[c]
        nu = x.nunique()
        r = {"feature": c, "values": int(nu), "value_delta": np.nan, "value_z": np.nan, "digit_delta": np.nan,
             "digit_z": np.nan}
        if (_is_num(x) and 20 < nu <= 5000) or (not _is_num(x) and nu > LEVELS):
            codes, _ = pd.factorize(x, use_na_sentinel=False)
            e_val, e0 = _oos(codes, R, half)
            d, z = _paired(e_val, e0, scale)
            r["value_delta"], r["value_z"] = round(d, 4), round(z, 1)
        if _is_num(x) and nu > 20:
            v = x.to_numpy(float)
            d = _decimals(v)
            if d is not None:
                digit = np.where(np.isfinite(v), np.round(np.abs(np.nan_to_num(v)) * 10 ** d) % 10, 10).astype(int)
                if len(np.unique(digit)) >= 3:
                    e_dig, e0 = _oos(digit, R, half)
                    d, z = _paired(e_dig, e0, scale)
                    r["digit_delta"], r["digit_z"] = round(d, 4), round(z, 1)
        if max(np.nan_to_num(r["value_z"]), np.nan_to_num(r["digit_z"])) >= Z_SIG:
            out.append(r)
    key = lambda r: -max(np.nan_to_num(r["value_delta"]), np.nan_to_num(r["digit_delta"]))  # noqa: E731
    return sorted(out, key=key)[:top]


def _relations(ref: pd.DataFrame, s: pd.DataFrame, cols: list[str], Y: np.ndarray, R: np.ndarray,
               half: np.ndarray, scale: float, rng) -> list[dict]:
    """Columns that are a function of the others in ``ref`` (linear, or linear in logs: products and ratios), fitted
    out of sample; then whether the equation holds in the train rows, and whether its residual predicts the target
    (``residual_gain``) and what the depth-1 model leaves (``residual_z``: the residual of a column that predicts the
    target predicts it too, so only what it adds beyond the one-feature shapes is a lead)."""
    from sklearn.linear_model import LinearRegression

    cols = [c for c in cols if c in ref.columns and _is_num(ref[c]) and ref[c].nunique() > 2][:MAX_RELATION_COLS]
    if len(cols) < 2:
        return []
    F = ref[cols]
    if len(F) > 50_000:
        F = F.sample(50_000, random_state=0)
    out = []
    for c in cols:
        others = [o for o in cols if o != c and F[o].isna().mean() < 0.2]
        best = None
        for form in ("linear", "log"):
            use = [o for o in others if form == "linear" or (F[o] > 0).all()]
            if not use or (form == "log" and not (F[c] > 0).all()):
                continue
            d = F[[c] + use].dropna()
            if len(d) < max(50, 3 * len(use)):
                continue
            v = np.log(d.to_numpy(float)) if form == "log" else d.to_numpy(float)
            yv, Xv = v[:, 0], v[:, 1:]
            if yv.std() == 0:
                continue
            h = rng.random(len(d)) < 0.5
            sse = 0.0
            for fit in (h, ~h):
                m = LinearRegression().fit(Xv[fit], yv[fit])
                sse += ((yv[~fit] - m.predict(Xv[~fit])) ** 2).sum()
            r2 = 1 - sse / ((yv - yv.mean()) ** 2).sum()
            if r2 >= RELATION_R2 and (best is None or r2 > best[0]):
                best = (r2, form, use, LinearRegression().fit(Xv, yv), Xv.std(0), yv.std())
        if best is None:
            continue
        r2, form, use, m, xs, ys = best
        std_coef = np.abs(m.coef_) * xs / ys
        order = np.argsort(-std_coef)
        terms = [use[i] for i in order[:3] if std_coef[i] >= 0.05]
        t = s[[c] + use]
        ok = t.notna().all(axis=1).to_numpy().copy()
        if form == "log":
            ok &= (t > 0).all(axis=1).to_numpy()
        if ok.sum() < 30:
            continue
        v = t[ok].to_numpy(float)
        v = np.log(v) if form == "log" else v
        resid = np.full(len(s), np.nan)
        resid[ok] = v[:, 0] - m.predict(v[:, 1:])
        r2_train = 1 - np.nansum(resid ** 2) / ((v[:, 0] - v[:, 0].mean()) ** 2).sum()
        codes, _, _ = _codes(pd.Series(resid, name=c))
        e_cell, e_const = _oos(codes, Y, half)
        gain, _ = _paired(e_cell, e_const, scale)
        e_cell, e_const = _oos(codes, R, half)
        beyond, z = _paired(e_cell, e_const, scale)
        out.append({"column": c, "form": form, "terms": terms, "r2_ref": round(float(r2), 4),
                    "r2_train": round(float(r2_train), 4), "residual_gain": round(gain, 4),
                    "residual_beyond": round(beyond, 4), "residual_z": round(z, 1)})
    return sorted(out, key=lambda r: -r["residual_z"])


def _row_keys(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    t = df[cols].copy()
    for c in cols:
        t[c] = t[c].astype(float) if _is_num(t[c]) else t[c].astype(str)
    return pd.util.hash_pandas_object(t, index=False)


def _original(orig: pd.DataFrame, train: pd.DataFrame, s: pd.DataFrame, target: str, feats: list[str],
              Y: np.ndarray, half: np.ndarray, scale: float, kind: str, y: np.ndarray, n_classes: int,
              losses: dict) -> dict:
    """The train rows against the dataset they were made from: range, pile-ups at the extremes (clipping), shift and
    value grid per column, rows copied whole, whether the model that did best on train explains train as well when
    it is fitted on the original (both as a share of the constant's loss), and features whose relation to the target
    flips sign."""
    from .scans import _level, _signed

    shared = [c for c in feats if c in orig.columns]
    res = {"rows": len(orig), "shared": shared, "missing": [c for c in feats if c not in orig.columns],
           "columns": [], "copies": 0, "copies_agree": np.nan, "transfer": {}, "flips": [], "note": ""}
    for c in shared:
        a, o = s[c], orig[c]
        if _is_num(a) and _is_num(o):
            av, ov = a.dropna().to_numpy(float), o.dropna().to_numpy(float)
            if not len(av) or not len(ov):
                continue
            omin, omax = ov.min(), ov.max()
            r = {"column": c, "orig_min": float(omin), "orig_max": float(omax),
                 "below%": round(100 * float((av < omin).mean()), 2), "above%": round(100 * float((av > omax).mean()), 2),
                 "min": float(av.min()), "max": float(av.max()),
                 "at_min%": round(100 * float((av == av.min()).mean()), 2),
                 "orig_at_min%": round(100 * float((ov == omin).mean()), 2),
                 "at_max%": round(100 * float((av == av.max()).mean()), 2),
                 "orig_at_max%": round(100 * float((ov == omax).mean()), 2),
                 "ks": round(float(stats.ks_2samp(av, ov).statistic), 3), "on_grid%": np.nan, "grid_z": np.nan}
            if o.nunique() <= 5000:
                on = a.isin(set(ov.tolist())).to_numpy() & a.notna().to_numpy()
                share = on[a.notna().to_numpy()].mean()
                r["on_grid%"] = round(100 * float(share), 1)
                if 0.02 < share < 0.98:
                    e_cell, e_const = _oos(on.astype(int), Y, half)
                    _, z = _paired(e_cell, e_const, scale)
                    r["grid_z"] = round(z, 1)
                    r["grid_on"], r["grid_off"] = float(Y[on, 0].mean()), float(Y[~on & a.notna().to_numpy(), 0].mean())
        else:
            seen = set(o.dropna().astype(str))
            r = {"column": c, "new_levels%": round(100 * float((~a.dropna().astype(str).isin(seen)).mean()), 2)}
        res["columns"].append(r)
    if shared:
        kt, ko = _row_keys(train, shared), _row_keys(orig, shared)
        hit = kt.isin(set(ko)).to_numpy()
        res["copies"] = int(hit.sum())
        if hit.any() and target in orig.columns:
            lab = pd.Series(orig[target].to_numpy(), index=ko.to_numpy())
            lab = lab[~lab.index.duplicated()]
            res["copies_agree"] = float((train[target].to_numpy()[hit] == lab.loc[kt[hit].to_numpy()].to_numpy()).mean())
    if target not in orig.columns or not orig[target].notna().any():
        res["note"] = f"the original has no `{target}` values: its label rule was not compared"
        return res
    o = orig[orig[target].notna()]
    tr_y = s[target]
    if not ((kind == "regression" and _is_num(o[target])) or set(o[target].unique()) <= set(tr_y.unique())):
        res["note"] = (f"the original's `{target}` values ({', '.join(map(str, sorted(map(str, o[target].unique()))[:5]))}) "
                       f"are not train's: map them to train's labels to compare the label rule")
        return res
    if not shared:
        return res
    (Xs, Xo), cat = _design([s, o], shared)
    if kind == "regression":
        yo = o[target].to_numpy(float)
    else:
        yo = pd.Index(pd.factorize(tr_y, sort=True)[1]).get_indexer(o[target])
    const = losses["constant"].sum()
    best = min(MODELS, key=lambda m: losses[m].sum())  # the model that did best on train, fitted on the original
    p = _fit_predict(kind, best, cat, Xo, yo, Xs, n_classes)
    explained, z = _paired(_row_loss(kind, y, p), losses["constant"], const)
    train_cv, _ = _paired(losses[best], losses["constant"], const)
    res["transfer"] = {"model": best, "original": round(explained, 4), "z": round(z, 1), "train": round(train_cv, 4)}
    if kind == "multiclass":
        return res
    yo1 = (yo == n_classes - 1).astype(float) if kind == "binary" else yo
    for c in shared:
        if _is_num(s[c]) and _is_num(o[c]):
            st, so = _signed(s[c], Y[:, 0]), _signed(o[c], yo1)
            if _level(st, len(s)) and _level(so, len(o)) and np.sign(st) != np.sign(so):
                res["flips"].append({"column": c, "train": round(st, 3), "original": round(so, 3)})
    return res


def signal(train: pd.DataFrame, target: str, id_col: str | None = None, original: pd.DataFrame | None = None,
           kind: str | None = None, folds=None, sample: int = SAMPLE, seed: int = 0) -> dict:
    """How the target depends on the features (see the module docstring). ``folds``: the frozen folds, one id per
    train row (the halves are then the even and the odd folds); ``sample``: rows used at most (0: all)."""
    rng = np.random.default_rng(seed)
    keep = train[target].notna().to_numpy().copy()
    if folds is not None:
        folds = np.asarray(folds)
        keep &= folds >= 0
    df = train[keep].reset_index(drop=True)
    f = folds[keep] if folds is not None else None
    of = len(df)
    if 0 < sample < len(df):
        idx = np.sort(rng.choice(len(df), sample, replace=False))
        df = df.iloc[idx].reset_index(drop=True)
        f = f[idx] if f is not None else None
    kind = target_kind(df[target], kind)
    Y, names, ycodes = _target_matrix(df[target], kind)
    half, halves = _halves(len(df), None if kind == "regression" else ycodes, f, rng)
    scale = float(((Y - Y.mean(0)) ** 2).sum())
    feats = _usable(df, [c for c in df.columns if c not in (target, id_col)])
    res = {"kind": kind, "target": target, "rows": len(df), "of": of, "halves": halves, "names": names,
           "features": [], "shape": None, "pairs": [], "values": [], "relations": [], "original": None, "leads": []}
    res["features"] = sorted((_feature(df[c], Y, half, kind, scale) for c in feats), key=lambda r: -r["gain"])
    if feats:
        n_classes = 0 if kind == "regression" else int(ycodes.max()) + 1
        (X,), cat = _design([df], feats)
        yv = ycodes.astype(float) if kind == "regression" else ycodes.astype(int)
        res["shape"], losses, p1 = _signal_shape(X, cat, yv, kind, half, n_classes)
        R = (yv - p1)[:, None] if kind == "regression" else np.eye(n_classes)[yv] - p1
        if kind == "binary":
            R = R[:, [1]]
        top = [r["feature"] for r in res["features"][:PAIR_FEATURES]]
        res["pairs"] = _pairs(df, top, R, half, scale)
        res["values"] = _values(df, [r["feature"] for r in res["features"]], R, half, scale)
        ranked = [r["feature"] for r in res["features"] if r["type"] == "numeric"]
        ref = original if original is not None else df
        res["relations"] = _relations(ref, df, ranked, Y, R, half, scale, rng)
        if original is not None:
            res["original"] = _original(original, train[keep].reset_index(drop=True), df, target, feats, Y, half,
                                        scale, kind, yv, n_classes, losses)
    res["leads"] = _leads(res)
    return res


# ---------------------------------------------------------------------------------------------------------- report
def _pct(v) -> str:
    return f"{100 * v:.1f}%"


def _leads(res: dict) -> list[str]:
    """Questions for the data-detective, each with its numbers: the shapes, spikes, steps, pairs, relations and
    traces of the original that a first model would not use on its own."""
    stat = res["names"]
    out = []
    for f in res["features"]:
        name, col = f["feature"], stat[f["stat"]]
        b = [r for r in f["bins"] if r["bin"] != "missing"]
        if f["shape"] == "non-monotonic" and b:
            hi = max(b, key=lambda r: r["stat"])
            lo = min(b, key=lambda r: r["stat"])
            out.append(f"`{name}`: the target is non-monotonic in it ({col} {lo['stat']:.3g} at {lo['bin']}, "
                       f"{hi['stat']:.3g} at {hi['bin']}): a linear model or a monotone constraint misses it; what "
                       f"makes the turn?")
        for sp in f["spikes"]:
            edge = f", the column's {sp['edge']}" if sp["edge"] else ""
            out.append(f"`{name}` = {_fmt(sp['value'])} ({_pct(sp['share'])} of rows{edge}): {col} {sp['inside']:.3g} "
                       f"vs {sp['around']:.3g} just around it (z {sp['z']}): a fill value, a clipping bound or a "
                       f"generator artefact? An indicator for it is cheap to test")
        miss = [r for r in f["bins"] if r["bin"] == "missing" and r["significant"]]
        if miss and f["z"] >= Z_SIG:
            out.append(f"`{name}` missing ({miss[0]['n']} rows): {col} {miss[0]['stat']:.3g} vs {f['overall']:.3g} "
                       f"overall: why is it missing, and is it missing the same way in test?")
    sh = res["shape"]
    if sh:
        m = {r["model"]: r for r in sh["models"]}
        text = {"none": "no model beats the constant on the other half: is the target predictable from these "
                        "columns at all, or is the signal in rows, groups or files the columns do not show?",
                "additive": "additive: depth-1 trees do as well as deeper ones, so one-feature shapes carry the "
                            "signal (bins, target encodings, splines; interactions add little)",
                "pairwise": f"pairwise: depth-2 trees remove {_pct(m['depth 2']['delta'])} more of the target's "
                            f"variance than depth-1 (z {m['depth 2']['z_step']}), deeper ones little beyond: "
                            f"engineer the pairs below",
                "higher-order": f"deeper than pairs: deep trees remove {_pct(m['deep']['delta'])} more than depth-2 "
                                f"(z {m['deep']['z_step']}): what joins three or more columns (a formula, an "
                                f"entity, a group)?"}[sh["verdict"]]
        out.append("Shape of the signal: " + text)
        if sh["nonlinear"]:
            out.append(f"Depth-1 trees beat the linear model by {_pct(m['depth 1']['delta'])} of the variance "
                       f"(z {m['depth 1']['z_step']}): the shapes are not linear; linear and NN members need "
                       f"binned, spline or target-encoded inputs")
    for p in res["pairs"][:3]:
        out.append(f"`{p['a']}` x `{p['b']}` interact beyond their own shapes (+{_pct(p['delta'])} of the variance, "
                   f"z {p['z']}), most where {p['where']} (residual {p['residual']:+.3g} over {p['n']} rows): a "
                   f"cross, product or ratio is worth testing")
    for v in res["values"][:3]:
        if np.nan_to_num(v["value_z"]) >= Z_SIG:
            out.append(f"`{v['feature']}`: per-value means explain what the depth-1 model leaves "
                       f"(+{_pct(v['value_delta'])} of the variance, z {v['value_z']}, {v['values']} values): the "
                       f"single values carry signal a smooth shape averages away (value tokens, rounding, codes); "
                       f"value-level target encoding is worth a run")
        if np.nan_to_num(v["digit_z"]) >= Z_SIG:
            out.append(f"`{v['feature']}`: the last written digit explains what the depth-1 model leaves "
                       f"(+{_pct(v['digit_delta'])}, z {v['digit_z']}): how were the values rounded or generated?")
    seen = set()
    for r in res["relations"]:
        key = frozenset([r["column"], *r["terms"]])
        if key in seen:
            continue
        seen.add(key)
        where = "the original" if res["original"] is not None else "train"
        cols = ", ".join(f"`{c}`" for c in sorted(key))
        held = (f"in train it holds with R2 {r['r2_train']:.3f}" if res["original"] is not None else "")
        if r["residual_z"] >= Z_SIG:
            out.append(f"{cols} are linked by an equation in {where} ({r['form']}, R2 {r['r2_ref']:.3f})"
                       f"{'; ' + held if held else ''}, and the residual of `{r['column']}` predicts what the "
                       f"one-feature shapes miss (+{_pct(r['residual_beyond'])} of the variance, z "
                       f"{r['residual_z']}): add the residual as a feature; what does the deviation encode?")
        elif res["original"] is not None and r["r2_train"] < r["r2_ref"] - 0.05:
            out.append(f"{cols} are linked by an equation in the original ({r['form']}, R2 {r['r2_ref']:.3f}) that "
                       f"train breaks (R2 {r['r2_train']:.3f}): the generator does not keep it; rebuilding the "
                       f"column from the equation may denoise it")
    o = res["original"]
    if o:
        for c in o["columns"]:
            name = c["column"]
            if "new_levels%" in c:
                if c["new_levels%"] > 1:
                    out.append(f"`{name}`: {c['new_levels%']}% of train values are levels the original never has")
                continue
            for side in ("min", "max"):
                at, orig_at = c[f"at_{side}%"], c[f"orig_at_{side}%"]
                if at > 1 and at > 3 * max(orig_at, 0.1):
                    out.append(f"`{name}` piles up at its {side} ({_fmt(c[side])}: {at}% of train rows; the "
                               f"original's {side} holds {orig_at}%): clipped? The clipped rows may deserve a flag")
            if c["below%"] + c["above%"] > 1:
                out.append(f"`{name}`: {c['below%'] + c['above%']:.1f}% of train values lie outside the original's "
                           f"range [{_fmt(c['orig_min'])}, {_fmt(c['orig_max'])}]")
            if np.isfinite(c.get("grid_z", np.nan)) and c["grid_z"] >= Z_SIG:
                out.append(f"`{name}`: {c['on_grid%']}% of train values lie on the original's value grid; "
                           f"{stat[0]} {c['grid_on']:.3g} on it vs {c['grid_off']:.3g} off it (z {c['grid_z']}): a "
                           f"trace of how rows were made; an on-grid flag is a feature")
        if o["copies"]:
            agree = f", labels agree on {_pct(o['copies_agree'])}" if np.isfinite(o["copies_agree"]) else ""
            out.append(f"{o['copies']} train rows copy an original row on every shared column{agree}: are there "
                       f"copies in test too?")
        t = o["transfer"]
        if t:
            out.append(f"A {t['model']} model fitted on the original explains {_pct(t['original'])} of the "
                       f"constant's loss on train, fitted on train {_pct(t['train'])}: "
                       + ("the label rule transfers; appending the original (with a flag column) is worth a run"
                          if t["original"] >= 0.5 * max(t["train"], 1e-9) else
                          "the rule changed between them; append the original only with a flag or a weight"))
        for fl in o["flips"]:
            out.append(f"`{fl['column']}` relates to the target with opposite signs in train ({fl['train']:+.2f}) "
                       f"and in the original ({fl['original']:+.2f})")
    return out


def _bins_table(f: dict, stat: str) -> str:
    lines = [f"| {'bin' if f['type'] == 'numeric' else 'level'} | rows | {stat} | 95% interval |", "|---|---|---|---|"]
    for b in f["bins"]:
        mark = " *" if b["significant"] else ""
        lines.append(f"| {b['bin']} | {b['n']:,} | {b['stat']:.4g}{mark} | {b['lo']:.4g} to {b['hi']:.4g} |")
    return "\n".join(lines)


def signal_markdown(res: dict) -> str:
    rows = (f"all {res['rows']:,} rows" if res["rows"] == res["of"]
            else f"a random sample of {res['rows']:,} of {res['of']:,} rows")
    out = ["## Target against each feature", "",
           f"On {rows}; fitted on one half, scored on the other ({res['halves']}). Binned R2: the share of the "
           f"target's variance (for a class, of its rate's) that the feature's bins explain on the other half; z: how "
           f"far beyond noise; monotone: 2 AUC - 1 (binary) or Spearman."
           + (" Random halves are optimistic on grouped or time-ordered rows: re-run once data/folds.csv exists."
              if res["halves"].startswith("random") else ""), ""]
    if not res["features"]:
        return "\n".join(out + ["No feature to bin."]) + "\n"
    out += ["| feature | type | binned R2 | z | monotone | shape | notes |", "|---|---|---|---|---|---|---|"]
    for f in res["features"][:60]:
        notes = []
        if f["spikes"]:
            notes.append("spike at " + ", ".join(_fmt(s["value"]) for s in f["spikes"]))
        if any(b["bin"] == "missing" and b["significant"] for b in f["bins"]):
            notes.append("missing differs")
        mono = "" if not np.isfinite(f["signed"]) else f"{f['signed']:+.3f}"
        out.append(f"| `{f['feature']}` | {f['type']} | {f['gain']:.4f} | {f['z']} | {mono} | {f['shape']} | "
                   f"{'; '.join(notes)} |")
    if len(res["features"]) > 60:
        out.append(f"\n({len(res['features']) - 60} weaker features not shown)")
    shown = [f for f in res["features"] if f["z"] >= Z_SIG][:DETAIL]
    for f in shown:
        out += ["", f"### `{f['feature']}` ({f['shape']})", "", _bins_table(f, res["names"][f["stat"]])]
    if shown:
        out += ["", f"`*`: the bin's {'rate' if res['kind'] != 'regression' else 'mean'} differs from the overall "
                    f"beyond z {Z_CELL:g}."]
    sh = res["shape"]
    if sh:
        out += ["", "## Shape of the signal", "",
                "The same features, the same halves: the share of the constant's loss each model removes "
                "(log loss for a class, squared error otherwise), and what each depth adds over the one before.", "",
                "| model | explained | z vs constant | adds over | z |", "|---|---|---|---|---|"]
        for r in sh["models"]:
            step = f"{r['delta']:+.4f} over {r['vs']}" if "vs" in r else ""
            out.append(f"| {r['model']} | {r['explained']:.4f} | {r['z']} | {step} | {r.get('z_step', '')} |")
        out += ["", f"Verdict: **{sh['verdict']}**" + (" (the one-feature shapes are not linear)" if sh["nonlinear"]
                                                       else "") + "."]
    if res["pairs"]:
        out += ["", "## Interacting pairs", "",
                "Pairs whose joint bins explain the depth-1 model's out-of-fold residual beyond either feature alone "
                "(share of the target's variance, on the other half).", "",
                "| pair | adds | z | strongest cell | residual there |", "|---|---|---|---|---|"]
        for p in res["pairs"]:
            out.append(f"| `{p['a']}` x `{p['b']}` | {p['delta']:.4f} | {p['z']} | {p['where']} | "
                       f"{p['residual']:+.3g} ({p['n']} rows) |")
    if res["values"]:
        out += ["", "## Value-level structure", "",
                "What the depth-1 model's out-of-fold residual keeps at single values: per-value means and the last "
                "written digit, fitted on one half, scored on the other (share of the target's variance).", "",
                "| feature | values | per-value adds | z | last digit adds | z |", "|---|---|---|---|---|---|"]
        for v in res["values"]:
            cells = ["" if not np.isfinite(v[k]) else str(v[k]) for k in ("value_delta", "value_z", "digit_delta",
                                                                           "digit_z")]
            out.append(f"| `{v['feature']}` | {v['values']} | " + " | ".join(cells) + " |")
    if res["relations"]:
        where = "the original" if res["original"] is not None else "train"
        out += ["", "## Relations between columns", "",
                f"Columns that a linear equation in the others (or in their logs: products, ratios) predicts in "
                f"{where} with out-of-sample R2 >= {RELATION_R2}; the equation applied to the train rows, and "
                f"whether its residual predicts the target, and beyond the depth-1 model.", "",
                "| column | form | main terms | R2 in " + where + " | R2 in train | residual R2 for target | "
                "beyond depth 1 | z |", "|---|---|---|---|---|---|---|---|"]
        for r in res["relations"][:15]:
            out.append(f"| `{r['column']}` | {r['form']} | {', '.join(f'`{t}`' for t in r['terms'])} | "
                       f"{r['r2_ref']:.4f} | {r['r2_train']:.4f} | {r['residual_gain']:.4f} | "
                       f"{r['residual_beyond']:.4f} | {r['residual_z']} |")
    o = res["original"]
    if o:
        out += ["", "## The original dataset", "",
                f"{o['rows']:,} rows; {len(o['shared'])} shared columns"
                + (f"; not in the original: {', '.join(f'`{c}`' for c in o['missing'])}" if o["missing"] else "")
                + f". {o['copies']:,} train rows copy an original row on every shared column"
                + (f" (labels agree on {_pct(o['copies_agree'])})" if np.isfinite(o["copies_agree"]) else "") + "."]
        num = [c for c in o["columns"] if "ks" in c]
        if num:
            out += ["", "| column | train range (original's) | below / above the original's | rows at train's min "
                        "(original's at its min) | at train's max (original's) | KS | on the original's grid | z on "
                        "vs off |", "|---|---|---|---|---|---|---|---|"]
            for c in num:
                grid = "" if not np.isfinite(c["on_grid%"]) else f"{c['on_grid%']}%"
                gz = "" if not np.isfinite(c["grid_z"]) else str(c["grid_z"])
                out.append(f"| `{c['column']}` | {_fmt(c['min'])} to {_fmt(c['max'])} ({_fmt(c['orig_min'])} to "
                           f"{_fmt(c['orig_max'])}) | {c['below%']}% / "
                           f"{c['above%']}% | {c['at_min%']}% ({c['orig_at_min%']}%) | {c['at_max%']}% "
                           f"({c['orig_at_max%']}%) | {c['ks']} | {grid} | {gz} |")
        cats = [c for c in o["columns"] if "new_levels%" in c]
        if cats:
            out += ["", "Levels the original never has: " + ", ".join(f"`{c['column']}` {c['new_levels%']}%"
                                                                     for c in cats) + "."]
        if o["note"]:
            out += ["", f"Label rule: {o['note']}."]
        t = o["transfer"]
        if t:
            out += ["", f"Label rule: the {t['model']} model fitted on the original explains {t['original']:.4f} of "
                        f"the constant's loss on the train rows (z {t['z']}); fitted on train (other half) "
                        f"{t['train']:.4f}."]
    out += ["", "## Leads for the data-detective", ""]
    out += [f"- {lead}" for lead in res["leads"]] or ["- none"]
    out += ["", "Each lead is a question, not a finding: explain it with a check (`src/eda/<check>.py`) or record it "
                "(`kgkit findings add \"<question>\" --lens signal --implication ideas`)."]
    return "\n".join(out) + "\n"


def report(train: pd.DataFrame, test: pd.DataFrame | None = None, target: str | None = None,
           id_col: str | None = None, original: pd.DataFrame | None = None, kind: str | None = None, folds=None,
           sample: int = SAMPLE, quick: bool = False) -> str:
    """The profile, then (with a target, unless ``quick``) the signal layer."""
    has_y = target is not None and target in train.columns and train[target].notna().sum() >= 20
    if quick or not has_y:
        return quick_eda(train, test, target, id_col)
    head = quick_eda(train, test, target, id_col, title="EDA")
    res = signal(train, target, id_col=id_col, original=original, kind=kind, folds=folds, sample=sample)
    return head + "\n\n" + signal_markdown(res)
