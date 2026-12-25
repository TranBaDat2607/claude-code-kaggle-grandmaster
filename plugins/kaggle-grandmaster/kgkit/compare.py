"""Is experiment A really better than B? Paired comparisons on the same folds.

The tempting rule "accept if the gain beats one fold std" is the wrong yardstick: the fold std
is dominated by how *hard* each fold is, and that difficulty is shared by both models, so it
cancels in a paired comparison. The right noise scale is the spread of the per-fold
*differences* (and, with OOF predictions, a paired bootstrap over rows). Using the fold std
throws away real gains, which in the late game are exactly the gains you are stacking.

    from kgkit.compare import compare_folds, paired_bootstrap, verdict
    f = compare_folds(new["fold_scores"], base["fold_scores"], greater_is_better=True)
    b = paired_bootstrap(y, oof_new, oof_base, "auc", groups=patient_ids)
    print(verdict(f, b))

CLI: ``kgkit ledger compare <new> <baseline> [--truth data/train.csv:target]``.

What each test does *not* see: the fold-paired test sees training noise only through K
numbers; the bootstrap sees row-sampling noise for *fixed* trained models, not seed noise. A
small gain that passes only the bootstrap deserves a second seed before it becomes the baseline.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from typing import Callable, Sequence

import numpy as np

from . import metrics as M
from .evalset import fmt_gain, fmt_se


def compare_folds(new_scores: Sequence[float], base_scores: Sequence[float], greater_is_better: bool = True) -> dict:
    """Paired per-fold comparison. ``gain`` is signed so that positive always means *new is better*."""
    a, b = np.asarray(new_scores, dtype=float), np.asarray(base_scores, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError(f"need per-fold scores of equal length, got {a.shape} vs {b.shape}")
    d = (a - b) if greater_is_better else (b - a)
    k = len(d)
    sd = float(np.std(d, ddof=1)) if k > 1 else float("nan")
    se = sd / math.sqrt(k) if k > 1 else float("nan")
    gain = float(d.mean())
    t = gain / se if k > 1 and se > 0 else (math.copysign(math.inf, gain) if gain else 0.0)
    return {
        "k": k,
        "gain": gain,
        "per_fold": d.tolist(),
        "folds_improved": int((d > 0).sum()),
        "diff_sd": sd,
        "se": se,
        "t": float(t),
        "base_fold_std": float(np.std(b)),
    }


METHODS = ("auto", "bootstrap", "bayes", "clt")
MAX_REDRAWS = 20
SMALL_N = 100
CLT_MIN_UNITS = 1000  # auto: the influence-function (CLT) fast path from this many units; the bootstrap below


def _phi(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _metric(metric: str | Callable, greater_is_better: bool | None):
    """(registered Metric or None, fn, greater_is_better)."""
    if isinstance(metric, str):
        m = M.get(metric)
        return m, m.fn, m.greater_is_better
    if greater_is_better is None:
        raise ValueError("pass greater_is_better with a callable metric")
    return None, metric, greater_is_better


def _arr(x, dtype=None) -> np.ndarray:
    """An array; per-row lists (ranking targets and predictions) become a 1-D object array."""
    try:
        return np.asarray(x, dtype=dtype)
    except (ValueError, TypeError):
        out = np.empty(len(x), dtype=object)
        out[:] = list(x)
        return out


def _required(y: np.ndarray):
    """What every resample must keep so the metric measures the same thing as on the full set: each label column
    that has both classes (a 0/1 multilabel matrix; a macro average silently drops a column that loses one), or
    two classes of a 1-D class target (AUC is undefined on one). None for a continuous target."""
    try:
        if y.ndim == 2 and y.size and np.isin(y, (0, 1)).all():
            return "cols", np.flatnonzero(y.min(0) != y.max(0))
        if y.ndim == 1 and y.size:
            if y.dtype.kind in "biuOUS" or (y.dtype.kind == "f" and np.allclose(y, np.round(y))):
                if len(np.unique(y)) <= 50:
                    return "classes", None
    except TypeError:  # per-row lists (ranking): nothing to keep
        pass
    return None


def _keeps(y_idx: np.ndarray, req) -> bool:
    kind, cols = req
    if kind == "cols":
        sub = y_idx[:, cols]
        return bool((sub.min(0) != sub.max(0)).all())
    return len(np.unique(y_idx)) > 1


def _units(rows: np.ndarray, groups) -> tuple[list[np.ndarray] | None, np.ndarray | None]:
    """(rows of each resampling unit, unit of each row position); (None, None) when every row is its own unit."""
    if groups is None:
        return None, None
    g = np.asarray(groups)[rows]
    _, inv = np.unique(g, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    return np.split(rows[order], np.cumsum(np.bincount(inv))[:-1]), inv


def estimate(
    y_true,
    pred_new,
    pred_base=None,
    metric: str | Callable = "auc",
    *,
    greater_is_better: bool | None = None,
    method: str = "auto",
    n_boot: int | None = None,
    seed: int = 0,
    groups=None,
    mask=None,
    size: int | None = None,
    rope: float | None = None,
) -> dict:
    """Noise of a score (``pred_base=None``: question ``absolute``) or of a paired difference
    metric(new) - metric(base) (question ``paired``) on one evaluation set, with the exact metric.

    The metric is a black box: any registered or custom metric works, multilabel and ranking ones included.
    Rows are resampled whole per ``groups`` (patients, studies, queries, time blocks) when given. Both
    predictions are scored on the *same* resample, which is what makes it paired: the shared difficulty of the
    rows cancels, so a paired SE is usually far below the SE of one score. A resample that loses a class (or a
    label column its classes) is redrawn, so every resample measures the same metric as the full set.

    ``method``: ``bootstrap``; ``bayes`` (Bayesian bootstrap: Dirichlet weights per unit, so no resample loses
    a class; metrics that take ``sample_weight``); ``clt`` (the metric's influence function, instant at any
    size); ``auto`` = ``clt`` from ``CLT_MIN_UNITS`` units when the metric has one, else ``bootstrap``. A
    method the metric does not support falls back to the bootstrap, with a caveat.

    ``size`` projects to another sample size (e.g. the public LB's rows), assuming that sample looks like the
    evaluation rows. ``rope``: gains within +/- rope are "practically equivalent"; the result then carries the
    probabilities of a gain above, within and below it. ``mask`` restricts to some rows. Seed (training) noise
    is not in this number, fixed predictions are resampled: see :func:`with_seed_noise`.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    m, fn, gib = _metric(metric, greater_is_better)
    paired = pred_base is not None
    num = None if m is not None and m.kind == "ranking" else float
    y, pa = _arr(y_true), _arr(pred_new, num)
    pb = _arr(pred_base, num) if paired else None
    rows = np.arange(len(y)) if mask is None else np.flatnonzero(np.asarray(mask))
    sign = 1.0 if gib else -1.0

    def stat(idx, w=None):
        kw = {} if w is None else {"sample_weight": w}
        if paired:
            return sign * (fn(y[idx], pa[idx], **kw) - fn(y[idx], pb[idx], **kw))
        return float(fn(y[idx], pa[idx], **kw))

    value = float(stat(rows))
    members, inv = _units(rows, groups)
    n_units = len(rows) if members is None else len(members)
    ctx = dict(question="paired" if paired else "absolute", value=value, members=members, n_units=n_units,
               rows=rows, size=size, rope=rope)
    name = m.name if m is not None else "a custom metric"
    caveats = []
    if method == "auto":
        method = "clt" if m is not None and m.influence is not None and n_units >= CLT_MIN_UNITS else "bootstrap"
    if method == "clt":
        if m is None or m.influence is None:
            caveats.append(f"{name} has no influence function: measured by the bootstrap instead")
        else:
            try:
                return _clt(m, y, pa, pb, sign, inv, caveats, **ctx)
            except (NotImplementedError, ValueError, TypeError, IndexError) as e:
                caveats.append(f"influence function failed ({e}): measured by the bootstrap instead")
    rng = np.random.default_rng(seed)
    n_boot = n_boot or (1000 if len(rows) <= 20_000 else 300)
    if method == "bayes":
        if m is None or not m.weighted:
            caveats.append(f"{name} takes no sample weights: measured by the plain bootstrap instead")
        else:
            out, failed = [], 0
            for _ in range(n_boot):
                w = rng.dirichlet(np.ones(n_units))
                try:
                    out.append(stat(rows, w if inv is None else w[inv]))
                except (ValueError, ZeroDivisionError, IndexError):
                    failed += 1
            stats = np.asarray([s for s in out if np.isfinite(s)], dtype=float)
            if size:  # Dirichlet weights describe n units; rescale the spread to the projected sample size
                stats = value + (stats - value) * math.sqrt(len(rows) / size)
            return _result(method="bayesian bootstrap", stats=stats, failed=failed + len(out) - len(stats),
                           caveats=caveats, **ctx)
    m_units = n_units if not size else max(2, int(round(size * n_units / max(1, len(rows)))))
    req = _required(y[rows])
    out, redrawn, kept_degenerate, failed = [], 0, 0, 0
    for _ in range(n_boot):
        for _try in range(MAX_REDRAWS + 1):
            pick = rng.integers(0, n_units, m_units)
            idx = rows[pick] if members is None else np.concatenate([members[i] for i in pick])
            if req is None or _keeps(y[idx], req):
                break
            if _try == MAX_REDRAWS:
                kept_degenerate += 1
            else:
                redrawn += 1
        try:
            s = stat(idx)
        except (ValueError, ZeroDivisionError, IndexError):
            failed += 1
            continue
        if np.isfinite(s):
            out.append(s)
        else:
            failed += 1
    return _result(method="bootstrap", stats=np.asarray(out, dtype=float), redrawn=redrawn,
                   kept_degenerate=kept_degenerate, failed=failed, caveats=caveats, **ctx)


def _clt(m, y, pa, pb, sign, inv, caveats, *, rows, size, **ctx) -> dict:
    """Normal approximation from the metric's influence function: Var = G/(G-1) * sum over units of the squared
    summed contributions (cluster-robust when rows are grouped). Paired: the contributions are differenced per
    row first, so whatever the two models share cancels, as in the paired bootstrap."""
    _, c = m.influence(y[rows], pa[rows])
    c = np.asarray(c, dtype=float)
    if pb is not None:
        c = sign * (c - np.asarray(m.influence(y[rows], pb[rows])[1], dtype=float))
    per_unit = c if inv is None else np.bincount(inv, weights=c)
    g = len(per_unit)
    se = math.sqrt(g / (g - 1) * float(((per_unit - per_unit.mean()) ** 2).sum())) if g > 1 else float("nan")
    if size:
        se *= math.sqrt(len(rows) / size)
    return _result(method="clt", se=se, caveats=caveats, rows=rows, size=size, **ctx)


def _result(question: str, value: float, method: str, members, n_units: int, rows, size, rope=None,
            stats: np.ndarray | None = None, se: float | None = None, redrawn: int = 0, kept_degenerate: int = 0,
            failed: int = 0, caveats=(), unit: str | None = None) -> dict:
    """The common result. ``stats``: resampled values (percentile CI, empirical probabilities); else a normal
    approximation around ``value`` with standard error ``se``. ``unit``: what was resampled, when not rows or
    groups of rows (``kgkit.units``: units)."""
    caveats = list(caveats)
    if stats is not None:
        se = float(stats.std(ddof=1)) if len(stats) > 1 else float("nan")
    unit = unit or ("rows" if members is None else "groups")
    if n_units < SMALL_N:
        caveats.append(f"small evaluation set ({n_units} {unit}): the interval is approximate")
    if size:
        caveats.append(f"projected to {size} rows: assumes those rows look like the evaluation rows")
    if kept_degenerate:
        caveats.append(f"{kept_degenerate} resamples still lacked a class or label after {MAX_REDRAWS} redraws")
    if failed > 0.05 * max(1, (len(stats) if stats is not None else 0) + failed):
        caveats.append(f"{failed} resamples could not be scored")
    ok = se == se and se > 0
    if stats is not None:
        ci = [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))] if len(stats) else None
    else:
        ci = [value - 1.96 * se, value + 1.96 * se] if ok else None
    res = {
        "question": question,
        "value": float(value),
        "se": se,
        "ci95": ci,
        "method": method,
        "unit": unit,
        "n_units": int(n_units),
        "n_rows": int(len(rows)),
        "size": int(size) if size else None,
        "n_boot": int(len(stats)) if stats is not None else 0,
        "n_redrawn": int(redrawn),
        "n_failed": int(failed),
        "caveats": caveats,
    }
    if question == "paired":
        res["gain"] = float(value)
        res["z"] = float(value / se) if ok else float("nan")
        if stats is not None:
            res["p_better"] = float((stats > 0).mean()) if len(stats) else float("nan")
        else:
            res["p_better"] = _phi(value / se) if ok else float("nan")
        if rope:
            _rope(res, rope, stats)
    return res


def _rope(res: dict, rope: float, stats: np.ndarray | None = None) -> None:
    """P(gain > rope), P(|gain| <= rope), P(gain < -rope): from the resamples, or the normal approximation."""
    rope = abs(float(rope))
    if stats is not None and len(stats):
        above, below = float((stats > rope).mean()), float((stats < -rope).mean())
    elif res["se"] == res["se"] and res["se"] > 0:
        above = 1 - _phi((rope - res["gain"]) / res["se"])
        below = _phi((-rope - res["gain"]) / res["se"])
    else:
        return
    res.update(rope=rope, p_above_rope=above, p_rope=max(0.0, 1 - above - below), p_below_rope=below)


def paired_bootstrap(
    y_true,
    pred_new,
    pred_base,
    metric: str | Callable,
    greater_is_better: bool | None = None,
    n_boot: int = 300,
    seed: int = 0,
    groups=None,
    mask=None,
) -> dict:
    """Paired bootstrap of metric(new) - metric(base) over rows (or over ``groups`` when rows are
    clustered, e.g. several images per patient — resample whole groups, like the CV does).

    ``mask`` restricts the comparison to some rows, e.g. one fold for a 1-fold screen.
    Both predictions are scored on the *same* resample each time, which is what makes it paired.
    See :func:`estimate` for the general form (absolute scores, other sample sizes).
    """
    return estimate(y_true, pred_new, pred_base, metric, greater_is_better=greater_is_better, method="bootstrap",
                    n_boot=n_boot, seed=seed, groups=groups, mask=mask)


def describe(res: dict) -> str:
    """One line that names the question and the method, e.g.
    'paired SE of the difference 0.0034 (bootstrap, 1000 resamples over 58 rows)'."""
    what = "paired SE of the difference" if res["question"] == "paired" else "SE of the score"
    at = f" at n={res['size']}" if res.get("size") else ""
    how = res["method"]
    if how.startswith("clt"):
        how = how.replace("clt", "influence-function CLT", 1)
    how += f", {res['n_boot']} resamples" if "bootstrap" in res["method"] else ""
    src = f"of {res['size']} rows drawn from" if res.get("size") else "over"
    redrawn = f"; {res['n_redrawn']} redrawn to keep every class/label" if res.get("n_redrawn") else ""
    return f"{what}{at} {fmt_se(res['se'])} ({how} {src} {res['n_units']} {res['unit']}{redrawn})"


# ----------------------------------------------------------------------------- best of N (#134)
# A run promoted from N tries against one baseline (a sweep, or ideas tried one after another until one passed) is the
# luckiest of N noisy draws: with no real gain anywhere, its z is the maximum of N standard normals. The usual z = 2
# then passes far more often than its one-comparison rate alpha, so KEEP asks for the z that the best of N pure-noise
# runs reaches with probability alpha (Sidak: (1 - alpha)^(1/N) quantile). One try keeps the usual z.
Z_KEEP = 2.0


def _norm_inv_upper(p: float) -> float:
    """The z with P(Z > z) = p, accurate for tiny p."""
    from statistics import NormalDist

    return -NormalDist().inv_cdf(p)


def best_of_n_z(n: int, z: float = Z_KEEP) -> float:
    """The z a KEEP needs when the run is the best of ``n`` tries: same false-promotion rate as ``z`` for one."""
    n = max(1, int(n))
    if n == 1:
        return float(z)
    alpha = 1 - _phi(z)
    return _norm_inv_upper(-math.expm1(math.log1p(-alpha) / n))


_EMAX: dict[int, float] = {}


def expected_max(n: int) -> float:
    """E[max of ``n`` independent standard normals]: what pure noise gives the best of n tries, in SE."""
    n = max(1, int(n))
    if n not in _EMAX:
        if n == 1:
            _EMAX[n] = 0.0
        else:
            x = np.linspace(-9.0, 9.0, 36001)
            cdf = 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))
            pdf = np.exp(-x * x / 2) / math.sqrt(2 * math.pi)
            f = x * n * pdf * cdf ** (n - 1)
            _EMAX[n] = float(np.sum((f[1:] + f[:-1]) / 2 * np.diff(x)))
    return _EMAX[n]


def best_of_line(tries: int, need: float, z: float = Z_KEEP) -> str:
    return (f"best of {tries}: noise alone puts the best of {tries} tries at ~{expected_max(tries):.2f} SE on average; "
            f"KEEP needs {need:.2f} SE (the {z:g} SE of one comparison, corrected for {tries} tries)")


def _strength(folds: dict | None, boot: dict | None) -> float:
    """The stronger of the two paired statistics (fold t, bootstrap z), NaN when neither is defined."""
    vals = []
    if folds is not None and folds["k"] > 1 and folds["t"] == folds["t"]:
        vals.append(float(folds["t"]))
    if boot is not None and boot["z"] == boot["z"]:
        vals.append(float(boot["z"]))
    return max(vals) if vals else float("nan")


def rejudge(logged: dict, tries: int, z: float = Z_KEEP) -> dict:
    """A comparison logged earlier (comparisons.jsonl), judged again with ``tries`` as they are now: a KEEP whose
    strength (else gain / SE) falls short of the best-of-N z becomes INCONCLUSIVE. Only ever stricter: the other
    conditions of a KEEP (most folds improving, no test against) are not on file to grant one."""
    tries = max(1, int(tries or 1))
    out = {**logged, "reasons": list(logged.get("reasons") or ()), "tries": tries}
    if tries <= int(logged.get("tries") or 1):
        out["tries"] = int(logged.get("tries") or 1)
        return out
    need = best_of_n_z(tries, z)
    out["z_needed"] = need
    out["reasons"].append(best_of_line(tries, need, z))
    strength = logged.get("strength")
    if not isinstance(strength, (int, float)):
        se = logged.get("se")
        strength = logged["gain"] / se if isinstance(se, (int, float)) and se > 0 else float("nan")
    if logged.get("decision") == "KEEP" and not strength >= need:
        member = logged.get("kind") == "member" and logged.get("mode") == "ev"
        if member and all(isinstance(logged.get(k), (int, float)) for k in ("tau2", "p_star", "se")):
            post = posterior(float(logged["gain"]), float(logged["se"]), float(logged["tau2"]), tries)
            out["p_gain"] = post["p_gain"]
            if post["p_gain"] >= logged["p_star"]:
                out["reasons"].append(f"member/final: KEEP (P(gain>0) {post['p_gain']:.2f} >= p* "
                                      f"{logged['p_star']:.2f} as the best of {tries})")
                return out
            out["reasons"].append(f"member/final: P(gain>0) {post['p_gain']:.2f} < p* {logged['p_star']:.2f} as the "
                                  f"best of {tries}")
        out["decision"] = "INCONCLUSIVE"
        out["reasons"].append(_short_of_best(z, tries))
    return out


def _short_of_best(z: float, tries: int) -> str:
    return (f"passes the {z:g} SE of one comparison but not as the best of {tries} tries: confirm it (a second seed, "
            "the full folds) before accepting")


def _how(folds: dict | None, boot: dict | None) -> str:
    """The method a verdict rests on, in words: what was resampled, and whether training noise is in it."""
    parts = []
    if boot is not None:
        method = str(boot.get("method", "bootstrap")).split(" + seed noise")[0].replace("clt", "influence CLT", 1)
        parts.append(f"{method} over {boot.get('n_units', boot.get('n_rows'))} {boot.get('unit', 'rows')}")
    if folds is not None and folds["k"] > 1:
        parts.append(f"paired t over {folds['k']} folds")
    seed = (boot or {}).get("seed_noise")
    return " and ".join(parts or ["one score each"]) + {True: ", seed noise included",
                                                        False: ", seed noise NOT included"}.get(seed, "")


def direct_verdict(gain: float, counts: tuple[int, int, int] | None = None) -> dict:
    """The verdict where the score has no sampling noise (an optimisation scored on instances everybody has): the
    better score is better, nothing is resampled. ``counts``: instances better, worse and equal."""
    how = "direct comparison: the score of known instances is exact, nothing to resample"
    reasons = [how] if counts is None else [f"{how}; instances better {counts[0]}, worse {counts[1]}, equal "
                                            f"{counts[2]}"]
    return {"decision": "KEEP" if gain > 0 else "DISCARD" if gain < 0 else "INCONCLUSIVE", "gain": gain,
            "reasons": reasons, "flags": [], "tries": 1, "z_needed": None, "strength": float("nan"),
            "how": "direct comparison"}


def verdict(folds: dict | None, boot: dict | None = None, z: float = Z_KEEP, tries: int = 1) -> dict:
    """KEEP / DISCARD / INCONCLUSIVE from the paired fold test and/or the paired bootstrap.

    KEEP needs a positive gain that is >= ``z`` standard errors from zero in one test, with the
    other test (if available) not pointing the other way and most folds improving. ``tries``: how many
    candidates the new run was picked from (``Ledger.tries``); above 1, ``z`` becomes ``best_of_n_z(tries, z)``.
    A gain far above the baseline's fold std is flagged: audit it for leakage before accepting.
    """
    if folds is None and boot is None:
        raise ValueError("need fold scores or OOF predictions")
    tries = max(1, int(tries or 1))
    need = best_of_n_z(tries, z)
    gain = folds["gain"] if folds is not None else boot["gain"]
    reasons, flags = [], []
    fold_strong = folds is not None and folds["k"] > 1 and folds["t"] >= need
    majority = folds is None or folds["folds_improved"] * 2 > folds["k"]
    boot_strong = boot is not None and boot["z"] == boot["z"] and boot["z"] >= need
    boot_against = boot is not None and boot["gain"] < 0
    strength = _strength(folds, boot)
    if folds is not None:
        reasons.append(f"folds: gain {fmt_gain(folds['gain'])}, improved {folds['folds_improved']}/{folds['k']}, "
                       f"paired SE {fmt_se(folds['se'])} (t={folds['t']:.2f}); baseline fold std "
                       f"{fmt_se(folds['base_fold_std'])}")
        if folds["base_fold_std"] > 0 and gain > 3 * folds["base_fold_std"]:
            flags.append("gain > 3x the baseline fold std: audit for leakage (validation-auditor) before accepting")
    if boot is not None:
        reasons.append(f"{boot.get('method', 'bootstrap')}: gain {fmt_gain(boot['gain'])} +/- {fmt_se(boot['se'])} "
                       f"(z={boot['z']:.2f}, P(better)={boot['p_better']:.2f}"
                       + (" without seed noise" if boot.get("seed_noise") is False else "") + ", "
                       f"{boot.get('n_units', boot['n_rows'])} {boot.get('unit', 'rows')})")
    equivalent = boot is not None and boot.get("p_rope") is not None and boot["p_rope"] >= 0.95
    if boot is not None and boot.get("p_rope") is not None:
        reasons.append(f"ROPE +/-{boot['rope']:g}: P(better by more) {boot['p_above_rope']:.2f}, P(practically "
                       f"equivalent) {boot['p_rope']:.2f}, P(worse by more) {boot['p_below_rope']:.2f}")
    if tries > 1:
        reasons.append(best_of_line(tries, need, z))
    if equivalent:
        decision = "INCONCLUSIVE"
        reasons.append("practically equivalent: keep whichever is simpler or cheaper")
    elif gain <= 0:
        decision = "DISCARD"
    elif (fold_strong or boot_strong) and majority and not boot_against:
        decision = "KEEP"
    else:
        decision = "INCONCLUSIVE"
        if tries > 1 and strength >= z and majority and not boot_against:
            reasons.append(_short_of_best(z, tries))
        else:
            reasons.append("positive but within noise: rerun with a second seed (or more folds) before "
                           "accepting, or keep only if it is free (no extra complexity / runtime)")
    return {"decision": decision, "gain": gain, "reasons": reasons, "flags": flags, "tries": tries,
            "z_needed": need, "strength": strength, "how": _how(folds, boot)}


# ----------------------------------------------------------------------------- member/final verdict (#165)
PRIOR_MIN = 8          # comparisons on the evaluation set before a prior on true gains is measured
P_2SE = 0.977          # P(gain > 0) of a 2-SE gain: the bar where small gains cannot be resolved


def prior_tau2(rows: Sequence[dict]) -> float | None:
    """How much true gains spread on this evaluation set, beyond their measurement noise: the variance of the logged
    paired gains minus their mean squared SE (empirical Bayes; 0 when the gains look like noise). None with fewer than
    ``PRIOR_MIN`` comparisons."""
    pts = [(float(r["gain"]), float(r["se"])) for r in rows if isinstance(r.get("gain"), (int, float))
           and isinstance(r.get("se"), (int, float)) and r["se"] > 0 and math.isfinite(r["gain"])]
    if len(pts) < PRIOR_MIN:
        return None
    gains = np.array([g for g, _ in pts])
    return max(0.0, float(np.var(gains, ddof=1)) - float(np.mean([s * s for _, s in pts])))


def posterior(gain: float, se: float, tau2: float, tries: int = 1) -> dict:
    """The gain shrunk toward 0 by the prior ``tau2`` (normal prior, normal noise), then by what the best of ``tries``
    noise runs reaches: ``{"mean", "se", "p_gain"}``, ``p_gain`` = P(true gain > 0)."""
    shrink = tau2 / (tau2 + se * se) if tau2 > 0 and se > 0 else 0.0
    se_post = math.sqrt(shrink) * se
    if se_post <= 0:
        return {"mean": 0.0, "se": 0.0, "p_gain": 0.5, "shrink": 0.0}
    mean = shrink * gain - expected_max(tries) * se_post
    return {"mean": mean, "se": se_post, "p_gain": _phi(mean / se_post), "shrink": shrink}


def p_star(r: float, floor: float) -> float:
    """The P(gain > 0) a member or final needs: the 2-SE bar where one SE moves no rank near the target (``r`` = 0),
    down toward ``floor`` (the user's own calibration) as one SE moves more ranks."""
    floor = min(P_2SE, max(0.5, float(floor)))
    return floor + (P_2SE - floor) / (1 + max(0.0, float(r or 0.0)))


def member_verdict(v: dict, gain: float, se: float, tau2: float | None, resolution: dict, floor: float,
                   n_prior: int | None = None) -> dict:
    """The verdict on a member or a final: the 2-SE verdict ``v`` (already BLOCKED when bias flags were found), and
    where the competition resolves small gains (``resolution["mode"] == "ev"``) a KEEP by expected gain too. Never
    stricter than ``v``. ``n_prior``: the comparisons logged on this evaluation set, to say how many are missing."""
    out = {**v, "kind": "member", "mode": resolution.get("mode", "threshold"), "direction": v["decision"],
           "tau2": tau2, "reasons": list(v["reasons"])}
    tries = int(v.get("tries") or 1)
    if v["decision"] in ("BLOCKED", "KEEP", "DISCARD") or gain <= 0:
        why = {"BLOCKED": "bias flags", "KEEP": "it passes the 2-SE bar", "DISCARD": "no gain"}.get(v["decision"],
                                                                                               "no gain")
        out["reasons"].append(f"member/final: {v['decision']} ({why})")
        return out
    if out["mode"] != "ev":
        out["reasons"].append(f"member/final: {v['decision']} (threshold mode: the 2-SE bar)")
        return out
    if tau2 is None:
        missing = "" if n_prior is None else f": {n_prior} logged, {max(1, PRIOR_MIN - n_prior)} more to go"
        out["reasons"].append(f"member/final: {v['decision']} (the 2-SE bar: a probability needs {PRIOR_MIN} comparisons "
                              f"on this evaluation set, to know how large true gains are here{missing}; `kgkit ledger "
                              "compare` of past pairs adds them)")
        return out
    post = posterior(gain, se, tau2, tries)
    bar = p_star(resolution.get("r") or 0.0, floor)
    out.update(p_gain=post["p_gain"], p_star=bar)
    keep = post["p_gain"] >= bar
    if keep:
        out["decision"] = "KEEP"
    out["reasons"].append(
        f"member/final: {out['decision']} (P(gain>0) {post['p_gain']:.2f} {'>=' if keep else '<'} p* {bar:.2f}; gain "
        f"shrunk x{post['shrink']:.2f} by the spread of true gains here (tau {fmt_se(math.sqrt(tau2))})"
        + (f" and by the best of {tries}" if tries > 1 else "") + ", taking as many ideas to hurt as to help; "
        + (f"{v['how']}; " if v.get("how") else "") + f"r {resolution.get('r') or 0:.1f} rank(s) per "
        f"SE near the target, floor {floor:.2f})")
    out["reasons"].append(f"direction: {v['decision']} (t {v['strength']:.2f} vs {v.get('z_needed', Z_KEEP):.2f}: "
                          "spend more compute on this line only past the 2-SE bar)")
    return out


def format_comparison(new_id: str, base_id: str, res: dict) -> str:
    lines = [f"{new_id} vs {base_id}: {res['decision']} (gain {fmt_gain(res['gain'])}, positive = better)"]
    if res.get("kind") != "member" and res.get("z_needed") is not None:  # a member's line names its own rule
        s = res["strength"]
        lines.append(f"  direction: {f'{s:.2f}' if s == s else 'no'} SE of the {res['z_needed']:.2f} a new baseline needs "
                     f"({res['how']})")
    lines += [f"  {r}" for r in res["reasons"]]
    lines += [f"  WARNING: {f}" for f in res["flags"]]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- seed (training) noise
SEED_KEYS = {"seed", "seeds", "random_state", "random_seed", "name", "notes", "run_name", "exp_name"}


def replica_key(rec: dict) -> str | None:
    """Records that differ only in their seed(s) share a key: the explicit ``variant`` (``ledger add --variant``),
    else the model, its params without seed keys and its features, on one clean git commit. None when unknown."""
    if rec.get("variant"):
        return f"v:{rec['variant']}"
    params = rec.get("params") or {}
    if not params or not rec.get("git_commit") or rec.get("git_dirty"):
        return None
    core = {k: v for k, v in params.items() if k not in SEED_KEYS}
    blob = json.dumps({"model": rec.get("model"), "params": core, "features": rec.get("features"),
                       "n_features": rec.get("n_features"), "commit": rec["git_commit"]}, sort_keys=True, default=str)
    return "p:" + hashlib.sha1(blob.encode()).hexdigest()[:12]


def n_seeds(rec: dict) -> int:
    """How many seeds a record's predictions average (templates log ``seeds``)."""
    return len(rec.get("seeds") or ()) or int(rec.get("n_seeds") or 1)


def seed_variance(records: Sequence[dict], eval_key: Callable[[dict], str | None] | None = None) -> dict | None:
    """Pooled single-seed SD of the score across replicas: records of one pipeline that differ only in their
    seed, scored on the same evaluation set. A seed re-run (``replica_of``, logged under KG_REPLICA_OF) joins the
    record it re-runs whatever its params or git state; one that scored exactly the same (``replica_identical``: the
    pipeline ignored its seed) measures nothing. None without at least one pipeline run twice."""
    from .evalset import own_score

    by_id = {r.get("id"): r for r in records}

    def key(r: dict) -> str | None:
        base = by_id.get(r.get("replica_of")) if r.get("replica_of") else None
        if base is not None:
            return replica_key(base) or f"id:{base['id']}"
        return replica_key(r) or f"id:{r.get('id')}"

    groups: dict = defaultdict(list)
    for r in records:
        if not own_score(r) or r.get("recheck") or r.get("replica_identical"):
            continue
        k = key(r)
        groups[(k, eval_key(r) if eval_key else None, n_seeds(r))].append(float(r["cv"]))
    ss = df = 0.0
    variants = 0
    for (_, _, r_seeds), scores in groups.items():
        if len(scores) > 1:
            ss += float(np.var(scores, ddof=1)) * (len(scores) - 1) * r_seeds  # back to a single seed's variance
            df += len(scores) - 1
            variants += 1
    if not df:
        return None
    return {"sd": math.sqrt(ss / df), "df": int(df), "n_variants": variants}


def with_seed_noise(res: dict, seed: dict, r_new: int = 1, r_base: int = 1) -> dict:
    """Add training noise to a paired result: se_total^2 = se^2 + sd_seed^2 (1/r_new + 1/r_base), where r is
    the number of seeds each side averages. The resampling SE stays in ``se_rows``."""
    out = dict(res, caveats=list(res.get("caveats") or ()), seed_noise=True)
    se = math.sqrt(res["se"] ** 2 + seed["sd"] ** 2 * (1 / max(1, r_new) + 1 / max(1, r_base)))
    gain = res["gain"]
    out.update(se=se, se_rows=res["se"], z=gain / se if se > 0 else float("nan"),
               p_better=_phi(gain / se) if se > 0 else float("nan"),
               ci95=[gain - 1.96 * se, gain + 1.96 * se],
               method=f"{res['method']} + seed noise (sd {fmt_se(seed['sd'])}, df {seed['df']})")
    for k in ("rope", "p_rope", "p_above_rope", "p_below_rope"):
        out.pop(k, None)
    if res.get("rope"):
        _rope(out, res["rope"])
    return out


# ---------------------------------------------------------------------------- two test files, no labels
# A record without predictions on the evaluation set (a blend with public files, a fork) still has the file the
# leaderboard scored. Its labels are unknown, so the noise of the LB gap between two such files is *estimated*: labels
# are simulated from the pair's own predictions, and each draw is split into a public and a private part and scored
# with the exact metric.
def _ranks01(x: np.ndarray) -> np.ndarray:
    """Ranks scaled to (0, 1), per column."""
    from scipy.stats import rankdata

    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        return (rankdata(x) - 0.5) / len(x)
    return np.column_stack([_ranks01(x[:, j]) for j in range(x.shape[1])])


def similarity(pa, pb, kind: str = "proba") -> dict:
    """How alike two prediction arrays are: Pearson and Spearman correlation and the SD of the rank difference
    (ranks scaled to 0-1), over all columns; for hard labels, the share of rows where they disagree."""
    pa, pb = np.asarray(pa), np.asarray(pb)
    if kind == "label":
        diff = pa != pb
        return {"disagree": float(diff.any(1).mean() if diff.ndim > 1 else diff.mean()), "n": int(len(pa))}
    a, b = pa.astype(float), pb.astype(float)
    ra, rb = _ranks01(a), _ranks01(b)
    def flat(x, y):
        return float(np.corrcoef(x.ravel(), y.ravel())[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan")

    def pick(x, j):
        return x if j is None else x[:, j]

    cols = [j for j in range(a.shape[1])] if a.ndim > 1 else [None]
    return {"pearson": float(np.nanmean([flat(pick(a, j), pick(b, j)) for j in cols])),
            "spearman": float(np.nanmean([flat(pick(ra, j), pick(rb, j)) for j in cols])),
            "rank_diff_sd": float(np.mean([np.std(pick(ra, j) - pick(rb, j)) for j in cols])), "n": int(len(pa))}


def _categorical(q: np.ndarray, classes: np.ndarray | None = None) -> Callable:
    """A sampler of one class per row from the row probabilities ``q`` (n, K)."""
    q = np.clip(np.asarray(q, dtype=float), 0, None)
    cum = np.cumsum(q / q.sum(1, keepdims=True), axis=1)

    def draw(rng):
        idx = np.minimum((rng.random((len(cum), 1)) > cum).sum(1), cum.shape[1] - 1)
        return idx if classes is None else classes[idx]

    return draw


def label_model(kind: str, pa, pb, y_ref=None, p_ref=None) -> tuple[Callable | None, str]:
    """``(draw, how)``: ``draw(rng)`` simulates the unknown test labels from two prediction arrays, optionally
    calibrated on a reference (``y_ref``, ``p_ref``: labels and predictions of a record with predictions on the
    evaluation set). ``draw`` is None when the metric's kind has no such model; ``how`` says what was done, or why not."""
    pa, pb = np.asarray(pa), np.asarray(pb)
    n = len(pa)
    ref = y_ref is not None and p_ref is not None
    if ref:
        y_ref, p_ref = np.asarray(y_ref), np.asarray(p_ref)
    if kind == "proba":
        multiclass = pa.ndim == 2 and pa.shape[1] > 2 and (y_ref is None or np.asarray(y_ref).ndim == 1)
        if multiclass:
            if not (np.allclose(pa.sum(1), 1, atol=1e-3) and np.allclose(pb.sum(1), 1, atol=1e-3)):
                return None, "multiclass predictions whose rows do not sum to 1 have no label model"
            return _categorical((pa.astype(float) + pb) / 2), \
                "classes drawn from the mean of the two predicted distributions (treated as calibrated)"
        if ref and y_ref.shape == p_ref.shape and y_ref.ndim == pa.ndim and \
                (pa.ndim == 1 or pa.shape[1] == p_ref.shape[1]):
            from sklearn.isotonic import IsotonicRegression

            ya = y_ref.reshape(len(y_ref), -1).astype(float)
            pr = p_ref.reshape(len(p_ref), -1).astype(float)
            mean_rank = _ranks01((_ranks01(pa) + _ranks01(pb)) / 2).reshape(n, -1)
            q = np.empty_like(mean_rank)
            eps = 1.0 / (2 * len(ya))
            for j in range(q.shape[1]):
                iso = IsotonicRegression(y_min=eps, y_max=1 - eps, increasing="auto", out_of_bounds="clip")
                q[:, j] = iso.fit(_ranks01(pr[:, j]), ya[:, j]).predict(mean_rank[:, j])
            q = q.reshape(pa.shape)
            return (lambda rng: (rng.random(q.shape) < q).astype(int)), \
                "labels drawn from P(y | rank) fitted on the reference record's predictions"
        lo, hi = float(min(pa.min(), pb.min())), float(max(pa.max(), pb.max()))
        if lo >= 0 and hi <= 1:
            q = (pa.astype(float) + pb) / 2
            return (lambda rng: (rng.random(q.shape) < q).astype(int)), \
                "labels drawn from the mean of the two predictions (treated as calibrated probabilities)"
        return None, "the predictions are not probabilities in [0, 1] and there is no reference record to calibrate them"
    if kind == "value":
        if not ref or pa.ndim != 1 or p_ref.ndim != 1:
            return None, "a regression target needs a reference record with predictions on the evaluation set"
        resid = y_ref.astype(float) - p_ref.astype(float)
        mean = (pa.astype(float) + pb) / 2
        lo, hi = float(np.min(y_ref)), float(np.max(y_ref))
        return (lambda rng: np.clip(mean + rng.choice(resid, n), lo, hi)), \
            "targets drawn as the mean of the two predictions plus residuals resampled from the reference record"
    if kind == "label":
        if not ref:
            return None, "label metrics need a reference record with predictions on the evaluation set"
        classes = np.unique(y_ref)
        if not (np.isin(np.unique(p_ref), classes).all() and np.isin(np.unique(np.concatenate([pa.ravel(), pb.ravel()])),
                                                                       classes).all()) or pa.ndim != 1:
            return None, "the reference or the test files do not hold hard labels from the target's classes"
        cm = np.ones((len(classes), len(classes)))  # Laplace smoothing
        np.add.at(cm, (np.searchsorted(classes, p_ref), np.searchsorted(classes, y_ref)), 1)
        cm /= cm.sum(1, keepdims=True)
        q = (cm[np.searchsorted(classes, pa)] + cm[np.searchsorted(classes, pb)]) / 2
        return _categorical(q, classes), "labels drawn from P(y | predicted label) of the reference record"
    return None, f"no label model for {kind} metrics"


def simulated_gap(pa, pb, metric: str, draw: Callable, size: int | None, n_sim: int | None = None,
                  seed: int = 0) -> dict:
    """Noise of the gap ``metric(pa) - metric(pb)`` between two test files, from simulated labels. Each draw makes the
    labels, splits the rows into a public part of ``size`` rows and the rest (private), and scores both gaps with the
    exact metric. ``se_public`` / ``se_private`` are the SDs of those gaps over the draws, ``se_shift`` the SD of
    public minus private. An estimate: the labels are simulated and the rows assumed independent."""
    m = M.get(metric)
    pa, pb = np.asarray(pa), np.asarray(pb)
    n = len(pa)
    caveats = ["estimated from simulated labels, not from the real ones",
               "assumes the public rows are a random sample of the test rows and that rows are independent "
               "(groups are not resampled whole)"]
    if not size or size >= n:
        if size and size > n:
            caveats.append(f"public n ({size}) is above the {n} rows of the files: the whole file is used as the public part")
        size = None
    n_sim = n_sim or (100 if n > 100_000 else 200)
    rng = np.random.default_rng(seed)
    pub, priv, failed = [], [], 0
    for _ in range(n_sim):
        y = draw(rng)
        perm = rng.permutation(n) if size else np.arange(n)
        a_idx = perm[:size] if size else perm
        try:
            gap_pub = m(y[a_idx], pa[a_idx]) - m(y[a_idx], pb[a_idx])
            gap_priv = None
            if size:
                b_idx = perm[size:]
                gap_priv = m(y[b_idx], pa[b_idx]) - m(y[b_idx], pb[b_idx])
        except (ValueError, ZeroDivisionError, IndexError):
            failed += 1
            continue
        pub.append(gap_pub)
        if size:
            priv.append(gap_priv)
    if failed > 0.05 * n_sim:
        caveats.append(f"{failed} of {n_sim} draws could not be scored")
    def sd(v):
        return float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")

    return {"method": "simulated labels", "n_sim": len(pub), "n_failed": failed, "n_rows": n,
            "size": int(size) if size else None, "se_public": sd(pub),
            "se_private": sd(priv) if size else None,
            "se_shift": sd(np.asarray(pub) - np.asarray(priv)) if size else None, "caveats": caveats}
