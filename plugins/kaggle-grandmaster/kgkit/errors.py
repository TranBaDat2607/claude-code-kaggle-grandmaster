"""Where a run fails, for any metric: `kgkit errors <run>`.

One definition for every competition. A *unit* is what the metric scores: a row, an image, a patient, a query, a
problem, a match (an OOF is one unit per row; other runs keep a unit table, ``kgkit.units``). What a unit costs is

    the score without it, minus the score of all of them   (signed so that positive = it costs points)

which exists for AUC, F-beta over a set, MAP@K or Dice alike, where a per-row loss does not. It is read off the
metric's influence function, exactly for label metrics (rows of one truth-prediction pair cost the same) and unit
tables (the aggregate without the unit), and by really removing the worst rows by a simple loss for the rest.

A costly row is not a failure when it is simply hard: a model that says 50% is wrong half of the time. So where a run
stored probabilities, a unit counts for what it costs *beyond what the model itself expected* (its probabilities,
calibrated on all rows, times what each outcome would cost). On a real table of 700,000 rows the plain cost put the
naturally uncertain region first with z = 58, and this found nothing there: there was nothing to fix. The hard groups
are still named, apart: only new information helps them.

The groups a model fails on come from attributes of the units: columns of the training file, a table given with
``--attrs``, the true class, the opponent of a match. Each is found on half of the folds and tested on the other half,
with the standard error of the evaluation groups, and groups made of mostly the same units are one lead. A group
that is found but not confirmed is printed apart with how sure it is: enough for a cheap experiment, not a fact.

It proposes ideas. It never decides on a run: that is the paired comparison (`kgkit ledger compare`).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M
from . import textcap as TC
from . import units as U
from .evalset import fmt_gain

SHORTLIST = 2000        # units really removed, one by one, where the metric has no per-unit formula
SHORTLIST_SECONDS = 30  # ... and the time given to it
FOUND_Z, CONFIRM_Z = 3.0, 2.0  # a group is searched for among many, then tested once
WEAK_FOUND_Z, WEAK_Z = 2.0, 1.0  # printed as uncertain from here
MAX_GROUPS, MAX_WEAK = 5, 3
MIN_CLUSTERS = 10       # evaluation groups a slice must span on each side for its standard error to mean anything
SMALL_HOLDOUT = 100     # labelled units below which only counts are reported
MATCH_ID = re.compile(r"^(?P<opponent>.+)\|s(?P<seed>-?\d+)\|p(?P<seat>\d+)$")  # units.fixture_id


# ------------------------------------------------------------------------------------------------ what a unit costs
def simple_loss(y, p) -> np.ndarray:
    """A plain per-row loss, to choose which rows to really remove where a metric has no per-unit formula."""
    y, p = np.asarray(y), np.asarray(p)
    if y.dtype.kind in "biuf" and p.dtype.kind in "biuf":
        if p.ndim == 2 and p.shape[1] > 1 and y.ndim == 1:
            idx = np.clip(y.astype(int), 0, p.shape[1] - 1)
            return 1.0 - p[np.arange(len(y)), idx].astype(float)
        d = np.abs(y.reshape(len(y), -1).astype(float) - p.reshape(len(p), -1).astype(float))
        return d.mean(1)
    return (y != p).reshape(len(y), -1).mean(1).astype(float)


def costs(metric: str | M.Metric, y, p, limit: int = SHORTLIST,
          seconds: float = SHORTLIST_SECONDS) -> tuple[np.ndarray, np.ndarray, str]:
    """``(cost, loss, how)`` per row. ``cost``: the score points the row costs (NaN where it was not worked out);
    ``loss``: a value for every row whose group means say where the points go (the cost, else the simple loss)."""
    import time

    m = M.get(metric) if isinstance(metric, str) else metric
    sign = 1.0 if m.greater_is_better else -1.0
    y, p = np.asarray(y) if m.kind != "ranking" else y, np.asarray(p) if m.kind != "ranking" else p
    n = len(y)
    if m.kind == "label":
        try:
            a, b, w, inv = M.label_cells(y, p)
            full, out = m(a, b, sample_weight=w), np.empty(len(w))
            for c in range(len(w)):
                left = w.copy()
                left[c] -= 1
                k = left > 0
                out[c] = sign * (m(a[k], b[k], sample_weight=left[k]) - full)
            return out[inv], out[inv], f"exact: one value per truth-prediction pair ({len(w)})"
        except NotImplementedError:
            pass
    elif m.influence is not None:
        try:
            c = -sign * np.asarray(m.influence(y, p)[1], dtype=float)
            return c, c, "the metric's influence function"
        except (NotImplementedError, ValueError, TypeError):
            pass
    loss = simple_loss(y, p)
    full, cost, rows = m(y, p), np.full(n, np.nan), np.argsort(-loss, kind="stable")[:limit]
    keep, t0, done = np.ones(n, dtype=bool), time.monotonic(), 0
    for i in rows:
        keep[i] = False
        try:
            cost[i] = sign * (m(y[keep], p[keep]) - full)
        except (ValueError, ZeroDivisionError):
            pass
        keep[i] = True
        done += 1
        if time.monotonic() - t0 > seconds:
            break
    return cost, loss - loss.mean(), (f"shortlist: the {done} rows of the largest simple loss, removed one by one; "
                                      "groups by the simple loss")


def calibrated(y, p) -> np.ndarray | None:
    """Class probabilities ``(n, K)`` of code labels ``y`` from a model's raw outputs, calibrated on all rows: a
    monotone fit for one score per row (logits and ranks too), a temperature for class columns. None when the outputs
    are not probabilities of single classes."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if y.ndim != 1:
        return None
    if p.ndim == 1:
        if set(np.unique(y)) != {0, 1}:
            return None
        from sklearn.isotonic import IsotonicRegression

        q = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit_transform(p, y)
        return np.column_stack([1 - q, q])
    if p.min() < -1e-6 or np.abs(p.sum(1) - 1).max() > 0.02 or y.max() >= p.shape[1]:
        return None
    from scipy.optimize import minimize_scalar

    logp, rows = np.log(np.clip(p, 1e-9, 1)), np.arange(len(y))

    def scaled(t):
        z = logp / t
        z = np.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)

    best = minimize_scalar(lambda t: -np.log(np.clip(scaled(t)[rows, y], 1e-12, 1)).mean(), bounds=(0.2, 10),
                           method="bounded")
    return scaled(best.x)


def expected_costs(metric: str | M.Metric, y, p, labels, cost, q) -> np.ndarray | None:
    """What each row should cost by the model's own (calibrated) class probabilities ``q``: the cost of each class
    being the true one, weighted by how likely the model holds it. ``y`` and ``labels`` are class codes. None for a
    metric whose cost is not a function of one row's truth and prediction."""
    m = M.get(metric) if isinstance(metric, str) else metric
    sign, (n, k) = 1.0 if m.greater_is_better else -1.0, q.shape
    y, cost = np.asarray(y), np.asarray(cost, dtype=float)
    if m.kind == "label" and labels is not None:
        if k * k > M.MAX_CELLS:
            return None
        labels = np.asarray(labels).astype(int)
        w = np.bincount(y * k + labels, minlength=k * k).astype(float)
        t, g = np.repeat(np.arange(k), k), np.tile(np.arange(k), k)
        have = w > 0
        full, table = m(t[have], g[have], sample_weight=w[have]), np.zeros((k, k))
        for c in np.flatnonzero(np.isin(g, np.unique(labels))):  # one row less where the pair exists, one more where not
            v = w.copy()
            v[c] += -1 if have[c] else 1
            on = v > 0
            table[t[c], g[c]] = sign * (m(t[on], g[on], sample_weight=v[on]) - full) * (1 if have[c] else -1)
        return (q * table[:, labels].T).sum(1)
    if m.kind != "proba":
        return None
    p = np.asarray(p, dtype=float)
    if p.ndim == 1 and k == 2:  # given the set, the cost depends on the row's class and score alone: read it off
        out = np.zeros(n)
        for c in (0, 1):
            order = np.argsort(p[y == c], kind="stable")
            out += q[:, c] * np.interp(p, p[y == c][order], cost[y == c][order])
        return out
    if m.name == "logloss":
        loss = -np.log(np.clip(p, 1e-15, 1))
        return ((q * loss).sum(1) - loss[np.arange(n), y].mean()) / n
    return None


def unit_costs(u: U.Units, limit: int = SHORTLIST) -> tuple[np.ndarray, str]:
    """The points each unit of a table costs: the aggregate without it minus the aggregate."""
    sign = 1.0 if u.gib else -1.0
    if u.agg != "custom" or len(u.ids) <= limit:
        return sign * (u.without_each() - u.score()), "exact: the score without each unit"
    idx = np.sort(np.random.default_rng(0).choice(len(u.ids), limit, replace=False))
    out = np.full(len(u.ids), np.nan)
    out[idx] = sign * (u.without_each(idx) - u.score())
    return out, f"exact, on {limit} of {len(u.ids)} units drawn at random (a custom aggregate is scored once per unit)"


# ------------------------------------------------------------------------------------------------ groups of units
def _num(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def _bins(col: str, s: pd.Series, max_cats: int = 30) -> tuple[np.ndarray, list[str]] | None:
    """``(group of each unit, group names)`` of one attribute: fifths of a number or a date, else its most frequent
    values; -1 for the rest. None for free text and ids, where nearly every value is its own."""
    when = pd.api.types.is_datetime64_any_dtype(s)
    if when or (_num(s) and s.nunique() > 10):
        try:
            b = pd.qcut(s, 5, duplicates="drop")
        except (ValueError, TypeError):
            return None
        fmt = (lambda v: f"{v:%Y-%m-%d}") if when else (lambda v: f"{v:.3g}")
        names = [f"`{col}` in [{fmt(iv.left)}, {fmt(iv.right)}]" for iv in b.cat.categories]
        codes = b.cat.codes.to_numpy().astype(int)
    else:
        try:
            codes, values = pd.factorize(s)
        except TypeError:  # lists, dicts
            return None
        if len(values) > max(50, 0.5 * len(s)):
            return None
        count = np.bincount(codes[codes >= 0], minlength=len(values))
        top = np.argsort(-count, kind="stable")[:max_cats]
        new = np.full(len(values) + 1, -1)
        new[top] = np.arange(len(top))
        names = [f"`{col}` = {TC.cut(str(values[k]), 40)}" for k in top]
        codes = new[codes]
    if s.isna().any():
        codes = np.where(s.isna().to_numpy(), len(names), codes)
        names.append(f"`{col}` missing")
    return codes, names


def _group_z(e: np.ndarray, e2: np.ndarray, slot: np.ndarray, k: int, cluster: np.ndarray | None):
    """Per group (``slot``; ``k`` = left out): ``(n, sum, z)`` of ``e``, each unit's distance from its side's mean. The
    standard error sums each cluster's units first and counts the effect itself as noise, so it is never optimistic."""
    n = np.bincount(slot, minlength=k + 1)[:k]
    total = np.bincount(slot, weights=e, minlength=k + 1)[:k]
    ss = np.bincount(slot, weights=e2, minlength=k + 1)[:k]
    if cluster is not None:
        m = int(cluster.max()) + 1
        pair = slot * m + cluster
        if (k + 1) * m > 5_000_000:
            pair, inv = np.unique(pair, return_inverse=True)
            sums, group = np.bincount(inv.ravel(), weights=e), pair // m
        else:
            size = np.bincount(pair, minlength=(k + 1) * m)
            sums, group = np.bincount(pair, weights=e, minlength=(k + 1) * m)[size > 0], np.flatnonzero(size) // m
        spans = np.bincount(group, minlength=k + 1)[:k]
        by_cluster = np.bincount(group, weights=sums ** 2, minlength=k + 1)[:k]
        ss = np.where(spans == 1, ss, by_cluster)  # a slice that is one evaluation group: its own rows are what varies
        n = np.where((spans >= MIN_CLUSTERS) | (spans == 1), n, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return n, total, np.where((n > 0) & (ss > 0), total / np.sqrt(ss), 0.0)


def split_half(n: int, folds=None, cluster=None, ids=None) -> tuple[np.ndarray, np.ndarray, str]:
    """``(search, confirm, how)``: two halves of the units. Every other fold, else every other seed of a match
    schedule, else half of the evaluation groups, else half of the units (drawn with a fixed seed)."""
    from .scans import discovery_folds

    if folds is not None:
        folds = np.asarray(folds)
        disc = discovery_folds(folds)
        a, b = np.isin(folds, disc), (folds >= 0) & ~np.isin(folds, disc)
        if a.any() and b.any():
            return a, b, f"folds {','.join(map(str, disc))}"
    if ids is not None:
        hits = [MATCH_ID.match(str(i)) for i in ids]
        if hits and all(hits):
            even = np.array([int(h["seed"]) % 2 == 0 for h in hits])
            if even.any() and not even.all():
                return even, ~even, "the even seeds"
    rng = np.random.default_rng(0)
    if cluster is not None and int(cluster.max()) >= 1:
        k = int(cluster.max()) + 1
        half = np.isin(cluster, rng.permutation(k)[: k // 2])
        return half, ~half, "half of the evaluation groups"
    half = np.zeros(n, dtype=bool)
    half[rng.permutation(n)[: n // 2]] = True
    return half, ~half, f"half of the {n} units"


def make_bins(attrs: pd.DataFrame) -> dict[str, tuple[np.ndarray, list[str]]]:
    """The groups of every attribute (`_bins`), once per table."""
    out = {str(c): _bins(str(c), attrs[c].reset_index(drop=True)) for c in attrs.columns}
    return {c: b for c, b in out.items() if b is not None}


def find_groups(v: np.ndarray, bins: dict[str, tuple[np.ndarray, list[str]]], search: np.ndarray, confirm: np.ndarray, cluster=None,
                found_z: float = FOUND_Z, confirm_z: float = CONFIRM_Z, weak: bool = True,
                min_n: int | None = None) -> tuple[list[dict], list[dict], int]:
    """``(confirmed, uncertain, tried)``: the groups of the attributes whose mean of ``v`` is above the others',
    largest total first, found on ``search`` and tested on ``confirm``. Groups that share at least half of their
    units with a larger one are listed under it (``same``)."""
    v = np.asarray(v, dtype=float)
    search, confirm = search & np.isfinite(v), confirm & np.isfinite(v)
    both = search | confirm
    if not search.any() or not confirm.any():
        return [], [], 0
    v = np.where(both, v, 0.0)
    e = np.where(search, v - v[search].mean(), np.where(confirm, v - v[confirm].mean(), 0.0))
    e2 = e * e
    min_n = min_n or max(15, int(0.005 * both.sum()))
    confirmed, uncertain, tried = [], [], 0
    for col, (codes, names) in bins.items():
        k = len(names)
        slot = np.where(both & (codes >= 0), codes + k * confirm, 2 * k)
        n, total, z = _group_z(e, e2, slot, 2 * k, cluster)
        na, nb, za, zb, eb = n[:k], n[k:], z[:k], z[k:], total[k:] / np.maximum(n[k:], 1)
        for k, name in enumerate(names):
            if min(na[k], nb[k]) < min_n:
                continue
            tried += 1
            sure = za[k] >= found_z and zb[k] >= confirm_z
            if not sure and not (weak and za[k] >= WEAK_FOUND_Z and zb[k] >= WEAK_Z):
                continue
            mask = (codes == k) & both
            rest = both & ~mask
            total = float((v[mask] - (v[rest].mean() if rest.any() else 0.0)).sum())
            (confirmed if sure else uncertain).append({
                "name": name, "column": col, "mask": mask, "n": int(mask.sum()), "share": mask.sum() / both.sum(),
                "total": total, "effect": float(eb[k]), "n_confirm": int(nb[k]), "z_found": float(za[k]),
                "z": float(zb[k]), "p": 0.5 * (1 + math.erf(zb[k] / math.sqrt(2))), "same": []})
    kept: list[dict] = []
    for g in sorted(confirmed, key=lambda g: -g["total"]) + sorted(uncertain, key=lambda g: -g["total"]):
        twin = next((h for h in kept if (h["mask"] & g["mask"]).sum() >= 0.5 * max(h["n"], g["n"])), None)
        if twin is None:
            kept.append(g)
        elif g["name"] not in twin["same"]:
            twin["same"].append(g["name"])
    sure = {id(g) for g in confirmed}
    return [g for g in kept if id(g) in sure], [g for g in kept if id(g) not in sure], tried


def sign_test(delta: np.ndarray, cluster=None) -> float:
    """z of +1 / -1 / 0 changes per unit, summed per evaluation group first: 0 when nothing moved."""
    s = delta.astype(float) if cluster is None else np.bincount(cluster, weights=delta.astype(float))
    ss = float((s * s).sum())
    return float(s.sum() / math.sqrt(ss)) if ss else 0.0


# ------------------------------------------------------------------------------------------------ one run
@dataclass
class Case:
    """One run's evaluation, unit by unit."""
    run: str
    metric: str
    score: float
    unit: str                               # what a unit is called: row, unit, match
    ids: np.ndarray
    cost: np.ndarray                        # score points each unit costs (NaN: not worked out)
    loss: np.ndarray                        # what groups are judged by: the cost beyond the expected one, else the cost
    how: str
    attrs: pd.DataFrame
    decoded: str = ""                       # how raw outputs became labels
    logged: float | None = None
    truth: np.ndarray | None = None
    pred: np.ndarray | None = None          # labels, or one number per unit
    proba: np.ndarray | None = None         # the model's class probabilities, calibrated on all rows
    beyond: bool = False                    # the loss is what a unit costs beyond what the model expected
    names: list[str] | None = None          # class names of label codes
    folds: np.ndarray | None = None
    cluster: np.ndarray | None = None
    cluster_name: str = ""
    points: bool = True                     # the loss is in score points (False: the simple loss)
    matches: bool = False
    greater: bool = True                    # a higher score is better
    notes: list[str] = field(default_factory=list)
    _bins: dict | None = field(default=None, repr=False)

    @property
    def wrong(self) -> np.ndarray | None:
        """1 where the predicted label is not the true one, when the run predicts labels (or class probabilities)."""
        if self.truth is None or self.pred is None or self.names is None:
            return None
        return (np.asarray(self.truth) != np.asarray(self.pred)).astype(float)

    @property
    def units(self) -> str:
        return {"match": "matches", "query": "queries"}.get(self.unit, f"{self.unit}s")

    @property
    def bins(self) -> dict:
        if self._bins is None:
            self._bins = make_bins(self.attrs)
        return self._bins

    def halves(self):
        return split_half(len(self.ids), self.folds, self.cluster, self.ids if self.matches else None)

    def groups(self, by: list[str] | None = None):
        a, b, _ = self.halves()
        return find_groups(self.loss, self.pick(by), a, b, None if self.matches else self.cluster)

    def hard(self, failing: list[dict], by: list[str] | None = None, top: int = 2) -> list[dict]:
        """The groups that hold the most points although the model expects to be wrong there, but for the failing ones."""
        if not self.beyond:
            return []
        a, b, _ = self.halves()
        sure, _, _ = find_groups(self.cost, self.pick(by), a, b, None if self.matches else self.cluster, weak=False)
        return [g for g in sure if not any(_same_group(g, h) for h in failing)][:top]

    def pick(self, by: list[str] | None) -> dict:
        return self.bins if not by else {c: b for c, b in self.bins.items() if c in by}


def _facts(case: Case, mask: np.ndarray, rest: np.ndarray) -> list[str]:
    """What is different in a group, in the terms its predictions allow."""
    out = []
    wrong = case.wrong
    if wrong is not None:
        out.append(f"wrong {wrong[mask].mean():.1%} vs {wrong[rest].mean():.1%}")
        if case.proba is not None:
            exp = 1 - case.proba[np.arange(len(wrong)), np.asarray(case.pred).astype(int)]
            out.append(f"the model expects {exp[mask].mean():.1%} vs {exp[rest].mean():.1%}")
    elif case.truth is not None and case.pred is not None and np.asarray(case.pred).ndim == 1 \
            and np.asarray(case.truth).dtype.kind in "biuf" and np.asarray(case.pred).dtype.kind in "biuf":
        t = np.asarray(case.truth, dtype=float)
        p = np.asarray(case.pred, dtype=float) if case.proba is None else case.proba[:, 1]
        out.append(f"predicted {p[mask].mean():.4g}, true {t[mask].mean():.4g} (elsewhere {p[rest].mean():.4g}, "
                   f"{t[rest].mean():.4g})")
    return out


def _group_line(case: Case, g: dict, uncertain: bool = False) -> str:
    rest = np.isfinite(case.loss) & ~g["mask"]
    facts = _facts(case, g["mask"], rest)
    if case.points:
        facts.insert(0, f"{fmt_gain(g['total'])} {case.metric} " + (
            "lost beyond what the model expects" if case.beyond else "to win if it scored like the rest"))
    else:
        facts.insert(0, f"simple loss {g['effect']:+.3g} per {case.unit} above the mean")
    how = (f"the other half agrees with P {g['p']:.2f}" if uncertain else
           f"z {g['z_found']:.1f} found, {g['z']:.1f} confirmed")
    line = f"{g['name']}: {g['n']} {case.units} ({g['share']:.0%}); {'; '.join(facts)} ({how})"
    if g["same"]:
        line += f". Mostly the same {case.units}: {', '.join(g['same'][:4])}" + (", ..." if len(g["same"]) > 4 else "")
    return line


def confusions(case: Case, top: int = 5) -> str:
    """The label pairs that hold the most errors."""
    wrong = case.wrong
    if wrong is None or not wrong.any():
        return ""
    t, p = np.asarray(case.truth)[wrong > 0].astype(int), np.asarray(case.pred)[wrong > 0].astype(int)
    k = len(case.names)
    code, n = np.unique(t * k + p, return_counts=True)
    best = np.argsort(-n, kind="stable")[:top]
    pairs = ", ".join(f"{TC.cut(case.names[code[i] // k], 30)} -> {TC.cut(case.names[code[i] % k], 30)} {n[i]}"
                      for i in best)
    return (f"confusions (true -> predicted): {pairs}; these hold {n[best].sum() / n.sum():.0%} of the "
            f"{int(n.sum())} errors")


LESS = ("hurt less than the rest", "helped less than the rest")


def against(new: Case, old: Case, by: list[str] | None = None) -> list[str]:
    """What changed from ``old`` to ``new``, by group; never unit by unit (which single units a change moved is
    mostly seed noise). Lines to print."""
    out = []
    wn, wo = new.wrong, old.wrong
    cluster = None if new.matches else new.cluster
    if wn is not None and wo is not None:
        d = wo - wn
        z = sign_test(d, cluster)
        out.append(f"vs {old.run}: fixed {int((d > 0).sum())}, broke {int((d < 0).sum())} (sign test z {z:+.1f}"
                   + (f" by {new.cluster_name}" if cluster is not None else "") + ")")
    else:
        out.append(f"vs {old.run} ({old.score:.5f}):")
    a, b, _ = new.halves()
    delta = new.cost - old.cost  # the same units: how hard each one is cancels
    if not new.points or not np.nanstd(delta) > 0:
        out[-1] += " groups not compared (" + ("no per-unit formula for this metric" if not new.points else
                                                "the same predictions") + ")"
        return out
    lines = []
    gain = (new.score - old.score) * (1 if new.greater else -1)

    def said(g: dict, better: bool, sure: bool) -> str:
        """The group's own part of the gain (the parts of all units add up to it), beside how it did against the rest:
        a group that gained less than the others was not hurt."""
        own = float(-np.nansum(delta[g["mask"]]) + g["share"] * gain)
        still = 0.02 * abs(gain)  # under it the formula's own rounding decides the sign
        what = ("helped" if own > still else LESS[0]) if better else ("hurt" if own < -still else LESS[1])
        return (f"  {what}{'' if sure else ', uncertain'}: {g['name']} ({g['share']:.0%} of the {new.units}, "
                f"{fmt_gain(own)}; " + (f"z {g['z']:.1f} confirmed)" if sure else f"P {g['p']:.2f})"))

    for better, v in ((True, -delta), (False, delta)):
        sure, weak, _ = find_groups(v, new.pick(by), a, b, cluster)
        lines += [said(g, better, True) for g in sure[:2]] + [said(g, better, False) for g in weak[:1]]
    less = tuple(f"  {w}" for w in LESS)
    lines = [ln for ln in lines if not ln.startswith(less)] or lines  # beside a real move, its other side says nothing
    out += lines or ["  no group moved beyond chance: the change did not act on one kind of unit"]
    return out


def top_group(case: Case, by: list[str] | None = None) -> dict | None:
    sure, _, _ = case.groups(by)
    return sure[0] if sure else None


def _same_group(a: dict | None, b: dict | None) -> bool:
    """Whether two runs' top failing groups are one: the same name, or mostly the same units."""
    if a is None or b is None:
        return a is b
    return a["name"] == b["name"] or (len(a["mask"]) == len(b["mask"])
                                      and (a["mask"] & b["mask"]).sum() >= 0.5 * max(a["n"], b["n"]))


def worst_table(case: Case, n: int) -> pd.DataFrame:
    """The ``n`` units that cost the most, with their attributes; for matches, whose single results are near-random,
    the opponents and seats instead."""
    small = [c for c in case.attrs.columns if not (case.attrs[c].dtype == object
                                                   and case.attrs[c].astype(str).str.len().max() > 80)]
    if case.matches:
        df = pd.DataFrame({"cost": case.cost, **{c: case.attrs[c].to_numpy() for c in ("opponent", "seat")}})
        return (df.groupby(["opponent", "seat"]).agg(matches=("cost", "size"), cost=("cost", "sum")).reset_index()
                .sort_values("cost", ascending=False).head(n))
    order = np.argsort(-np.where(np.isfinite(case.cost), case.cost, -np.inf), kind="stable")[:n]
    df = pd.DataFrame({"id": np.asarray(case.ids)[order], "cost": case.cost[order]})
    for name, v in (("true", case.truth), ("predicted", case.pred)):
        if v is not None and np.asarray(v).ndim == 1:
            v = np.asarray(v)[order]
            df[name] = [case.names[int(i)] for i in v] if case.names is not None else v
    for c in small:
        if c not in df.columns:
            df[c] = case.attrs[c].to_numpy()[order]
    return df


def digest(case: Case, old: Case | None = None, by: list[str] | None = None, worst: str = "") -> str:
    """The report on one run, under ``textcap.LIST_BYTES``."""
    s = f"errors of {case.run}: {case.metric} {case.score:.5f} over {len(case.ids)} {case.units}"
    if case.decoded:
        s += f" (labels by {case.decoded})"
    if case.logged is not None and abs(case.logged - case.score) > 5e-4:
        s += f"; the ledger says {case.logged:.5f} (a mean of folds, or another post-processing)"
    lines = [s]
    small = case.folds is None and len(case.ids) < SMALL_HOLDOUT and not case.matches
    if small:
        lines.append(f"{len(case.ids)} {case.units} are too few to test groups: counts only, treat a pattern as an "
                     "anecdote")
        if case.wrong is not None:
            lines.append(f"wrong: {int(case.wrong.sum())} of {len(case.ids)}")
    elif case.attrs.shape[1] == 0:
        lines.append(f"no attribute to group the {case.units} by: run `kgkit profile` on the raw data (lengths, sizes, levels), or give a table "
                     "with `--attrs FILE` (one row per id)")
    else:
        sure, weak, tried = case.groups(by)
        a, _, half = case.halves()
        lines.append(f"cost of a {case.unit} = score without it - score ({case.how})"
                     + (", judged beyond what the model's own calibrated probabilities expect" if case.beyond else "")
                     + f". Groups searched on {half}, tested "
                     f"on the rest" + (f", standard errors by {case.cluster_name}" if case.cluster is not None
                                       and not case.matches else "") + f"; {tried} groups tried")
        lines += [f"{i}. {_group_line(case, g)}" for i, g in enumerate(sure[:MAX_GROUPS], 1)]
        if not sure:
            lines.append("no failing group is confirmed: " + ("no group tried does worse than the model itself expects"
                                                                if case.beyond else "no group tried costs more than chance")
                         if tried else "no group is large enough to test")
        if weak:
            lines.append("uncertain, worth a test only if it is cheap:")
            lines += [f"- {_group_line(case, g, uncertain=True)}" for g in weak[:MAX_WEAK]]
        hard = case.hard(sure, by)
        if hard:
            lines.append("hard, and the model knows it (only new information helps there): "
                         + "; ".join(f"{g['name']} ({g['share']:.0%}, {', '.join(_facts(case, g['mask'], ~g['mask']))})"
                                     for g in hard))
        if old is not None:
            t_new, t_old = (sure[0] if sure else None), top_group(old, by)
            if t_new is not None or t_old is not None:
                same = _same_group(t_new, t_old)
                lines.append(f"top failing group: {'unchanged' if same else 'CHANGED'} since {old.run}"
                             + ("" if same or t_old is None else f" (it was {t_old['name']})"))
    lines += [c for c in (confusions(case),) if c]
    if old is not None and not small:
        lines += against(case, old, by)
    lines += [f"not done: {n}" for n in case.notes]
    if worst:
        lines.append(f"the units that cost the most: {worst} (look at them: what do they share?)")
    lines.append("These are leads for experiments, never a reason to keep or drop a run (`kgkit ledger compare` decides)")
    return "\n".join(TC.fit(lines, TC.LIST_BYTES, more="kgkit errors <run> --by <column>"))


# ------------------------------------------------------------------------------------------------ optimisation
def instance_report(run: str, u: U.Units, others: dict[str, U.Units], n: int = 10) -> str:
    """An optimisation's instances against the best solution any run on file has for each: exact, nothing to test."""
    sign = 1.0 if u.gib else -1.0
    mine = U.unit_scores(u)
    lines = [f"errors of {run}: score {u.score():.6g} over {len(u.ids)} instance(s); scores are exact, so each instance is "
             "compared with the best solution on file"]
    if len(u.ids) == 1:
        return "\n".join([*lines, "one instance: nothing to rank; read the solution itself"])
    best, holder = mine.copy(), np.full(len(mine), run, dtype=object)
    for name, o in others.items():
        try:
            s = U.unit_scores(U.check_pair(u, o))
        except ValueError:
            continue
        better = sign * s > sign * best
        best, holder = np.where(better, s, best), np.where(better, name, holder)
    if not (holder != run).any():
        order = np.argsort(sign * mine, kind="stable")[:n]
        lines.append("no other run has a better instance on file; its lowest instances: "
                     + ", ".join(f"{u.ids[i]} {mine[i]:.6g}" for i in order))
        return "\n".join(lines)
    gap = sign * (best - mine)
    ideal = U.Units(u.ids, {**u.cols, "score": best}, u.agg, u.params, u.greater_is_better) if u.agg == "mean" else None
    order = [i for i in np.argsort(-gap, kind="stable")[:n] if gap[i] > 0]
    lines.append(f"{int((gap > 0).sum())} instance(s) have a better solution in another run"
                 + (f"; taking the best of each gives {ideal.score():.6g}" if ideal is not None else "") + ":")
    lines += [f"- {u.ids[i]}: {mine[i]:.6g}, best {best[i]:.6g} by {holder[i]}" for i in order]
    return "\n".join(TC.fit(lines, TC.LIST_BYTES))


# ------------------------------------------------------------------------------------------------ loading a run
def _join(ids: np.ndarray, table: pd.DataFrame, id_col: str | None) -> pd.DataFrame | None:
    """``table``'s columns for these ids (None when it does not hold most of them)."""
    key = id_col if id_col in table.columns else ("id" if "id" in table.columns else table.columns[0])
    t = table.drop_duplicates(key).set_index(table.drop_duplicates(key)[key].astype(str))
    pos = t.index.get_indexer(pd.Index([str(i) for i in ids]))
    if (pos >= 0).mean() < 0.5:
        return None
    out = t.drop(columns=[key]).reset_index(drop=True)
    out = out.reindex(np.where(pos >= 0, pos, len(out) + 1)).reset_index(drop=True)
    return out


def _unit_attrs(u: U.Units) -> tuple[pd.DataFrame, bool]:
    """Attributes a unit table carries itself: the opponent and seat of a match, how much there was to find."""
    hits = [MATCH_ID.match(i) for i in u.ids.tolist()]
    if all(hits):
        return pd.DataFrame({"opponent": [h["opponent"] for h in hits], "seat": [h["seat"] for h in hits]}), True
    out, c = {}, u.cols
    if u.agg == "dice":
        out["true size"] = c["true"]
    if u.agg in ("fbeta", "recall") and "tp" in c:
        out["true objects"] = c["tp"] + c["fn"]
    for k in U._classes(c):
        out[f"true objects of {k}"] = c[f"tp_{k}"] + c[f"fn_{k}"]
    if "weight" in c:
        out["weight"] = c["weight"]
    if u.group is not None:
        size = pd.Series(u.group).map(pd.Series(u.group).value_counts())
        out["units in its group"] = size.to_numpy()
    df = pd.DataFrame(out, index=range(len(u.ids)))
    return df.loc[:, df.nunique() > 1], False


def load_case(led, st, ref: str, attrs: list[str] | None = None, threshold: float | None = None,
              pred: str | None = None) -> Case:
    """One run of the ledger as a :class:`Case`; SystemExit (a sentence) when it has nothing to look at."""
    from .cli_common import _read

    rec = led.get(ref)
    tables = [_read(f) for f in attrs or ()]
    id_col = st.id_col if st is not None else None
    profile = _profile(led, st)
    if rec.get("units") and not pred:
        return _load_units(led, st, rec, tables, id_col, profile)
    return _load_rows(led, st, rec, tables, id_col, threshold, pred, profile)


def _profile(led, st) -> pd.DataFrame | None:
    """The attributes `kgkit profile` wrote for this workspace's units, without the labels they carry."""
    from .cli_common import _read
    from .unitprofile import table_path

    p = table_path(led.root)
    if p is None:
        return None
    try:
        t = _read(str(p))
    except (OSError, ValueError, ImportError):
        return None
    labels = {c.strip() for c in (st.target if st is not None else "").split(",")}
    return t.drop(columns=[c for c in t.columns[1:] if c in labels])


def _load_units(led, st, rec: dict, tables: list[pd.DataFrame], id_col: str | None, profile=None) -> Case:
    from .cli_common import _read

    u = led.load_units(rec["id"])
    cost, how = unit_costs(u)
    attrs, matches = _unit_attrs(u)
    notes = []
    train = Path(led.root) / "data" / "train.csv"
    if not matches and id_col and train.is_file():
        try:
            tables = [*tables, _read(str(train))]
        except (OSError, ValueError):
            pass
    for t in tables:
        extra = _join(u.ids, t, id_col)
        if extra is None:
            notes.append(f"a table with {len(t)} rows shares too few ids with the units to describe them")
        else:
            attrs = pd.concat([attrs, extra[[c for c in extra.columns if c not in attrs.columns]]], axis=1)
    extra = _join(u.ids, profile, id_col) if profile is not None and not matches else None
    if extra is not None:
        attrs = pd.concat([attrs, extra[[c for c in extra.columns if c not in attrs.columns]]], axis=1)
    cluster = name = None
    if u.group is not None and not matches:
        cluster, name = np.unique(u.group, return_inverse=True)[1].ravel(), "the table's group"
    metric = st.metric if st is not None and st.metric else u.agg
    return Case(rec["id"], metric, u.score(), "match" if matches else "unit", u.ids, cost, cost, how, attrs,
                logged=rec.get("cv"), folds=None if u.fold is None else u.fold, cluster=cluster,
                cluster_name=name or "", matches=matches, notes=notes, greater=u.greater_is_better)


def _split_list(s) -> list[str]:
    return [t for t in re.split(r"[\s,;]+", str(s).strip("[]() ")) if t]


def _load_rows(led, st, rec: dict, tables: list[pd.DataFrame], id_col: str | None, threshold: float | None,
               pred: str | None, profile=None) -> Case:
    from . import evalset as E
    from .cli_common import _col, _default_truth, _frame, _load_pred, _preds, _truth
    from .scans import _scan_folds
    from .thresholds import decode, decode_as_scored

    holdout = st is not None and st.holdout
    if not pred and not rec.get("holdout_path" if holdout else "oof_path"):
        raise SystemExit(f"{rec['id']} has neither {'holdout' if holdout else 'OOF'} predictions nor a unit table: there is "
                         "nothing to look at. Log one row per image, query, problem or match with `kgkit ledger add "
                         "<name> auto --units FILE`, or per-row predictions with --pred")
    truth_spec = _default_truth(led.root, st)
    if not truth_spec or st is None or not st.metric:
        raise SystemExit("needs the metric and the labels: `kgkit config metric=... target=...` (labels in data/train.csv) "
                         "or `eval_truth=FILE:COL`")
    m = M.get(st.metric)
    df, cols = _frame(truth_spec)
    names = None
    if m.kind == "ranking":
        y = np.empty(len(df), dtype=object)
        y[:] = [_split_list(v) for v in df[cols[0]]]
    else:
        import contextlib
        import io

        with contextlib.redirect_stdout(io.StringIO()):  # its note on encoded labels: the names are used below
            y = _truth(truth_spec)
    p = _preds(pred, truth_spec, id_col or "") if pred else _load_pred(led, rec["id"], len(y))[0]
    if len(p) != len(y):
        raise SystemExit(f"{rec['id']} has {len(p)} predictions, {truth_spec} {len(y)} rows: "
                         + ("log one unit per query (`--units`), its score per row" if m.kind == "ranking" else
                            "name the labels it was scored on (`kgkit config eval_truth=FILE:COL`)"))
    notes, folds = [], None
    if not holdout and E.folds_path(led.root).is_file():
        try:
            folds = _scan_folds(str(E.folds_path(led.root)), df, id_col)
        except (SystemExit, ValueError) as e:
            notes.append(f"groups by fold ({e}): the units were split at random instead")
    raw, decoded = p, ""
    if m.kind == "label":
        try:
            if pred:
                p, decoded = decode(y, p, threshold)
            else:
                p, decoded = decode_as_scored(m.name, y, p, rec.get("cv"), folds, threshold)
        except (ValueError, TypeError) as e:
            raise SystemExit(f"{rec['id']}: {e}. The errors of other labels than the scored ones say nothing about the run: "
                             "give the threshold it used (`--threshold T`), or its labels (`--pred FILE:COL`)")
    if m.kind == "ranking":
        q = np.empty(len(p), dtype=object)
        q[:] = [_split_list(r) if isinstance(r, str) else [str(v) for v in np.asarray(r).ravel()] for r in p]
        p, ok = q, np.ones(len(y), dtype=bool)
    else:
        num = np.asarray(raw)
        ok = ~np.isnan(num.reshape(len(num), -1).astype(float)).any(1) if num.dtype.kind == "f" else np.ones(len(y), bool)
    if not ok.all():
        notes.append(f"{int((~ok).sum())} rows without a prediction (a partial OOF)")
    y, p, df = y[ok], p[ok], df[ok].reset_index(drop=True)
    folds = None if folds is None else folds[ok]
    score, (cost, loss, how) = m(y, p), costs(m, y, p)
    flat = p[:, 0] if p.ndim == 2 and p.shape[1] == 1 else p
    proba = None
    if m.kind in ("label", "proba") and np.asarray(raw).dtype.kind == "f":
        proba = raw[ok, 0] if raw.ndim == 2 and raw.shape[1] == 1 else raw[ok]
    label = flat if m.kind == "label" and flat.ndim == 1 else None
    if m.kind == "proba" and flat.ndim == 2 and y.ndim == 1 and np.asarray(y).dtype.kind in "biu" \
            and y.max() < flat.shape[1]:
        label = flat.argmax(1)  # classes: errors and confusions of the most likely one
    if label is not None and y.ndim == 1:
        values = np.unique(np.concatenate([np.asarray(y).ravel(), np.asarray(label).ravel()]))
        raw_y = df[cols[0]]
        if pd.api.types.is_numeric_dtype(raw_y) and not pd.api.types.is_bool_dtype(raw_y):
            names = [f"{v:g}" for v in values]
            y, label = np.searchsorted(values, y), np.searchsorted(values, label)
        else:
            names = [str(c) for c in np.unique(raw_y.astype(str))]
    attrs = df.drop(columns=[c for c in (*cols, id_col) if c in df.columns])
    ids = df[id_col].to_numpy() if id_col in df.columns else np.arange(len(ok))[ok]
    for t in tables:
        extra = _join(ids, t, id_col)
        if extra is None:
            raise SystemExit("--attrs shares too few ids with the labelled rows: it needs their id column "
                             f"({id_col or 'id'})")
        attrs = pd.concat([attrs, extra[[c for c in extra.columns if c not in attrs.columns]]], axis=1)
    extra = _join(ids, profile, id_col) if profile is not None else None
    if extra is not None:  # made for other units (the training files of a holdout workspace): not theirs, not an error
        attrs = pd.concat([attrs, extra[[c for c in extra.columns if c not in attrs.columns]]], axis=1)
    if names is not None and 2 < len(names) <= 50 or (names is not None and m.kind == "label"):
        attrs = attrs.assign(**{"true class": [names[int(i)] for i in y]})
    if st.task == "timeseries":
        from .cli_compare import _time_col

        t = _time_col(led.root, truth_spec)
        if t in attrs.columns and not _num(attrs[t]):
            attrs = attrs.assign(**{t: pd.to_datetime(attrs[t], errors="coerce")})
    cluster, cname = None, ""
    if st.eval_groups:
        g = _col(st.eval_groups).to_numpy()
        if len(g) == len(ok):
            cluster, cname = np.unique(g[ok].astype(str), return_inverse=True)[1].ravel(), st.eval_groups.rpartition(":")[2]
        else:
            notes.append(f"standard errors by {st.eval_groups}: it has {len(g)} rows, the labels {len(ok)}")
    elif st.task == "timeseries":
        from .cli_compare import _time_groups

        g, by = _time_groups(led.root, truth_spec, len(ok))
        cluster, cname = np.unique(g[ok], return_inverse=True)[1].ravel(), f"time block ({by})"
    ranking, beyond, q = m.kind == "ranking", False, None
    if proba is not None and names is not None or m.kind == "proba" and flat.ndim == 1:
        q = calibrated(y, proba) if m.kind == "proba" or decoded else None
        exp = expected_costs(m, y, proba, label, cost, q) if q is not None else None
        if exp is not None:
            loss, beyond = cost - exp, True
    if not beyond:
        notes.append("telling a hard group from a fixable one (no class probabilities to say what the model expected): "
                     "the groups are where the points are, some of them naturally hard")
    one = label if label is not None else flat if not ranking and flat.ndim == 1 else None
    return Case(rec["id"], m.name, score, "query" if ranking else "row", ids, cost, loss, how, attrs, decoded=decoded,
                logged=None if pred else rec.get("cv"), truth=None if ranking else y, pred=one, proba=q, beyond=beyond,
                names=names, folds=folds, cluster=cluster, cluster_name=cname, points=not how.startswith("shortlist"), notes=notes,
                greater=m.greater_is_better)


# ------------------------------------------------------------------------------------------------ the command
def _seeds(led, rec: dict) -> list[dict]:
    """A run and its seed re-runs (``replica_of``)."""
    return [rec, *(r for r in led.records() if r.get("replica_of") == rec["id"] and not r.get("replica_identical"))]


def seed_moves(led, st, new: Case, old: Case, attrs=None) -> tuple[pd.DataFrame, float] | None:
    """``(units, by_chance)``: the units that every seed of ``new`` scores better (or worse) than every seed of
    ``old``, the clearest first, and how many would do so if nothing had changed (three seeds against three agree on a
    unit one time in ten). The only per-unit list of a change that can be more than seed luck. None without three
    seeds of both."""
    runs = [_seeds(led, led.get(c.run)) for c in (new, old)]
    if min(map(len, runs)) < 3 or not new.points:
        return None
    try:
        a, b = (np.stack([load_case(led, st, r["id"], attrs).cost for r in rs]) for rs in runs)
    except (SystemExit, ValueError):
        return None
    apart = np.maximum(b.min(0) - a.max(0), a.min(0) - b.max(0))
    keep = np.flatnonzero(apart > 0)
    var = a.var(0) + b.var(0)
    clear = apart / np.sqrt(var + np.median(var) + 1e-300)  # in seed noise: the row's own, and never less than usual
    keep = keep[np.argsort(-clear[keep], kind="stable")]
    moved = pd.DataFrame({"id": np.asarray(new.ids)[keep], "gain": (b.mean(0) - a.mean(0))[keep],
                          "gap_in_seed_sd": clear[keep]})
    return moved, 2 * len(new.ids) / math.comb(len(a) + len(b), len(a))


def _parent(led, st, rec: dict, attrs=None) -> Case | None:
    """The run a record is compared with, as a Case; None when there is none to compare."""
    from .cli_compare import _default_base

    try:
        base = _default_base(led, rec)
        return None if base is None or base["id"] == rec["id"] else load_case(led, st, base["id"], attrs)
    except (SystemExit, KeyError, ValueError, OSError):
        return None


def _comparable(a: Case, b: Case) -> bool:
    """Whether two runs were scored on the same units, in the same order; the groups are then worked out once."""
    same = len(a.ids) == len(b.ids) and np.array_equal(np.asarray(a.ids).astype(str), np.asarray(b.ids).astype(str))
    if same:
        b._bins = a.bins
    return same


def headline(led, exp_id: str) -> str:
    """One line for `kgkit exp finish <run> keep`: the largest failing group and whether it is still the parent's. ''
    when it cannot be said; never raises, and leaves a very large training file to `kgkit errors`."""
    from . import state as S
    from .cli_common import _default_truth
    from .cli_compare import _exact_scores
    from .evalset import split_spec

    try:
        st, rec = S.load(led.root), led.get(exp_id)
        spec = _default_truth(led.root, st)
        if st is None or _exact_scores(st) or (spec and Path(split_spec(spec)[0]).stat().st_size > 300e6):
            return ""
        case = load_case(led, st, exp_id)
        if case.folds is None and len(case.ids) < SMALL_HOLDOUT or case.attrs.shape[1] == 0:
            return ""
        top, old = top_group(case), _parent(led, st, rec)
        if old is not None and not _comparable(case, old):
            old = None
        was = top_group(old) if old is not None else None
        more = f"`kgkit errors {case.run}`"
        if top is None:
            return f"errors: no failing group is confirmed among the attributes on file ({more})"
        since = "" if old is None else f"; unchanged since {old.run}" if _same_group(top, was) else \
            f"; CHANGED since {old.run}: look before the next idea"
        return f"errors: the largest failing group is {top['name']} ({top['share']:.0%} of the {case.units}){since} ({more})"
    except (SystemExit, Exception):  # noqa: B014 - a hint after the decision is recorded: it must not fail it
        return ""


def cli_errors(a) -> None:
    from . import state as S
    from .cli_compare import _exact_scores
    from .experiment import Ledger

    led = Ledger()
    st = S.load(led.root)
    try:
        rec = led.get(a.run) if a.run else led.baseline(fallback=False)
        base = led.get(a.vs) if a.vs else None
    except KeyError as e:
        raise SystemExit(str(e.args[0]) if e.args else str(e))
    if rec is None:
        raise SystemExit("no accepted baseline yet: name a run, `kgkit errors <id>`")
    if _exact_scores(st):
        if not rec.get("units"):
            raise SystemExit(f"{rec['id']} has one score and no instances: log a unit table (one row per instance: `kgkit "
                             "ledger add <name> auto --units FILE`) to see where it loses")
        others = {r["id"]: led.load_units(r["id"]) for r in led.records() if r.get("units") and r["id"] != rec["id"]}
        print(instance_report(rec["id"], led.load_units(rec["id"]), others, a.n))
        return
    case = load_case(led, st, rec["id"], a.attrs, a.threshold, a.pred)
    by = [c.strip() for c in (a.by or "").split(",") if c.strip()] or None
    unknown = [c for c in by or () if c not in case.attrs.columns]
    if unknown:
        raise SystemExit(f"no attribute {', '.join(unknown)}; there are: {', '.join(map(str, case.attrs.columns)) or 'none'}")
    old = load_case(led, st, base["id"], a.attrs) if base is not None else _parent(led, st, rec, a.attrs)
    if old is not None and not _comparable(case, old):
        if base is not None:
            raise SystemExit(f"{rec['id']} and {base['id']} were not scored on the same units")
        old = None
    out = Path(led.root) / "work" / "errors" / case.run
    out.mkdir(parents=True, exist_ok=True)
    worst_table(case, a.n).to_csv(out / "worst.csv", index=False)
    print(digest(case, old, by, (out / "worst.csv").relative_to(led.root).as_posix()))
    found = seed_moves(led, st, case, old, a.attrs) if old is not None else None
    if found is not None:
        moved, chance = found
        line = (f"every seed agrees on {len(moved)} {case.units} ({int((moved['gain'] > 0).sum())} better, "
                f"{int((moved['gain'] < 0).sum())} worse than {old.run}); {chance:.0f} would by chance")
        if len(moved) > 1.5 * chance:
            moved.head(a.n).to_csv(out / "moved.csv", index=False)
            line += f". The clearest: {(out / 'moved.csv').relative_to(led.root).as_posix()}"
        print(line)
