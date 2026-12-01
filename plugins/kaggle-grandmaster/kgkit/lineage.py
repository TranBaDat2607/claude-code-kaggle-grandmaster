"""The comparisons decisions were taken on, and the families of runs they fall into.

A comparison is a run against its parent (``kgkit.dag``): the run it was compared with when it was kept or
discarded. ``pairs`` gives the ones whose validation scores compare: both scored on the same evaluation set, each
with a score of its own, the run a change of its own. ``family`` groups runs that share a way of being built (#163):
one family whose CV gains never hold can sink a correlation over every run, and only a breakdown by family shows it.

``ledger predictiveness`` reads them after the deadline (on private), ``final pick`` before it (on public).
"""

from __future__ import annotations

from . import dag as D
from . import evalset as E

KEY_FIELDS = ("folds_hash", "eval_hash")  # the evaluation set a record was scored on (``experiment.KEY_FIELDS``)


def family(rec: dict) -> str | None:
    """A run's family: its ``model`` (what the training code says it built), else the kind of change it declared
    (``change.kind``: features, blend, ...), else None."""
    model = rec.get("model")
    if isinstance(model, str) and model.strip():
        return model.strip()
    change = rec.get("change")
    kind = change.get("kind") if isinstance(change, dict) else None
    return kind if isinstance(kind, str) and kind else None


def pairs(recs: list[dict], g: D.Graph, holdout: bool) -> list[tuple[dict, dict]]:
    """``(run, parent)`` for every comparison of validation scores: both with a score of their own on the same
    evaluation set (no screen, fitted file, or run on other folds or rows), the run a change (not a control, a seed
    re-run or a re-check), neither a re-check."""
    by_id = {r["id"]: r for r in recs if isinstance(r, dict) and isinstance(r.get("id"), str)}
    out = []
    for child, parent, kind in g.edges():
        a, b = by_id.get(child), by_id.get(parent)
        if kind != "parent" or a is None or b is None or not g._is_change(a) or b.get("recheck"):
            continue
        if not (E.own_score(a, holdout) and E.own_score(b, holdout)):
            continue
        if any(a.get(k) and b.get(k) and a[k] != b[k] for k in KEY_FIELDS):
            continue
        out.append((a, b))
    return out


def gain(a: dict, b: dict, key: str, greater: bool) -> float | None:
    """``a``'s gain over ``b`` in ``key`` (positive: better in the metric's direction), None when either lacks it."""
    x, y = a.get(key), b.get(key)
    if not isinstance(x, (int, float)) or not isinstance(y, (int, float)) or isinstance(x, bool) or isinstance(y, bool):
        return None
    return (1 if greater else -1) * (float(x) - float(y))


def span(xs: list[float]) -> str:
    """The range of some gains as printed: ``+0.00004..+0.00011``, one value when they agree to 5 decimals."""
    lo, hi = f"{min(xs):+.5f}", f"{max(xs):+.5f}"
    return lo if lo == hi else f"{lo}..{hi}"
