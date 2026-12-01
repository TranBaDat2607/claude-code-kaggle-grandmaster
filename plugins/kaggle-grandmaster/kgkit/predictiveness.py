"""Which signal predicted the private leaderboard: ``kgkit ledger predictiveness``.

After the deadline the post-mortem question is not whether the CV and the public score tracked the private score over
the whole competition: early, large gains make any signal look good (the run that prompted this showed a CV-LB
Pearson of 0.98). It is whether they ranked the *strongest* submissions, the ones the finals were picked from; there
the same run's 58-study holdout had a Spearman of 0.03 with private, against 0.70 for the public score.

This reports the Spearman rank correlation of each signal with the private score over every scored submission, over
the ledger records with a validation score of their own, and over the top k of those by public score and by CV, each
with a 95% bootstrap interval. Then the comparisons the decisions were taken on (each run against its parent, as the
edge audit reads it): how often a CV or public gain came with a private gain, what the keeps and discards were worth
privately, and the same by the run's audit verdict. A gain over the parent cancels most of what neighbouring variants
share, so it is the cleaner test of the signal a keep was decided on. Then what each way of picking the finals would
have scored, since Kaggle scores a team
by the best private score among its finals, and the private rank it would have given on the board ``kgkit final``
cached; then how far private fell from public. Public-LB-fitted files are left out of those (their public score is
tilted toward the public labels by construction) and get a row of their own: what fitting cost.

Inputs: the ledger (CV, public and private after ``kgkit ledger sync-lb``) and Kaggle's list of submissions that
``sync-lb`` saves (``S.kaggle_list``), which also holds the submissions no ledger record names.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np

from . import dag as D
from . import evalset as E
from . import finals as FN
from . import lineage as L
from . import safety
from . import state as S
from .experiment import ACCEPTED, has_own_cv

N_BOOT = 2000
MIN_N = 3  # fewer points: no correlation
MIN_CI = 5  # fewer points: no interval
SEED = 0


def _num(v) -> float | None:
    return FN._num(v)


def saved_list(root) -> dict:
    """Kaggle's list as ``sync-lb`` saved it (``finals.saved_list``)."""
    return FN.saved_list(root)


def gather(recs: list[dict], rows: list[dict], holdout: bool) -> dict:
    """The points: ``subs``, every scored submission with both scores (from Kaggle's list, else one per ledger record);
    ``own``, the ledger records with a validation score of their own and both scores; ``fitted_pts``, the
    public-LB-fitted submissions left out of both (``fitted`` counts them)."""
    recs = [r for r in recs if isinstance(r, dict) and isinstance(r.get("id"), str)]
    index = FN._index(recs)
    subs, fitted = [], []
    for row in rows:
        v = FN._view(index, row)  # linked to its record; fitted when the record is tagged or the description says so
        if v["score"] is None or v["private"] is None:
            continue
        point = {"public": v["score"], "private": v["private"], "date": str(row.get("date") or ""),
                 "name": FN._short(v), "tuned": v["tuned"]}
        (fitted if v["fitted"] else subs).append(point)
    if not rows:  # no list saved: one point per ledger record
        for r in recs:
            pub, prv = _num(r.get("lb_public")), _num(r.get("lb_private"))
            if pub is None or prv is None or r.get("recheck"):
                continue
            point = {"public": pub, "private": prv, "date": str(r.get("time") or ""), "name": r["id"],
                     "tuned": E.public_tuned(r)}
            (fitted if E.lb_fitted(r) else subs).append(point)
    own = []
    for r in recs:
        pub, prv = _num(r.get("lb_public")), _num(r.get("lb_private"))
        if pub is None or prv is None or r.get("recheck") or not has_own_cv(r, holdout):
            continue
        own.append({"name": r["id"], "cv": float(r["cv"]), "public": pub, "private": prv, "family": L.family(r)})
    return {"subs": subs, "own": own, "fitted": len(fitted), "fitted_pts": fitted}


def spearman(x, y, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Spearman's rho (Pearson on average ranks, so ties are handled) and a 95% percentile bootstrap interval over
    the points. ``rho`` is None under ``MIN_N`` points or when a signal is constant; no interval under ``MIN_CI``."""
    from scipy.stats import rankdata

    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    n = len(x)
    out = {"n": n, "rho": None, "lo": None, "hi": None}
    if n < MIN_N or np.ptp(x) == 0 or np.ptp(y) == 0:
        return out

    def rho(ix) -> float:
        a, b = rankdata(x[ix]), rankdata(y[ix])
        if np.ptp(a) == 0 or np.ptp(b) == 0:
            return float("nan")
        return float(np.corrcoef(a, b)[0, 1])

    out["rho"] = rho(np.arange(n))
    if n >= MIN_CI:
        rng = np.random.default_rng(seed)
        draws = np.array([rho(rng.integers(0, n, n)) for _ in range(n_boot)])
        draws = draws[np.isfinite(draws)]
        if len(draws) >= n_boot // 2:
            out["lo"], out["hi"] = (float(v) for v in np.percentile(draws, [2.5, 97.5]))
    return out


def comparison_points(recs: list[dict], g: D.Graph, holdout: bool, greater: bool) -> tuple[list[dict], int]:
    """The comparisons the decisions were taken on (``lineage.pairs``: each run against its parent, both scored on
    the same evaluation set with a score of their own). Returns the points with both runs scored on both
    leaderboards, each ``{child, parent, cv, public, private, decision, verdict, family}`` with gains signed so that
    positive is better, and the number of comparisons."""
    pairs = L.pairs(recs, g, holdout)
    pts = []
    for a, b in pairs:
        gains = {k: L.gain(a, b, f, greater) for k, f in (("cv", "cv"), ("public", "lb_public"),
                                                           ("private", "lb_private"))}
        if None in gains.values():
            continue
        verdict = g.own_verdict(a["id"])
        pts.append({"child": a["id"], "parent": b["id"], **gains, "decision": a.get("decision"),
                    "verdict": (verdict or {}).get("verdict"), "family": L.family(a)})
    return pts, len(pairs)


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval of a share ``k`` of ``n``."""
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def _agree(pts: list[dict], key: str) -> tuple[int, int]:
    """(same direction, n) of a signal's gain and the private gain, over the points where neither is zero."""
    both = [p for p in pts if p[key] != 0 and p["private"] != 0]
    return sum((p[key] > 0) == (p["private"] > 0) for p in both), len(both)


def _share(k: int, n: int) -> str:
    if not n:
        return "-"
    lo, hi = _wilson(k, n)
    return f"{k} of {n} ({100 * k / n:.0f}%) [{100 * lo:.0f}%, {100 * hi:.0f}%]"


NO_FAMILY = "(no family)"


def _range(xs: list[float]) -> str:
    lo, hi = min(xs), max(xs)
    return f"{lo:+.5f}" if f"{lo:+.5f}" == f"{hi:+.5f}" else f"{lo:+.5f}..{hi:+.5f}"


def family_comparison_lines(pts: list[dict], val: str) -> list[str]:
    """The comparisons by family (``lineage.family``), when there are two or more: n, the range of each gain over
    the parent, how many improved privately, and a mark on a family whose validation gains never held on private
    (#163: one such family sinks the correlation over every run, and only this breakdown names it)."""
    fams: dict[str, list[dict]] = {}
    for p in pts:
        fams.setdefault(p.get("family") or NO_FAMILY, []).append(p)
    if len(fams) < 2:
        return []
    out = ["  by family (the run's model, else its kind of change): the range of each gain over the parent, and "
           "how many improved privately"]
    for name, group in sorted(fams.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        k, n = _agree(group, "cv")
        never = n >= 2 and k == 0
        out.append(f"    {name:14s} {len(group):3d}   {val} {_range([p['cv'] for p in group])}   public "
                   f"{_range([p['public'] for p in group])}   private {_range([p['private'] for p in group])}   "
                   f"private improved {sum(p['private'] > 0 for p in group)} of {len(group)}"
                   + (f"  <- the {val} gains never held on private" if never else ""))
    return out


def comparison_lines(pts: list[dict], total: int, val: str) -> list[str]:
    """Which comparisons predicted the private leaderboard: how often a gain over the parent in each signal came
    with a private gain (Wilson interval), the Spearman correlation of the gains, what the keep and discard
    decisions were worth privately, and the same split by the run's audit verdict (``validation-auditor``)."""
    if not pts:
        return ["", f"Comparisons: none of the {total} comparisons has both runs scored privately (only a submitted "
                    "run has a private score)."] if total else []
    out = ["", f"Which comparisons predicted the private leaderboard: each run against the run it was compared with, "
               f"over the {len(pts)} of {total} comparisons with both runs scored privately (a gain is positive when "
               "better):",
           f"  {'signal':14s} {'n':>3s}   {'same direction as the private gain':34s}   Spearman with the private gain"]
    priv = [p["private"] for p in pts]
    for key, name in (("cv", f"{val} gain"), ("public", "public gain")):
        k, n = _agree(pts, key)
        out.append(f"  {name:14s} {n:3d}   {_share(k, n):34s}   {_fmt_rho(spearman([p[key] for p in pts], priv))}")
    for name, group, why in (("kept", [p for p in pts if p["decision"] in ACCEPTED], ""),
                             ("discarded", [p for p in pts if p["decision"] == "discard"],
                              " (changes turned down that would have helped privately)")):
        if not group:
            continue
        up, flat = sum(p["private"] > 0 for p in group), sum(p["private"] == 0 for p in group)
        out.append(f"  {name} on the {val}: private improved in {up} of {len(group)}"
                   + (f" ({flat} no change)" if flat else "") + (why if up and why else ""))
    if any(p["verdict"] for p in pts):
        parts = []
        for v in (*D.VERDICTS, None):
            k, n = _agree([p for p in pts if p["verdict"] == v], "cv")
            if n:
                parts.append(f"{v or 'not audited'} {k} of {n}")
        out.append(f"  by the run's audit verdict, {val} and private gain in the same direction: " + "; ".join(parts))
    out += family_comparison_lines(pts, val)
    ties = sum(p["private"] == 0 for p in pts)
    if ties:
        out.append(f"  note: {ties} comparison(s) with no private change (Kaggle rounds private scores) left out of "
                   "the shares")
    return out


def _fmt_rho(r: dict) -> str:
    if r["rho"] is None:
        return "-"
    ci = f" [{r['lo']:+.2f}, {r['hi']:+.2f}]" if r["lo"] is not None else ""
    return f"{r['rho']:+.2f}{ci}"


def _best_first(points: list[dict], key: str, greater: bool) -> list[dict]:
    return sorted(points, key=lambda p: p[key], reverse=greater)


def correlations(g: dict, top: int, greater: bool) -> list[tuple[str, int, dict | None, dict]]:
    """``(set, n, CV->private or None, public->private)`` for each set of points."""
    out = [("every scored submission", len(g["subs"]), None,
            spearman([p["public"] for p in g["subs"]], [p["private"] for p in g["subs"]]))]
    tuned = [p for p in g["subs"] if p.get("tuned")]
    if tuned and len(tuned) < len(g["subs"]):  # picked on the public LB: is that where public stopped predicting?
        rest = [p for p in g["subs"] if not p.get("tuned")]
        out += [(name, len(pts), None, spearman([p["public"] for p in pts], [p["private"] for p in pts]))
                for name, pts in (("  of those, public-tuned", tuned), ("  of those, not public-tuned", rest))]
    own = g["own"]
    sets = [("records with their own validation score", own)] if own else []
    if len(own) > top:
        sets += [(f"top {top} of those by public score", _best_first(own, "public", greater)[:top]),
                 (f"top {top} of those by validation score", _best_first(own, "cv", greater)[:top])]
    for name, pts in sets:
        priv = [p["private"] for p in pts]
        out.append((name, len(pts), spearman([p["cv"] for p in pts], priv), spearman([p["public"] for p in pts], priv)))
    return out


def family_lines(own: list[dict], val: str) -> list[str]:
    """The validation score's Spearman correlation with private within each family (``lineage.family``) and over
    every other record without it, when there are two families or more. A row without a family that falls outside
    the interval over every record is marked: that family moves the correlation (#163: +0.25 over 19 records, 0.99
    over the 11 that were not 50/50 hedges with a leaky public stack)."""
    fams: dict[str, list[dict]] = {}
    for p in own:
        fams.setdefault(p.get("family") or NO_FAMILY, []).append(p)
    if len(fams) < 2:
        return []
    every = spearman([p["cv"] for p in own], [p["private"] for p in own])
    out = [f"  by family, {val} -> private over the records with their own validation score (each family, then every "
           "other record without it):"]
    ordered = sorted(fams.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    for name, group in ordered:
        r = spearman([p["cv"] for p in group], [p["private"] for p in group])
        out.append(f"    {name:24s} {len(group):4d}   {_fmt_rho(r)}")
    for name, group in ordered:
        rest = [p for p in own if (p.get("family") or NO_FAMILY) != name]
        r = spearman([p["cv"] for p in rest], [p["private"] for p in rest])
        if r["rho"] is None:
            continue
        moved = every["lo"] is not None and not every["lo"] <= r["rho"] <= every["hi"]
        out.append(f"    {'without ' + name:24s} {len(rest):4d}   {_fmt_rho(r)}"
                   + ("  <- outside the interval over every record: this family moves it" if moved else ""))
    return out


def _span(r: tuple[float, float] | None, digits: int = 5) -> str:
    if r is None:
        return "-"
    lo, hi = sorted(r)
    return f"{lo:.{digits}f}" if lo == hi else f"{lo:.{digits}f} to {hi:.{digits}f}, depending on a tie at the cut"


def _private_of(names: list[str], recs: list[dict], saved: dict) -> list[float | None]:
    """The private score of each final named as ``kgkit final`` names it: its ledger record's, else that of the one
    submission in Kaggle's saved list with that name."""
    index = FN._index([r for r in recs if isinstance(r, dict) and isinstance(r.get("id"), str)])
    by_id = {r["id"]: r for r in recs if isinstance(r, dict) and isinstance(r.get("id"), str)}
    rows: dict[str, list] = {}
    for row in saved["scored"]:
        v = FN._view(index, row)
        rows.setdefault(FN._short(v), []).append(v["private"])
    out = []
    for name in names:
        p = _num((by_id.get(name) or {}).get("lb_private"))
        out.append(p if p is not None else (rows[name][0] if len(rows.get(name) or ()) == 1 else None))
    return out


def finals_private(root, st: S.CompetitionState, recs: list[dict], saved: dict) -> dict:
    """The finals as the latest read of Kaggle's selection lists them (``selection_reads``), the team's private score
    from them (the best among them), where and when they were read (``src``), an earlier read that listed others
    (``older``), and ``stale`` when a submission made after that read and before the deadline may have changed them."""
    best = max if st.greater_is_better else min
    reads = FN.selection_reads(root, st, recs, saved)
    if not reads:
        return {"known": False, "n": 0, "private": None, "ids": [], "src": "", "stale": "", "older": ""}
    last = reads[-1]
    later = FN.submitted_after(root, st, last["at"]) if last["at"] else None
    older = next((r for r in reversed(reads[:-1]) if set(r["ids"]) != set(last["ids"])), None)
    privs = last["private"] if last["private"] is not None else _private_of(last["ids"], recs, saved)
    got = [p for p in privs if p is not None]
    return {"known": True, "n": len(last["ids"]), "ids": last["ids"], "private": best(got) if got else None,
            "src": FN.read_text(last), "stale": f"a submission at {FN._hm(later)}" if later else "",
            "older": (f"an earlier read of the selection ({FN.read_text(older)}) listed "
                      f"{', '.join(older['ids']) or 'none'}: the later one is scored") if older else ""}


def _picked(span: tuple[float, float] | None, board: dict | None, greater: bool) -> str:
    """'private 0.96236 (rank 390-437 (tie) if picked)': a way of picking's private score and, on the cached
    private board, the rank it would have given the team."""
    if span is None:
        return "private -"
    if not board:
        return f"private {_span(span)}"
    lo, hi = sorted(span)
    worse, better = (lo, hi) if greater else (hi, lo)
    a, b = FN.rank_if(board, better, greater), FN.rank_if(board, worse, greater)
    rank = None if a is None or b is None else (a[0], b[1])
    return f"private {_span(span)}" + (f"; {FN.rank_text(rank)} if picked" if rank else "")


def report(st: S.CompetitionState, g: dict, finals: dict, top: int, board: dict | None = None) -> list[str]:
    """The tables of ``ledger predictiveness``. ``board``: the cached private leaderboard (``FN.load_board``), for
    the rank each way of picking would have given the team."""
    greater = st.greater_is_better
    best = max if greater else min
    val = "holdout" if st.holdout else "CV"
    rows = correlations(g, top, greater)
    out = [f"Which signal predicted the private leaderboard ({st.slug}): Spearman rank correlation with the private "
           "score, 95% bootstrap interval in brackets",
           f"  {'set':44s} {'n':>4s}   {val + ' -> private':22s}   public -> private"]
    for name, n, cv, pub in rows:
        out.append(f"  {name:44s} {n:4d}   {(_fmt_rho(cv) if cv else '-'):22s}   {_fmt_rho(pub)}")
    out += family_lines(g["own"], val)
    notes = []
    if not g["own"]:
        notes.append(f"no ledger record has a {val} of its own and both scores: `kgkit ledger sync-lb` links a "
                     "submission to its record by the ledger id its description starts with")
    elif len(g["own"]) <= top:
        notes.append(f"the top-{top} sets need more than {top} records with their own {val} and both scores "
                     "(`--top` sets k)")
    if g["fitted"]:
        notes.append(f"{g['fitted']} public-LB-fitted submission(s) left out")
    pts = g["own"] or g["subs"]
    distinct = len({p["private"] for p in pts})
    if pts and distinct < len(pts):
        notes.append(f"private scores tie: {distinct} distinct values among {len(pts)}, as Kaggle rounds them")
    notes.append("neighbouring submissions are variants of one another, so n overstates the evidence: trust a gap "
                 "between two signals only when it is large next to these intervals")
    out += [f"  note: {x}" for x in notes]
    out += comparison_lines(g.get("edges") or [], g.get("edge_total") or 0, val)

    n = max(1, int(st.final_submissions or 2))
    out += ["", f"Picking {n} final(s) by each signal (Kaggle scores a team by the best private score among its "
                "finals):"]
    if g["own"]:
        by_cv = FN.best_of_n([(p["cv"], p["private"]) for p in g["own"]], n, greater)
        out.append(f"  best {val + ':':24s} {_picked(by_cv, board, greater)}")
    stale = finals.get("stale")
    none = finals["known"] and not stale and not finals["n"]
    fitted = g.get("fitted_pts") or []
    if g["subs"]:
        out.append(f"  {'best public score:':29s} "
                   f"{_picked(FN.best_of_n([(p['public'], p['private']) for p in g['subs']], n, greater), board, greater)}"
                   + ("; Kaggle's rule when nothing is selected" if none and not fitted else ""))
    if fitted:
        both = g["subs"] + fitted
        out.append(f"  {'best public, fitted included:':29s} "
                   f"{_picked(FN.best_of_n([(p['public'], p['private']) for p in both], n, greater), board, greater)}"
                   + ("; Kaggle's rule when nothing is selected" if none else ""))
    src = finals.get("src") or "time unknown"
    picked = f"{finals['n']} selected: {', '.join(finals.get('ids') or ())}; read {src}"
    if not finals["known"]:
        out.append(f"  {'your finals:':29s} unknown (`python -m kgkit ledger sync-lb` saves Kaggle's selection)")
    elif stale:
        out.append(f"  {'your finals:':29s} stale: the latest read of the selection ({src}) predates {stale}: "
                   f"`python -m kgkit ledger sync-lb` reads it again")
    elif none:
        out.append(f"  {'your finals:':29s} none selected on Kaggle (read {src}): the public-score rule above applied")
    elif finals["private"] is None:
        out.append(f"  {'your finals:':29s} no private score on record ({picked})")
    else:
        out.append(f"  {'your finals:':29s} {_picked((finals['private'],) * 2, board, greater)} ({picked})")
    if finals.get("older"):
        out.append(f"  note: {finals['older']}")
    every = g["subs"] or g["own"]
    if every:
        top_p = best(p["private"] for p in every)
        names = [p["name"] for p in every if abs(p["private"] - top_p) < 1e-9]
        out.append(f"  {'best possible:':29s} {_picked((top_p, top_p), board, greater)} ({', '.join(names[:5])}"
                   + (f" and {len(names) - 5} more" if len(names) > 5 else "") + ")")
    if not board:
        out.append("  note: no private leaderboard cached, so no rank if picked: `python -m kgkit final` after the "
                   "close caches it (.kaggle-gm/cache/leaderboard.json)")
    out += fitted_lines(fitted, board, greater)

    if g["subs"]:
        sign = 1 if greater else -1
        d = np.array([sign * (p["public"] - p["private"]) for p in g["subs"]])
        out += ["", f"Public minus private (positive: private was worse): mean {d.mean():+.4f} (SD {d.std():.4f}), "
                    f"from {d.min():+.4f} to {d.max():+.4f} over {len(d)} submissions."]
    return out


def fitted_lines(fitted: list[dict], board: dict | None, greater: bool) -> list[str]:
    """What fitting the public LB cost: the fitted files' fall from public to private, and the best of them by public
    score (the one Kaggle would have taken with nothing selected) with its private score and rank if picked."""
    if not fitted:
        return []
    sign = 1 if greater else -1
    d = np.array([sign * (p["public"] - p["private"]) for p in fitted])
    top = _best_first(fitted, "public", greater)[0]
    rank = FN.rank_if(board, top["private"], greater) if board else None
    best_p = _best_first(fitted, "private", greater)[0]
    drop = (f"public minus private {d[0]:+.5f}" if len(d) == 1 else
            f"public minus private mean {d.mean():+.5f} (from {d.min():+.5f} to {d.max():+.5f})")
    line = (f"Public-LB-fitted submissions ({len(fitted)}, left out above): {drop}. The best of them by public "
            f"score, {top['name']} (public {top['public']:.5f}), scored private {top['private']:.5f}"
            + (f", {FN.rank_text(rank)} had it been a final" if rank else ""))
    if best_p is not top and best_p["private"] != top["private"]:
        line += f"; the best of them by private score: {best_p['private']:.5f} ({best_p['name']})"
    return ["", line + ". A fitted file's public score says nothing about its private one."]


def _when(text: str) -> dt.datetime | None:
    try:
        return dt.datetime.fromisoformat(str(text)[:19])
    except ValueError:
        return None


def figures(outdir, g: dict, st: S.CompetitionState) -> tuple[list[Path], str | None]:
    """public_vs_private.png, private_over_time.png, cv_vs_private.png and cv_gain_vs_private_gain.png (with two
    comparisons or more), or why none was written."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return [], "matplotlib is not installed (pip install matplotlib)"
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    greater = st.greater_is_better
    val = "holdout" if st.holdout else "CV"

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(out / name, dpi=150)
        plt.close(fig)
        written.append(out / name)

    subs = g["subs"]
    if subs:
        x, y = [p["public"] for p in subs], [p["private"] for p in subs]
        fig, ax = plt.subplots(figsize=(5.5, 5))
        ax.scatter(x, y, s=18, alpha=0.7, label="submission")
        lo, hi = min(x + y), max(x + y)
        ax.plot([lo, hi], [lo, hi], ls="--", lw=1, color="grey", label="private = public")
        ax.set(xlabel="public score", ylabel="private score", title=f"{st.slug}: public vs private")
        ax.legend(fontsize=8)
        save(fig, "public_vs_private.png")
        dated = sorted(((_when(p["date"]), p) for p in subs if _when(p["date"])), key=lambda t: t[0])
        if dated:
            when = [t for t, _ in dated]
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.scatter(when, [p["public"] for _, p in dated], s=16, facecolors="none", edgecolors="tab:blue",
                       label="public")
            ax.scatter(when, [p["private"] for _, p in dated], s=16, color="tab:orange", label="private")
            running, cur = [], None
            for _, p in dated:
                cur = p["private"] if cur is None else (max if greater else min)(cur, p["private"])
                running.append(cur)
            ax.step(when, running, where="post", color="tab:orange", lw=1, alpha=0.6, label="best private so far")
            ax.set(xlabel="submitted", ylabel="score", title=f"{st.slug}: scores over time")
            ax.legend(fontsize=8)
            fig.autofmt_xdate()
            save(fig, "private_over_time.png")
    own = g["own"]
    if len(own) >= 2:
        fig, ax = plt.subplots(figsize=(5.5, 5))
        ax.scatter([p["cv"] for p in own], [p["private"] for p in own], s=18, alpha=0.7)
        ax.set(xlabel=f"{val} score", ylabel="private score", title=f"{st.slug}: {val} vs private")
        save(fig, "cv_vs_private.png")
    edges = g.get("edges") or []
    if len(edges) >= 2:  # the comparisons table: points to the upper right or lower left agreed with private
        fig, ax = plt.subplots(figsize=(5.5, 5))
        for name, group in (("kept", [p for p in edges if p["decision"] in ACCEPTED]),
                            ("discarded", [p for p in edges if p["decision"] == "discard"]),
                            ("other", [p for p in edges if p["decision"] not in (*ACCEPTED, "discard")])):
            if group:
                ax.scatter([p["cv"] for p in group], [p["private"] for p in group], s=22, alpha=0.8, label=name)
        ax.axhline(0, lw=1, color="grey")
        ax.axvline(0, lw=1, color="grey")
        ax.set(xlabel=f"{val} gain over the parent", ylabel="private gain over the parent",
               title=f"{st.slug}: {val} gain vs private gain (positive: better)")
        ax.legend(fontsize=8)
        save(fig, "cv_gain_vs_private_gain.png")
    return written, None


def main(led, a) -> None:
    """``kgkit ledger predictiveness [--top K] [--plot DIR]``."""
    st = S.load(led.root)
    if st is None:
        raise SystemExit("not inside a kaggle-grandmaster workspace (no .kaggle-gm/competition.json)")
    saved = saved_list(led.root)
    g = gather(led.records(), saved["scored"], st.holdout)
    g["edges"], g["edge_total"] = comparison_points(led.records(), D.load(led.root), st.holdout, st.greater_is_better)
    if not g["subs"] and not g["own"]:
        raise SystemExit("no submission has both a public and a private score on record: once the private leaderboard "
                         "is out, run `python -m kgkit ledger sync-lb` first")
    if not saved["scored"]:
        print("note: Kaggle's list is not saved (`python -m kgkit ledger sync-lb` saves it): every scored submission "
              "below is a ledger record, and submissions no record names are missing")
    top = max(2, int(a.top or 10))
    finals = finals_private(led.root, st, led.records(), saved)
    board = FN.load_board(led.root, st.slug)
    board = board if board and board.get("private") else None
    probes = FN.tuned_lines(st, led.records(), probes=True)  # untagged public-tuned blends blur the rows above
    print("\n".join(safety.clean(line) for line in report(st, g, finals, top, board) + probes))
    if a.plot:
        written, why = figures(a.plot, g, st)
        if why:
            print(f"\nfigures not written: {why}")
        else:
            print("\nwrote " + ", ".join(str(p) for p in written))
