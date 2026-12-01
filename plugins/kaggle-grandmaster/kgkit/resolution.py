"""Can this competition resolve gains below the 2-SE bar, and do they move ranks? (#165)

A fixed noise threshold throws away real gains where the leaderboard is crowded: in UAT the two stack steps that
carried most of the private gain were under 2 paired SE, with the gold cut-off 6 units away and 22 teams in between.
Elsewhere a sub-SE gain is noise the CV cannot resolve (a small gold set, a shift between train and test, a CV that
does not track the board). So the rule is measured per competition:

* **target**: ``target_rank`` (``kgkit config --set target_rank=N``), else the next medal cut-off above the best
  honest public score on the cached public board (``kgkit standing``), else the gold cut-off when already above it;
* **r**: how many ranks one paired SE moves near the target: the teams within +/-2 SE of the target's score, per
  SE (``n_close / 4``; the band is at least one unit of the scores Kaggle shows);
* **trust**: the CV resolves small gains only with no strong train/test shift (``adv_auc`` < 0.7, written by
  ``kgkit adv``), an evaluation set of at least 1,000 units, and CV that tracks the public board (Spearman >= 0.5
  over 8 or more honest records).

``mode`` is ``"ev"`` (small gains count: members and finals are kept by expected gain after the bias checks,
``kgkit.compare.member_verdict``) when the CV is trusted and r >= 1, else ``"threshold"`` (the 2-SE rule).
Standard library only: the session brief may read it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from . import evalset as E

FLOOR = 0.6            # the lowest P(gain > 0) bar for a member or final, until the user's calibration sets it
FLOOR_MIN_N = 10       # sub-SE keeps on record (pooled over competitions) before the record sets the floor
FLOOR_RANGE = (0.55, 0.977)
R_MIN = 1.0            # ranks one SE must move near the target for small gains to count
BAND_SE = 2.0          # the band around the target's score, in paired SE
ADV_AUC_MAX = 0.7      # train/test shift beyond which CV does not resolve small gains
MIN_UNITS = 1_000      # evaluation units (rows, groups) below which sub-SE gains are not resolved
RHO_MIN, RHO_N = 0.5, 8  # CV-public Spearman, over at least this many honest records


def _scores(board: dict) -> list[float]:
    return [float(s) for s in board.get("scores") or [] if isinstance(s, (int, float)) and not isinstance(s, bool)]


def target(board: dict, st, recs: list[dict]) -> dict | None:
    """The rank whose neighbourhood decides whether a small gain matters: ``{"rank", "score", "why"}``, or None."""
    from . import finals as FN
    from . import progress as PG

    scores = _scores(board)
    if not scores:
        return None
    want = getattr(st, "target_rank", None)
    if isinstance(want, int) and want > 0:
        rank = min(want, len(scores))
        return {"rank": rank, "score": scores[rank - 1], "why": "target_rank"}
    ours = PG.honest_public(recs, st)
    if ours is None:
        return None
    mine = FN.rank_if(board, ours["lb_public"], st.greater_is_better)
    if mine is None:
        return None
    cuts = FN.medal_cutoffs(len(scores))
    above = [(r, m) for m, r in cuts.items() if 0 < r < mine[0]]
    rank, medal = max(above) if above else (cuts["gold"], "gold")
    if rank <= 0:
        return None
    rank = min(rank, len(scores))
    return {"rank": rank, "score": scores[rank - 1], "why": f"the {medal} cut-off"}


def _ranks(x: list[float]) -> list[float]:
    order = sorted(range(len(x)), key=lambda i: x[i])
    out = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2
        i = j + 1
    return out


def spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3:
        return None
    rx, ry = _ranks(x), _ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sxx, syy = sum((a - mx) ** 2 for a in rx), sum((b - my) ** 2 for b in ry)
    return sxy / (sxx * syy) ** 0.5 if sxx > 0 and syy > 0 else None


def untrusted(st, noise: dict | None, recs: list[dict]) -> list[str]:
    """Why this competition's CV cannot resolve gains below the 2-SE bar (empty: it can)."""
    out = []
    adv = getattr(st, "adv_auc", None)
    if isinstance(adv, (int, float)) and adv >= ADV_AUC_MAX:
        out.append(f"adversarial AUC {adv:.2f} (>= {ADV_AUC_MAX}): train and test differ, so CV does not resolve "
                   "small gains")
    n = (noise or {}).get("n_units")
    if isinstance(n, (int, float)) and n < MIN_UNITS:
        out.append(f"small evaluation set ({int(n):,} {(noise or {}).get('unit') or 'units'} < {MIN_UNITS:,})")
    pairs = [(float(r["cv"]), float(r["lb_public"])) for r in recs
             if isinstance(r.get("cv"), (int, float)) and isinstance(r.get("lb_public"), (int, float))
             and E.own_score(r, bool(getattr(st, "holdout", False))) and not E.public_tuned(r) and not r.get("recheck")]
    if len(pairs) >= RHO_N:
        rho = spearman([p[0] for p in pairs], [p[1] for p in pairs])
        if rho is not None and rho < RHO_MIN:
            out.append(f"CV-public Spearman {rho:.2f} over {len(pairs)} records (< {RHO_MIN}): CV does not track the "
                       "board")
    return out


def check(root, st, recs: list[dict]) -> dict:
    """The resolution check: ``{"mode", "reason", "untrusted", "target", "se", "band", "n_close", "r"}``. Never
    raises."""
    res = {"mode": "threshold", "reason": "", "untrusted": [], "target": None, "se": None, "band": None,
           "n_close": None, "r": None}
    try:
        from . import finals as FN

        noise = E.recent_noise(root, E.current_key(root, st))
        res["untrusted"] = untrusted(st, noise, recs)
        board = FN.load_board(root, st.slug)
        if noise is None:
            res["reason"] = "no paired comparison measured yet"
        elif not board or not _scores(board):
            res["reason"] = "no public board cached (`kgkit standing` caches it)"
        elif board.get("private"):
            res["reason"] = "the cached board is the private one: the competition has ended"
        else:
            res["se"] = se = float(noise["se"])
            res["target"] = t = target(board, st, recs)
            if t is None:
                res["reason"] = "no honest public score to place on the board (`kgkit ledger lb`)"
            else:
                scores = _scores(board)
                res["band"] = band = max(BAND_SE * se, FN.score_unit(scores))
                eps = band * 1e-9
                res["n_close"] = n = sum(1 for s in scores if abs(s - t["score"]) <= band + eps)
                res["r"] = r = n * se / (2 * band)
                if r < R_MIN:
                    res["reason"] = (f"{n} team(s) within +/-{E.fmt_se(band)} of rank {t['rank']} ({t['why']}): a "
                                     f"gain of one SE moves {r:.1f} rank(s) there")
        if not res["reason"] and not res["untrusted"]:
            res["mode"] = "ev"
    except Exception as e:  # the check informs a decision; it must never break one
        res["reason"] = f"not checked ({type(e).__name__})"
    return res


def calibration_path() -> Path:
    return Path.home() / ".kaggle-gm" / "calibration.jsonl"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval of a share ``k`` of ``n``."""
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def calibration_floor(extra: dict | None = None) -> float:
    """The lowest P(gain > 0) bar a member or a final can get (``compare.p_star``), from the user's own record
    (``kgkit.calibration``): with ``FLOOR_MIN_N`` or more keeps below 2 SE pooled over competitions, 1 minus the lower
    bound of the share that held on private (a record of holding lowers the bar, one of failing raises it to the
    2-SE rule), else ``FLOOR``. ``extra``: a record not saved yet. Never raises."""
    n = held = 0
    try:
        p = calibration_path()
        lines = p.read_text(encoding="utf-8").splitlines() if p.is_file() else []
        recs = []
        for line in lines:
            try:
                recs.append(json.loads(line))
            except ValueError:
                continue
        if extra:
            recs = [r for r in recs if isinstance(r, dict) and r.get("slug") != extra.get("slug")] + [extra]
        for r in recs:
            b = (r.get("sub_se") or {}) if isinstance(r, dict) else {}
            if isinstance(b.get("n"), int) and isinstance(b.get("held"), int) and 0 <= b["held"] <= b["n"]:
                n, held = n + b["n"], held + b["held"]
    except Exception:
        return FLOOR
    if n < FLOOR_MIN_N:
        return FLOOR
    lo, _ = wilson(held, n)
    return min(FLOOR_RANGE[1], max(FLOOR_RANGE[0], 1 - lo))


def line(res: dict) -> str:
    t = res.get("target")
    if res["mode"] == "ev":
        return (f"Resolution: small gains count here: one paired SE (~{E.fmt_se(res['se'])}) moves ~{res['r']:.1f} "
                f"rank(s) near rank {t['rank']} ({t['why']}), with {res['n_close']} team(s) within "
                f"+/-{E.fmt_se(res['band'])}. Members and finals are kept by expected gain once the bias checks pass; "
                "directions keep the 2-SE bar.")
    why = "; ".join([*([res["reason"]] if res["reason"] else []), *res["untrusted"]])
    return f"Resolution: below what this competition can resolve: threshold mode (the 2-SE bar) - {why}."
