"""`kgkit` commands for the finals: final and standing."""
from __future__ import annotations

import json
from pathlib import Path

from .cli_common import _col, _default_truth, _truth
from .cli_compare import _time_col


def _import_scored(root, slug: str, rows: list[dict]) -> int:
    """Add scored submissions that Kaggle lists (``kgkit.kaggle_submissions`` rows) and the local log misses."""
    from . import adopt as A

    recs = A.parse_submissions(json.dumps([{"date": r.get("date"), "description": r.get("description"),
                                            "fileName": r.get("file"), "status": "complete",
                                            "publicScore": r.get("public_score"),
                                            "privateScore": r.get("private_score")} for r in rows]), slug)
    added = A.import_submissions(root, recs)[0]
    if added:
        print(f"added {added} scored submission(s) from Kaggle's list that the local log was missing")
    return added


def _final_pick(root, st, a) -> None:
    """`kgkit final pick [ID ...]`: the set of finals with the highest expected best private score, from a
    simulation of the private leaderboard on the evaluation rows (``kgkit.finalpick``). Never selects on Kaggle."""
    import numpy as np

    from . import finalpick as FP
    from . import finals as FN
    from . import metrics as M
    from . import vault as V
    from .evalset import split_spec
    from .experiment import Ledger

    if st.task in FP.SKIP_TASKS:
        print(f"kgkit final pick does not apply to a {st.task} competition: {FP.SKIP_TASKS[st.task]}.")
        return
    try:
        m = M.get(st.metric)
    except KeyError:
        raise SystemExit(f"the competition metric {st.metric!r} is not in kgkit's metric registry: the simulation "
                         "scores every candidate with the exact metric, so register it first (`kgkit.metrics`). A "
                         "metric that cannot run offline (an LLM judge) cannot be simulated.")
    led = Ledger(root)
    try:
        ids = [led.get(r)["id"] for r in a.ids] if a.ids else None
    except KeyError as e:
        raise SystemExit(str(e.args[0]))
    cands, excluded = FP.pool(st, led.records(), V.gate(V.meta(root)), led.eval_key(), ids)
    truth = _default_truth(root, st)
    if not truth:
        raise SystemExit("needs the evaluation labels: `kgkit config eval_truth=FILE:COL[,COL...]`")
    y = _truth(truth)
    preds = {}
    for r in cands:
        p = led.load_eval_pred(r["id"])
        why = (f"{len(p)} predictions for {len(y)} labels" if len(p) != len(y) else
               FP.metric_problem(m, np.asarray(p)))
        if why:
            excluded.append((r["id"], why))
        else:
            preds[r["id"]] = p
    if not preds:
        found = "; ".join(f"{i}: {w}" for i, w in excluded) or "no accepted baseline or honest candidate yet"
        raise SystemExit(f"no candidate to simulate ({found})")
    mask, dropped = FP.shared_rows(preds)
    for i in dropped:
        excluded.append((i, "predictions on a subset of the rows: name the others to compare on those rows"))
        preds.pop(i)
    y = y[mask]
    preds = {i: np.asarray(p)[mask] for i, p in preds.items()}
    groups, groups_note = None, ""
    if st.eval_groups:
        groups = _col(st.eval_groups).to_numpy()
        if len(groups) != len(mask):
            raise SystemExit(f"eval_groups has {len(groups)} rows, the labels {len(mask)}")
        groups = groups[mask]
        groups_note = f"resampled in whole groups ({st.eval_groups})"
    elif st.task == "timeseries":
        time_col = a.time_col or _time_col(root, truth)
        order = np.arange(len(mask))
        if time_col:
            import pandas as pd

            t = _col(f"{split_spec(truth)[0]}:{time_col}")
            order = (t if pd.api.types.is_numeric_dtype(t) else pd.to_datetime(t)).to_numpy()
        groups = FP.time_blocks(order[mask])
        groups_note = (f"resampled in {len(set(groups.tolist()))} contiguous time blocks (by "
                       f"{time_col or 'row order: pass --time-col'}); the private LB is usually a later period, a "
                       "shift this cannot see")
    if a.size:
        size, others, note = a.size, [], f"private LB of {a.size:,} rows (--size)"
    else:
        n_test = None
        for r in cands:
            if r.get("test_path"):
                try:
                    n_test = int(np.load(Path(root) / r["test_path"], mmap_mode="r").shape[0])
                    break
                except (OSError, ValueError):
                    continue
        size, others, note = FP.private_sizes(n_test, st.public_lb_n, len(y), st.code_competition)
    k = FN._picks(st)
    try:
        sim = FP.simulate(y, preds, m.name, groups=groups, size=size, n_draws=a.draws, seed=a.seed)
        alts = {s: FP.rank_sets(FP.simulate(y, preds, m.name, groups=groups, size=s, n_draws=a.draws, seed=a.seed),
                                k, m.greater_is_better) for s in others}
    except ValueError as e:
        raise SystemExit(f"could not simulate: {e}")
    ranked = FP.rank_sets(sim, k, m.greater_is_better)
    recs = {r["id"]: r for r in cands}
    if len(preds) <= k:
        note += f"; {len(preds)} candidate(s) for {k} finals: the set is all of them"
    print("\n".join(FP.lines(sim, ranked, recs, note=note, others=alts, top_n=a.top, excluded=excluded,
                            groups_note=groups_note)))
    warnings = FP.family_warnings(cands, led.records(), st.holdout, m.greater_is_better)
    if warnings:
        print("\n" + "\n".join(warnings))
    path = FP.save(root, st, ranked, sim, size)
    print(f"\nsaved to {path.relative_to(root).as_posix()}: after the deadline `kgkit final` shows how this set "
          "would have ranked")


def cmd_final(a):
    """Ask Kaggle which submissions are selected as finals; with none selected, which ones its auto-selection would
    take, and whether any is a public-lb-fitted file. Records the selection in ``final_picks`` and stamps
    ``final_picks_confirmed``: only this read of Kaggle silences the auto-selection warning. After the deadline, the
    outcome instead (``finals.outcome``): private scores of the finals or of the pool Kaggle picked from, the team's
    rank and the best private score of any submission."""
    import datetime as dt

    from . import finals as FN
    from . import state as S
    from .experiment import Ledger

    root = S.find_root()
    st = S.load()
    if st is None or root is None:
        raise SystemExit("not inside a kaggle-grandmaster workspace (no .kaggle-gm/competition.json)")
    from . import vault as V

    if getattr(a, "accept_unvaulted", None):
        rid = Ledger(root).get(a.accept_unvaulted)["id"]
        V.accept_unvaulted(root, rid, a.why or "")
        print(f"recorded: {rid} may be a final pick without a vault pass ({a.why.strip()}); written to "
              "reports/final-selection.md")
        return
    if getattr(a, "action", None) == "pick":
        return _final_pick(root, st, a)
    recs = Ledger(root).records()
    after = FN.past_deadline(st)
    if after:
        print("The deadline has passed: reading the submissions and the whole leaderboard (up to a few minutes)...")
    data, error = FN.live(st.slug, leaderboard=after)
    if data is not None:
        _import_scored(root, st.slug, data["scored"])
    ended = data is not None and (after or FN.revealed(data))
    if ended:
        text, picks = FN.outcome(st, recs, data, FN.load_pick(root, st.slug))
        FN.save_standing(root, st, recs, data)  # for the session brief after the deadline
        FN.save_board(root, st.slug, data, by="final")
    elif after:
        text, picks = [f"The deadline has passed, but Kaggle could not be asked for the outcome ({error})."], None
    else:
        text, picks = FN.report(st, recs, data, error, local=FN.lines(root, st, recs))
        text += FN.tuned_lines(st, recs, probes=True)
    print("\n".join(text))
    if picks:
        if st.final_picks and st.final_picks != picks and not st.final_picks_confirmed:
            print(f"replaced the intended picks {', '.join(st.final_picks)} with Kaggle's selection")
        st.final_picks = picks
        st.final_picks_confirmed = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        st.save(root)
        print(f"recorded final_picks = {', '.join(picks)} (confirmed on Kaggle)")
    elif data is not None and st.final_picks:  # Kaggle answered: nothing is selected, so nothing is confirmed
        st.final_picks_confirmed = ""
        st.save(root)
        print(f"intended picks {', '.join(st.final_picks)} were not selected on Kaggle" if ended else
              f"intended picks {', '.join(st.final_picks)} are not selected on Kaggle yet")
    if not (ended or after):
        blocked = FN.blocked_line(FN.selection(S.load(root), recs, (), V.gate(V.meta(root))))
        if blocked:
            print(blocked)
    print()
    if ended or after:
        print("next: `kgkit ledger sync-lb` attaches the public and private scores to the ledger, then "
              "`kgkit ledger predictiveness` measures which signal predicted the private leaderboard")
        return
    print("\n".join(FN.steps(st)))


def cmd_standing(a):
    """Where the team stands on the leaderboard Kaggle shows (the private one once revealed), read whole through the
    SDK: ``kaggle competitions leaderboard --download`` returns the public one even after the end, and ``--show``
    pages 200 teams at a time. Rank, team count, score, the medal cut-offs with the score at each, and how many teams
    share the team's shown score (and whether a cut-off falls inside that tie). In the competition's own workspace,
    cached in ``.kaggle-gm/standing.json`` for the session brief."""
    from . import finals as FN
    from . import state as S
    from .experiment import Ledger

    root, st = S.find_root(), S.load()
    slug = a.competition or (st.slug if st else None)
    if not slug:
        raise SystemExit("--competition required (no competition state found)")
    print(f"Reading the whole leaderboard of {slug} (up to a few minutes)...")
    data, error = FN.live(slug, leaderboard=True)
    if data is None:
        raise SystemExit(f"could not read the leaderboard of {slug}: {error}")
    print("\n".join(FN.standing_lines(data)))
    if root is not None and st is not None and st.slug == slug and FN.save_standing(
            root, st, Ledger(root).records(), data, by="standing"):
        FN.save_board(root, slug, data)
        print("cached in .kaggle-gm/standing.json (the session brief repeats it after the deadline) and the scores in "
              ".kaggle-gm/cache/leaderboard.json (the crowd check in the brief and `kgkit status` reads them)")
