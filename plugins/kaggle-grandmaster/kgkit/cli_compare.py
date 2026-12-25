"""Paired comparisons behind `ledger compare`, `exp compare` and `exp finish`: the tests, the gates and the notes
they print."""
from __future__ import annotations

from pathlib import Path

from .cli_common import _col, _load_pred, _truth


def _bias_gate(led, ids: list[str], decision: str, a) -> None:
    """keep, baseline and --member of a stack or a member with bias flags (``kgkit.bias``) need --accept-bias: refuse
    the whole list, before anything is recorded (and before the audit gate, which would ask for an audit first)."""
    from . import bias as B
    from . import evalset as E

    if decision.lower() not in E.ACCEPTED or (getattr(a, "accept_bias", None) or "").strip():
        return
    recs = led.records()
    out = []
    for i in ids:
        rec = led.get(i)
        found = B.flags(rec, recs) if B.gated(rec, bool(getattr(a, "member", False))) else []
        if found:
            out.append(B.refusal(rec["id"], found, decision.lower()))
    if out:
        raise SystemExit("\n".join(out))


def _audit_gate(led, ids: list[str], decision: str, a) -> None:
    """keep, baseline and --member wait for the audit the edge checks ask for (`kgkit.edgecheck.gate`): refuse the
    whole list, before anything is recorded, when one of them must wait."""
    from . import edgecheck as EC

    notes, refused = [], []
    for i in ids:
        ok, lines = EC.gate(led.root, i, decision.lower(), member=bool(getattr(a, "member", False)),
                            unaudited=getattr(a, "unaudited", None))
        (notes if ok else refused).extend(lines)
    if refused:
        raise SystemExit("\n".join(refused))
    for line in notes:
        print(line)


def _mark_unaudited(led, ids: list[str], a) -> None:
    why = (getattr(a, "unaudited", None) or "").strip()
    if not why:
        return
    from . import dag as D

    g = D.load(led.root)
    for i in ids:
        if not g.coverage(i).covered:
            led.update(i, unaudited=why)


MIN_BLOCKS = 10  # fewer time blocks than this say too little to resample: their gains are printed one by one
TIME_NAMES = ("date", "datetime", "timestamp", "time", "ds", "date_time")


def _time_col(root, truth_spec: str) -> str | None:
    """The time column of the labels file: the one the vault was cut by, else a column with a date's name."""
    from . import vault as V
    from .cli_common import _csv_header
    from .evalset import split_spec

    header = _csv_header(Path(split_spec(truth_spec)[0]))
    known = (V.meta(root) or {}).get("time_col")
    return known if known in header else next((c for c in header if c.strip().lower() in TIME_NAMES), None)


def _time_groups(root, truth_spec: str, n: int):
    """``(block of each row, what they were cut by)`` for a time series without `eval_groups`: contiguous time blocks
    (``finalpick.time_blocks``), since neighbouring rows err together; the row order without a time column."""
    import numpy as np
    import pandas as pd

    from .cli_common import _read
    from .evalset import split_spec
    from .finalpick import time_blocks

    col = _time_col(root, truth_spec)
    if col:
        try:
            t = _read(split_spec(truth_spec)[0])[col]
            t = t if pd.api.types.is_numeric_dtype(t) else pd.to_datetime(t)
            if len(t) == n and t.notna().all():
                return time_blocks(t.to_numpy()), f"by {col}"
        except (ValueError, TypeError):
            pass  # not dates after all: the row order
    return time_blocks(np.arange(n)), "by row order: no date column"


def _as_scored(led, m, y, preds: list, folds=None) -> list:
    """The labels a label metric scored, from the raw outputs the ledger keeps (``[(ref, predictions), ...]``);
    SystemExit when decoding them does not give back a run's logged score."""
    from .thresholds import decode_as_scored

    out, how = [], []
    for ref, p in preds:
        try:
            cv = led.get(ref).get("cv")
        except KeyError:  # an artefact folder: no score to check against
            cv = None
        try:
            labels, h = decode_as_scored(m.name, y, p, cv, folds)
        except (ValueError, TypeError) as e:
            raise SystemExit(f"{ref}: {e}")
        out.append(labels)
        how += [h] if h else []
    if how:
        print(f"note: {m.name} scores labels: raw outputs decoded by {' and '.join(dict.fromkeys(how))}")
    return out


def _exact_scores(st) -> bool:
    """An optimisation scored on instances everybody has: its score has no sampling noise. With hidden instances (a
    code competition) the known ones are a sample of them."""
    return st is not None and st.task == "optimization" and not st.code_competition


def _direct_result(led, new_id: str, base_id: str, gain: float, a, counts=None, hint: bool = True,
                   backlog: int | None = None) -> dict:
    """`ledger compare` where nothing is resampled (`_exact_scores`): printed, and returned as `_ledger_compare` does."""
    from .compare import direct_verdict, format_comparison

    v = _bias_verdict(led, new_id, direct_verdict(gain, counts), getattr(a, "member", False))
    print(format_comparison(new_id, base_id, v))
    if hint:
        print(f"\n{_record_hint(led, new_id, base_id, v['decision'].lower(), backlog)}")
    return {**v, "new": new_id, "base": base_id, "se": None, "k": None, "folds_improved": None}


def _ledger_compare(led, a, hint: bool = True, backlog: int | None = None) -> dict | None:
    """`ledger compare`: print the paired comparison and return the verdict (``compare.verdict`` plus ``new``,
    ``base``, ``se``, ``k`` and ``folds_improved``), or None when the two were compared on their test files.
    ``hint``: end with the `exp finish` command that records it."""
    import numpy as np

    from . import metrics as M
    from . import state as S
    from .compare import compare_folds, describe, estimate, format_comparison, verdict
    from .evalset import fmt_se
    from .experiment import selection_note

    st = S.load()
    holdout = st is not None and st.holdout
    if len(a.args) > 1:
        base_ref = a.args[1]
    else:
        base = None
        if not Path(a.args[0]).is_dir() and not _is_file_ref(led, a.args[0]):
            try:
                base = _default_base(led, led.get(a.args[0]))
            except KeyError:
                pass  # a typo: reported below
        base = base or led.baseline()
        if base is None:
            raise SystemExit("the ledger is empty: nothing to compare against")
        base_ref = base["id"]
    refs = (a.args[0], base_ref)
    for ref in refs:
        if not Path(ref).is_dir() and not _is_file_ref(led, ref):
            led.get(ref)  # fail early on a typo
    _check_fidelity(led, refs)
    pair = _unit_records(led, refs)
    if pair is not None:  # both scored on unit tables: compared on them, whatever else they stored
        return _ledger_compare_units(led, a, *pair, hint=hint, backlog=backlog)
    if _exact_scores(st) and not a.truth and not any(Path(r).is_dir() or _is_file_ref(led, r) for r in refs):
        ra, rb = (led.get(r) for r in refs)
        if ra["id"] != rb["id"] and all(isinstance(r.get("cv"), (int, float)) for r in (ra, rb)):
            gain = (ra["cv"] - rb["cv"]) * (1 if st.greater_is_better else -1)
            return _direct_result(led, ra["id"], rb["id"], gain, a, hint=hint, backlog=backlog)
    if not any(Path(r).is_dir() for r in refs):
        why = _test_route(led, refs, holdout, bool(a.truth))
        if why:  # no predictions on the evaluation set for one of them: compare the files the LB scored
            return _ledger_compare_test(led, a, st, refs, why)
    if not any(Path(r).is_dir() or _is_file_ref(led, r) for r in refs):
        ha, hb = (led.eval_record_key(led.get(r)) for r in (a.args[0], base_ref))
        if led.get(a.args[0])["id"] == led.get(base_ref)["id"]:
            raise SystemExit(f"{base_ref} is both the new experiment and the baseline (no accepted baseline yet? "
                             "pass the baseline explicitly, or `ledger decide <id> baseline`)")
        if ha and hb and ha != hb:
            print("WARNING: the two experiments were scored on different holdout labels (eval_hash differs) - they "
                  "are not comparable" if holdout else
                  "WARNING: the two experiments used different fold splits - the per-fold pairing is not valid; "
                  "only the OOF bootstrap (with --truth) is meaningful")
        sel = selection_note(led.get(a.args[0]), led.get(base_ref))
        if sel:
            print(("WARNING: " if "scored fold" in sel else "note: ") + sel)
    if holdout and (a.folds or a.fold is not None):
        raise SystemExit("holdout+lb workspace: there are no folds; the holdout predictions are compared as a whole")
    truth_spec = a.truth
    if not truth_spec and st is not None and st.eval_truth:  # K-fold records without OOF: fold scores only
        if holdout or all(Path(r).is_dir() or led.get(r).get("oof_path") for r in (a.args[0], base_ref)):
            truth_spec = st.eval_truth
    if holdout and not truth_spec:
        raise SystemExit("holdout+lb: set the holdout labels (`kgkit config eval_truth=FILE:COL[,COL...]`) or pass "
                         "--truth; the stored holdout predictions are then compared paired")
    y = _truth(truth_spec) if truth_spec else None
    n = len(y) if y is not None else None
    metric_name = a.metric or (st.metric if st else None)
    gib = st.greater_is_better if st else True
    folds_res = boot = None
    if y is None:
        if Path(a.args[0]).is_dir() or Path(base_ref).is_dir():
            raise SystemExit("artifact folders have no stored fold scores: pass --truth FILE:COL --folds FILE:COL")
        ra, rb = led.get(a.args[0]), led.get(base_ref)
        if not (ra.get("fold_scores") and rb.get("fold_scores")) or len(ra["fold_scores"]) != len(rb["fold_scores"]):
            raise SystemExit("no comparable fold_scores in the ledger: pass --truth (and --folds) to compare OOFs")
        folds_res = compare_folds(ra["fold_scores"], rb["fold_scores"], gib)
        new_id, base_id = ra["id"], rb["id"]
    else:
        if not metric_name:
            raise SystemExit("--metric required (no competition state found)")
        m = M.get(metric_name)
        gib = m.greater_is_better
        pa, new_id = _load_pred(led, a.args[0], n)
        pb, base_id = _load_pred(led, base_ref, n)
        ok = ~np.isnan(pa.reshape(n, -1)).any(1) & ~np.isnan(pb.reshape(n, -1)).any(1)
        folds = _col(a.folds).to_numpy() if a.folds else None
        if m.kind == "label":
            pa, pb = _as_scored(led, m, y, [(a.args[0], pa), (base_ref, pb)], folds)
        if a.fold is not None:
            if folds is None:
                raise SystemExit("--fold needs --folds FILE:COL")
            ok &= folds == a.fold
        if folds is not None:
            ks = [k for k in sorted(set(folds[ok & (folds >= 0)].tolist()))]
            if len(ks) >= 2:
                fa = [m(y[ok & (folds == k)], pa[ok & (folds == k)]) for k in ks]
                fb = [m(y[ok & (folds == k)], pb[ok & (folds == k)]) for k in ks]
                folds_res = compare_folds(fa, fb, gib)
        groups_spec = a.groups or (st.eval_groups if st else "")
        groups = _col(groups_spec).to_numpy() if groups_spec else None
        blocks = by = None
        if groups is None and st is not None and st.task == "timeseries":
            groups, by = _time_groups(led.root, truth_spec, n)
            blocks = np.unique(groups[ok])
        rope = a.rope if a.rope is not None else (st.rope if st else None)
        if blocks is not None and len(blocks) < MIN_BLOCKS:
            print(f"note: {len(blocks)} time block(s) ({by}) are too few to resample: the gain of each")
            if len(blocks) > 1:
                per = compare_folds(*([m(y[ok & (groups == b)], p[ok & (groups == b)]) for b in blocks]
                                      for p in (pa, pb)), gib)
                print("  " + " ".join(f"{g:+.5g}" for g in per["per_fold"]))
                folds_res = folds_res or per
            if folds_res is None:
                raise SystemExit("one time block: nothing to pair")
        else:
            boot = estimate(y, pa, pb, m.name, method=_method(a), n_boot=a.boot, groups=groups, mask=ok, rope=rope)
            if by:
                boot["unit"] = f"time blocks ({by})"
            boot = _add_seed_noise(led, boot, a.args[0], base_ref)
    tries = getattr(a, "tries", None) or _tries(led, refs)
    v = _bias_verdict(led, new_id, verdict(folds_res, boot, tries=tries), getattr(a, "member", False))
    v = _member_verdict(led, new_id, v, (boot if boot is not None else folds_res)["se"], getattr(a, "member", False))
    print(format_comparison(new_id, base_id, v))
    lb = None
    if boot is None and (a.public_n or (st.public_lb_n if st else None)):
        try:  # fold scores say nothing about the LB: the files that were submitted do
            _ledger_compare_test(led, a, st, refs, "the fold scores carry no public-LB noise")
        except SystemExit as e:
            print(f"  public LB noise not estimated: {e}")
    if boot is not None:
        print(f"  {describe(boot)}")
        for c in boot["caveats"]:
            print(f"  note: {c}")
        public_n = a.public_n or (st.public_lb_n if st else None)
        if public_n:
            lb = estimate(y, pa, pb, m.name, method=_method(a), n_boot=a.boot, groups=groups, mask=ok, size=public_n)
            print(f"  public LB (n={public_n}): {describe(lb)}: LB gaps between these two under "
                  f"~{fmt_se(2 * lb['se'])} are noise (assumes the public rows look like the evaluation rows)")
    _log_comparison(led, new_id, base_id, folds_res, boot, lb, v["decision"], v["flags"], v["tries"], v["strength"],
                    extra=_member_fields(v))
    src = boot if boot is not None else folds_res
    res = {**v, "new": new_id, "base": base_id, "se": src["se"],
           "k": folds_res["k"] if folds_res is not None else None,
           "folds_improved": folds_res["folds_improved"] if folds_res is not None else None}
    if hint:
        print(f"\n{_record_hint(led, new_id, base_id, res['decision'].lower(), backlog)}")
    return res


def _check_fidelity(led, refs) -> None:
    """Refuse to compare runs made at different fidelity (a screen with a full run, two screens of other settings):
    the gap would measure the fidelity, not the change."""
    from . import evalset as E
    from . import screen as SC

    if any(Path(r).is_dir() or _is_file_ref(led, r) for r in refs):
        return
    ra, rb = (led.get(r) for r in refs)
    if E.fidelity_key(ra) != E.fidelity_key(rb):
        name = (ra.get("fidelity") or rb.get("fidelity") or {}).get("screen")
        base = rb if E.partial(ra) else ra
        how = (f"`kgkit screen control {base['id']} {name}` prints the command for the control" if name else
               "run the baseline's pipeline with the same KG_FIDELITY and KG_CONTROL_OF=<baseline>")
        raise SystemExit(f"{ra['id']} ({SC.describe(ra.get('fidelity'))}) and {rb['id']} "
                         f"({SC.describe(rb.get('fidelity'))}) were run at different fidelity: the gap would measure "
                         f"that, not the change. A screen is compared with its control, the baseline's pipeline at the "
                         f"same fidelity ({how}); a full run with a full run")


def _record_hint(led, new_id: str, base_id: str, decision: str, backlog: int | None = None) -> str:
    """The line after a verdict: the `exp finish` call that records it, or for a screen, what to do with it."""
    from . import evalset as E

    try:
        screen = E.partial(led.get(new_id))
    except KeyError:
        screen = False
    if decision == "blocked":
        return (f"blocked by bias flags: fix the flagged member (re-run it on the shared folds, early-stop on an inner "
                f"slice, drop it) and blend again, or keep it with the reason: "
                f"`kgkit exp finish {new_id} keep --accept-bias \"<why>\"`")
    if screen:
        return (f"screen {decision.upper()} against its control: a screen is never kept. Promote one that passed (run "
                "it at the next fidelity, up to the full run that is decided as usual: `kgkit sweep` does it); "
                f"record one that failed with `kgkit exp finish {new_id} discard \"<why>\"`")
    return f"record it: {_finish_command(led, new_id, base_id, decision, backlog)}"


def _unit_records(led, refs) -> tuple[dict, dict] | None:
    """The two ledger records of a comparison when both carry a unit table, else None."""
    if any(Path(r).is_dir() or _is_file_ref(led, r) for r in refs):
        return None
    ra, rb = (led.get(r) for r in refs)
    return (ra, rb) if ra.get("units") and rb.get("units") else None


def _ledger_compare_units(led, a, ra: dict, rb: dict, hint: bool = True, backlog: int | None = None) -> dict:
    """`ledger compare` of two records scored on unit tables (``kgkit.units``): the paired unit bootstrap (whole
    groups when the table has them), plus the per-fold pairing when both assign units to the same folds."""
    from . import state as S
    from . import units as U
    from .compare import compare_folds, describe, format_comparison, verdict
    from .experiment import selection_note

    if ra["id"] == rb["id"]:
        raise SystemExit(f"{rb['id']} is both the new experiment and the baseline (no accepted baseline yet? pass the "
                         "baseline explicitly, or `ledger decide <id> baseline`)")
    sel = selection_note(ra, rb)
    if sel:
        print(("WARNING: " if "scored fold" in sel else "note: ") + sel)
    st = S.load(led.root)
    ua, ub = led.load_units(ra["id"]), led.load_units(rb["id"])
    rope = a.rope if a.rope is not None else (st.rope if st else None)
    if _exact_scores(st):
        try:
            sa, sb = U.unit_scores(ua), U.unit_scores(U.check_pair(ua, ub))
        except ValueError as e:
            raise SystemExit(f"{ra['id']} vs {rb['id']}: {e}")
        d = (sa - sb) * (1 if ua.gib else -1)
        gain = (ua.score() - ub.score()) * (1 if ua.gib else -1)
        return _direct_result(led, ra["id"], rb["id"], gain, a, hint=hint, backlog=backlog,
                              counts=(int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum())))
    try:
        boot = U.compare(ua, ub, n_boot=a.boot, rope=rope)
        folds = U.paired_folds(ua, ub)
    except ValueError as e:
        raise SystemExit(f"{ra['id']} vs {rb['id']}: {e}")
    boot = _add_seed_noise(led, boot, ra["id"], rb["id"])
    folds_res = compare_folds(*folds, ua.gib) if folds else None
    tries = getattr(a, "tries", None) or _tries(led, (ra["id"], rb["id"]))
    v = _bias_verdict(led, ra["id"], verdict(folds_res, boot, tries=tries), getattr(a, "member", False))
    v = _member_verdict(led, ra["id"], v, boot["se"], getattr(a, "member", False))
    print(format_comparison(ra["id"], rb["id"], v))
    print(f"  {describe(boot)}; aggregate {ua.agg}" + "".join(f" {k}={x}" for k, x in ua.params.items()))
    for c in boot["caveats"]:
        print(f"  note: {c}")
    if a.public_n:
        print("  public LB noise not projected: a unit table holds no rows to project to the public LB's size")
    _log_comparison(led, ra["id"], rb["id"], folds_res, boot, None, v["decision"], v["flags"], v["tries"],
                    v["strength"], extra=_member_fields(v))
    res = {**v, "new": ra["id"], "base": rb["id"], "se": boot["se"],
           "k": folds_res["k"] if folds_res is not None else None,
           "folds_improved": folds_res["folds_improved"] if folds_res is not None else None}
    if hint:
        print(f"\n{_record_hint(led, ra['id'], rb['id'], res['decision'].lower(), backlog)}")
    return res


def _bias_verdict(led, new_ref: str, v: dict, member: bool = False) -> dict:
    """The verdict BLOCKED, whatever the gain, when the new record is a stack or a member and carries bias flags
    (``kgkit.bias``): bias is checked before size (#165)."""
    from . import bias as B

    try:
        rec = led.get(new_ref)
    except KeyError:  # an artefact folder or a file: no record to check
        return v
    found = B.flags(rec, led.records()) if B.gated(rec, member) else []
    if not found:
        return v
    return {**v, "decision": "BLOCKED", "blocked": B.labels(found),
            "reasons": [*v["reasons"], f"would be {v['decision']} by size, but bias comes first:",
                        *(f"  {f['code']} on {f['member']}: {f['why']}" for f in found)]}


def _member_verdict(led, new_ref: str, v: dict, se: float, member: bool = False) -> dict:
    """For a member or a final (a stack, or `--member`): the resolution line, then the member/final verdict
    (``compare.member_verdict``), which keeps by expected gain where small gains count. A direction is returned as
    it is."""
    import math

    from . import bias as B
    from . import evalset as E
    from . import resolution as RS
    from . import state as S
    from .compare import member_verdict, prior_tau2

    try:
        rec = led.get(new_ref)
    except KeyError:
        rec = None
    if not ((rec is not None and B.is_stack(rec)) or member) or not (isinstance(se, float) and math.isfinite(se)):
        return v
    st = S.load(led.root)
    res = RS.check(led.root, st, led.records()) if st is not None else {"mode": "threshold", "reason": "no workspace",
                                                                        "untrusted": []}
    print(RS.line(res))
    key = (led.eval_record_key(rec) if rec is not None else None) or led.eval_key()
    rows = [c for c in E.comparisons(led.root) if c.get("question") == "paired" and c.get("eval") == key]
    return member_verdict(v, v["gain"], se, prior_tau2(rows), res, RS.calibration_floor(), n_prior=len(rows))


def _member_fields(v: dict) -> dict:
    """What comparisons.jsonl keeps of a member/final verdict, for `exp finish` and the calibration (part 5)."""
    return {k: v[k] for k in ("kind", "mode", "p_gain", "p_star", "tau2", "blocked", "direction")
            if v.get(k) is not None}


def _tries(led, refs) -> int:
    """`Ledger.tries` of the new ref against the base ref; 1 when either is an artefact folder or a file."""
    if any(Path(r).is_dir() or _is_file_ref(led, r) for r in refs):
        return 1
    try:
        return led.tries(refs[0], led.get(refs[1])["id"])
    except KeyError:
        return 1


def _default_base(led, rec: dict) -> dict | None:
    """What a record is compared with when no baseline is named (``Ledger.base_for``): its nearest kept ancestor,
    else its parent; without a parent, its track's accepted baseline."""
    from .experiment import NoControl

    try:
        return led.base_for(rec)
    except NoControl as e:
        raise SystemExit(str(e))
    except KeyError:
        raise SystemExit(f"{rec['id']}'s parent {rec['parent']} is not in this ledger: name the baseline with "
                         "--parent <id>")


def _no_baseline_yet(led, rec: dict) -> str:
    """'no accepted baseline yet', naming the record's model line when it is not the main one."""
    from . import evalset as E

    track = led.track(rec)
    if track == E.ENSEMBLE:
        return "no accepted blend yet"
    return "no accepted baseline yet" if track == E.MAIN else f"no accepted baseline in track {track} yet"


def _check_track_arg(a) -> None:
    from . import evalset as E

    if getattr(a, "track", None):
        try:
            E.check_track(a.track)
        except ValueError as e:
            raise SystemExit(str(e))


def _finish_command(led, new_id: str, base_id: str, decision: str, backlog: int | None = None) -> str:
    """The `exp finish` call that records a decision on ``new_id`` compared with ``base_id`` (--parent only when
    `exp finish` would not pick that baseline itself)."""
    try:
        default = _default_base(led, led.get(new_id))
    except (KeyError, SystemExit):  # an artefact folder, or a parent this ledger does not have
        default = None
    parent = "" if default is not None and default["id"] == base_id else f" --parent {base_id}"
    kind = "" if _kind_known(led, new_id, backlog) else " --change-kind <kind>"
    return (f"kgkit exp finish {new_id} {decision} \"<why>\"{parent}{kind}"
            + (f" --backlog {backlog}" if backlog is not None else " [--backlog <n>]"))


def _kind_known(led, exp_id: str, backlog: int | None = None) -> bool:
    """Whether `exp finish` can tell what kind of change a run is without being told (`_settle_kind`)."""
    from .backlog import Backlog
    from .levers import kind_of

    try:
        if kind_of(led.get(exp_id)):
            return True
    except KeyError:
        return True  # an artefact folder: nothing to record a kind on
    return backlog is not None and any(i["id"] == backlog and i.get("kind") for i in Backlog(led.root).items())


def _is_file_ref(led, ref: str) -> bool:
    """A prediction file given in place of a ledger id (a ledger id or name wins when both exist)."""
    if not Path(ref).is_file():
        return False
    try:
        led.get(ref)
    except KeyError:
        return True
    return False


def _test_route(led, refs, holdout: bool, truth_given: bool) -> str:
    """Why two refs are compared on their test files instead of the evaluation set ('' when they are not): a file was
    given, or a record has no predictions on the evaluation set and the fold scores cannot stand in."""
    recs = [None if _is_file_ref(led, r) else led.get(r) for r in refs]
    if any(r is None for r in recs):
        return "a prediction file was given"
    key = "holdout_path" if holdout else "oof_path"
    lacking = [r["id"] for r in recs if not r.get(key)]
    if not lacking:
        return ""
    folds = [r.get("fold_scores") for r in recs]
    if not holdout and not truth_given and all(folds) and len(folds[0]) == len(folds[1]):
        return ""  # the fold-paired test applies
    what = "holdout" if holdout else "OOF"
    return f"{' and '.join(lacking)} {'has' if len(lacking) == 1 else 'have'} no {what} predictions on the evaluation set"


def _test_pred(led, ref: str, rec: dict | None):
    """(data, path) of the test predictions of a ledger record or of a file given as the ref: the record's
    `submission` (what the LB scored), else the newest file of its rows in submissions.jsonl, else `test_path`."""
    import numpy as np
    import pandas as pd

    from . import finals as FN
    from . import state as S

    def find(p):
        for c in (Path(p), led.root / p):
            if c.is_file():
                return c
        return None

    if rec is None:
        names = [ref]
    else:
        names = [rec.get("submission")] if rec.get("submission") else []
        names += FN.submission_files(led.records(), S.submission_records(led.root), rec["id"])
        names += [rec["test_path"]] if rec.get("test_path") else []
    for name in names:
        f = find(name)
        if f is not None:
            if f.suffix.lower() == ".npy":
                return np.load(f), str(name)
            if f.suffix.lower() in (".csv", ".gz", ".tsv"):
                return pd.read_csv(f, sep="\t" if f.suffix.lower() == ".tsv" else ","), str(name)
    rid = rec["id"] if rec else ref
    raise SystemExit(f"{rid} has no test predictions on file to compare: attach its submission file with "
                     f"`kgkit ledger lb {rid} <public_score> --sub FILE` (or `ledger add <name> lb-only --sub FILE`), "
                     "or pass the file path in place of the id")


def _align_test_pair(da, db, st, kind: str):
    """(pa, pb, note): the prediction arrays of two test files on the same rows. Two CSVs are matched on the id column
    (competition.json id_col, else the first column); with an .npy the row order is assumed to be the same."""
    import numpy as np
    import pandas as pd

    id_col = st.id_col if st else ""
    notes = ""
    if isinstance(da, pd.DataFrame) and isinstance(db, pd.DataFrame):
        idc = id_col if id_col and id_col in da.columns and id_col in db.columns else da.columns[0]
        if idc not in db.columns:
            raise SystemExit(f"the two files have no common id column ({idc!r} is missing from the second)")
        ia, ib = pd.Index(da[idc]), pd.Index(db[idc])
        if not (ia.is_unique and ib.is_unique):
            raise SystemExit(f"{idc} has duplicate values: cannot match the rows of the two files")
        if len(ia) != len(ib) or set(ia) != set(ib):
            raise SystemExit(f"the two files hold different rows: {len(ia)} and {len(ib)} {idc} values, "
                             f"{len(set(ia) ^ set(ib))} not in both")
        db = db.iloc[ib.get_indexer(ia)]
        ca, cb = [c for c in da.columns if c != idc], [c for c in db.columns if c != idc]
        if len(ca) != len(cb):
            raise SystemExit(f"the two files have {len(ca)} and {len(cb)} prediction columns")
        pa, pb = da[ca].to_numpy(), db[cb if set(ca) != set(cb) else ca].to_numpy()
    else:
        def arr(d):
            if isinstance(d, pd.DataFrame):
                return d[[c for c in d.columns if c != id_col]].to_numpy()
            return np.asarray(d)

        pa, pb = arr(da), arr(db)
        if len(pa) != len(pb):
            raise SystemExit(f"the two files have {len(pa)} and {len(pb)} rows")
        notes = "; an .npy file is assumed to hold its rows in the same order as the other file"
    if pa.dtype == object or pb.dtype == object:
        if kind != "label":
            raise SystemExit("the predictions are not numeric")
        classes, inv = np.unique(np.concatenate([pa.ravel(), pb.ravel()]).astype(str), return_inverse=True)
        pa, pb = inv[:pa.size].reshape(pa.shape), inv[pa.size:].reshape(pb.shape)
        notes += f"; labels encoded {', '.join(f'{c}={i}' for i, c in enumerate(classes))}"
    if pa.shape != pb.shape:
        raise SystemExit(f"the predictions have shapes {pa.shape} and {pb.shape}")
    if pa.ndim == 2 and pa.shape[1] == 1:
        pa, pb = pa[:, 0], pb[:, 0]
    return pa, pb, notes


def _label_reference(led, a, st, recs):
    """(y, p, id): labels and predictions of a record with predictions on the evaluation set, to calibrate the
    simulated test labels. `--ref`, else a record of the pair, else the accepted baseline; none when there is no
    such record or no labels."""
    key = "holdout_path" if (st is not None and st.holdout) else "oof_path"
    want = getattr(a, "ref", None)
    cands = [want] if want else [r["id"] for r in recs if r and r.get(key)]
    if not want:
        base = led.baseline(fallback=False)
        if base is not None and base.get(key):
            cands.append(base["id"])
    truth_spec = a.truth or (st.eval_truth if st else "")
    if not cands or not truth_spec:
        if want:
            raise SystemExit("--ref needs the evaluation labels: `kgkit config eval_truth=FILE:COL` or --truth")
        return None, None, None
    y = _truth(truth_spec)
    p, rid = _load_pred(led, cands[0], len(y))
    if len(p) != len(y):
        raise SystemExit(f"{rid} has {len(p)} predictions but {truth_spec} has {len(y)} rows")
    return y, p, rid


def _ledger_compare_test(led, a, st, refs, why: str) -> None:
    """`ledger compare` on the two files the leaderboard scored, for records with no predictions on the evaluation
    set (a blend with public files, a fork). Without labels the SD of the public-LB gap is an estimate from simulated
    labels (`compare.label_model`, `compare.simulated_gap`); it answers whether an LB gap is noise, not whether one
    model is better, so there is no decision to record."""
    import math

    from . import compare as C
    from . import metrics as M
    from .evalset import fmt_se

    metric_name = a.metric or (st.metric if st else None)
    if not metric_name:
        raise SystemExit("--metric required (no competition state found)")
    m = M.get(metric_name)
    recs = [None if _is_file_ref(led, r) else led.get(r) for r in refs]
    (da, fa), (db, fb) = (_test_pred(led, r, rec) for r, rec in zip(refs, recs))
    pa, pb, note = _align_test_pair(da, db, st, m.kind)
    print(f"public-LB noise from the two test files ({why}): {fa} vs {fb}, {len(pa)} rows{note}")
    sim = C.similarity(pa, pb, m.kind)
    if "disagree" in sim:
        print(f"  the files disagree on {100 * sim['disagree']:.2f}% of the rows")
    else:
        print(f"  Pearson {sim['pearson']:.4f}, Spearman {sim['spearman']:.4f}, SD of the rank difference "
              f"{sim['rank_diff_sd']:.4f} (ranks scaled to 0-1)")
    public_n = a.public_n or (st.public_lb_n if st else None)
    if not public_n:
        print("  pass --public-n <rows in the public LB> (or `kgkit config public_lb_n=...`) for the estimated noise "
              "of their LB gap")
        return
    y_ref, p_ref, ref_id = _label_reference(led, a, st, recs)
    draw, how = C.label_model(m.kind, pa, pb, y_ref, p_ref)
    if draw is None:
        hint = "" if ref_id else " (`--ref <id>` of a record with predictions on the evaluation set, with eval_truth set, calibrates it)"
        print(f"  no estimate of the LB noise: {how}{hint}")
        return
    res = C.simulated_gap(pa, pb, m.name, draw, public_n, n_sim=getattr(a, "boot", None))
    if not (math.isfinite(res["se_public"]) and res["se_public"] > 0):
        print("  no estimate of the LB noise: the simulated gaps could not be scored")
        return
    private = (f"; private ({res['n_rows'] - res['size']} rows): {fmt_se(res['se_private'])}, "
               f"public minus private: {fmt_se(res['se_shift'])}" if res["size"] else "")
    print(f"  ESTIMATED SD of the {m.name} gap between them on the public LB (n={public_n}): "
          f"{fmt_se(res['se_public'])}; LB gaps under ~{fmt_se(2 * res['se_public'])} are noise{private}")
    print(f"  {how}{f' ({ref_id})' if ref_id else ''}; {res['n_sim']} draws")
    gaps = [r.get("lb_public") if r else None for r in recs]
    if all(isinstance(g, (int, float)) for g in gaps):
        g = gaps[0] - gaps[1]
        print(f"  observed LB gap {g:+.5f} = {abs(g) / res['se_public']:.1f} x the estimated SD: "
              + ("within 2 SD, indistinguishable on the public LB" if abs(g) <= 2 * res["se_public"]
                 else "beyond 2 SD, more than public noise"))
    for c in res["caveats"]:
        print(f"  note: {c}")


def _method(a) -> str:
    """--method, where an explicit --boot asks for the bootstrap."""
    return "bootstrap" if a.method == "auto" and a.boot else a.method


def _add_seed_noise(led, res: dict, new_ref: str, base_ref: str) -> dict:
    """Training noise from re-runs on file (same pipeline, other seeds): added to the resampling SE, which only
    sees the rows. Without re-runs, a close call says so."""
    from .compare import n_seeds, seed_variance, with_seed_noise

    seed = seed_variance(led.records(), led.eval_record_key)
    recs = [led.get(r) if not Path(r).is_dir() else {} for r in (new_ref, base_ref)]
    if seed is not None:
        return with_seed_noise(res, seed, n_seeds(recs[0]), n_seeds(recs[1]))
    res["seed_noise"] = False  # said beside the probability it is missing from (`compare.verdict`)
    if not abs(res.get("z", 0)) >= 4:
        res["caveats"].append("seed noise not included: `kgkit ledger seed-noise` prints the one re-run (the "
                              "baseline with another seed) that measures it for every comparison")
    return res


def _seed_noise_line(led) -> str | None:
    """`kgkit status`: the seed noise every comparison adds, or that it is not measured yet."""
    from .compare import seed_variance
    from .evalset import fmt_se, own_score

    recs = led.records()
    if not any(own_score(r) for r in recs):
        return None
    sv = seed_variance(recs, led.eval_record_key)
    if sv is None:
        return ("seed noise: not measured, so close calls ignore training noise: `kgkit ledger seed-noise` prints the "
                "one re-run that measures it")
    return f"seed noise: SD {fmt_se(sv['sd'])} (df {sv['df']}), added to every paired comparison"


def _log_comparison(led, new_id: str, base_id: str, folds_res: dict | None, boot: dict | None, lb: dict | None,
                    decision: str, flags: list[str] | None = None, tries: int = 1,
                    strength: float | None = None, extra: dict | None = None) -> None:
    """Append the measured paired noise to .kaggle-gm/comparisons.jsonl: `status` and the session hook read it
    there instead of re-running a bootstrap (or guessing from the size of the evaluation set), and `exp finish`
    reads the verdict back (``k``, ``folds_improved``, ``flags``) instead of comparing the pair again."""
    import hashlib
    import math

    from . import evalset as EV

    src = boot if boot is not None else folds_res
    if src is None or not (isinstance(src.get("se"), float) and math.isfinite(src["se"]) and src["se"] > 0):
        return
    try:
        new_rec = led.get(new_id)
        key = led.eval_record_key(new_rec)
    except KeyError:  # an artefact folder
        new_rec, key = {}, None
    key = key or led.eval_key()
    if EV.partial(new_rec):  # a screen's noise is a subset's: kept apart from the noise `status` reports
        key = f"{key}|fidelity:{hashlib.sha1(EV.fidelity_key(new_rec).encode()).hexdigest()[:12]}"
    entry = {"new": new_id, "base": base_id, "eval": key, "question": "paired",
             "gain": src["gain"], "se": src["se"], "decision": decision,
             "method": boot["method"] if boot is not None else "fold-paired t",
             "unit": boot["unit"] if boot is not None else "folds",
             "n_units": boot["n_units"] if boot is not None else folds_res["k"]}
    if folds_res is not None:
        entry.update(k=folds_res["k"], folds_improved=folds_res["folds_improved"])
    if flags:
        entry["flags"] = list(flags)
    entry["tries"] = int(tries or 1)
    if isinstance(strength, float) and math.isfinite(strength):
        entry["strength"] = strength
    if lb is not None:
        entry.update(public_n=lb["size"], se_public=lb["se"])
    entry.update(extra or {})
    EV.log_comparison(led.root, entry)


def _decide_baseline_note(led, done: list[dict], before: dict[str, dict]) -> None:
    """After `ledger decide` / `exp finish`: the accepted baseline of each model line that changed (``before``: the
    heads, ``Ledger.heads``, before the decisions), and a warning when a record decided keep/baseline does not
    become its line's."""
    from . import evalset as E
    from .experiment import fmt_cv

    after = led.heads()

    def label(t):
        return "accepted baseline" if t == E.MAIN else f"accepted baseline of track {t}"

    changed = False
    for t in [*before, *(t for t in after if t not in before)]:
        b, n = before.get(t), after.get(t)
        if n is not None and (b is None or n["id"] != b["id"]):
            print(f"{label(t)} is now {n['id']} (CV {fmt_cv(n)})")
            changed = True
        elif n is None and b is not None:
            print(f"no {label(t)} left: " + ("`ledger baseline` falls back to the highest CV; " if not after else "")
                  + "decide one (`ledger decide <id> baseline" + ("" if t == E.MAIN else f" --track {t}") + "`)")
            changed = True
    last = done[-1] if done else None
    if last is None or last["decision"] not in E.ACCEPTED:
        return
    t = led.track(last)
    if not changed and after.get(t) is not None:
        print(f"{label(t)} stays {after[t]['id']} (CV {fmt_cv(after[t])})")
    if not last.get("member") and (after.get(t) is None or after[t]["id"] != last["id"]):
        why = (": it is a re-check on re-drawn folds (recheck), not comparable with the frozen folds"
               if last.get("recheck") else "")
        print(f"warning: {last['id']} is {last['decision']} but is not the {label(t)}{why}")


def _member_note(led, members: list[dict]) -> None:
    """After keeping records with --member: their worth is what they add to the blend, tested paired."""
    if members:
        print(f"note: a member is worth what it adds to the ensemble: blend it, "
              f"`{_blend_command(led, [m['id'] for m in members])}`; the blend is compared paired with the best "
              "accepted blend, and `kgkit exp finish <blend> keep` keeps it")


def _blend_command(led, ids: list[str]) -> str:
    """The `kgkit blend` call over the model lines' accepted baselines, the ensemble's members and ``ids``, with this
    workspace's labels and folds when they are known."""
    from . import evalset as E
    from . import state as S

    recs = led.records()
    heads = E.track_heads(recs)
    pool = [h["id"] for t, h in heads.items() if t != E.ENSEMBLE]
    if E.ENSEMBLE in heads:
        pool += E.resolve_members(heads[E.ENSEMBLE], recs)
    return "kgkit blend --exp " + " ".join(dict.fromkeys([*pool, *ids])) + _blend_args(led, S.load(led.root))


def _blend_args(led, st) -> str:
    truth = st.eval_truth if st is not None and st.eval_truth else "FILE:COL"
    folds = "data/folds.csv:fold" if (Path(led.root) / "data" / "folds.csv").is_file() else "FILE:COL"
    return f" --truth {truth} --folds {folds}"
