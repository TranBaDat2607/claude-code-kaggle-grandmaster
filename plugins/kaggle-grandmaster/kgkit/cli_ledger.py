"""`kgkit ledger`: the experiment ledger's subcommands."""
from __future__ import annotations

import contextlib
import json
from pathlib import Path

from . import dag as _dag
from .cli_common import _col, _load_pred, _preds, _truth
from .cli_compare import (
    _as_scored, _audit_gate, _bias_gate, _blend_args, _check_track_arg, _decide_baseline_note, _default_base,
    _ledger_compare, _mark_unaudited, _member_note, _method, _no_baseline_yet, _time_groups,
)


def _cv_arg(v: str) -> float | None:
    """A CV value, or none / lb-only / - for a record that cannot be cross-validated."""
    if v.lower() in ("none", "lb-only", "-", "na", "n/a"):
        return None
    try:
        return float(v)
    except ValueError:
        raise SystemExit(f"CV must be a number or 'lb-only', got {v!r}")


def _add_notes(a) -> str:
    """`ledger add` notes: the words after the CV, then --notes."""
    return " ".join([*a.args[2:], *([a.notes] if a.notes else [])])


def _fitted_note(r: dict) -> str:
    """What the ``public-lb-fitted`` tag does, appended to the commands that log or tag a record."""
    from . import evalset as E

    if not E.lb_fitted(r):
        return ""
    return (" (public-LB fitted: display only, never a final pick. Kept out of best CV, the baseline and the CV-LB "
            "correlation; `kgkit status` warns while Kaggle's auto-selection would take it)")


def _change_arg(a) -> dict | None:
    """`--change` / `--change-kind` as the record's change (None when neither is given: KG_CHANGE then applies)."""
    if not (getattr(a, "change", None) or getattr(a, "change_kind", None)):
        return None
    return {"summary": a.change, "kind": a.change_kind}


def cmd_ledger(a):
    from . import evalset as E
    from .experiment import Ledger, fmt_cv

    led = Ledger()
    _check_track_arg(a)
    if a.action == "list":
        print(led.table(a.n))
    elif a.action == "best":
        print(led.table(a.n, sort="cv"))
    elif a.action == "show":
        print(json.dumps(led.get(a.args[0]), indent=2))
    elif a.action == "lb":
        priv = float(a.args[2]) if len(a.args) > 2 else None
        r = led.attach_lb(a.args[0], float(a.args[1]), priv, submission=a.sub)
        print(f"{r['id']}: CV {fmt_cv(r)} -> public LB {r['lb_public']}"
              + (f", private {r['lb_private']}" if r.get("lb_private") is not None else "") + _fitted_note(r))
        agreement = led.cv_lb_summary()
        if agreement:
            print(agreement)
    elif a.action == "sync-lb":
        _ledger_sync_lb(led, a)
    elif a.action == "predictiveness":
        from . import predictiveness as P

        P.main(led, a)
    elif a.action == "add":
        extra = {"variant": a.variant} if a.variant else {}
        extra.update(_from_arg(a))
        if _change_arg(a):
            extra["change"] = _change_arg(a)
        extra.update(_vault_pred_arg(a))
        if a.sub:
            extra["submission"] = a.sub
        if a.track:
            extra["track"] = a.track
        if getattr(a, "curves", None):
            extra["curves"] = a.curves
        if a.units:
            r = _ledger_add_units(led, a, extra)
            _auto_compare(led, a, r)
            return
        if a.pred:
            r = _ledger_add_preds(led, a, extra)
            _auto_compare(led, a, r)
            return
        if a.args[1].lower() == "auto":
            raise SystemExit("'auto' recomputes the score from predictions: pass --pred FILE:COLS (or preds.npy)")
        r = led.log(a.args[0], _cv_arg(a.args[1]), notes=_add_notes(a), parent=a.parent, tags=a.tag or (),
                    **extra)
        note = ""
        if r["cv"] is None:
            note = (f" (LB-only: attach its score with `ledger lb {r['id']} <score>`; it stays out of the CV-LB "
                    "correlation)")
        elif "lb-blend" in r["tags"]:
            note = (" (lb-blend on a fixed holdout: the blend's holdout score is its own and counts)" if led._holdout()
                    else " (lb-blend: this CV is not the blend's own; kept out of best CV and the CV-LB correlation)")
        print(f"logged {r['id']}{note}{_fitted_note(r)}")
    elif a.action == "compare":
        _ledger_compare(led, a)
    elif a.action == "noise":
        _ledger_noise(led, a)
    elif a.action == "seed-noise":
        _ledger_seed_noise(led, a)
    elif a.action == "tag":
        r = led.tag(a.args[0], *a.args[1:], remove=a.remove)
        print(f"{r['id']}: tags {', '.join(r['tags']) or '(none)'}" + _fitted_note(r))
    elif a.action == "decide":
        try:
            ids = led.ids(a.args[0])
            _bias_gate(led, ids, a.args[1], a)
            _audit_gate(led, ids, a.args[1], a)
            before = led.heads()
            done = [led.decide(i, a.args[1], " ".join(a.args[2:]), parent=a.parent, member=a.member, track=a.track,
                               accept_bias=a.accept_bias) for i in ids]
            _mark_unaudited(led, ids, a)
        except KeyError as e:
            raise SystemExit(str(e.args[0]) if e.args else str(e))
        except ValueError as e:
            raise SystemExit(str(e))
        for r in done:
            print(f"{r['id']}: {r['decision']}" + (" (member)" if r.get("member") else "")
                  + (f" (vs {r['parent']})" if r.get("parent") else ""))
        from .textcap import long_note

        warn = long_note(" ".join(a.args[2:]), "decision note")
        if warn:
            print(warn)
        _decide_baseline_note(led, done, before)
        _member_note(led, [r for r in done if r.get("member")])
    elif a.action == "phase":
        _ledger_phase(led, a)
    elif a.action == "card":
        _ledger_card(led, a)
    elif a.action == "headline":
        from .search import exp_headline
        from .textcap import HEADLINE_CHARS

        text = " ".join(" ".join(a.args[1:]).split())
        if len(text) > HEADLINE_CHARS:
            raise SystemExit(f"a headline is one line of at most {HEADLINE_CHARS} characters (this is {len(text)})")
        try:
            r = led.update(led.get(a.args[0])["id"], headline=text or None)
        except KeyError as e:
            raise SystemExit(str(e.args[0]) if e.args else str(e))
        print(f"{r['id']}: {exp_headline(r)}")
    elif a.action == "calibration":
        from . import calibration as CA

        CA.main(led, a)
    elif a.action == "journey":
        from . import journey as J

        J.main(led, a)
    elif a.action == "baseline":
        if a.track:
            r = led.baseline(track=a.track)
            if r is None:
                raise SystemExit(f"no accepted baseline in track {a.track} yet (lines with one: "
                                 f"{', '.join(led.heads()) or 'none'})")
            print(f"{r['id']}  CV {fmt_cv(r)}  [{r.get('decision')}, track {a.track}]")
            return
        r = led.baseline()
        if r is None:
            print("(ledger is empty)")
        else:
            src = r.get("decision") if E.accepted(r) else "highest CV - nothing accepted yet"
            print(f"{r['id']}  CV {fmt_cv(r)}  [{src}]")
            others = [(t, h) for t, h in led.heads().items() if h["id"] != r["id"]]
            if others:
                print("other model lines (a record is compared with its nearest kept ancestor, else its own track's):")
                for t, h in others:
                    print(f"  {t}: {h['id']}  CV {fmt_cv(h)}")
    elif a.action == "levers":
        _ledger_levers(led, a)
    elif a.action == "tracks":
        _ledger_tracks(led)
    elif a.action == "change":
        rec = led.get(a.args[0])
        cur = rec.get("change") or {}
        summary = " ".join(a.args[1:]).strip() or cur.get("summary")
        change = _dag.check_change({"summary": summary, "kind": a.change_kind or cur.get("kind")})
        if change is None:
            raise SystemExit("say what changed: `kgkit ledger change <id> --change-kind <kind> <what, in words>`")
        r = led.update(rec["id"], change=change)
        print(f"{r['id']}: {change['kind'] or 'kind not given'} - {change['summary'] or '(no summary)'}")
    elif a.action == "dag":
        from . import dag as D

        g = D.load(led.root)
        ref = g.resolve(a.args[0]) if a.args else None
        print(D.mermaid(g, ref) if a.mermaid else D.render(g, ref))
    elif a.action == "lineage":
        chain = led.lineage(a.args[0] if a.args else led.baseline()["id"])
        prev = None
        for r in chain:
            d = E.fmt_gain(r["cv"] - prev) if prev is not None and r.get("cv") is not None else "root"
            print(f"{r['id']:40s} CV {fmt_cv(r)} ({d})  {r.get('decision') or '-':12s} "
                  f"{(r.get('decision_note') or r.get('notes') or '')[:60]}")
            prev = r.get("cv")
        if len(chain) > 2:
            print("\nreverse ablation: re-test removing each marginal KEEP above from the current baseline; "
                  "small gains decided on the same folds can be noise that compounded.")
    elif a.action == "members":
        _ledger_members(led, a)
    elif a.action == "import":
        import numpy as np

        def arr(spec):
            return np.load(spec) if spec.endswith(".npy") else _col(spec).to_numpy()

        prov = _from_arg(a, a.source)
        if prov and a.source == "external":  # --from dataset:<ref> tags the record with its kind
            a.source = prov["provenance"]["kind"]
        y = _truth(a.truth) if a.truth else None
        folds = _col(a.folds).to_numpy() if a.folds else None
        r = led.import_preds(a.args[0], arr(a.args[1]), arr(a.test) if a.test else None, y_true=y, folds=folds,
                             cv=a.cv, notes=a.notes or "", source=a.source, tags=a.tag or (),
                             **({"track": a.track} if a.track else {}), **prov)
        print(f"logged {r['id']}: CV {r['cv']:.5f}" + (f" +/- {E.fmt_se(r['cv_std'])}" if r.get("cv_std") else "")
              + f" [{a.source}]")


def _from_arg(a, default_kind: str | None = None) -> dict:
    """``--from [KIND:]REF`` as the record's ``provenance`` field (``kgkit.provenance``), or nothing."""
    if not getattr(a, "from_", None):
        return {}
    from . import provenance as P

    try:
        return {"provenance": P.parse(a.from_, default_kind)}
    except ValueError as e:
        raise SystemExit(f"--from {a.from_!r}: {e}") from None


def _ledger_members(led, a) -> None:
    """`ledger members <id> [--set NAME=KIND[:REF] ...] [--json]`: the leaves of a blend or a stack with whose work
    each is (kgkit.provenance); --set records the answers first."""
    from . import provenance as P

    rec = led.get(a.args[0])
    if a.set:
        try:
            done = P.set_answers(led, rec["id"], a.set)
        except ValueError as e:
            raise SystemExit(str(e)) from None
        if not a.json:
            print("recorded: " + "; ".join(done) + "\n")
        rec = led.get(rec["id"])
    rep = P.report(rec, led.records(), led.root)
    print(json.dumps(rep, indent=1) if a.json else P.format_report(rep))


def _ledger_phase(led, a) -> None:
    """`ledger phase [<name>] [--records IDS]`: name the phase new records belong to, put existing records in one, or
    list the phases the ledger has."""
    from . import state as S

    st = S.load(led.root)
    if st is None:
        raise SystemExit("not inside a kaggle-grandmaster workspace (no .kaggle-gm/competition.json)")
    name = " ".join(a.args).strip()
    if a.records:
        if not name:
            raise SystemExit('--records needs the phase: `kgkit ledger phase "<name>" --records 12..20`')
        try:
            ids = led.ids(a.records)
        except KeyError as e:
            raise SystemExit(str(e.args[0]) if e.args else str(e))
        def in_current() -> int:
            return sum(1 for r in led.records() if st.phase and r.get("phase") == st.phase)

        had = in_current()
        n = led.set_phase(ids, name)
        print(f"put {n} record(s) in phase {name!r}: " + (", ".join(ids) if len(ids) <= 6 else f"{ids[0]} .. {ids[-1]}"))
        if had and not in_current():  # the current phase was emptied: the next record would revive it (UAT #164)
            emptied, recs = st.phase, led.records()
            st.phase = (recs[-1].get("phase") or "") if recs else ""
            st.save(led.root)
            print(f"current phase {emptied!r} has no records left: "
                  + (f"now {st.phase!r}, the newest record's, which records logged from now on carry"
                     if st.phase else 'no current phase now: `kgkit ledger phase "<name>"` names the next one'))
        return
    if name:
        before = st.phase
        lesson = getattr(a, "lesson", None)
        if lesson:
            if not before or before == name:
                raise SystemExit("--lesson is the lesson of the phase being closed, and there is none: "
                                 "`kgkit ledger card <phase> --lesson \"...\"` sets one for any phase")
            _set_lesson(led.root, before, lesson)
        st.phase = name
        st.save(led.root)
        print(f"phase is now {name!r}" + (f" (was {before!r})" if before and before != name else "")
              + ": every record logged from now on carries it")
        if before and before != name:
            from . import phasecard as PC

            c = PC.find(led.root, before)
            if c is not None:
                print("closed phase:\n  " + "\n  ".join(PC.lines(c)))
                if not c["lesson"]:
                    print(f'its lesson, in one sentence: `kgkit ledger card P{c["number"]} --lesson "<...>"`')
        return
    phases = led.phases()
    if not phases:
        print("(ledger is empty)")
    for p in phases:
        when = f"{str(p['first'] or '')[:10]} .. {str(p['last'] or '')[:10]}"
        print(f"  {p['name'] or '(no phase)':44s} {p['n']:4d} record(s)  {when}")
    if st.phase:
        print(f"current phase: {st.phase!r}")
    else:
        print('no current phase: name what the work is about now, `kgkit ledger phase "<name>"` (records without one '
              'are grouped as "(no phase)" in the journey; `--records` puts past ones in a phase)')


def _set_lesson(root, phase: str, lesson: str) -> None:
    from . import phasecard as PC

    try:
        PC.set_lesson(root, phase, lesson)
    except ValueError as e:
        raise SystemExit(str(e))


def _ledger_card(led, a) -> None:
    """`ledger card [<phase>] [--lesson ...]`: a phase's card, or every phase on a line each."""
    from . import phasecard as PC
    from . import textcap as TC

    ref = " ".join(a.args).strip()
    if not ref:
        if a.lesson:
            raise SystemExit("--lesson needs the phase: `kgkit ledger card P3 --lesson \"...\"`")
        cs, current = PC.cards(led.root)
        if not cs:
            print("(ledger is empty)")
            return
        lines = [PC.one_line(c) + ("  <- current" if c["name"] == current else "") for c in reversed(cs)]
        print("\n".join(TC.fit(lines, TC.LIST_BYTES, more="kgkit ledger card <P#>")))
        return
    c = PC.find(led.root, ref)
    if c is None:
        raise SystemExit(f"no phase {ref!r}: `kgkit ledger card` lists them")
    if a.lesson:
        _set_lesson(led.root, c["name"], a.lesson)
        c = PC.find(led.root, ref)
    print("\n".join(PC.lines(c)))


def _shown(v: float, row: dict) -> str:
    """A score with the decimals Kaggle shows it with (``kaggle_submissions.row``)."""
    digits = row.get("digits")
    ok = isinstance(digits, int) and not isinstance(digits, bool) and 0 <= digits <= 12
    return f"{v:.{digits}f}" if ok else str(v)


def _pair(row: dict) -> str:
    """'public / private' of a submission row, '-' where Kaggle has none."""
    return " / ".join(_shown(v, row) if isinstance(v, float) else "-" for v in (row.get("public_score"),
                                                                                row.get("private_score")))


SYNC_WAIT_POLL_S = 60  # sync-lb --wait: one read of Kaggle's list a minute


SYNC_WAIT_SINCE_S = 1800  # a scored submission this much older than the wait's start is an earlier one


def _sync_lb_waited(led, slug: str, a) -> tuple[dict | None, str | None]:
    """`ledger sync-lb --wait <exp_id>`: read Kaggle's list once a minute, in this process, until a scored submission
    names the record (one dated from 30 min before the wait on: an older one is an earlier submit of it), then let
    sync-lb attach everything from that read. Run in the background, it wakes Claude once instead of a poll per minute
    of the whole conversation (#189). Kaggle lists only successful submissions, so a failed one shows as the
    timeout."""
    import datetime as dt
    import time

    from . import finals as FN

    try:
        rid = led.get(a.wait)["id"]
    except KeyError as e:
        raise SystemExit(f"--wait: {e.args[0] if e.args else a.wait}")
    since = dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=SYNC_WAIT_SINCE_S)
    deadline = time.monotonic() + a.max_min * 60

    def when(text) -> dt.datetime:
        try:
            d = dt.datetime.fromisoformat(str(text).replace("Z", "+00:00"))
        except ValueError:
            return dt.datetime.min.replace(tzinfo=dt.timezone.utc)
        return d if d.tzinfo else d.replace(tzinfo=dt.timezone.utc)  # the SDK's dates are UTC

    failures = 0
    while True:
        data, error = FN.live(slug)
        if data is not None:
            failures = 0
            subs = FN.link_scores(led.records(), data["scored"])["records"].get(rid, [])
            if any(when(s.get("date")) >= since for s in subs):
                print(f"{rid}: Kaggle scored its submission.")
                return data, None
        else:
            failures += 1
            if failures >= 3:  # three reads in a row failed: Kaggle or the credentials, not a slow scorer
                return None, error
        if time.monotonic() + SYNC_WAIT_POLL_S > deadline:
            if data is None:
                return None, error
            raise SystemExit(f"{rid}: no scored submission names it after {a.max_min:g} min; nothing written. It may "
                             "still be scoring (a code competition reruns the notebook: wait longer with --max-min), "
                             f"or it failed: `kaggle competitions submissions {slug}` shows its status.")
        time.sleep(SYNC_WAIT_POLL_S)


def _ledger_sync_lb(led, a) -> None:
    """`ledger sync-lb`: one read of Kaggle's submission list. Every scored submission whose description or file name
    names a ledger record (``finals.link_scores``) gives that record its public and private score, the newest one
    when several name it. A score typed by hand that agrees with Kaggle's to the digits Kaggle shows is kept (it may
    have more). The list is saved as Kaggle gave it (``S.kaggle_list``) for `ledger predictiveness`, which also counts
    the submissions no record names."""
    import datetime as dt

    from . import finals as FN
    from . import safety as SF
    from . import state as S
    from .experiment import fmt_cv

    st = S.load(led.root)
    if st is None:
        raise SystemExit("not inside a kaggle-grandmaster workspace (no .kaggle-gm/competition.json)")
    data, error = _sync_lb_waited(led, st.slug, a) if getattr(a, "wait", None) else FN.live(st.slug)
    if data is None:
        raise SystemExit(f"could not ask Kaggle for the submission list ({error})")
    rows = data["scored"]
    recs = led.records()
    by_id = {r["id"]: r for r in recs}
    links = FN.link_scores(recs, rows)
    private = sum(1 for r in rows if r.get("private_score") is not None)
    print(f"Kaggle lists {len(rows)} scored submission(s) for {st.slug}, {private} with a private score"
          + ("" if private else " (private scores appear once the private leaderboard is out)") + ".")
    changes, kept, several = [], [], []
    for rid, subs in links["records"].items():
        rec, sub = by_id[rid], subs[0]
        if len(subs) > 1:
            several.append((rid, subs))
        fields = {}
        for key, col in (("lb_public", "public_score"), ("lb_private", "private_score")):
            new = sub.get(col)
            if new is None:
                continue
            if FN.same_score(rec.get(key), new, sub.get("digits")):
                if rec.get(key) != new:
                    kept.append((rid, key, rec.get(key), _shown(new, sub)))
                continue
            fields[key] = new
        if fields:
            changes.append((rid, rec, fields, sub))
    named = sum(len(s) for s in links["records"].values())
    print(f"{named} of them name {len(links['records'])} ledger record(s); "
          f"{'would update' if a.dry_run else 'updated'} {len(changes)}" + (":" if changes else "."))
    for rid, rec, fields, sub in changes:
        parts = [f"{label} {_shown(fields[key], sub)}" + (f" (was {rec[key]})" if rec.get(key) is not None else "")
                 for key, label in (("lb_public", "public"), ("lb_private", "private")) if key in fields]
        print(f"  {rid:40s} CV {fmt_cv(rec)}  " + ", ".join(parts))
    for rid, key, old, new in kept:
        print(f"  {rid}: kept {key} {old}; Kaggle shows {new}, the same score to the digits it gives")
    for rid, subs in several:
        print(f"  {rid}: {len(subs)} scored submissions name it; its scores come from the newest "
              f"({str(subs[0].get('date') or '')[:16].replace('T', ' ')}): " + "; ".join(_pair(s) for s in subs))
    loose = links["unlinked"]
    if loose:
        print(f"{len(loose)} scored submission(s) name no ledger record:")
        for r in loose[:15]:
            text = " ".join(SF.clean(str(r.get("description") or r.get("file") or "")).split())[:70]
            print(f"  {str(r.get('date') or '')[:16].replace('T', ' '):16s}  {_pair(r)}  {text}")
        if len(loose) > 15:
            print(f"  ... and {len(loose) - 15} more")
        print("  attach one by hand: `kgkit ledger lb <id> <public> [<private>]`. A description that starts "
              "with the ledger id links a submission by itself.")
    if a.dry_run:
        print("dry run: nothing written")
        return
    for rid, _, fields, _ in changes:
        led.attach_lb(rid, fields.get("lb_public"), fields.get("lb_private"))
    path = S.kaggle_list(led.root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"competition": st.slug,
                                "read_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                "selected": data["selected"], "scored": rows}, indent=1), encoding="utf-8")
    print(f"saved Kaggle's list to {path.relative_to(led.root).as_posix()} (for `kgkit ledger predictiveness`)")
    agreement = led.cv_lb_summary()
    if agreement:
        print(agreement)
    if private:
        print("next: kgkit ledger predictiveness   (which signal predicted the private leaderboard)")


def _vault_pred_arg(a) -> dict:
    """`ledger add --vault-pred FILE[:COLS]`: predictions on the sealed vault's rows, put in data/vault.csv's order by
    the id column. They are stored for `kgkit vault check` and never scored here."""
    spec = getattr(a, "vault_pred", None)
    if not spec:
        return {}
    from . import state as S
    from . import vault as V

    root = S.find_root()
    m = V.meta(root)
    if not V.sealed(root):
        raise SystemExit("--vault-pred: no sealed vault in this workspace (`kgkit vault status`)")
    feats = root / V.FEATURES
    p = _preds(spec, f"{feats}:{m['id_col']}", m["id_col"])
    if len(p) != int(m["n_rows"]):
        raise SystemExit(f"{spec} has {len(p)} rows but the vault has {m['n_rows']} (data/vault.csv): predict every "
                         "row of it, with its id column so the rows can be matched")
    return {"vault_pred": p}


def _ledger_add_preds(led, a, extra: dict) -> dict:
    """`ledger add <name> <cv|auto> --pred ...`: the score is recomputed from predictions on the evaluation set,
    and they are stored (holdout predictions in a holdout+lb workspace, OOF otherwise) so that later records can
    be compared with this one, paired, on the same rows."""
    from . import metrics as M
    from . import state as S
    from .experiment import score_preds

    st = S.load()
    truth_spec = a.truth or (st.eval_truth if st else "")
    if not truth_spec:
        raise SystemExit("--pred needs the evaluation labels: `kgkit config eval_truth=FILE:COL[,COL...]` (one column "
                         "per label of a multilabel target) or --truth FILE:COLS")
    metric = a.metric or (st.metric if st else None)
    if not metric:
        raise SystemExit("--metric required (no competition state found)")
    m = M.get(metric)
    auto = a.args[1].lower() == "auto"
    passed = None if auto else _cv_arg(a.args[1])
    if not auto and passed is None:
        raise SystemExit("an LB-only record has no score to recompute: drop --pred, or pass 'auto'")
    y = _truth(truth_spec)
    p = _preds(a.pred, truth_spec, st.id_col if st else "")
    if len(p) != len(y):
        raise SystemExit(f"{a.pred} has {len(p)} rows but {truth_spec} has {len(y)}")
    holdout = st is not None and st.holdout
    folds = _col(a.folds).to_numpy() if a.folds and not holdout else None
    scored, how = p, ""
    if m.kind == "label":  # class probabilities for a metric on labels: scored as labels, stored as they are
        from .thresholds import decode

        with contextlib.suppress(ValueError, TypeError):
            scored, how = decode(y, p)
    score, fold_scores = score_preds(m.name, y, scored, folds)
    if how:
        print(f"note: {m.name} scores labels: the raw outputs were decoded by {how} (a run that used another cut: pass "
              "its labels)")
    if passed is not None and abs(passed - score) > 1e-6 * max(1.0, abs(score)):
        print(f"note: {m.name} recomputed from the predictions is {score:.6f}, not {passed}; "
              "logging the recomputed score")
    kw = dict(notes=_add_notes(a), parent=a.parent, tags=a.tag or (), metric=m.name, fold_scores=fold_scores,
              **extra)
    r = led.log(a.args[0], score, holdout_pred=p, **kw) if holdout else led.log(a.args[0], score, oof=p, **kw)
    where = "holdout" if holdout else "OOF"
    blend = "; tagged lb-blend, its own holdout score still counts" if holdout and "lb-blend" in (a.tag or ()) else ""
    print(f"logged {r['id']}: {where} {m.name} {score:.5f} recomputed from {len(y)} rows, predictions stored{blend}"
          + _fitted_note(r))
    return r


def _units_params(pairs) -> dict:
    """--units-param KEY=VALUE pairs: a VALUE that parses as JSON (4, 0.5, {"a": 1}) is taken as such, else as text."""
    out = {}
    for p in pairs or ():
        key, sep, value = p.partition("=")
        if not sep or not key.strip():
            raise SystemExit(f"--units-param takes KEY=VALUE, not {p!r}")
        try:
            out[key.strip()] = json.loads(value)
        except json.JSONDecodeError:
            out[key.strip()] = value
    return out


def _ledger_add_units(led, a, extra: dict) -> dict:
    """`ledger add <name> <cv|auto> --units FILE`: a run scored on a unit table (``kgkit.units``); the score and the
    fold scores are recomputed from it and the table is stored, so later runs on the same units compare paired."""
    from . import units as U

    try:
        u = U.read(a.units, agg=a.units_agg, params=_units_params(a.units_param))
    except (OSError, ValueError) as e:
        raise SystemExit(f"--units {a.units}: {e}")
    auto = a.args[1].lower() == "auto"
    passed = None if auto else _cv_arg(a.args[1])
    if not auto and passed is None:
        raise SystemExit("an LB-only record has no score to recompute: drop --units, or pass 'auto'")
    r = led.log_units(a.args[0], u, notes=_add_notes(a), parent=a.parent, tags=a.tag or (),
                      **({"metric": a.metric} if a.metric else {}), **extra)
    if passed is not None and abs(passed - r["cv"]) > 1e-6 * max(1.0, abs(r["cv"])):
        print(f"note: the score recomputed from the units is {r['cv']:.6f}, not {passed}; logging the recomputed score")
    spec = r["units"]
    parts = [f"{spec['n']} units"] + ([f"{spec['n_groups']} groups"] if spec.get("n_groups") else []) \
        + ([f"{spec['n_folds']} folds"] if spec.get("n_folds") else [])
    params = "".join(f" {k}={v}" for k, v in spec["params"].items())
    print(f"logged {r['id']}: {spec['agg']}{params} {r['cv']:.5f} recomputed from {', '.join(parts)}, table stored"
          + _fitted_note(r))
    return r


def _auto_compare(led, a, r: dict) -> None:
    """After `ledger add --pred` / `--units`: compare the new record, paired, with the accepted baseline when that
    baseline has predictions on the same evaluation set (a unit table, for a record logged with one)."""
    import argparse

    base = _default_base(led, r)
    path = "units" if r.get("units") else "holdout_path" if led._holdout() else "oof_path"
    if base is None or base["id"] == r["id"] or not base.get(path):
        if base is None:
            print(f"{_no_baseline_yet(led, r)}: `kgkit ledger decide <id> baseline`, then later records are compared "
                  "with it automatically")
        return
    if path != "units" and led.eval_record_key(base) != led.eval_record_key(r):
        print(f"not compared with the baseline {base['id']}: its predictions are on a different evaluation set")
        return
    print()
    folds = {"folds": None, "fold": None} if led._holdout() else {}  # a fixed holdout has no folds to pair
    _ledger_compare(led, argparse.Namespace(**{**vars(a), "args": [r["id"], base["id"]], **folds}))


def _ledger_seed_noise(led, a) -> None:
    """Measure the training (seed) noise once per workspace: the SD so far, and the re-run that adds to it."""
    from .compare import seed_variance
    from .evalset import fmt_se

    recs = led.records()
    for r in recs:
        if r.get("replica_identical"):
            print(f"{r['id']} re-ran {r['replica_of']} with an identical score: the pipeline ignored KG_SEED (or has "
                  "no randomness), so it measured nothing")
    sv = seed_variance(recs, led.eval_record_key)
    if sv is not None:
        print(f"seed noise: SD {fmt_se(sv['sd'])} of one seed's score (df {sv['df']}, {sv['n_variants']} pipeline(s) "
              "run more than once); every paired comparison adds it to the resampling SE")
        if sv["df"] >= 3 and not a.args:
            return
    try:
        rec = led.get(a.args[0]) if a.args else led.baseline()
    except KeyError as e:
        raise SystemExit(str(e.args[0]) if e.args else str(e))
    if rec is None:
        print("seed noise: not measured, and nothing is logged yet: log a baseline, then run this again")
        return
    if rec.get("replica_of"):
        rec = led.get(rec["replica_of"])
    lead = ("a rough estimate: one more re-run firms it up" if sv is not None else
            "seed noise: not measured. Re-run one pipeline with another seed, once")
    cmd = rec.get("cmd") or "<the command that trained it>"
    print(f"{lead} ({rec['id']}, logged as its seed replica):\n"
          f"  KG_SEED={led.replica_seed(rec['id'])} KG_REPLICA_OF={rec['id']} {cmd}\n"
          "The templates train with KG_SEED (a pipeline of your own: `kgkit.experiment.run_seeds`). The replica is "
          "no try, needs no decision and is never the best CV.")


def _ledger_noise(led, a):
    """`ledger noise <id>`: the noise of one absolute score. It bounds that record's CV-LB gap; it is not the
    noise of a difference between two models (that is `ledger compare`, paired)."""
    import math

    from . import metrics as M
    from . import state as S
    from .compare import describe, estimate
    from .evalset import fmt_se

    st = S.load()
    if not Path(a.args[0]).is_dir() and led.get(a.args[0]).get("units") and not a.truth:
        from . import units as U

        rec = led.get(a.args[0])
        u = led.load_units(rec["id"])
        res = U.compare(u, None, n_boot=a.boot)
        print(f"{rec['id']}: {u.agg} {res['value']:.5f}; {describe(res)}")
        for c in res["caveats"]:
            print(f"  note: {c}")
        return
    truth_spec = a.truth or (st.eval_truth if st else "")
    metric_name = a.metric or (st.metric if st else None)
    if not truth_spec or not metric_name:
        raise SystemExit("needs the evaluation labels (`kgkit config eval_truth=FILE:COLS` or --truth) and a metric")
    m = M.get(metric_name)
    y = _truth(truth_spec)
    p, rid = _load_pred(led, a.args[0], len(y))
    groups_spec = a.groups or (st.eval_groups if st else "")
    groups = _col(groups_spec).to_numpy() if groups_spec else None
    if groups is None and st is not None and st.task == "timeseries":
        groups, _ = _time_groups(led.root, truth_spec, len(y))
    if m.kind == "label":
        p = _as_scored(led, m, y, [(a.args[0], p)])[0]
    res = estimate(y, p, None, m.name, method=_method(a), n_boot=a.boot, groups=groups)
    print(f"{rid}: {m.name} {res['value']:.5f}; {describe(res)}")
    for c in res["caveats"]:
        print(f"  note: {c}")
    public_n = a.public_n or (st.public_lb_n if st else None)
    if public_n:
        lb = estimate(y, p, None, m.name, method=_method(a), n_boot=a.boot, groups=groups, size=public_n)
        gap = math.hypot(res["se"], lb["se"])
        print(f"public LB (n={public_n}): {describe(lb)}; a CV-LB gap within ~{fmt_se(2 * gap)} (2 x sqrt(SE_eval^2 + "
              "SE_LB^2)) is sampling noise, not a validation problem (assumes the public rows look like the "
              "evaluation rows)")
    print("this is the noise of one absolute score: judge a difference between two models with `kgkit ledger "
          "compare` (paired), not with this")


def _ledger_levers(led, a) -> None:
    """`ledger levers`: which kinds of change were tried, and which never were."""
    from . import levers as LV
    from . import state as S

    st = S.load(led.root)
    if a.skip:
        if st is None:
            raise SystemExit("not inside a kaggle-grandmaster workspace (no .kaggle-gm/competition.json)")
        try:
            print(LV.skip(led.root, st, a.skip, " ".join(a.args)))
        except ValueError as e:
            raise SystemExit(str(e))
        return
    if a.args:
        raise SystemExit("the words are the reason of --skip KIND")
    print(LV.unlabelled_report(led.records()) if a.unlabelled else LV.report(led.root, st, led.records()))


def _ledger_tracks(led) -> None:
    """`ledger tracks`: one line per model line, then what the ensemble misses."""
    from . import evalset as E
    from . import state as S
    from .experiment import fmt_cv

    st = S.load(led.root)
    recs = led.records()
    stats = E.track_stats(recs, st.greater_is_better if st is not None else True)
    if not stats:
        print("(ledger is empty)")
        return
    for t, ts in stats.items():
        head = ts["head"]
        what = (f"{head['id']}  CV {fmt_cv(head)}" if head is not None else
                f"no accepted baseline yet ({ts['records']} record(s): `kgkit exp finish <id> baseline"
                + ("" if t == E.MAIN else f" --track {t}") + "`)")
        bits = [f"{ts['kept']} kept of {ts['compared']} compared"]
        if ts.get("gain") is not None:
            bits.append(f"{E.fmt_gain(ts['gain'])} since {ts['root']['id']}"
                        + (f" ({E.fmt_gain(ts['gain_per_hour'])}/h)" if ts.get("gain_per_hour") is not None else ""))
        print(f"{t:10s} {what}  {'; '.join(bits)}")
    for line in E.ensemble_advice(recs, _blend_args(led, st)):
        print(line)
    if len(stats) > 1:
        print("spend the next hours where the gain per hour is highest; a line whose last decisions kept nothing has "
              "plateaued: give it a bigger change, or its time to the other lines")
