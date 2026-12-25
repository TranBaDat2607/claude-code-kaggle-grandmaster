"""`kgkit` commands that run and judge experiments: exp, blend, screen, sweep, grind, backlog, challenge,
findings, audit, curves, recheck, bench and speedcheck."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import dag as _dag
from .cli_common import _col, _csv_header, _default_truth, _read, _spec_path, _truth
from .cli_compare import (
    _audit_gate, _bias_gate, _check_track_arg, _decide_baseline_note, _default_base, _ledger_compare,
    _mark_unaudited, _member_note, _no_baseline_yet, _record_hint, _seed_noise_line,
)


def cmd_screen(a):
    """`kgkit screen new|list|show|control`: the frozen subsets screened runs share (``kgkit.screen``)."""
    from . import screen as SC
    from . import state as S

    root = S.find_root()
    if root is None:
        raise SystemExit("not inside a kaggle-grandmaster workspace (no .kaggle-gm/)")
    if a.action == "list":
        screens = SC.listed(root)
        for s in screens:
            print(f"  {s.describe()}")
        if not screens:
            print("(no screens yet: `kgkit screen new <name> --frac 0.3 [--folds 0]`)")
        return
    if not a.args:
        raise SystemExit(f"`kgkit screen {a.action}` needs the screen's name"
                         + (": `kgkit screen control <baseline id> <screen>`" if a.action == "control" else ""))
    if a.action == "show":
        try:
            s = SC.load(root, a.args[0])
        except ValueError as e:
            raise SystemExit(str(e))
        print(s.describe())
        print(f"  ids: {s.ids_file}; fingerprint {s.hash}; seed {s.seed}")
        return
    if a.action == "control":
        _screen_control(root, a)
        return
    _screen_new(root, a)


def _screen_new(root, a) -> None:
    import pandas as pd

    from . import screen as SC
    from . import state as S

    st = S.load(root)
    if a.ids:
        path, _, col = a.ids.rpartition(":")
        df, id_col = _read(path), col
    else:
        train = Path(root) / "data" / "train.csv"
        if not train.is_file():
            raise SystemExit("no data/train.csv: name the units to draw from with --ids FILE:COL")
        df = _read(str(train))
        id_col = st.id_col if st and st.id_col in df.columns else None
        if id_col is None:
            raise SystemExit(f"data/train.csv has no id column {st.id_col if st else ''!r}: set it "
                             "(`kgkit config id_col=<col>`) or pass --ids FILE:COL")
    group = a.group
    if group is None and not a.ids:
        spec = Path(root) / S.STATE_DIR / "folds_spec.json"
        if spec.is_file():
            group = json.loads(spec.read_text(encoding="utf-8")).get("group") or None
    if group and group not in df.columns and not a.ids:
        from .unitprofile import with_group

        df = with_group(root, df, group, id_col)
    for c in (id_col, group, a.time_col, a.stratify):
        if c and c not in df.columns:
            raise SystemExit(f"{a.ids or 'data/train.csv'} has no column {c!r}")
    strata, strategy = None, "random"
    if a.time_col:
        strategy = f"time:{a.time_col}" + (f", groups {group}" if group else "")
    elif a.stratify:  # a share of each value: e.g. fewer games of every opponent
        strata, strategy = df[a.stratify].astype(str).to_numpy(), f"stratified:{a.stratify}"
    elif group:
        strategy = f"group:{group}"
    elif not a.no_stratify and not a.ids and st is not None and st.target in df.columns \
            and df[st.target].nunique() <= 50:
        strata, strategy = df[st.target].to_numpy(), f"stratified:{st.target}"
    time = None
    if a.time_col:
        t = df[a.time_col]
        time = t.to_numpy() if pd.api.types.is_numeric_dtype(t) else pd.to_datetime(t).to_numpy()
    try:
        s = SC.create(root, a.args[0], df[id_col].to_numpy(), a.frac, folds=a.folds, seed=a.seed,
                      group=df[group].to_numpy() if group else None, time=time, strata=strata, strategy=strategy)
    except ValueError as e:
        raise SystemExit(str(e))
    print(f"{s.describe()}; frozen in .kaggle-gm/screens/{s.name}.json")
    print(f"a pipeline run with KG_SCREEN={s.name} trains and scores only these rows"
          + (" and folds" if s.folds else "") + "; compare its runs with a control: `kgkit screen control <baseline> "
          f"{s.name}`")


def _screen_control(root, a) -> None:
    from . import screen as SC
    from .experiment import Ledger

    if len(a.args) < 2:
        raise SystemExit("`kgkit screen control <baseline id> <screen>`")
    led = Ledger(root)
    try:
        base, s = led.get(a.args[0]), SC.load(root, a.args[1])
    except (KeyError, ValueError) as e:
        raise SystemExit(str(e.args[0]) if e.args else str(e))
    env = f"KG_SCREEN={s.name} KG_CONTROL_OF={base['id']}"
    have = led.control(base["id"], {"fidelity": s.fidelity()})
    if have is not None:
        print(f"{base['id']} already has a control on {s.name}: {have['id']} (another run replaces it)")
    if base.get("cmd"):
        print(f"{env} {base['cmd']}")
        print("add the same KG_FIDELITY='{...}' as the screens when they run at cheaper settings")
    else:
        print(f"{base['id']} has no command on record (logged by hand): run its pipeline with {env}")


def cmd_sweep(a):
    """`kgkit sweep new|run|status|decide` (``kgkit.sweep``)."""
    from . import state as S
    from . import sweep as SW

    root = S.find_root()
    if root is None:
        raise SystemExit("not inside a kaggle-grandmaster workspace (no .kaggle-gm/)")
    if a.action in ("status", "fidelity") and not a.name:
        sweeps = SW.listed(root)
        for st in sweeps:
            if a.action == "status":
                print(f"  {st['name']}: {len(st['variants'])} variant(s) of {st['base']}, {st['state']}")
            else:
                print(f"sweep {st['name']}:\n" + "\n".join(f"  {line}" for line in SW.fidelity_lines(st)))
        if not sweeps:
            print("(no sweeps yet: `kgkit sweep new <name> --cmd '...' --variant NAME=ARGS --rung screen=<s>`)")
        return
    if not a.name:
        raise SystemExit(f"`kgkit sweep {a.action}` needs the sweep's name")
    try:
        if a.action == "new":
            _sweep_new(root, a)
        elif a.action == "run":
            SW.run(root, a.name, parallel=a.parallel, one=a.one, dry_run=a.dry_run, new_control=a.new_control)
        elif a.action == "status":
            print("\n".join(SW.status_lines(root, a.name)))
        elif a.action == "fidelity":
            print("\n".join(SW.fidelity_lines(SW.load(root, a.name))))
        else:
            SW.decide(root, a.name)
    except ValueError as e:
        raise SystemExit(str(e))


def _sweep_new(root, a) -> None:
    import math

    from . import evalset as E
    from . import screen as SC
    from . import sweep as SW
    from .experiment import Ledger

    if not a.cmd:
        raise SystemExit("`kgkit sweep new` needs --cmd: the command of one run, with {args} where each variant's "
                         "arguments go")
    led = Ledger(root)
    try:
        base = led.get(a.base) if a.base else led.baseline()
    except KeyError as e:
        raise SystemExit(str(e.args[0]) if e.args else str(e))
    if base is None:
        raise SystemExit("no accepted baseline yet: name the run the variants branch from with --base <id>")
    if E.partial(base) or not isinstance(base.get("cv"), (int, float)):
        raise SystemExit(f"{base['id']} is not a full run with a score of its own: a sweep branches from one")
    rung_list = SW.rungs(a.rung)
    for r in rung_list:
        if r["screen"]:
            SC.load(root, r["screen"])  # ValueError on an unknown screen
    variant_list = SW.variants(a.variant, a.grid)
    st = SW.new(root, a.name, base["id"], a.cmd, variant_list, rung_list, eta=a.eta, base_args=a.base_args,
                check=a.check)
    n, total = len(variant_list), 0
    for r in range(len(rung_list)):
        total += n
        n = max(1, math.ceil(n / max(1, a.eta)))
    print(f"sweep {a.name}: {len(variant_list)} variant(s) of {base['id']}, rungs "
          + " -> ".join(SW.describe_rung(st, r) for r in range(len(rung_list)))
          + f", eta {a.eta}: at most {total} runs, plus {len(rung_list) - 1} control(s) (reused when on file)")
    print(f"`kgkit sweep run {a.name} --dry-run` prints the first commands; `kgkit sweep run {a.name} [--parallel N]` "
          "runs them")


def cmd_grind(a):
    from . import grind as GR
    from . import state as S

    root = S.find_root()
    if root is None:
        raise SystemExit("not inside a kaggle-grandmaster workspace (no .kaggle-gm/)")
    try:
        if a.action == "start":
            b = GR.parse_budget(a.budget) if a.budget else {}
            yes = {"yes": True, "no": False, None: None}
            grants = {"gpu_hours": a.gpu_hours, "submit": yes[a.submit], "unaudited": yes[a.unaudited]}
            GR.start(root, a.session, hours=b.get("hours"), experiments=b.get("experiments"), focus=a.focus,
                     resume=a.resume, takeover=a.takeover, grants={k: v for k, v in grants.items() if v is not None})
        elif a.action == "note":
            if not a.started:
                raise SystemExit("grind note needs --started <name> --cmd \"<command>\"")
            GR.note_started(root, a.session, a.started, a.cmd)
            print(f"in flight: {a.started}")
            return
        elif a.action == "next":
            if a.kaggle:
                from . import gpu as G

                G.refresh_runs(root)
            from .experiment import Ledger

            seed = _seed_noise_line(Ledger(root))
            lines = GR.next_lines(root, a.session, extra=(seed,) if seed and "not measured" in seed else ())
            if lines is None:
                raise SystemExit("no grind in progress (`kgkit grind start --budget 4h|10 --session "
                                 "${CLAUDE_SESSION_ID}`)")
            print("\n".join(lines))
            return
        elif a.action == "yield":
            if GR.yield_(root, a.session) is None:
                print("nothing to release: no grind in progress, or this session does not drive it")
            else:
                print("released: the grind stays in progress; `/kg-grind resume` (`kgkit grind start --resume`) "
                      "continues it from any session, with no --takeover")
            return
        elif a.action == "stop":
            g = GR.stop(root, a.session, a.reason)
            print("no grind in progress" if g is None else
                  f"grind {g['id']} stopped: {g['experiments_done']} experiments, {g['active_hours']:.2f} h active "
                  "(kept in .kaggle-gm/grinds.jsonl)")
            return
    except GR.GrindError as e:
        raise SystemExit(str(e))
    if a.kaggle:
        from . import gpu as G

        G.refresh_runs(root)
    s = GR.status(root, a.session)
    if s is None:
        if a.json:
            print("null")
            return
        print("no grind in progress (`kgkit grind start --budget 4h|10 --session ${CLAUDE_SESSION_ID}`)")
        return
    s["runs"] = GR.reconcile(root, s)
    if a.json:  # for a script that drives the loop with a fresh context per iteration (`claude -p`, #186)
        s.pop("said", None)
        print(json.dumps(s, indent=1, default=str))
        return
    print(GR.format_status(s))


def cmd_challenge(a):
    from .challenge import cli_challenge

    cli_challenge(a)


def cmd_findings(a):
    from .findings import cli_findings

    cli_findings(a)


def cmd_audit(a):
    from . import edgecheck as EC
    from . import state as S

    root = S.find_root() or Path.cwd()
    ref = a.args[0] if a.args else None
    try:
        if a.action == "check":
            print(EC.format_check(EC.record(root, EC.check(root, ref, a.against))))
        elif a.action == "dossier":
            text = EC.dossier(root, ref, a.against, a.max_lines)
            if a.out:
                Path(a.out).parent.mkdir(parents=True, exist_ok=True)
                Path(a.out).write_text(text, encoding="utf-8")
                print(f"wrote {a.out}")
            else:
                print(text, end="")
        elif a.action == "status":
            print(EC.status(root, a.args or None))
        elif a.action == "record":
            if not (a.verdict and a.scope and (a.why or "").strip()):
                raise SystemExit("record needs --verdict, --scope and --why: a verdict written by hand says why "
                                 "(validation-auditor's are recorded from its report)")
            e = _dag.append_audit(root, ref, a.verdict, a.scope, against=a.against, findings=a.findings or [],
                                  by="manual", why=a.why.strip())
            print(f"{e['id']}: {e['scope']} {e['verdict']}" + (f" against {e['against']}" if e["against"] else "")
                  + " (recorded by hand)")
    except (KeyError, ValueError) as e:
        raise SystemExit(str(e.args[0]) if e.args else str(e))


def _replica_note(led, rec: dict) -> str:
    """What a seed re-run (KG_REPLICA_OF) measured: it is compared with nothing."""
    from .compare import seed_variance
    from .evalset import fmt_se

    seed = f" (seed {rec['replica_seed']})" if rec.get("replica_seed") is not None else ""
    head = f"{rec['id']}: seed replica of {rec['replica_of']}{seed}"
    if rec.get("replica_identical"):
        return (f"{head}, with an identical score: the pipeline ignored KG_SEED (or has no randomness), so this "
                "measures no seed noise. Make it train with KG_SEED (`kgkit.experiment.run_seeds`; the templates do) "
                "and re-run")
    sv = seed_variance(led.records(), led.eval_record_key)
    if sv is None:
        return (f"{head}, but it does not pair with it (another evaluation set, or another number of seeds "
                "averaged): no seed noise measured")
    return (f"{head}: seed noise SD {fmt_se(sv['sd'])} (df {sv['df']}), now added to every paired comparison. A "
            "replica is a measurement: no try, no decision, never the best CV")


def cmd_blend(a):

    from . import ensemble as E
    from . import metrics as M
    from . import state as S
    from .experiment import Ledger

    led = Ledger()
    st = S.load()
    metric = a.metric or (st.metric if st else None)
    if not metric:
        raise SystemExit("--metric required (no competition state found)")
    y = _truth(a.truth)  # string / bool labels: sorted-class codes, the same encoding the training templates use
    oofs = {e: led.load_oof(e) for e in a.exp}
    if a.prune:
        pr = E.prune_library(oofs, y, metric, max_models=a.prune, corr_threshold=a.corr_threshold)
        for n, why in pr["dropped"].items():
            print(f"pruned {n}: {why}")
        oofs = {e: oofs[e] for e in pr["kept"]}
        a.exp = pr["kept"]
    for e, o in oofs.items():
        if len(o) != len(y):
            raise SystemExit(f"OOF of {e} has {len(o)} rows but truth has {len(y)}")
    hashes = {e: led.get(e).get("folds_hash") for e in a.exp}
    if len({h for h in hashes.values() if h}) > 1:
        print("WARNING: members were trained on DIFFERENT fold splits: "
              + ", ".join(f"{e}={h}" for e, h in hashes.items())
              + "\n  Blend weights fit on mismatched OOFs leak held-out labels into the level-2 fit, so nested/"
                "stacked scores are optimistic. Re-run members on the shared folds, or keep the blend simple.\n")
    if len(oofs) <= 25:
        print("OOF correlation:\n" + E.oof_correlation(oofs).round(4).to_string() + "\n")
    ids = [led.get(e)["id"] for e in oofs]  # the members as ledger ids, whatever ref was typed
    ens = led.baseline(track="ensemble")  # the best accepted blend: this one is tested against it (#133)
    parent = ens["id"] if ens is not None else None
    if a.method in ("stack", "residual"):
        if not a.folds:
            raise SystemExit(f"--method {a.method} needs --folds FILE:COLUMN (meta-models are fit out-of-fold)")
        folds = _col(a.folds).to_numpy()
        tests, n_test = _tests_with_vault(led, list(oofs))
        if a.method == "stack":
            res = E.multi_level_stack(oofs, tests, y, folds, metric, n_layers=a.levels)
            for i, ls in enumerate(res["layer_scores"], start=2):
                print(f"level {i}: " + ", ".join(f"{k}={v:.6f}" for k, v in ls.items()))
            print("final blend of the last level: " + ", ".join(f"{k}={v:.3f}" for k, v in res["weights"].items()))
            params = {"method": "stack", "levels": a.levels + 1, "members": ids, "final_weights": res["weights"],
                      "oof": "out-of-fold"}
        else:
            base = a.base or max(oofs, key=lambda e: M.score(metric, y, oofs[e]) * (1 if M.get(metric).greater_is_better else -1))
            res = E.residual_stack(oofs, tests, y, folds, base=base)
            print(f"residual stack on base {base}: base OOF {M.score(metric, y, oofs[base]):.6f}")
            params = {"method": "residual", "base": base, "members": ids, "oof": "out-of-fold"}
        score = M.score(metric, y, res["oof"])
        print(f"meta OOF {metric}: {score:.6f} (out-of-fold; stacking on the same folds is still slightly optimistic)")
        if res.get("final_honest") is not None:
            print(f"honest (nested) final-blend {metric}: {res['final_honest']:.6f}")
        test_pred, vault_pred = _split_vault(res["test"], n_test)
        rec = led.log(a.name, score, model="blend", params=params, oof=res["oof"], test_pred=test_pred,
                      notes=f"{a.method} of {', '.join(oofs)}", metric=metric, parent=parent, vault_pred=vault_pred)
        print(f"logged {rec['id']}")
        _write_blend_sub(led, rec, test_pred, a)
        _blend_compare(led, rec, a, in_sample=False)
        return
    if a.method == "hill":
        res = E.hill_climb(oofs, y, metric, allow_negative=a.allow_negative)
    elif a.method == "weights":
        res = E.optimize_weights(oofs, y, metric)
    else:
        res = {"weights": {e: 1 / len(oofs) for e in oofs}}
        res["score"] = M.score(metric, y, E.blend(oofs, res["weights"], "rank"))
    print("weights: " + ", ".join(f"{k}={v:.3f}" for k, v in res["weights"].items()))
    print(f"blended OOF {metric}: {res['score']:.6f}")
    honest = None
    if a.folds:
        honest = E.cv_blend_score(oofs, y, _col(a.folds).to_numpy(), metric,
                                  method="hill_climb" if a.method == "hill" else "weights")
        print(f"honest (nested) blended {metric}: {honest['oof_score']:.6f}")
    method = "rank" if a.method == "rank" else "mean"
    blended_oof = E.blend(oofs, res["weights"], method)
    tests, n_test = _tests_with_vault(led, list(res["weights"]))
    blended_test, vault_pred = _split_vault(E.blend(tests, res["weights"], method), n_test)
    fitted = a.method in ("hill", "weights")  # rank: equal weights, nothing fit on the OOFs
    nested = fitted and honest is not None  # the logged OOF and CV are the nested ones: not fit to the rows they score
    params = {"weights": res["weights"], "method": a.method, "members": ids, "in_sample_cv": float(res["score"]),
              "oof": "nested" if nested else ("in-sample" if fitted else "equal weights")}
    rec = led.log(a.name, honest["oof_score"] if nested else res["score"], model="blend", params=params,
                  oof=honest["oof"] if nested else blended_oof, test_pred=blended_test,
                  notes=f"blend of {', '.join(a.exp)}", metric=metric, parent=parent, vault_pred=vault_pred)
    print(f"logged {rec['id']}" + (" (its CV and OOF are the nested blend's; the test prediction uses the weights "
                                   "fit on every fold)" if nested else ""))
    from . import bias as B

    found = B.flags(rec, led.records())
    if found:
        print(B.blocked(rec["id"], found))
    _write_blend_sub(led, rec, blended_test, a)
    _blend_compare(led, rec, a, in_sample=fitted and not nested)


def _tests_with_vault(led, members: list[str]) -> tuple[dict, int | None]:
    """The members' test predictions; when every member predicted the sealed vault, each with its vault predictions
    appended (so a blend or a meta-model is applied to both alike), and the number of test rows. Else (tests, None)."""
    import numpy as np

    from . import vault as V

    tests = {e: led.load_test(e) for e in members}
    h = V.current_hash(led.root)
    recs = [led.get(e) for e in members]
    if not h or not all(r.get("vault_path") and r.get("vault_hash") == h for r in recs):
        if h:
            print("note: not every member predicted the vault: the blend has no vault predictions, so it cannot be "
                  "vault-checked (re-run the members with this kgkit's templates)")
        return tests, None
    n = {len(t) for t in tests.values()}
    if len(n) != 1:
        return tests, None
    return {e: np.concatenate([tests[e], led.load_vault(e)]) for e in members}, n.pop()


def _split_vault(pred, n_test: int | None):
    """(test predictions, vault predictions or None) of a prediction made on tests from ``_tests_with_vault``."""
    if n_test is None or pred is None:
        return pred, None
    return pred[:n_test], pred[n_test:]


def _blend_compare(led, rec: dict, a, in_sample: bool) -> None:
    """The blend-gain test: a new blend, paired with the best accepted blend (its parent), on the same rows."""
    try:
        res = compare_logged(rec, truth=a.truth, folds=a.folds, root=led.root)
    except SystemExit as e:
        print(f"not compared with the best accepted blend: {e}")
        return
    if res is not None and in_sample:
        print("note: these weights were fit on the OOFs they are scored on, so the gain is optimistic (a blend with "
              "more members has more to fit): pass --folds for nested weights and an honest comparison")


def _write_blend_sub(led, rec, blended_test, a):
    import numpy as np
    import pandas as pd

    if a.sample:
        sub = pd.read_csv(a.sample)
        cols = [c for c in sub.columns[1:]] if not a.pred_cols else a.pred_cols.split(",")
        bt = np.asarray(blended_test)
        if bt.ndim == 1:
            sub[cols[0]] = bt
        else:
            sub[cols] = bt
        out = Path(a.out or f"subs/{rec['id']}.csv")
        out.parent.mkdir(parents=True, exist_ok=True)
        sub.to_csv(out, index=False)
        led.update(rec["id"], submission=str(out))
        print(f"wrote {out}")


def cmd_backlog(a):
    from .backlog import Backlog

    bl = Backlog()
    if a.action == "add":
        i = bl.add(" ".join(a.args), gain=a.gain or 2, prob=a.prob if a.prob is not None else 0.3,
                   cost=a.cost if a.cost is not None else (0 if a.gpu_hours else 1), evidence=a.evidence or "",
                   source=a.source or "", first_experiment=a.first_experiment or "", gpu_hours=a.gpu_hours or 0,
                   status=a.status or "todo", result=a.result or "", kind=a.kind)
        if a.exp:
            i = bl.set(i["id"], exp=a.exp)
        print(f"#{i['id']} {i['idea']} (status {i['status']}, score {bl.score(i):.2f})"
              + (f": {i['result']}" if i.get("result") else ""))
        from .search import similar_lines  # ideas and runs it may repeat: proposed twice only knowingly

        for line in similar_lines(bl.root, i["idea"] + " " + (a.evidence or ""), kinds=("idea", "exp", "phase"),
                                  skip=(("idea", str(i["id"])),)):
            print(line)
    elif a.action == "list":
        print(bl.table(include_closed=a.all, n=a.n))
    elif a.action == "set":
        i = bl.set(int(a.args[0]), exp=a.exp, status=a.status, result=a.result, gain=a.gain, prob=a.prob,
                   cost=a.cost, gpu_hours=a.gpu_hours, evidence=a.evidence, source=a.source,
                   first_experiment=a.first_experiment, screen_gain=a.screen_gain, full_gain=a.full_gain,
                   kind=a.kind)
        print(f"#{i['id']} {i['idea']} -> {i['status']}" + (f": {i['result']}" if i.get("result") else ""))
        from .textcap import long_note

        warn = long_note(a.result, "result")
        if warn:
            print(warn)
        if a.status == "running":
            from . import challenge as CH

            warn = CH.warning(bl.root, i)
            if warn:
                print(warn)
    elif a.action == "render":
        print(f"wrote {bl.render(a.out)}")
    elif a.action == "fidelity":
        f = bl.fidelity()
        if f is None:
            print("need >= 3 ideas with both --screen-gain and --full-gain recorded")
        else:
            print(f"screens vs full CV over {f['n']} ideas: sign agreement {f['sign_agreement']:.0%}, "
                  f"spearman {f['spearman']:.2f}")
            if f["sign_agreement"] < 0.7 or f["spearman"] < 0.5:
                print("screens are a poor proxy here: screen on 2 folds, at closer-to-final resolution/epochs, "
                      "or with 2 seeds before promoting")


# ---------------------------------------------------------------------------- exp: one call per experiment (#127)
DECISIONS = ("keep", "discard", "inconclusive", "baseline")


# the options of the paired test: given any of them, `exp finish` compares afresh instead of reusing the log
_PAIRED_DESTS = ("truth", "folds", "fold", "groups", "boot", "rope", "public_n", "metric")


def _ledger_namespace(**kw) -> argparse.Namespace:
    """The options `ledger compare` reads, at their defaults, with ``kw`` set."""
    common = argparse.ArgumentParser(add_help=False)
    for flag, opt in _LEDGER_OPTIONS:
        common.add_argument(flag, **opt)
    return argparse.Namespace(**{**vars(common.parse_args([])), "args": [], **kw})


def _default_folds(root: Path) -> str | None:
    from . import evalset as E

    f = E.folds_path(root)
    return f"{_spec_path(root, f)}:fold" if "fold" in _csv_header(f) else None


def exp_compare(led, new_id: str, base_id: str, opts: dict | None = None, fallback: bool = False,
                hint: bool = True, backlog: int | None = None) -> dict | None:
    """The paired comparison of ``new_id`` with ``base_id``, printed, its verdict returned (`_ledger_compare`).
    Without ``truth``, the OOF bootstrap runs on the workspace's labels (eval_truth, else the target column of
    data/train.csv) and the per-fold pairing on the frozen folds. ``fallback``: a truth that was not given by the
    user and does not fit (another row count, raw outputs that do not decode to the logged score) gives way to the stored per-fold
    scores instead of failing the comparison."""
    import contextlib
    import io

    from . import state as S

    opts = {k: v for k, v in (opts or {}).items() if v is not None}
    st = S.load(led.root)
    holdout = st is not None and st.holdout
    new, base = led.get(new_id), led.get(base_id)
    pred_key = "holdout_path" if holdout else "oof_path"
    defaulted = fallback or "truth" not in opts
    if "truth" not in opts and new.get(pred_key) and base.get(pred_key):
        truth = _default_truth(led.root, st)
        if truth:
            opts["truth"] = truth
    if opts.get("truth") and "folds" not in opts and not holdout:
        folds = _default_folds(led.root)
        if folds:
            opts["folds"] = folds
    ns = _ledger_namespace(**opts, args=[new["id"], base["id"]])
    if not (defaulted and opts.get("truth")):
        return _ledger_compare(led, ns, hint=hint, backlog=backlog)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            res = _ledger_compare(led, ns, hint=hint, backlog=backlog)
    except (SystemExit, ValueError, IndexError) as e:
        if not new.get("fold_scores") or not base.get("fold_scores"):
            print(buf.getvalue(), end="")
            raise
        print(f"note: not compared on {opts['truth']} ({e}): on the per-fold scores")
        ns.truth = ns.folds = None
        return _ledger_compare(led, ns, hint=hint, backlog=backlog)
    print(buf.getvalue(), end="")
    return res


def compare_logged(rec: dict, parent: str | None = None, truth: str | None = None, folds: str | None = None,
                   fallback: bool = True, root=None) -> dict | None:
    """After a training script logs ``rec``: its paired comparison with ``parent`` (else its own parent, else the
    accepted baseline), printed with the `exp finish` call that records it. None when there is nothing to compare
    with (and then it says how to make a baseline). Raises SystemExit on a parent this ledger does not have."""
    from .experiment import Ledger

    led = Ledger(root)
    rec = led.get(rec["id"])
    if rec.get("control_of"):
        from . import screen as SC

        print(f"\n{rec['id']}: control of {rec['control_of']} at {SC.describe(rec.get('fidelity'))}; the screens run "
              "at this fidelity are compared with it")
        return None
    if rec.get("replica_of"):
        print("\n" + _replica_note(led, rec))
        return None
    if parent:
        from . import evalset as E

        try:
            base = led.get(parent)
        except KeyError:
            raise SystemExit(f"its parent {parent} is not in this ledger")
        if E.fidelity_key(base) != E.fidelity_key(rec):  # a screen of that baseline: compared with its control
            base = _default_base(led, rec) if rec.get("parent") == base["id"] else led.control(base["id"], rec) or base
    else:
        base = _default_base(led, rec)
    if base is None:
        print(f"{_no_baseline_yet(led, rec)}: make this run the baseline with `kgkit exp finish {rec['id']} "
              "baseline \"<why>\"`; later runs are compared with it when they log")
        return None
    if base["id"] == rec["id"]:
        return None
    print()
    return exp_compare(led, rec["id"], base["id"], {"truth": truth, "folds": folds}, fallback=fallback)


def _logged_comparison(led, new_id: str, base_id: str) -> dict | None:
    """The last paired comparison of the pair in .kaggle-gm/comparisons.jsonl, if it has the fields of a verdict."""
    from . import evalset as E

    for c in reversed(E.comparisons(led.root)):
        if c.get("new") == new_id and c.get("base") == base_id and c.get("question") == "paired" \
                and c.get("decision") in ("KEEP", "DISCARD", "INCONCLUSIVE", "BLOCKED") and "gain" in c:
            return c
    return None


def _verdict_summary(res: dict) -> str:
    from .evalset import fmt_gain, fmt_se

    out = f"gain {fmt_gain(res['gain'])}"
    if res.get("se"):
        out += f" +/- {fmt_se(res['se'])}"
    if res.get("k"):
        out += f", folds {res['folds_improved']}/{res['k']}"
    return out


def _finish_item(bl, led, exp_id: str, n: int | None) -> tuple[dict | None, list[dict]]:
    """The backlog item an experiment closes: ``n``, else the one open item that lists the experiment. Also the open
    items, to name when none is found."""
    items = bl.items()
    if n is not None:
        for i in items:
            if i["id"] == n:
                return i, []
        raise SystemExit(f"backlog item {n} not found (`kgkit backlog list --all`)")
    open_ = [i for i in items if i.get("status") in ("todo", "running")]
    naming = [i for i in open_ if any(led._resolve_id(e) == exp_id for e in i.get("exp_ids") or ())]
    if len(naming) == 1:
        return naming[0], []
    return None, naming or [i for i in open_ if i.get("status") == "running"]


def _settle_kind(led, rec: dict, given: str | None, item: dict | None, decision: str | None) -> dict:
    """The run's kind of change, settled before it is decided: ``--change-kind``, else what the run declared, else its
    backlog idea's. `kgkit ledger levers` reads it to show which kinds were never tried, and the audit tier rests on
    it, so a keep without one is refused; another decision only says how to add it."""
    from . import dag as D
    from .levers import implied_kind

    change = rec.get("change") if isinstance(rec.get("change"), dict) else {}
    kind = given or change.get("kind") or (item or {}).get("kind") or implied_kind(rec)
    if kind:
        if decision is not None and kind != change.get("kind"):
            summary = change.get("summary") or (item or {}).get("idea")
            rec = led.update(rec["id"], change=D.check_change({"summary": summary, "kind": kind}))
        return rec
    if decision is None or decision == "baseline":
        return rec
    how = f"--change-kind <{'|'.join(D.KINDS)}>"
    if decision == "keep":
        raise SystemExit(f"{rec['id']} does not say what kind of change it is, and a keep needs it: add {how}")
    print(f"note: {rec['id']} does not say what kind of change it is: `kgkit ledger change {rec['id']} {how}`")
    return rec


def cmd_exp(a):
    from .experiment import Ledger

    led = Ledger()
    _check_track_arg(a)
    if a.action == "finish":
        _exp_finish(led, a)


def cmd_errors(a):
    from .errors import cli_errors

    cli_errors(a)


def _exp_finish(led, a) -> None:
    """`exp finish <id> [decision [why...]] [--backlog n]`: compare (or reuse the comparison made when the run was
    logged), then, given a decision, record it and close the backlog item. Without a decision it records nothing:
    it prints the verdict and the call that records it."""
    from .backlog import Backlog

    decision = a.args[1].lower() if len(a.args) > 1 else None
    why = " ".join(a.args[2:]).strip()
    from .textcap import long_note

    if decision is not None and long_note(why, "decision note"):
        print(long_note(why, "decision note"))
    if decision is not None and decision not in DECISIONS:
        raise SystemExit(f"the decision is keep|discard|inconclusive|baseline, not {a.args[1]!r} (the note goes "
                         "after it)")
    try:
        rec = led.get(a.args[0])
    except KeyError as e:
        raise SystemExit(str(e.args[0]) if e.args else str(e))
    if a.track and a.track != rec.get("track"):
        rec = led.update(rec["id"], track=a.track)  # before the baseline is chosen: the line's own
    bl = Backlog(led.root)
    item, candidates = _finish_item(bl, led, rec["id"], a.backlog)
    res = base = None
    if decision != "baseline":
        try:
            base = led.get(a.parent) if a.parent else _default_base(led, rec)
        except KeyError as e:
            raise SystemExit(str(e.args[0]) if e.args else str(e))
        if base is None or base["id"] == rec["id"]:
            raise SystemExit(f"nothing to compare {rec['id']} with: {_no_baseline_yet(led, rec)}. Make it the "
                             f"baseline: `kgkit exp finish {rec['id']} baseline \"<why>\"`, or name one with "
                             "--parent <id>")
    rec = _settle_kind(led, rec, a.change_kind, item, decision)  # a missing kind is said before the paired test runs
    if base is not None:
        opts = {k: getattr(a, k) for k in _PAIRED_DESTS if getattr(a, k, None) is not None}
        if a.method != "auto":
            opts["method"] = a.method
        logged = None if opts else _logged_comparison(led, rec["id"], base["id"])
        if logged is not None and a.member and logged.get("kind") != "member":
            logged = None  # compared as a direction: judge it again as a member
        if logged is not None:
            from .compare import rejudge

            # the run was compared when it logged, often before the rest of its sweep ran: count the tries as now
            res = rejudge({**logged, "reasons": [], "flags": logged.get("flags") or []},
                          a.tries or led.tries(rec["id"], base["id"]))
            print(f"{rec['id']} vs {base['id']}: {res['decision']} ({_verdict_summary(res)}, "
                  f"{logged.get('method', 'paired')}) - compared when it was logged")
            for r in res["reasons"]:
                print(f"  {r}")
            for f in res["flags"]:
                print(f"  WARNING: {f}")
        else:
            res = exp_compare(led, rec["id"], base["id"], {**opts, "tries": a.tries, "member": a.member}, hint=False)
    suggested = res["decision"].lower() if res is not None else None
    if decision is None:
        if suggested:
            print(f"\n{_record_hint(led, rec['id'], base['id'], suggested, item['id'] if item else None)}")
        else:
            print(f"\nno verdict from the comparison: decide by hand, `kgkit exp finish {rec['id']} "
                  "keep|discard|inconclusive \"<why>\"`")
        return
    if suggested and decision != "baseline" and decision != suggested:
        print(f"note: {decision} against the comparison's {res['decision']}: the note says why")
    note = why
    if not note and res is not None:  # the numbers the decision rests on (and the verdict, when it went against it)
        note = _verdict_summary(res) + ("" if decision == suggested else f" (comparison: {res['decision']})")
    _bias_gate(led, [rec["id"]], decision, a)
    _audit_gate(led, [rec["id"]], decision, a)
    before = led.heads()
    try:
        r = led.decide(rec["id"], decision, note, parent=base["id"] if base is not None else None, member=a.member,
                       accept_bias=a.accept_bias)
    except ValueError as e:
        raise SystemExit(str(e))
    _mark_unaudited(led, [rec["id"]], a)
    print(f"{r['id']}: {r['decision']}" + (" (member)" if r.get("member") else "")
          + (f" (vs {r['parent']})" if r.get("parent") else ""))
    _decide_baseline_note(led, [r], before)
    _member_note(led, [r] if r.get("member") else [])
    if decision == "keep":
        from .errors import headline

        line = headline(led, r["id"])
        if line:
            print(line)
    if item is None:
        if candidates:
            print("backlog not updated: name the idea with --backlog <n> (open: "
                  + "; ".join(f"#{i['id']} {i['idea'][:50]}" for i in candidates) + ")")
        return
    status = "running" if decision == "inconclusive" else "done"  # an inconclusive idea gets its second seed
    i = bl.set(item["id"], exp=rec["id"], status=status, result=f"{decision}: {note}" if note else decision)
    print(f"backlog #{i['id']} {i['idea'][:60]} -> {i['status']}: {i['result']}")


def cmd_curves(a):
    """The training curves of a record (or a run's output folder): the digest, raw points, the JSON diagnosis, the
    figure, or the journey figure of several records for the showcase."""
    from . import curves as C
    from .experiment import Ledger

    led = Ledger()

    def resolve(ref):
        p = Path(ref)
        if p.is_dir():
            return p.name, C.find(p), None
        if p.is_file():  # a training log or a notebook of code that writes no trace: parsed
            return p.name, C.parse_log(C.log_text(p)), None
        try:
            rec = led.get(ref)
        except KeyError as e:
            raise SystemExit(str(e).strip("'\"")) from None
        return rec["id"], led.load_curves(rec), rec

    if a.showcase:
        from . import curveplot as CP

        try:
            ids = led.ids(a.showcase)
        except KeyError as e:
            raise SystemExit(str(e).strip("'\"")) from None
        runs = [(f"{r['id']}", led.load_curves(r)) for r in (led.get(i) for i in ids)]
        missing = [label for label, tr in runs if not tr]
        if missing:
            print(f"no training curves for {', '.join(missing)}: left out")
        out = Path(a.plot or "reports/figures") / "learning_curves.png"
        path, alt, why = CP.journey_figure([r for r in runs if r[1]], out)
        if path is None:
            raise SystemExit(f"learning_curves.png not drawn: {why}")
        print(f"wrote {path}\nalt text: {alt}")
        return
    if not a.ref:
        raise SystemExit("name a record (id or name) or a run's output folder, or give --showcase IDS")
    label, traces, rec = resolve(a.ref)
    if not traces:
        print(f"no training curves for {label}: the templates write them (TrainBudget with metric=, "
              "kgkit.curves.Trace in a loop of your own, kgkit.curves.from_boosting for GBDT, kgkit.curve_adapters for HF / Lightning / "
              "Keras); `ledger add ... --curves <out_dir|train.log>` keeps them with the record, a log parsed")
        return
    parent, parent_id = [], a.vs or (rec or {}).get("parent")
    if parent_id:
        _, parent, _ = resolve(parent_id)
    if a.fold is not None or a.series or a.stage:
        print(C.raw(traces, a.fold, a.series, a.stage), end="")
        return
    d = C.diagnose(traces, parent or None)
    if a.plot is not None:
        from . import curveplot as CP

        where = Path(a.plot) if a.plot else (led.curves_dir(rec) if rec else Path(a.ref))
        path, why = CP.run_figure(traces, where / "curves.png", parent or None, title=label, diag=d)
        d["plot"] = str(path) if path else f"skipped ({why})"
    ref_id = (rec or {}).get("id") or label
    suggestion = C.idea(d, ref_id)
    queued = None
    if suggestion and rec:
        try:
            from .backlog import Backlog

            queued = next((i for i in Backlog(led.root).items() if i.get("source") == suggestion["source"]
                           and i.get("idea") == suggestion["idea"]), None)
        except Exception:  # noqa: BLE001  - a missing or odd backlog never hides the digest
            queued = None
    if a.json:
        if suggestion:
            d["idea"] = {**suggestion, **({"backlog": queued["id"]} if queued else {})}
        print(json.dumps(d, indent=2))
        return
    print(C.digest(traces, d, parent or None, title=label, parent_id=parent_id if parent else None), end="")
    if queued:
        print(f"idea    already in the backlog: #{queued['id']} {queued['idea']} ({queued.get('status')})")
    elif suggestion:
        print("idea    if you agree, queue it (evidence, not an order):\n        " + C.idea_command(d, ref_id))


def cmd_recheck(a):
    from .recheck import main_recheck

    main_recheck(a)


def cmd_bench(a):
    from .bench import main_bench

    main_bench(a)


def cmd_speedcheck(a):
    from .speedcheck import main_speedcheck

    main_speedcheck(a)


_LEDGER_OPTIONS = [
    ("-n", dict(type=int, default=15, help="rows to show")),
    ("--parent", dict(help="the baseline experiment this one was compared against")),
    ("--truth", dict(help="FILE:COL[,COL...] target, one column per label of a multilabel target (default: "
                          "eval_truth); compare/noise: scored on the stored predictions; import/add --pred: the "
                          "score")),
    ("--folds", dict(help="FILE:COLUMN fold ids (per-fold paired scores; import: fold scores)")),
    ("--fold", dict(type=int, help="restrict to one fold (1-fold screens)")),
    ("--groups", dict(help="FILE:COLUMN groups to resample whole (patients, sessions; default eval_groups)")),
    ("--boot", dict(type=int, help="bootstrap resamples (default 1000, 300 above 20k rows)")),
    ("--method", dict(default="auto", choices=["auto", "bootstrap", "bayes", "clt"],
                      help="bootstrap; bayes (Bayesian bootstrap, weighted metrics); clt (the metric's influence "
                           "function, instant); auto: clt from 1000 units when available, else bootstrap")),
    ("--rope", dict(type=float, help="gains within +/- this are practically equivalent (default: rope in "
                                     "competition.json)")),
    ("--public-n", dict(type=int, help="rows in the public LB (default public_lb_n): noise projected to the LB's "
                                       "sample size")),
    ("--tries", dict(type=int, help="how many candidates the new run was picked from, for the best-of-N correction "
                                    "(default: its sweep's members, else its parent's children on this split)")),
    ("--metric", dict(help="kgkit metric name or alias (default: competition.json)")),
    ("--test", dict(help="test predictions (.npy or FILE:COLUMN)")),
    ("--cv", dict(type=float, help="reported CV when no --truth is given")),
    ("--source", dict(default="external", help="teammate | notebook | dataset | model | external")),
    ("--from", dict(dest="from_", metavar="[KIND:]REF",
                    help="whose work it is, for `ledger members` and the showcase's credits: KIND:owner/slug "
                         "(notebook:alice/x, dataset:alice/oof-bank, model:alice/m/pytorch/v/1, teammate:<name>); "
                         "import: a bare REF is of the source kind the import names")),
    ("--notes", dict(help="free text (add: appended to the notes words)")),
    ("--tag", dict(action="append", help="tag the record; repeatable. lb-blend: blended with public files (K-fold: "
                                         "its CV is borrowed, kept out of best CV and the CV-LB correlation; "
                                         "holdout+lb: its holdout score still counts). public-lb-fitted: fitted to "
                                         "the public labels: display only, never a baseline or a final pick, and "
                                         "`kgkit status` warns while Kaggle would auto-select it")),
    ("--remove", dict(action="store_true", help="tag: remove the tags instead of adding them")),
    ("--member", dict(action="store_true", help="decide keep: keep it as an ensemble member without making it the "
                                                "accepted baseline (its worth is tested by blending it: `kgkit blend`)")),
    ("--accept-bias", dict(metavar="WHY", help="decide keep/baseline/--member of a stack or a member that carries "
                                               "bias flags (another split, early stopping on the scored fold, fitted "
                                               "to the public LB, an oof-teacher, in-sample stack weights): the "
                                               "reason, written into the decision note")),
    ("--unaudited", dict(metavar="WHY", help="decide keep/baseline/--member without the audit the edge checks ask "
                                             "for (`kgkit audit`), with the reason: written into the record, and "
                                             "/kg-final asks for the audit again")),
    ("--track", dict(help="the model line the record belongs to (gbdt, cnn, vit-l...): each line has its own accepted "
                          "baseline. Left out: its parent's line (a blend's: ensemble; no parent: main). With "
                          "baseline: start the line")),
    ("--pred", dict(help="FILE:COL[,COL...] or .npy predictions on the evaluation set (holdout+lb: the holdout; else "
                         "OOF); the score is recomputed, the predictions stored and compared with the baseline")),
    ("--vault-pred", dict(help="FILE:COL[,COL...] (with the id column) or .npy predictions on the sealed vault's rows "
                               "(data/vault.csv): stored for `kgkit vault check`, never scored here")),
    ("--variant", dict(help="name shared by re-runs of one pipeline with other seeds (seed noise)")),
    ("--units", dict(help="a unit table (CSV / parquet / .npz with an id column): one row per image, study, "
                          "tomogram, query, problem or match, with the values the metric is built from (score; "
                          "tp/fp/fn; inter/union; ...), optional group and fold columns. The score is recomputed "
                          "from it and later runs on the same units are compared with it paired")),
    ("--units-agg", dict(choices=["mean", "ratio", "iou", "dice", "fbeta", "precision", "recall", "custom"],
                         help="the table's aggregate (default: from its column names)")),
    ("--units-param", dict(action="append", metavar="KEY=VALUE",
                           help="a parameter of the aggregate, e.g. beta=4, class_weights={\"apo\":1,\"rib\":3}, "
                                "fn=mymetric:score; repeatable")),
    ("--curves", dict(metavar="PATH", help="the run's training curves: its output folder (curves/*.jsonl, "
                                           "curve_fold*.json), or a training log or notebook (.ipynb) of code that "
                                           "writes none (HF Trainer, Keras, Lightning, tqdm, 'epoch 3 loss 0.41 val "
                                           "auc 0.91'), parsed")),
    ("--sub", dict(help="the submission file of the record (CSV or .npy): without predictions on the evaluation set, "
                        "`ledger compare` estimates the public-LB noise between two records from these files")),
    ("--ref", dict(help="compare: a record with predictions on the evaluation set, used to calibrate the labels "
                        "simulated for records that have none (default: the pair's, else the baseline)")),
    ("--dry-run", dict(action="store_true", help="sync-lb: show what would change and write nothing")),
    ("--wait", dict(metavar="EXP_ID", help="sync-lb: first wait, in this process, until Kaggle has scored a "
                                          "submission naming this record (run it in the background)")),
    ("--max-min", dict(type=float, default=20, help="sync-lb --wait: give up after this many minutes "
                                                   "(default 20; longer for a code competition)")),
    ("--top", dict(type=int, default=10, help="predictiveness: k for the k strongest records by public score and "
                                              "by CV (default 10)")),
    ("--save", dict(action="store_true", help="calibration: keep the record for the next competitions")),
    ("--records", dict(help="phase: put these existing records in the phase: an id, a list 3,7,9 or a range 12..20")),
    ("--lesson", dict(help="phase: the lesson of the phase being closed; card: of that phase (one sentence, at most "
                           "120 characters)")),
    ("--out", dict(default="journey/experiments.md", help="journey: the file to write (default "
                                                          "journey/experiments.md)")),
    ("--repo-url", dict(help="journey: web address of the repository the code links open (default: the GitHub "
                             "remote, https://github.com/<owner>/<repo>)")),
    ("--plot", dict(metavar="DIR", help="predictiveness: also write public_vs_private.png, private_over_time.png, "
                                        "cv_vs_private.png and cv_gain_vs_private_gain.png to DIR (needs matplotlib)")),
    ("--unlabelled", dict(action="store_true", help="levers: list the runs with no kind of change, to label them")),
    ("--skip", dict(metavar="KIND", help="levers: this kind cannot help on this competition (then why, in words): it "
                                         "is not brought up again")),
    ("--mermaid", dict(action="store_true", help="dag: print a Mermaid flowchart instead of the tree")),
    ("--json", dict(action="store_true", help="members: print the tree, the leaves and the summary as JSON")),
    ("--set", dict(action="append", metavar="NAME=KIND[:REF]",
                   help="members: record whose work a member is (a name or a glob of the stack's members; KIND one of "
                        "own, notebook, dataset, model, teammate, competition, external, unknown; REF owner/slug, a "
                        "teammate's name); repeatable")),
    ("--change", dict(help="the one change this run tests, in words (e.g. 'OOF target encoding of city')")),
    ("--change-kind", dict(choices=list(_dag.KINDS),
                           help="what kind of change it is: " + ", ".join(_dag.LEAK_PRONE) + " are leak-prone and "
                                "audited at any gain; " + ", ".join(k for k in _dag.KINDS if k not in _dag.LEAK_PRONE)
                                + " when the numbers look wrong")),
]
