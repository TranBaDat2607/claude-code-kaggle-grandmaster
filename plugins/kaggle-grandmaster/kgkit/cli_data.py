"""`kgkit` commands on the data: folds, vault, eda, scan, adv, score, metrics, validate and features."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .cli_common import _col, _frame, _preds, _read, _truth


def cmd_folds(a):
    from . import findings as F
    from . import state as S

    _cmd_folds(a)
    root = S.find_root()
    note = F.open_on_validation(root) if root is not None else ""
    if note:  # #177: the folds rest on what the validation questions found
        print("\n" + note)


def _cmd_folds(a):
    from .cv import assign_folds, fold_report
    from . import state as S
    from . import vault as V

    target = a.target.split(",") if a.target and "," in a.target else a.target
    root = S.find_root()
    df = _with_group(root, _read(a.train), a.group, a.id_col)
    spec = {"train": a.train, "strategy": a.strategy, "target": a.target, "group": a.group,
            "n_splits": a.n_splits, "seed": a.seed, "id_col": a.id_col, "out": a.out}
    report_target = target if isinstance(target, str) else None
    if root is not None and V.sealed(root):  # the train file has no vault rows: the split keeps naming them
        _folds_sealed(root, df, spec, a, report_target)
        return
    vault = None if getattr(a, "no_vault", False) else getattr(a, "vault", None)
    if vault and "artifacts" in Path(a.train).parts:  # a profile table: sealing it would leave the labels in data/
        raise SystemExit(f"--vault takes its rows out of the file it reads, and {a.train} is a copy: name the training "
                         "file (`kgkit folds data/train.csv ... --vault FRAC`); its --group may be a profile column")
    if vault and root is not None:
        why = _vault_skip(root, df, a, vault, target)
        if why is None:
            m = V.seal(root, vault, train=a.train, target=a.target, group=a.group, time_col=a.time_col,
                       id_col=a.id_col, seed=a.vault_seed, budget=a.vault_budget, spec=spec, folds_out=a.out)
            rest = _with_group(root, _read(a.train), a.group, a.id_col)
            folds = pd_read_folds(root, m)
            rest["fold"] = folds
            print(fold_report(rest, "fold", target=report_target, group=a.group))
            print(f"\nwrote {a.out} ({len(rest)} rows in {a.n_splits} folds + {m['n_rows']} vault rows, "
                  f"strategy={a.strategy}, seed={a.seed})")
            print(_sealed_text(root, m))
            return
        print(why)
    elif vault:
        print("note: --vault needs a competition workspace (`kgkit init`): no vault sealed")
    folds = assign_folds(df, a.n_splits, a.strategy, target=target, group=a.group, seed=a.seed)
    df["fold"] = folds
    keep = [c for c in [a.id_col] if c and c in df.columns] + ["fold"]
    df[keep].to_csv(a.out, index=False)
    if root is not None:  # remember how the split was made, so `kgkit recheck` can re-draw it with another seed
        (root / S.STATE_DIR / "folds_spec.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    print(fold_report(df, "fold", target=report_target, group=a.group))
    print(f"\nwrote {a.out} ({len(df)} rows, strategy={a.strategy}, seed={a.seed})")


def _with_group(root, df, group: str | None, id_col: str | None):
    if not group or group in df.columns:
        return df
    from .unitprofile import with_group

    return with_group(root, df, group, id_col)


def pd_read_folds(root, m: dict):
    """The folds of the visible training rows, from the split a seal wrote (its vault rows left out)."""
    import pandas as pd

    from . import vault as V

    f = pd.read_csv(root / m["folds"])
    return f.loc[f["fold"] != V.VAULT, "fold"].to_numpy()


def _vault_skip(root, df, a, frac: float, target) -> str | None:
    """Why `kgkit folds --vault` does not seal here (and what to do), or None to seal."""
    from . import vault as V

    if not a.id_col or a.id_col not in df.columns:
        return ("note: no vault sealed: it needs an id column (--id-col), which names the vault rows in the split so a "
                "remote run on the original data can drop them")
    if V._records_in_play(root):
        return ("note: no vault sealed: records are already logged on the current folds, and sealing re-draws the "
                "split. `kgkit vault seal --reset-comparisons` seals one anyway")
    small = V.small_reason(df, frac, target, a.group)
    if small:
        return (f"SMALL DATA: no vault sealed yet: {small}, which may be too noisy to judge anything. Measure it "
                "first: train two quick pipelines on these folds (the template, and the template with --model "
                "linear), then `kgkit vault size --exp <template run> --vs <linear run>`: it says which fraction "
                "confirms a real gain. Ask the user before sealing a larger fraction (`kgkit vault seal --frac F`) or "
                "none.")
    return None


def _sealed_text(root, m: dict) -> str:
    from . import vault as V

    unit = f" ({m['n_units']} {m['unit']})" if m.get("unit") != "rows" else ""
    pre = (f"\n{m['pre_vault_records']} earlier record(s) marked pre_vault: they scored rows the vault took, so none "
           "is a baseline, the best CV or a final pick again; re-run the baseline on the new split"
           if m.get("pre_vault_records") else "")
    zips = V._zip_note(root)
    return (f"\nVAULT sealed: {m['n_rows']} rows{unit}, {float(m['frac']):.0%} of the training set. Their labels "
            f"left the workspace (the hook denies reading them); data/vault.csv has their features, and the "
            f"templates predict it like the test set. `kgkit vault check <id>` answers PASS or FAIL only, "
            f"{m['budget']} checks in all: spend them on final candidates, after the CV gate and `kgkit recheck`."
            + pre + (f"\n{zips}" if zips else ""))


def _folds_sealed(root, df, spec: dict, a, report_target) -> None:
    """`kgkit folds` with a sealed vault: re-draw the visible rows' folds, keep the vault rows as VAULT."""
    import pandas as pd

    from . import vault as V
    from .cv import fold_report

    m = V.meta(root)
    old = pd.read_csv(root / m["folds"])
    ids = old.loc[old["fold"] == V.VAULT, m["id_col"]].to_numpy()
    spec = {**spec, "id_col": spec.get("id_col") or m["id_col"], "out": a.out,
            "vault": {"frac": m["frac"], "seed": m["seed"], "time_col": m.get("time_col")}}
    folds = V.write_folds(root, df, spec, a.out, vault_ids=ids)
    (root / ".kaggle-gm" / "folds_spec.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    df["fold"] = folds
    print(fold_report(df, "fold", target=report_target, group=a.group))
    print(f"\nwrote {a.out} ({len(df)} rows + the {len(ids)} vault rows, strategy={a.strategy}, seed={a.seed}); the "
          "vault stays sealed")


def cmd_vault(a):
    """`kgkit vault seal|size|check|status|open`: the sealed vault split (#141, kgkit.vault)."""
    from . import state as S
    from . import vault as V
    from .experiment import Ledger

    root = S.find_root()
    if root is None:
        raise SystemExit("not inside a competition workspace (`kgkit init`)")
    if a.action == "seal":
        m = V.seal(root, a.frac, train=a.train, target=a.target, group=a.group, time_col=a.time_col,
                   id_col=a.id_col, seed=a.seed, budget=a.budget, reset=a.reset_comparisons,
                   folds_out=a.out)
        print(_sealed_text(root, m))
        if m.get("mode") == "holdout":
            print("holdout+lb: the holdout file lost the vault rows (earlier holdout scores are not comparable). Log "
                  "each pipeline's predictions on data/vault.csv's ids: `kgkit ledger add <name> auto --pred ... "
                  "--vault-pred FILE:ID,PRED`")
    elif a.action == "size":
        print(V.format_size(V.size(root, a.exp, a.vs, tuple(float(x) for x in a.fracs.split(",")))))
    elif a.action == "check":
        print(V.format_check(V.check(root, a.id, a.against)))
    elif a.action == "status":
        line = V.status_line(root, Ledger(root).records())
        if not line:
            print("no vault in this workspace: `kgkit folds ... --vault 0.1` (a new workspace) or `kgkit vault seal`")
            return
        print(line)
        m = V.meta(root)
        print(f"mode {m.get('mode')}, sealed {m.get('sealed_at')}, {m.get('n_rows')} rows, vault_hash "
              f"{m.get('vault_hash')}")
        for c in V.checks(m):
            print(f"  {c.get('time')}  {c.get('exp')} vs {c.get('against')}"
                  + (f" (baseline {c['baseline']})" if c.get("baseline") else "") + f": {c.get('result')}")
        for i, why in V.overrides(root).items():
            print(f"  accepted without a pass: {i} ({why})")
    elif a.action == "open":
        st = S.load(root)
        m = V.open_vault(root)
        print(f"vault opened: its {m['n_rows']} rows are back in "
              + ("the holdout file" if m.get("mode") == "holdout" else
                 f"{m['train']} and train every fold (fold -1 in the split, scored by none)")
              + "; no more checks.")
        led = Ledger(root)
        for ref in (st.final_picks if st else []) or []:
            try:
                r = led.get(ref)
            except KeyError:
                continue
            print(f"  retrain {r['id']} on all rows: {r.get('cmd') or '(no command on file: re-run its pipeline)'}")
        print("The retrained runs are what ship; their CV is on the same scored rows but they trained on more, so "
              "submit them as the finals' files.")


def cmd_eda(a):
    from . import eda
    from . import state as S
    from .scans import _scan_folds

    root = S.find_root()
    st = S.load(root) if root else None
    target = a.target or (st.target if st else None) or None
    id_col = a.id_col or (st.id_col if st else None) or None
    tr = _read(a.train)
    te = _read(a.test) if a.test else None
    orig = _read(a.original) if a.original else None
    folds_spec = a.folds
    if folds_spec is None and root and (root / "data" / "folds.csv").is_file():
        folds_spec = str(root / "data" / "folds.csv")
    folds = None
    if folds_spec and not a.quick and target:
        try:
            folds = _scan_folds(folds_spec, tr, id_col)
        except SystemExit as e:
            print(f"eda: {e} - halves drawn at random instead")
    rep = eda.report(tr, te, target, id_col, original=orig, kind=a.target_kind, folds=folds, sample=a.sample,
                     quick=a.quick)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(rep, encoding="utf-8")
        print(f"wrote {a.out}")
    print(rep)


def cmd_scan(a):
    from .scans import cli_scan

    cli_scan(a)


def cmd_profile(a):
    from .unitprofile import cli_profile

    cli_profile(a)


def cmd_adv(a):
    from .adversarial import adversarial_validation

    tr, te = _read(a.train), _read(a.test)
    drop = set(a.drop.split(",")) if a.drop else set()
    feats = [c for c in tr.columns if c in te.columns and c not in drop]
    res = adversarial_validation(tr, te, feats, n_splits=a.n_splits)
    print(f"adversarial AUC: {res['auc']:.4f}  (folds: {', '.join(f'{x:.3f}' for x in res['fold_aucs'])})")
    from . import state as S

    st = S.load()
    if st is not None:  # the resolution check reads it: a strong shift means CV does not resolve small gains
        st.adv_auc = round(float(res["auc"]), 4)
        st.save(S.find_root())
    verdict = ("no meaningful shift" if res["auc"] < 0.6 else "moderate shift — inspect top features" if res["auc"] < 0.8
               else "STRONG shift — CV may not track LB; investigate before modelling")
    print(f"verdict: {verdict}\n\ntop drifting features (AUC drop when permuted):")
    print(res["importance"].head(15).to_string(index=False))
    if a.save_p:
        import pandas as pd

        pd.DataFrame({"p_test": res["p_test"]}).to_csv(a.save_p, index=False)
        print(f"\nwrote per-train-row p(test) to {a.save_p}")


def cmd_score(a):
    from . import metrics as M
    from . import state as S

    st = S.load()
    tdf, tcols = _frame(a.truth)
    y = tdf[tcols].to_numpy()
    p = _preds(a.pred, a.truth, st.id_col if st else "")
    print(f"{a.metric}: {M.score(a.metric, y[:, 0] if len(tcols) == 1 else y, p):.6f}")


def cmd_metrics(a):
    from . import metrics as M

    for m in M.list_metrics():
        aliases = M.aliases_of(m.name)
        print(f"{m.name:20s} {'max' if m.greater_is_better else 'min'}  {m.kind:8s} {m.description}"
              + (f"  [aliases: {', '.join(aliases)}]" if aliases else ""))


def cmd_features(a):
    import numpy as np
    import pandas as pd

    from . import featsearch as FS
    from . import state as S

    st = S.load()
    train = _read(a.train)
    target = a.target or (st.target if st else None)
    if not target:
        raise SystemExit("--target required")
    y = _truth(f"{a.train}:{target}") if not a.truth else _truth(a.truth)
    folds = _col(a.folds).to_numpy()
    test = _read(a.test) if a.test else None
    id_col = a.id_col or (st.id_col if st else None)
    drop = {target, id_col, "fold"} | set((a.drop or "").split(","))
    cols = [c for c in train.columns if c not in drop]
    is_num = {c: pd.api.types.is_numeric_dtype(train[c]) and not pd.api.types.is_bool_dtype(train[c]) for c in cols}
    # integer columns with few distinct values are usually codes: use them as group keys too (they stay numeric)
    int_codes = [c for c in cols if is_num[c] and train[c].nunique() <= 200
                 and np.allclose(train[c].dropna() % 1, 0)]
    cats = a.cat.split(",") if a.cat else [c for c in cols if not is_num[c]] + int_codes
    nums = a.num.split(",") if a.num else [c for c in cols if is_num[c]]
    print(f"categorical keys: {', '.join(cats) or '-'}\nnumeric: {', '.join(nums) or '-'}  (override with --cat/--num)")
    metric = a.metric or (st.metric if st else None)
    if not metric:
        raise SystemExit("--metric required (no competition state found)")
    specs = FS.generate_specs(cats, nums, kinds=a.kinds.split(","), aggs=a.aggs.split(","),
                              max_candidates=a.max_candidates, seed=a.seed)
    print(f"{len(specs)} candidates from {len(cats)} categorical x {len(nums)} numeric columns")
    recheck = None
    if a.recheck_seed is not None:
        from .cv import assign_folds

        k = len(set(folds[folds >= 0].tolist()))
        df = pd.DataFrame({"__y": y, "__g": train[a.group].to_numpy() if a.group else 0})
        recheck = assign_folds(df, k, "auto", target="__y", group="__g" if a.group else None, seed=a.recheck_seed)
        if (recheck == folds).all():
            print("WARNING: the recheck split equals the screening split (deterministic splitter); recheck skipped")
            recheck = None
    if a.device == "cuda" and (a.model == "lgbm" or (a.model == "auto" and not FS._have("xgboost")
                                                    and FS._have_lgbm())):
        print(FS.lightgbm_device_params("cuda")[1])
    res = FS.feature_search(train, y, folds, cats, nums, metric, base_cols=list(dict.fromkeys(cats + nums)),
                            test=test, specs=specs,
                            batch_size=a.batch, max_batches=a.max_batches,
                            screen_folds=[int(x) for x in a.screen_folds.split(",")] if a.screen_folds else None,
                            model=a.model, time_budget_s=a.minutes * 60 if a.minutes else None,
                            recheck_folds=recheck, seed=a.seed, device=a.device)
    out = FS.save_specs(a.out, res)
    md = Path(a.out).with_suffix(".md")
    md.write_text(FS.report(res), encoding="utf-8")
    print(FS.report(res).split("## Kept features")[0])
    print(f"wrote {out} and {md}")


def cmd_validate(a):
    from .submission import format_report, validate_submission

    metric = a.metric
    if metric is None:
        from . import state as S

        st = S.load()
        metric = st.metric if st and st.metric else None
    res = validate_submission(a.sub, a.sample, a.id_col, a.prob_cols.split(",") if a.prob_cols else None, metric)
    print(format_report(res))
    sys.exit(0 if res["ok"] else 1)
