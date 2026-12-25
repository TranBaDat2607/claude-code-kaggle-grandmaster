"""Does the accepted baseline's gain survive a fresh fold split?

After dozens of keep/discard decisions on the same frozen folds, part of the measured progress is
selection noise: changes that happened to land positive on *these* folds. The test is to re-draw
the folds with the same strategy and a different seed, re-run the old and the current pipeline on
the new split, and compare. A real gain survives, while an overfit one shrinks or vanishes.

    kgkit recheck --seed 7 \\
        --run "git stash && python src/train_gbdt.py --name root_rc; git stash pop" \\
        --run "python src/train_gbdt.py --name base_rc" \\
        --exp 0001 0042 --truth data/train.csv:target

Each ``--run`` is a shell command that trains one pipeline and logs one ledger record (the plugin's
templates do). It runs with ``KG_FOLDS_FILE`` pointing at the re-drawn split (``{folds}`` in the
command is replaced by its path too) and ``KG_RECHECK=<seed>``, so its record is tagged and never
becomes a baseline or "best CV". The first run is the reference (old pipeline), the last is the
current one. ``--exp OLD NEW`` gives the original-split records for the before/after report.

The split recipe comes from ``.kaggle-gm/folds_spec.json``, which ``kgkit folds`` writes.

``--chain <id>`` rechecks every kept step of the lineage behind ``<id>`` (#165): many decisions on the same folds
make CV optimistic, and raising the bar would throw away real small gains, so each step is re-run on the fresh split
from the command its record kept, and the report says which steps held, shrank or were lost. Without ``--execute``
it prints the plan; records already re-run on that seed (``recheck_of``) are reused, so a run can be resumed.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from . import evalset as E
from . import state as S
from .compare import _phi, compare_folds, format_comparison, paired_bootstrap, verdict
from .evalset import fmt_gain
from .experiment import Ledger


def folds_spec(root: Path) -> dict:
    p = root / S.STATE_DIR / "folds_spec.json"
    if not p.is_file():
        raise SystemExit("no .kaggle-gm/folds_spec.json: re-create the frozen folds once with `kgkit folds ...` "
                         "(it records the recipe), or pass --strategy/--target/--group to recheck")
    return json.loads(p.read_text(encoding="utf-8"))


def redraw(root: Path, spec: dict, seed: int) -> Path:
    """Write data/folds_recheck_s<seed>.csv with the frozen split's recipe and a new seed."""
    from .cv import assign_folds

    train = pd.read_csv(root / spec["train"]) if not Path(spec["train"]).is_absolute() else pd.read_csv(spec["train"])
    target = spec.get("target")
    target = target.split(",") if target and "," in target else target
    if spec.get("group") and spec["group"] not in train.columns:  # a column of the profile table, as the first split
        from .unitprofile import with_group

        train = with_group(root, train, spec["group"], spec.get("id_col"))
    folds = assign_folds(train, int(spec.get("n_splits") or 5), spec.get("strategy") or "auto", target=target,
                         group=spec.get("group"), seed=seed)
    orig_path = root / (spec.get("out") or "data/folds.csv")
    if orig_path.is_file():
        orig = pd.read_csv(orig_path)["fold"].to_numpy()
        orig = orig[orig != -2]  # kgkit.vault.VAULT rows are in no fold
        if len(orig) == len(folds) and (orig == folds).all():
            raise SystemExit(f"strategy {spec.get('strategy')!r} produced the identical split for seed {seed} "
                             "(a deterministic splitter such as GroupKFold): pass --strategy stratified_group "
                             "(seeded) for the recheck")
    out = root / "data" / f"folds_recheck_s{seed}.csv"
    df = pd.DataFrame({"fold": folds})
    id_col = spec.get("id_col")
    if id_col and id_col in train.columns:
        df.insert(0, id_col, train[id_col].to_numpy())
        from . import vault as V

        if V.sealed(root) and orig_path.is_file():  # the vault stays out of the re-drawn split too
            old = pd.read_csv(orig_path)
            if id_col in old.columns:
                df = pd.concat([df, old.loc[old["fold"] == V.VAULT, [id_col, "fold"]]], ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out


def run_pipelines(root: Path, cmds: list[str], folds_path: Path, seed: int, kgkit_home: str | None = None) -> list[dict]:
    """Run each command on the re-drawn split; return the last ledger record each one added."""
    led = Ledger(root)
    env = dict(os.environ, KG_FOLDS_FILE=str(folds_path), KG_RECHECK=str(seed))
    home = kgkit_home or str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(p for p in [home, env.get("PYTHONPATH", "")] if p)
    env.setdefault("KGKIT_HOME", home)
    recs = []
    for i, cmd in enumerate(cmds):
        n0 = len(led.records())
        cmd = cmd.replace("{folds}", str(folds_path))
        print(f"[recheck] run {i + 1}/{len(cmds)}: {cmd}", flush=True)
        r = subprocess.run(cmd, shell=True, cwd=root, env=env)
        if r.returncode != 0:
            raise SystemExit(f"[recheck] command failed (exit {r.returncode}): {cmd}")
        new = led.records()[n0:]
        if not new:
            raise SystemExit(f"[recheck] the command logged nothing to the ledger: {cmd}")
        rec = new[-1]
        if not rec.get("recheck"):
            led.update(rec["id"], recheck=str(seed))
            rec = led.get(rec["id"])
        recs.append(rec)
        print(f"[recheck]   -> {rec['id']} CV {rec['cv']:.5f}", flush=True)
    return recs


def report(old_rc: dict, new_rc: dict, gib: bool, orig: tuple[dict, dict] | None = None, boot: dict | None = None) -> str:
    rc = compare_folds(new_rc["fold_scores"], old_rc["fold_scores"], gib) if (
        old_rc.get("fold_scores") and new_rc.get("fold_scores")
        and len(old_rc["fold_scores"]) == len(new_rc["fold_scores"])) else None
    v = verdict(rc, boot)
    lines = ["# Recheck on a fresh fold split", "", format_comparison(new_rc["id"], old_rc["id"], v)]
    if orig is not None:
        o_old, o_new = orig
        o = (o_new["cv"] - o_old["cv"]) * (1 if gib else -1)
        r_gain = v["gain"]
        kept = r_gain / o if o > 0 else float("nan")
        lines += ["", f"original split: {o_old['id']} -> {o_new['id']} gain {fmt_gain(o)}",
                  f"fresh split:    gain {fmt_gain(r_gain)} ({kept:.0%} of the original gain survived)" if o > 0
                  else f"fresh split:    gain {fmt_gain(r_gain)}"]
        if o <= 0:
            lines.append("VERDICT: nothing to recheck - the current pipeline was not better than the old one on the "
                         "frozen split either (check the order: --exp OLD NEW, old --run first).")
        elif r_gain <= 0 or v["decision"] == "DISCARD":
            lines.append("VERDICT: the gain did NOT survive. The progress on the frozen folds was largely selection "
                         "noise: reverse-ablate the marginal KEEPs (`kgkit ledger lineage`).")
        elif kept < 0.5:
            lines.append("VERDICT: the gain shrank by more than half. The CV is optimistic: trust only the big steps "
                         "and reverse-ablate the marginal ones.")
        else:
            lines.append("VERDICT: the gain holds on an independent split.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------- the accepted chain (#165)
def chain(led: Ledger, exp_id: str) -> list[dict]:
    """The kept records of the lineage behind ``exp_id`` (itself included), oldest first."""
    return [r for r in led.lineage(exp_id) if r.get("decision") in E.ACCEPTED and not r.get("recheck")]


def rerun_of(led: Ledger, orig_id: str, seed: int) -> dict | None:
    hits = [r for r in led.records() if r.get("recheck_of") == orig_id and str(r.get("recheck")) == str(seed)]
    return hits[-1] if hits else None


def rerun_command(rec: dict) -> tuple[str | None, str]:
    """The command that re-runs a record on the fresh split, or (None, why not). ``python`` becomes this interpreter,
    so the command runs the same environment on every OS."""
    if rec.get("model") == "blend" or (rec.get("params") or {}).get("members"):
        return None, "a blend: re-blend its members once they are re-run"
    cmd = rec.get("cmd")
    if not cmd:
        return None, "no command recorded (logged by hand or imported)"
    if cmd.startswith("python "):
        cmd = f'"{sys.executable}" ' + cmd[len("python "):]
    return cmd, ""


def _step(parent: dict, child: dict, fresh: dict, gib: bool) -> tuple[str, str | None]:
    sign = 1 if gib else -1
    head = f"{parent['id']} -> {child['id']}"
    orig = (child["cv"] - parent["cv"]) * sign if all(isinstance(r.get("cv"), (int, float)) for r in (parent, child))         else None
    fp, fc = fresh.get(parent["id"]), fresh.get(child["id"])
    if fp is None or fc is None:
        missing = [r["id"] for r in (parent, child) if fresh.get(r["id"]) is None]
        return f"{head}: not re-runnable here ({', '.join(missing)} not re-run on the fresh split)", None
    folds = (compare_folds(fc["fold_scores"], fp["fold_scores"], gib) if fp.get("fold_scores") and fc.get("fold_scores")
             and len(fp["fold_scores"]) == len(fc["fold_scores"]) else None)
    gain = folds["gain"] if folds is not None else (fc["cv"] - fp["cv"]) * sign
    p = (f", P(gain>0) {_phi(folds['t']):.2f}" if folds is not None and folds["t"] == folds["t"] else "")
    if gain <= 0:
        status = "LOST"
    elif orig is not None and orig > 0 and gain < 0.5 * orig:
        status = "SHRANK"
    else:
        status = "HELD"
    was = f"{fmt_gain(orig)}" if orig is not None else "?"
    return f"{head}: {status} (frozen split {was}, fresh split {fmt_gain(gain)}{p})", status


def main_chain(a, root: Path, st, path: Path) -> None:
    led = Ledger(root)
    try:
        steps = chain(led, a.chain)
    except KeyError as e:
        raise SystemExit(str(e.args[0]) if e.args else str(e))
    if len(steps) < 2:
        raise SystemExit(f"nothing to recheck: {a.chain} has no kept ancestor (`kgkit ledger lineage {a.chain}`)")
    fresh, todo = {}, []
    print(f"[recheck] the accepted chain behind {steps[-1]['id']}: {len(steps)} kept record(s)")
    for r in steps:
        got = rerun_of(led, r["id"], a.seed)
        cmd, why = rerun_command(r)
        if got is not None:
            fresh[r["id"]] = got
            print(f"  {r['id']}: re-run already ({got['id']})")
        elif cmd is None:
            print(f"  {r['id']}: not re-runnable ({why})")
        else:
            todo.append((r, cmd))
            print(f"  {r['id']}: {cmd}")
    if todo and not a.execute:
        print(f"nothing run: `kgkit recheck --chain {a.chain} --seed {a.seed} --execute` runs the {len(todo)} "
              f"command(s) above on {path.relative_to(root).as_posix()} (KG_FOLDS_FILE), each logged as a recheck "
              "record that never becomes a baseline")
        return
    for r, cmd in todo:
        rec = run_pipelines(root, [cmd], path, a.seed)[0]
        fresh[r["id"]] = led.update(rec["id"], recheck_of=r["id"])
    gib = st.greater_is_better if st else True
    lines = [f"# Recheck of the accepted chain behind {steps[-1]['id']} on a fresh fold split (seed {a.seed})", ""]
    results = [_step(p, c, fresh, gib) for p, c in zip(steps, steps[1:])]
    lines += [f"- {text}" for text, _ in results]
    ran = [s for _, s in results if s is not None]
    held = sum(1 for s in ran if s == "HELD")
    lines += ["", f"{held} of {len(ran)} re-run step(s) held on the fresh split."]
    if any(s in ("LOST", "SHRANK") for s in ran):
        lines.append("A LOST or SHRANK step was largely selection noise on the frozen folds: reverse-ablate it "
                     "(`kgkit ledger lineage`), and treat what was built on it as provisional.")
    text = "\n".join(lines)
    print(text)
    out = root / "reports" / f"recheck_chain_s{a.seed}.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    print(f"\nwrote {out.relative_to(root).as_posix()}", file=sys.stderr)


def main_recheck(a) -> None:
    root = S.find_root()
    if root is None:
        raise SystemExit("not inside a competition workspace")
    st = S.load(root)
    gib = st.greater_is_better if st else True
    have_spec = (root / S.STATE_DIR / "folds_spec.json").is_file()
    if not have_spec and not a.strategy:
        folds_spec(root)  # raises with instructions
    spec = dict(folds_spec(root)) if have_spec else {"train": "data/train.csv", "out": "data/folds.csv",
                                                      "id_col": st.id_col if st else None}
    for k in ("strategy", "target", "group", "n_splits", "train", "id_col"):  # explicit flags override the recipe
        if getattr(a, k, None):
            spec[k] = getattr(a, k)
    path = redraw(root, spec, a.seed)
    print(f"[recheck] re-drawn split: {path.relative_to(root)} (strategy {spec.get('strategy')}, seed {a.seed})")
    if getattr(a, "chain", None):
        main_chain(a, root, st, path)
        return
    if not a.run and not a.existing:
        print("no --run commands: train the old and the current pipeline with KG_FOLDS_FILE pointing at this file, "
              "then rerun with --existing <old_id> <new_id>")
        return
    led = Ledger(root)
    if a.existing:
        old_rc, new_rc = led.get(a.existing[0]), led.get(a.existing[1])
    else:
        if len(a.run) < 2:
            raise SystemExit("need two --run commands: the old pipeline first, the current one last")
        recs = run_pipelines(root, a.run, path, a.seed)
        old_rc, new_rc = recs[0], recs[-1]
    boot = None
    if a.truth and old_rc.get("oof_path") and new_rc.get("oof_path"):
        from .cli_common import _truth

        boot = paired_bootstrap(_truth(a.truth), led.load_oof(new_rc["id"]), led.load_oof(old_rc["id"]),
                                (st.metric if st else None) or a.metric, n_boot=a.boot)
    orig = (led.get(a.exp[0]), led.get(a.exp[1])) if a.exp else None
    text = report(old_rc, new_rc, gib, orig, boot)
    print(text)
    out = root / "reports" / f"recheck_s{a.seed}.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    print(f"\nwrote {out.relative_to(root)}", file=sys.stderr)
