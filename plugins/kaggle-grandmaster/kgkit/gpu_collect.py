"""A finished kernel brought back: its outputs, the ledger import, GPU-hour accounting and the diagnosis.

Split out of gpu.py, which re-exports every name here: code here reaches gpu.py's names as ``G.name``
when it runs, so a test's monkeypatch of ``gpu.name`` reaches it too."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

from . import filelock as FL
from . import state as S


# ----------------------------------------------------------------------------- collect
def _next_exp_num(ledger_path: Path) -> int:
    nums = [0]
    if ledger_path.is_file():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            try:
                head = json.loads(line)["id"].split("_")[0]
            except (ValueError, KeyError):
                continue
            if head.isdigit():
                nums.append(int(head))
    return max(nums) + 1


def _merge_tree(src: Path, dst: Path) -> int:
    n = 0
    for p in src.rglob("*"):
        if p.is_file():
            q = dst / p.relative_to(src)
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, q)
            n += 1
    return n


def import_ledger(root: Path, out: Path, report: dict, kernel: str, version: int | None) -> list[dict]:
    """Append the remote run's ledger records to the local ledger with fresh ids (idempotent), holding the ledger's
    lock so a run logging locally meanwhile cannot take the same ids (#126)."""
    with FL.locked(root / S.STATE_DIR / "ledger.jsonl"):
        return _import_ledger(root, out, report, kernel, version)


def _import_ledger(root: Path, out: Path, report: dict, kernel: str, version: int | None) -> list[dict]:
    lp = root / S.STATE_DIR / "ledger.jsonl"
    existing = []
    if lp.is_file():
        existing = [json.loads(l) for l in lp.read_text(encoding="utf-8").splitlines() if l.strip()]
    seen = {(r.get("remote") or {}).get("key") for r in existing}
    gpu_h = round(report.get("elapsed_s", 0) / 3600, 3)
    used_key = G.hours_key(report_resource(report))
    imported = []
    for rec in report.get("ledger", []):
        key = f"{report.get('build_id') or kernel}:{rec['id']}"
        if key in seen:
            continue
        num = _next_exp_num(lp)
        new_id = f"{num:04d}_{rec['id'].split('_', 1)[1] if '_' in rec['id'] else G._slug(rec['name'])}"
        old_id = rec["id"]
        src_art = out / "artifacts" / old_id
        if src_art.is_dir():
            _merge_tree(src_art, root / "artifacts" / new_id)
        for k in ("oof_path", "test_path", "holdout_path", "vault_path"):
            if rec.get(k):
                rec[k] = rec[k].replace(f"artifacts/{old_id}/", f"artifacts/{new_id}/")
        cur = rec.get("curves")
        if isinstance(cur, dict):  # the training curves came with the artifacts (kgkit.curves)
            for k in ("path", "plot"):
                if isinstance(cur.get(k), str):
                    cur[k] = cur[k].replace(f"artifacts/{old_id}/", f"artifacts/{new_id}/").replace(
                        f"artifacts/{old_id}", f"artifacts/{new_id}")
        if rec.get("submission"):
            src_sub = out / "subs" / f"{old_id}.csv"
            if src_sub.is_file():
                (root / "subs").mkdir(exist_ok=True)
                shutil.copy2(src_sub, root / "subs" / f"{new_id}.csv")
                rec["submission"] = f"subs/{new_id}.csv"
            else:
                rec["submission"] = None
        if report.get("git_snapshot"):
            rec["git_snapshot"] = report["git_snapshot"]
        else:
            rec.pop("git_snapshot", None)
        rec.update(id=new_id, git_commit=report.get("git_commit"), git_dirty=report.get("git_dirty"),
                   **{used_key: gpu_h},
                   remote={"key": key, "kernel": kernel, "version": version, "remote_id": old_id,
                           "accelerator": report.get("accelerator"), "gpus": report.get("gpus"),
                           used_key: gpu_h, "gpu_util": report.get("gpu_util")})
        lp.parent.mkdir(parents=True, exist_ok=True)
        with lp.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        imported.append(rec)
    return imported


def _baseline_fold_score(root: Path, ref: str | None, fold: int) -> tuple[str | None, float | None, float | None]:
    """(baseline id, its score on ``fold``, its fold std) for a ledger id/name, or the accepted baseline."""
    lp = root / S.STATE_DIR / "ledger.jsonl"
    if not lp.is_file():
        return None, None, None
    recs = []
    for line in lp.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("fold_scores") and r.get("model") != "blend":
            recs.append(r)
    if not ref or ref in ("best", "baseline"):
        st = S.load(root)
        gib = st.greater_is_better if st else True
        cands = [r for r in recs if isinstance(r.get("cv"), (int, float))]
        rec = G._accepted_or_best(cands, gib)
    else:
        rec = next((r for r in reversed(recs) if r.get("id") == ref or r.get("name") == ref), None)
    if rec is None or fold >= len(rec["fold_scores"]):
        return None, None, None
    return rec["id"], rec["fold_scores"][fold], rec.get("cv_std")


def report_resource(report: dict) -> str:
    return report.get("resource") or G.resource_of(report.get("accelerator"))


MIN_DIAG_S, MIN_DIAG_SAMPLES = 1200, 20


def diagnose(report: dict) -> list[str]:
    """Findings for a finished remote run: inputs it did not have, then quota efficiency."""
    out = []
    rows = report.get("inputs") or []
    lost = [f"{r['source']} ({r['error']})" for r in rows if r.get("error")]
    if lost:
        out.append("inputs the run did not have: " + "; ".join(lost) + " - `gpu push` prints the inputs Kaggle "
                   "could not attach, and a kernel's output is bound when the kernel reading it is pushed")
    skipped = [f"{e} from {r['source']} (already {why})" for r in rows for e, why in (r.get("skipped") or {}).items()]
    if skipped:
        more = f"; {len(skipped) - 8} more in kg_run.json" if len(skipped) > 8 else ""
        out.append(f"{len(skipped)} input entries were not linked, as the name was already taken: "
                   + "; ".join(skipped[:8]) + more + ". Give each input its own folder: `gpu build --input-layout "
                   "nested` (data/ext/<slug>/, kernel outputs data/ext/kout-<slug>/) or `--dataset "
                   "<owner>/<slug>=data/<folder>`")
    util = report.get("gpu_util") or {}
    gpus = report.get("gpus") or []
    elapsed = report.get("elapsed_s")
    samples = max((u.get("n") or 0 for u in util.values()), default=None) if util else None
    if any(u.get("n") is None for u in util.values()):
        samples = None
    if report_resource(report) != "GPU":
        util = {}
    elif (elapsed is not None and elapsed < MIN_DIAG_S) or (samples is not None and samples < MIN_DIAG_SAMPLES):
        if util:
            out.append(f"too short to diagnose GPU utilisation ({(elapsed or 0) / 60:.0f} min, {samples or 0} "
                       "samples, mostly start-up: installs, downloads, model build); judge throughput on a run "
                       f"of >= {MIN_DIAG_S // 60} min")
        util = {}
    busy = [u for u in util.values() if u.get("util_mean", 0) > 5]
    if len(gpus) >= 2 and util and len(busy) < 2:
        out.append("only one GPU did work: the second T4 was idle for this quota hour - give every session >= 2 "
                   "tasks (2 folds, or two 1-fold screens via --extra-job)")
    means = [u["util_mean"] for u in busy]
    if means and min(means) < 60:
        out.append(f"GPU utilisation {min(means):.0f}% (mean): input-bound. Kaggle GPU sessions have few CPU cores "
                   "(typically 4) - pre-resize/cache inputs in a CPU kernel or locally (no GPU quota), use uint8 "
                   "tensors, GPU-side augmentation, fewer/cheaper CPU transforms")
    if report.get("deadline_hit"):
        out.append("hit the session deadline: resume from this output with `gpu build ... --resume-from "
                   "<this kernel>` (finished folds are skipped, timed-out folds continue from their checkpoint)")
    statuses = [s for j in report.get("jobs", []) for s in j.get("fold_status", {}).values()]
    secs = [s["seconds"] for s in statuses if s.get("status") == "done" and s.get("seconds")]
    if secs:
        per_fold_h = sum(secs) / len(secs) / 3600
        par = max(1, len(gpus))
        out.append(f"cost: {per_fold_h:.2f}h wall per fold = {per_fold_h / par:.2f} quota-hours per fold with "
                   f"{par} GPU(s) busy")
    for j in report.get("jobs", []):
        status = j.get("fold_status", {})
        pruned = [k for k, s in status.items() if s.get("status") == "pruned"]
        if pruned:
            why = next((status[k].get("reason") for k in pruned if status[k].get("reason")), None)
            out.append(f"{j['name']}: pruned on folds {pruned} ({why or 'trailing the baseline curve'}) - discard the "
                       "idea or change it materially instead of spending a full run")
    return out


def _status_of(kernel: str) -> str:
    try:
        return G.kernel_status(kernel)[0]
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _move_tree(src: Path, dst: Path) -> list[str]:
    """Move the files under ``src`` to ``dst`` (replacing a file of the same name), then ``src`` itself away; the moved
    files' paths relative to ``dst``."""
    moved = []
    for p in sorted(src.rglob("*")):
        if p.is_file():
            rel = p.relative_to(src)
            q = dst / rel
            q.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.replace(p, q)
            except OSError:  # another disk
                shutil.copy2(p, q)
                p.unlink()
            moved.append(rel.as_posix())
    shutil.rmtree(src, ignore_errors=True)
    return moved


def _session_log(out: Path, kslug: str) -> list[dict]:
    """The entries of the session log that `kaggle kernels output` writes as <slug>.log beside the output files."""
    p = out / f"{kslug}.log"
    try:
        return G.log_entries(p.read_text(encoding="utf-8", errors="replace")) if p.is_file() else []
    except OSError:
        return []


def _raw_log_tail(out: Path, n: int) -> list[str]:
    """The last ``n`` lines of the first *.log in ``out``, when the session log is not the JSON `log_entries` reads."""
    for p in sorted(out.glob("*.log")):
        return p.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]
    return []


def _collect_without_report(root: Path, kernel: str, out: Path, status: str | None, staged: bool,
                            weights: bool) -> dict:
    """`collect` of an output with no kg_run.json, which only the runner of a `gpu build` kernel writes. The outcome is
    what Kaggle reports (``status``, asked here when None) and the hours are the session's (the run log, and the
    session log's last time). A `gpu build` kernel whose runner did not finish is an error. Any other kernel just has
    files: the ones downloaded to ``out`` (``staged``) move to ``kernel_output_dir``, to be read like any input, and
    nothing reaches the ledger, as no kg-train.json says which experiment a file belongs to."""
    kslug = kernel.split("/")[-1]
    if status is None:
        status = _status_of(kernel)
    if status in G.FINISHED:
        G.note_status(root, kernel, status)  # older still-open entries of this kernel ended before this output
    run = G.latest_run(root, kernel)
    entries = _session_log(out, kslug)
    ran_s = max((e["time"] for e in entries if isinstance(e.get("time"), (int, float))), default=None)
    key, res = G.hours_key(G.run_resource(run)), G.run_resource(run)
    fields = {"collected_at": G._iso(G._now())}
    # A session Kaggle reports finished is charged, even on an entry the log closed by hand (released, deleted): the
    # quota was spent. An entry still in flight is not charged a session that may not be over.
    if run.get("status") in G.ENDED or (run and status in G.FINISHED):
        h = G.session_hours(run, ran_s)
        if h is not None and h > (run.get(key) or 0):
            fields[key] = h
    if G.stopped_by_cap(run, status, ran_s):
        fields["stopped_by"] = "cap"
    used = fields.get(key, run.get(key))
    if run.get("cmd"):
        fields["status"] = status if status in ("error", "cancelled") else "error"
        G.update_run(root, kernel, run.get("version"), **fields)
        raise SystemExit(f"{kernel}: Kaggle reports {status}, and its output has no kg_run.json: the runner did not "
                         "finish. Last log lines:\n" + "\n".join(G.log_tail(entries, 40) if entries else
                                                                  _raw_log_tail(out, 40))
                         + f"\nWhat it saved is in {out}; `gpu build ... --resume-from {kernel}` continues the folds "
                         "that finished or have a checkpoint."
                         + (f" {used:.2f} {res}-hours accounted." if used is not None else ""))
    if staged:
        where = G.kernel_output_dir(kernel)
        dest = root / where
        before = {p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()} if dest.is_dir() else set()
        files = _move_tree(out, dest)
        kept = sorted(before - set(files))
    else:
        where, kept = out.as_posix(), []
        files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    if status in G.FINISHED:
        fields["status"] = status
    if run:
        G.update_run(root, kernel, run.get("version"), outputs=where, **fields)
    if used is not None:
        hours = f", {used:.2f} {res}-hours (session wall time)"
    elif not run:
        hours = ", no hours accounted: it is not in the run log (`gpu log`), so its accelerator is unknown"
    else:
        why = ([f"Kaggle has not reported it finished ({status})"]
               if status not in G.FINISHED and run.get("status") not in G.ENDED else [])
        if ran_s is None:
            why.append("its session log shows no time")
        hours = ", no hours accounted yet: " + (" and ".join(why) or "how long its session lasted is unknown")
    saved = [f for f in files if f != f"{kslug}.log"]  # the session log comes with them, but the kernel did not save it
    outcome = ("" if status in G.FINISHED else " (Kaggle could not be asked for its outcome)" if status == "unknown"
               else f" (Kaggle has it {status})")
    lines = [f"collected {kernel}" + (f" v{run['version']}" if run.get("version") else "") + f": {status}" + outcome
             + (f", stopped by its {float(run['hours']):g}h cap" if fields.get("stopped_by") == "cap" else "") + hours,
             f"  {len(saved)} file(s) in {where}/"
             + (": " + ", ".join(saved[:8]) + (f" and {len(saved) - 8} more" if len(saved) > 8 else "") if saved
                else " (it saved none)")
             + (f" (+ {kslug}.log, the session log)" if len(saved) < len(files) else "")]
    if kept:
        lines.append(f"  kept {len(kept)} file(s) already there that this version did not write: "
                     + ", ".join(kept[:8]) + (f" and {len(kept) - 8} more" if len(kept) > 8 else ""))
    if staged and not weights:
        lines.append("  weights (.pt .pth .bin .ckpt .safetensors) are not downloaded; --weights gets them")
    if status == "error" and entries:
        lines += ["  last log lines:"] + ["    " + l for l in G.log_tail(entries, 15)]
    lines.append("  nothing went into the ledger: no kg-train.json says which experiment a file belongs to. OOF "
                 f"predictions: `kgkit ledger import <name> {where}/<oof>.npy --test {where}/<test>.npy`; "
                 "a score only: `kgkit ledger add <name> <cv> <notes>`.")
    summary = "\n".join(lines)
    print(summary)
    return {"report": None, "imported": [], "status": status, "files": files, "dir": where, "summary": summary}


from . import gpu as G  # noqa: E402  (imported last: gpu.py imports this module's names at its top)
