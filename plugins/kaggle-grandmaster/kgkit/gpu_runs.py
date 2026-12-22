"""The GPU run log, `.kaggle-gm/gpu_runs.jsonl`: pushes, their status and reservations, and the machine checks.

Split out of gpu.py, which re-exports every name here: code here reaches gpu.py's names as ``G.name``
when it runs, so a test's monkeypatch of ``gpu.name`` reaches it too."""
from __future__ import annotations

import datetime as dt
import json
import re
import subprocess
from pathlib import Path

from . import state as S


# ----------------------------------------------------------------------------- run log
def runs_path(root: str | Path) -> Path:
    return Path(root) / S.STATE_DIR / G.RUNS_FILE


def runs(root: str | Path) -> list[dict]:
    p = runs_path(root)
    if not p.is_file():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def _write_runs(root: str | Path, recs: list[dict]) -> None:
    p = runs_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(x) + "\n" for x in recs), encoding="utf-8")
    tmp.replace(p)


def log_run(root: str | Path, rec: dict) -> dict:
    p = runs_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def _same_push(a: dict, b: dict) -> bool:
    """Whether two entries of one kernel version are one push logged twice: pushed within DUPLICATE_PUSH_S (an entry
    without a push time is taken to be the same)."""
    ta, tb = G._parse_time(a.get("pushed_at")), G._parse_time(b.get("pushed_at"))
    return ta is None or tb is None or abs((ta - tb).total_seconds()) <= G.DUPLICATE_PUSH_S


def record_push(root: str | Path, rec: dict) -> dict:
    """Log a new push. Older still-active entries of the same kernel are marked superseded: Kaggle reports
    only a kernel's latest version, and a re-push must not hold a second reservation. The same push logged twice
    (that version's entry still in flight, pushed moments before) is logged once: its entry is returned and nothing
    is written. A version at or below one already logged is a new kernel's: Kaggle numbers the versions of a kernel
    deleted and pushed again under its slug from 1, whether or not kgkit saw the delete, so the entries before are
    marked deleted (`note_deleted`) and the push gets its own entry (#114)."""
    kernel, version = rec.get("kernel"), rec.get("version")
    if isinstance(version, int):
        live = [r for r in runs(root) if r.get("kernel") == kernel and not r.get("deleted_at")]
        for r in live:
            if r.get("version") == version and r.get("status") in G.ACTIVE and _same_push(r, rec):
                return r
        if any(isinstance(r.get("version"), int) and r["version"] >= version for r in live):
            note_deleted(root, kernel)
    recs = runs(root)
    for r in recs:
        if r.get("kernel") == rec.get("kernel") and r.get("status") in G.ACTIVE:
            r.update(status="superseded", finished_at=r.get("finished_at") or G._iso(G._now()))
    recs.append(rec)
    _write_runs(root, recs)
    return rec


def update_run(root: str | Path, kernel: str, version: int | None = None, **fields) -> dict | None:
    """Update the latest run of ``kernel`` (optionally a given version); a pending push is not a run yet."""
    recs = runs(root)
    for r in reversed(recs):
        if (r.get("kernel") == kernel and r.get("status") != G.PENDING
                and (version is None or r.get("version") in (None, version))):
            r.update(fields)
            _write_runs(root, recs)
            return r
    return None


def note_status(root: str | Path, kernel: str, status: str) -> None:
    """Record a status read from Kaggle. A finished status closes every active entry of the kernel (Kaggle
    reports only the latest version, and earlier versions ended before it) and charges the latest run its session
    time (`session_hours`), whether or not anything is ever collected from it; a running one stamps
    ``started_at`` the first time it is seen, so a queued TPU job is not charged for its queue time. A pending
    push takes neither: the status is still an earlier version's."""
    recs = runs(root)
    mine = [r for r in recs if r.get("kernel") == kernel and r.get("status") != G.PENDING]
    if not mine or status not in (*G.FINISHED, "queued", "running"):
        return
    now = G._iso(G._now())
    if status in G.FINISHED:
        for r in mine:
            if r.get("status") in G.ACTIVE:
                r.update(status=status, finished_at=r.get("finished_at") or now)
                key = G.hours_key(G.run_resource(r))
                h = G.session_hours(r) if r is mine[-1] and r.get(key) is None else None
                if h is not None:
                    r[key] = h
    else:
        last = mine[-1]
        if last.get("status") in G.ACTIVE:
            last["status"] = status
            if status == "running" and not last.get("started_at"):
                last["started_at"] = now
    _write_runs(root, recs)


def release(root: str | Path, kernel: str, status: str = "released") -> int:
    """Close every active entry of ``kernel`` by hand (it finished, was deleted, or never started)."""
    recs = runs(root)
    n = 0
    for r in recs:
        if r.get("kernel") == kernel and r.get("status") in G.ACTIVE:
            r.update(status=status, finished_at=G._iso(G._now()))
            n += 1
    if n:
        _write_runs(root, recs)
    return n


def note_deleted(root: str | Path, kernel: str) -> int:
    """The kernel was deleted on Kaggle: every entry of it is marked ``deleted_at`` (a push under the same slug starts
    again at version 1, and is a new run), and a run still in flight is closed as deleted. A run seen queued never
    started and spent nothing; one seen running is charged its session time so far. Returns the entries marked."""
    recs = runs(root)
    now, n = G._iso(G._now()), 0
    for r in recs:
        if r.get("kernel") != kernel or r.get("deleted_at"):
            continue
        r["deleted_at"] = now
        n += 1
        if r.get("status") in G.ACTIVE:
            was = r.get("status")
            r.update(status=G.DELETED, finished_at=now)
            key = G.hours_key(G.run_resource(r))
            if was == "queued" and not r.get("started_at"):
                r[key] = 0.0
            elif was == "running":
                r[key] = G.session_hours(r)
    if n:
        _write_runs(root, recs)
    return n


def queued_minutes(r: dict, now: dt.datetime | None = None) -> float | None:
    """Minutes since the run was pushed, for a run Kaggle still has queued."""
    pushed = G._parse_time(r.get("pushed_at"))
    return None if pushed is None else max(0.0, ((now or G._now()) - pushed).total_seconds() / 60)


def expected_gpus(accelerator: str | None) -> int | None:
    """The GPUs ``accelerator`` promises; None for a TPU, a CPU or an unknown shape."""
    return G.GPU_COUNT.get(str(accelerator or "").strip())


def _machine_verdict(log_text: str, accelerator: str | None = None) -> tuple[str | None, str | None]:
    """('bad', what) when a session log shows its machine has fewer GPUs than its shape promises (a KG_BAD_MACHINE
    line, or a [kgmon] reading with fewer GPUs than its `want` or the shape's) or a process found none; ('ok', None)
    when a reading lists the GPUs it should; (None, None) when the log does not tell yet."""
    entries = G.log_entries(log_text)
    text = "".join(str(e.get("data") or "") for e in entries) if entries else (log_text or "")
    shape = G.MACHINE_SHAPES.get(str(accelerator or ""), accelerator) or "its machine shape"
    bad = no_cuda = None
    ok = False
    for line in text.splitlines():
        if G.BAD_MACHINE_TAG in line:
            m = re.search(r"promises (\d+) GPUs?, nvidia-smi lists (\d+)", line)
            if m:
                want, found = int(m.group(1)), int(m.group(2))
                bad = bad or f"the session got {found} GPU{'' if found == 1 else 's'} where {shape} promises {want}"
            else:
                bad = bad or line[line.index(G.BAD_MACHINE_TAG):].strip()
        elif "[kgmon] " in line:
            try:
                snap = json.loads(line[line.index("[kgmon] ") + 8:])
            except ValueError:
                continue
            if not isinstance(snap, dict) or not isinstance(snap.get("gpus"), list):
                continue
            want, found = snap.get("want") or expected_gpus(accelerator), len(snap["gpus"])
            if isinstance(want, int) and found < want:
                bad = bad or f"the session got {found} GPU{'' if found == 1 else 's'} where {shape} promises {want}"
            elif found:
                ok = True
        elif "No CUDA GPUs are available" in line:
            no_cuda = no_cuda or "a process of the kernel found no GPU (No CUDA GPUs are available)"
    if bad or no_cuda:
        return "bad", bad or no_cuda
    return ("ok", None) if ok else (None, None)


def machine_problem(log_text: str, accelerator: str | None = None) -> str | None:
    """What is wrong with a session's machine, from its log (`_machine_verdict`); None when nothing is."""
    verdict, what = _machine_verdict(log_text, accelerator)
    return what if verdict == "bad" else None


def machine_advice(root: str | Path, kernel: str, problem: str) -> str:
    """What helps a session that landed on a bad machine."""
    r = G.latest_run(root, kernel)
    return (f"WARNING: {kernel}: bad machine: {problem}. Kaggle sometimes starts a session on a machine with fewer "
            "(or slower) GPUs than its shape promises; pushing again usually gets a healthy one at once. A kernel "
            "with the hardware monitor (gpu build, gpu push) stops by itself; otherwise it spends its cap. Remedy: "
            f"ask the user first, then `kgkit gpu repush {kernel} --yes`" + ("" if r.get("dir") else " <folder>")
            + " (deleting is irreversible: every version and output of the kernel goes).")


def queue_advice(root: str | Path, kernel: str, minutes: float) -> str:
    """What helps a GPU job stuck in Kaggle's queue."""
    r = G.latest_run(root, kernel)
    other = [G.run_label(x) for x in G.active_runs(root, "GPU") if x.get("kernel") != kernel and x.get("status") == "running"]
    return (f"WARNING: {kernel} has been queued for {minutes:.0f} min, more than {G.GPU_QUEUE_WARN_MIN} min: GPU sessions "
            "normally start within a minute or two. "
            + (f"{', '.join(other)} of yours {'is' if len(other) == 1 else 'are'} running and may hold the session "
               "slots; if not, " if other else "")
            + "Kaggle has most likely left it stuck. What usually helps: delete it and push it again, which starts "
            f"a fresh queue: `kgkit gpu repush {kernel} --yes`" + ("" if r.get("dir") else " <folder>")
            + " (deleting is irreversible: every version and output of the kernel goes, so ask the user first); or "
            "if the code does not use PyTorch, build it for the other GPU pool (P100: `--accelerator "
            "NvidiaTeslaP100`, one GPU; Kaggle's PyTorch of November 2026 has no kernels for it) and push that.")


def refresh_runs(root: str | Path) -> dict[str, str]:
    """Ask Kaggle for the status of every kernel the log still has as active (one call per kernel). Pending
    pushes are looked up first (`confirm_pending`); one Kaggle has not run yet is reported as pending."""
    G.confirm_pending(root)
    recs = runs(root)
    kernels = list(dict.fromkeys(r["kernel"] for r in recs if r.get("status") in G.ACTIVE and r.get("kernel")))
    pending = {r.get("kernel") for r in recs if r.get("status") == G.PENDING}
    out = {}
    for k in kernels:
        if k in pending:
            out[k] = G.PENDING
            continue
        try:
            s, _ = G.kernel_status(k)
        except (OSError, subprocess.SubprocessError):
            s = "unknown"
        out[k] = s
        note_status(root, k, s)
    return out


from . import gpu as G  # noqa: E402  (imported last: gpu.py imports this module's names at its top)
