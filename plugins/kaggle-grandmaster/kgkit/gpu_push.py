"""Pushing kernels: what a push sends, why Kaggle refused one, local runs, repush, and cancel advice.

Split out of gpu.py, which re-exports every name here: code here reaches gpu.py's names as ``G.name``
when it runs, so a test's monkeypatch of ``gpu.name`` reaches it too."""
from __future__ import annotations

import datetime as dt
import json
import re
import subprocess
from pathlib import Path

from . import kaggle_cli as KC
from . import state as S


# ----------------------------------------------------------------------------- push / status
STATUS_WORDS = (("cancel", "cancelled"), ("error", "error"), ("complete", "complete"), ("running", "running"),
                ("queued", "queued"), ("new_script", "queued"))


def normalize_status(text: str) -> str:
    low = text.lower()
    m = re.search(r'has status "([^"]+)"', low)
    s = m.group(1) if m else low
    for key, val in STATUS_WORDS:
        if key in s:
            return val
    return "unknown"


def _truthy(v) -> bool:
    return v is True or str(v).lower() == "true"


def kernel_meta_accelerator(meta: dict) -> str:
    """The accelerator a kernel-metadata.json asks for: its machine_shape (Kaggle's API marks enable_gpu and
    enable_tpu deprecated in its favour), also without either flag; else the default shape of enable_tpu or
    enable_gpu; else 'none'. Under enable_tpu, a shape that is not a TPU's gives the TPU default."""
    shape = str(meta.get("machine_shape") or "").strip()
    if shape.lower() in ("none", "cpu", "no"):
        shape = ""
    if _truthy(meta.get("enable_tpu")):
        return shape if shape.lower().startswith("tpu") else "TpuV5E8"
    if shape or _truthy(meta.get("enable_gpu")):
        return shape or "NvidiaTeslaT4"
    return "none"


def push_spec(kdir: Path, hours: float | None = None) -> dict:
    """What a push needs: from kg-train.json (written by `gpu build`), else from kernel-metadata.json for
    any other kernel folder (a notebook, an inference or diagnostics kernel), which needs ``hours``."""
    tp, mp = kdir / "kg-train.json", kdir / "kernel-metadata.json"
    if tp.is_file():
        tm = json.loads(tp.read_text(encoding="utf-8"))
        if hours is not None:
            tm["hours"] = hours
        return tm
    if not mp.is_file():
        raise SystemExit(f"{kdir}: no kernel-metadata.json (not a kernel folder)")
    try:
        meta = json.loads(mp.read_text(encoding="utf-8"))
    except ValueError as e:
        raise SystemExit(f"{mp}: invalid JSON ({e})")
    if not meta.get("id"):
        raise SystemExit(f"{mp}: no \"id\": \"<username>/<slug>\" (your username: `kgkit whoami`)")
    if hours is None:
        raise SystemExit(f"{kdir} was not built by `kgkit gpu build` (no kg-train.json): pass --hours H, the "
                         "session cap, so the quota check and the -t timeout use it")
    slug = str(meta["id"]).split("/")[-1]
    return {"kernel": meta["id"], "name": slug, "jobs": ["notebook"], "hours": hours,
            "accelerator": kernel_meta_accelerator(meta), "folds": None, "cmd": None}


def pending_sources(kdir: Path) -> list[tuple[str, str]]:
    """Attached kernel outputs that have no finished version yet. Kaggle binds a kernel's inputs when it is
    pushed, not when it starts: a job queued behind a run that is still going starts without its output."""
    try:
        meta = json.loads((kdir / "kernel-metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out = []
    for src in meta.get("kernel_sources") or []:
        try:
            s, _ = G.kernel_status(src)
        except (OSError, subprocess.SubprocessError):
            continue
        if s in ("queued", "running"):
            out.append((src, s))
    return out


def recent_kernels(max_kernels: int = 8, env: dict[str, str] | None = None
                   ) -> list[tuple[str, dt.datetime | None]] | None:
    """(ref, lastRunTime) of the account's own ``max_kernels`` most recently run kernels, latest first (the account
    ``env`` runs the CLI as, default the active one); lastRunTime is when Kaggle ran a kernel's latest version (UTC).
    None when the listing fails."""
    try:
        r = G.run_kaggle(["kernels", "list", "-m", "--sort-by", "dateRun", "--page-size", str(max_kernels),
                        "--format", "json"], timeout=120, **G._env_kw(env))
    except (OSError, subprocess.SubprocessError):
        return None
    text = r.stdout or ""
    try:
        rows = json.loads(text[text.find("["):]) if r.returncode == 0 and "[" in text else None
    except ValueError:
        rows = None
    if not isinstance(rows, list):
        return None
    return [(row["ref"], G._parse_time(row.get("lastRunTime"))) for row in rows
            if isinstance(row, dict) and row.get("ref")]


def busy_sessions(max_kernels: int = 8, within_h: float = 48.0, env: dict[str, str] | None = None
                  ) -> list[tuple[str, str]] | None:
    """(kernel, status) of the account's own kernels queued or running now, in any competition (the account ``env``
    runs the CLI as, default the active one): the most recently run ``max_kernels`` are checked. None when the
    listing fails."""
    recent = recent_kernels(max_kernels, env)
    if recent is None:
        return None
    out = []
    for ref, t in recent:
        if t is None or (G._now() - t).total_seconds() / 3600 > within_h:
            continue
        try:
            s, _ = G.kernel_status(ref)
        except (OSError, subprocess.SubprocessError):
            continue
        if s in ("queued", "running"):
            out.append((ref, s))
    return out


def _session_preflight(root: Path, resource: str, force: bool, env: dict[str, str] | None = None,
                       label: str = "your account") -> None:
    busy = busy_sessions(env=env)
    if not busy:
        return
    known = {r.get("kernel"): G.run_resource(r) for r in G.runs(root)}
    same = [k for k, _ in busy if known.get(k) == resource]
    slots = G.SESSION_SLOTS.get(resource, 2)
    print(f"busy sessions on {label}: " + ", ".join(f"{k} ({s})" for k, s in busy))
    if len(same) >= slots and not force:
        raise SystemExit(f"refusing to push: Kaggle allows {slots} batch {resource} session(s) at a time and "
                         f"{', '.join(same)} hold them. Wait for one to finish (`kgkit gpu wait <kernel>`), "
                         "or pass --force.")
    if len(busy) >= slots:
        print(f"note: Kaggle allows {slots} batch {resource} session(s) at a time; if the kernels above use "
              f"{resource}s the push fails with 'Maximum batch {resource} session count'")


# Kaggle's answer to a push. Refused: the Kaggle CLI prints requests' error for the SaveKernel call. Accepted without
# some inputs: Kaggle CLI 2.2.4 prints "The following are not valid dataset sources and could not be added to the
# kernel: [...]" before that push's "Kernel version N successfully pushed", and the run starts without them.
REFUSED_RE = re.compile(r"\b4\d\d client error\b[^\n]*savekernel", re.IGNORECASE)


DROPPED_RE = re.compile(r"the following are not valid (\w+) sources and could not be added to the kernel: *([^\n]*)",
                        re.IGNORECASE)


PUSHED_URL_RE = re.compile(r"successfully pushed[^\n]*?/code/([\w.-]+/[\w.-]+)", re.IGNORECASE)


def kernel_source(kdir: str | Path) -> tuple[str, int] | None:
    """(name, bytes) of the source file of the kernel in ``kdir`` (kernel-metadata.json's code_file); None when it
    cannot be told."""
    try:
        name = str(json.loads((Path(kdir) / "kernel-metadata.json").read_text(encoding="utf-8"))["code_file"])
        return name, (Path(kdir) / name).stat().st_size
    except (OSError, ValueError, KeyError, TypeError):
        return None


def source_problem(kdir: str | Path | None) -> str | None:
    """Why Kaggle would refuse the source of the kernel in ``kdir``: 1 MB or more. None when it would not, or when the
    size cannot be told."""
    src = kernel_source(kdir) if kdir is not None else None
    if src is None or src[1] < G.SOURCE_MAX_BYTES:
        return None
    return (f"its source {src[0]} is {G._size(src[1])}, and Kaggle refuses a kernel source of 1 MB or more with a bare "
            "400 Bad Request")


def refusal_causes(kdir: str | Path | None, shape: str | None) -> list[str]:
    """What Kaggle is known to answer with a bare 400 in a push of the kernel in ``kdir`` asking for machine_shape
    ``shape``: a source of 1 MB or more, a shape it does not take."""
    return [p for p in (source_problem(kdir), G.machine_shape_problem(shape)) if p]


def push_failure_hint(output: str, shape: str | None = None, kdir: str | Path | None = None) -> str:
    """What the output of a failed kernel push means and what to change; '' when kgkit has nothing to add.
    ``shape``: the machine_shape the push asked for; ``kdir``: the kernel folder pushed."""
    if "session count" in output.lower():
        return ("Kaggle allows 2 batch GPU sessions and 1 batch TPU session at a time: wait for a running kernel to "
                "finish (`kgkit gpu status`), or free a queued one (`kgkit gpu cancel <kernel>`).")
    if not REFUSED_RE.search(output):
        return ""
    causes = refusal_causes(kdir, shape)
    if causes:
        return f"Kaggle refused the push: {'; '.join(causes)}."
    if KC.REASON in output:
        return "Kaggle refused the push; its reason is above."
    src = kernel_source(kdir) if kdir is not None else None
    fine = ([f"the source {src[0]} is {G._size(src[1])}, under 1 MB"] if src else []) + [
        f"machine_shape {shape or 'none'} is one Kaggle accepts"]
    return ("Kaggle refused the push, and the Kaggle CLI does not print why. The causes kgkit can check are ruled out ("
            + "; ".join(fine) + "). Check each source in kernel-metadata.json next: a competition, dataset, kernel or "
            "model that does not exist, or that this account cannot read. Kaggle's reason is in the response body "
            "(skill kaggle-cli, 'A refused request').")


def dropped_sources(output: str) -> dict[str, list[str]]:
    """Inputs Kaggle left out of the pushes it accepted, by the kernel each push reports ('' when none is named)."""
    out: dict[str, list[str]] = {}
    for m in DROPPED_RE.finditer(output):
        nxt = PUSHED_URL_RE.search(output, m.end())
        out.setdefault(nxt.group(1) if nxt else "", []).append(f"{m.group(1).lower()} {m.group(2).strip()}")
    return out


def dropped_sources_warning(output: str) -> str:
    """'' unless Kaggle accepted a push but left inputs out of it: then what that means and what to do."""
    found = dropped_sources(output)
    if not found:
        return ""
    what = "; ".join((f"{k}: " if k else "") + ", ".join(v) for k, v in found.items())
    kernel = next((k for k in found if k), "<kernel>")
    return (f"Kaggle accepted the push but left out inputs it could not attach ({what}), so the run starts without "
            "them. Check each slug in kernel-metadata.json and that this account can read it, push again, and stop "
            f"this version (`kgkit gpu cancel {kernel}` says how).")


def push_local(root: str | Path | None, kdir: str | Path, hours: float | None = None, force: bool = False) -> dict:
    """`gpu push --backend local`: run a `gpu build` output on this machine's GPU(s) as a background process
    (`kgkit.localrun`). No Kaggle quota is spent or reserved; `gpu wait` / `gpu collect` / `gpu cancel` take its
    kernel id, local/<slug>."""
    root = G._root(root)
    st = S.load(root)
    if st is None:
        raise SystemExit("not inside a competition workspace (no .kaggle-gm/competition.json)")
    S.ensure_state_ignores(root)
    rec = G.LR.push(root, Path(kdir), G.runs(root), S.STATE_DIR, G.kernel_output_dir, st.slug, hours=hours, force=force,
                  gpu_note=G.cpu_torch_line())
    G.record_push(root, rec)
    return rec


def _add_monitor(kdir: Path, accelerator: str) -> None:
    """The hardware monitor in a hand-written kernel's code (`kgkit.monitor`): its readings for /kaggle-monitor,
    and a stop on a machine with fewer GPUs than ``accelerator`` promises. Never stops the push."""
    from . import monitor

    try:
        meta = json.loads((kdir / "kernel-metadata.json").read_text(encoding="utf-8"))
        note = monitor.add_monitor(kdir, meta, accelerator)
    except (OSError, ValueError) as e:
        note = f"no hardware monitor added: {e}"
    if note:
        print(note)


def _rel_dir(root: Path, kdir: Path) -> str:
    """The kernel folder as `gpu repush` finds it again: relative to the workspace when inside it."""
    try:
        return kdir.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return kdir.resolve().as_posix()


def repush(root: str | Path | None, kernel: str, kdir: str | Path | None = None, yes: bool = False) -> dict:
    """Delete a queued (or running) kernel on Kaggle and push its folder again: the remedy for a GPU job Kaggle left
    in the queue (#110). Deleting is irreversible, so without ``yes`` it only says what it would do."""
    root = G._root(root)
    prev = latest_run(root, kernel)
    try:
        status, text = G.kernel_status(kernel)
    except (OSError, subprocess.SubprocessError) as e:
        status, text = "unknown", str(e)
    if status in G.FINISHED:
        raise SystemExit(f"{kernel} is {status}: nothing to repush. Push it again with `kgkit gpu push <dir>`.")
    if status not in ("queued", "running"):
        raise SystemExit(f"{kernel}: could not read its status ({status}: {text[:200]}); nothing deleted")
    folder = Path(kdir) if kdir else (root / prev["dir"] if prev.get("dir") else None)
    if folder is None:
        raise SystemExit(f"the run log has no folder for {kernel} (it was not pushed with `kgkit gpu push`): pass "
                         f"the kernel folder: `kgkit gpu repush {kernel} <dir> --yes`")
    spec = push_spec(folder, prev.get("hours") if not (folder / "kg-train.json").is_file() else None)
    if spec["kernel"] != kernel:
        raise SystemExit(f"{folder} pushes {spec['kernel']}, not {kernel}")
    hours = prev.get("hours") or spec["hours"]
    lost = ("it has not started, so no output is lost" if status == "queued" else
            "it is RUNNING: its session stops and whatever it has not written out yet is lost")
    if not yes:
        print(f"would run: kaggle kernels delete {kernel} -y   ({lost}; every version and output of the kernel on "
              f"Kaggle goes)\n  then push {folder.as_posix()} again (cap {float(hours):g}h).\nDeleting is "
              f"irreversible: ask the user, then run `kgkit gpu repush {kernel}"
              + ("" if kdir is None else f" {folder.as_posix()}") + " --yes`.")
        raise SystemExit(2)
    r = G.kaggle_for_kernel(kernel, ["kernels", "delete", kernel, "-y"], timeout=300)
    out = (r.stdout or "") + (r.stderr or "")
    if r.returncode != 0 or not G.DELETED_RE.search(out):
        raise SystemExit(f"deleting {kernel} failed; nothing was pushed: {_one_line(out)[:500]}")
    n = G.note_deleted(root, kernel)
    print(f"deleted {kernel} on Kaggle ({lost}); {n} run(s) of it marked deleted in the GPU log")
    owner = G.account_of(G.kernel_owner(kernel))  # back on the account it ran on, whichever one is active
    return G.push(root, folder, hours=float(hours), account=owner[0] if owner else None)


def _one_line(text: str) -> str:
    return " ".join(text.split())


def is_local(kernel: str | None) -> bool:
    """A run on this machine (`gpu push --backend local`, `kgkit.localrun`), not a Kaggle kernel."""
    return str(kernel or "").startswith("local/")


def cancel_advice(kernel: str, status: str) -> str:
    url = f"https://www.kaggle.com/code/{kernel}"
    if status == "queued":
        return (f"{kernel} is queued. A queued session has no session id yet, so the API cannot cancel it; the "
                f"only way to free its slot is to delete the kernel (irreversible: every version and output goes):\n"
                f"  kaggle kernels delete {kernel} -y\n"
                "Ask the user before running it, then push again (the queue starts from zero). `kgkit gpu repush "
                f"{kernel} --yes` does both and keeps the run log right.")
    if status == "running":
        return (f"{kernel} is running. Stop it from the website ({url}, Edit -> session controls -> Stop "
                f"session) or let its -t cap end it; then `kgkit gpu release {kernel}` if it was not collected.")
    return f"{kernel}: {status}; nothing to cancel." + (f" `kgkit gpu release {kernel}` clears a stale reservation."
                                                         if status in G.FINISHED else "")


def latest_run(root: str | Path, kernel: str) -> dict:
    """The log entry of ``kernel``'s latest run ({} when there is none); a pending push is not a run yet."""
    return next((r for r in reversed(G.runs(root)) if r.get("kernel") == kernel and r.get("status") != G.PENDING), {})


from . import gpu as G  # noqa: E402  (imported last: gpu.py imports this module's names at its top)
