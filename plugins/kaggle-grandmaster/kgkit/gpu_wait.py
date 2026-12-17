"""A running kernel watched: stop rules, its log and curves, the machine check, and `gpu wait`.

Split out of gpu.py, which re-exports every name here: code here reaches gpu.py's names as ``G.name``
when it runs, so a test's monkeypatch of ``gpu.name`` reaches it too."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path


# A kernel of your own capped above this many hours with no stop rule spends its whole cap even when it is clearly
# losing (#119: 13 T4-hours of a screen whose eval curve had peaked hours before).
STOP_RULE_HOURS = 6.0


STOP_RULE_RE = re.compile(r"\bTrainBudget\b|\bshould_stop\b|\bKG_PRUNE_")


def stop_rule_warning(kdir: str | Path, hours: float, resource: str) -> str:
    """Why a push of the kernel in ``kdir`` capped at ``hours`` may spend all of them: its code file names no stop
    rule (``kgkit.budget.TrainBudget`` / ``should_stop``, or ``KG_PRUNE_*``). '' for a ``gpu build`` kernel (the
    runner's own deadline and ``--prune-against``), a CPU session (no quota), a cap of at most ``STOP_RULE_HOURS``, or
    code that cannot be read."""
    kdir = Path(kdir)
    if resource == "CPU" or hours <= STOP_RULE_HOURS or (kdir / "kg-train.json").is_file():
        return ""
    src = G.kernel_source(kdir)
    try:
        text = (kdir / src[0]).read_text(encoding="utf-8", errors="replace") if src else None
    except OSError:
        text = None
    if text is None or STOP_RULE_RE.search(text):
        return ""
    return (f"{src[0]} is capped at {hours:g}h and kgkit finds no stop rule in it (no TrainBudget, should_stop or "
            f"KG_PRUNE_ setting): a run that is clearly losing still spends up to {hours:g} {resource}-hours of quota. "
            "Give its loop one before pushing: `TrainBudget(..., baseline=<control curves>, margin=<fold std>, "
            "mode='last')` or `kgkit.budget.should_stop` on its curve_fold<k>.json (skill kaggle-gpu, section 3), and "
            "write down the stop rule next to the promote rule. If the code this kernel runs has one elsewhere, ignore "
            "this.")


def cap_note(hours: float, resource: str, built: bool) -> str:
    """What a push's ``--hours`` (the ``-t`` of the push) does: it is a hard kill, not only a quota reservation."""
    limit = G.session_limit(resource)
    note = (f"note: the cap of {hours:g}h is a hard stop, not only a quota reservation: Kaggle kills the session at "
            f"{hours:g}h wherever the script is (status 'cancelled') and keeps only the files already in "
            "/kaggle/working. A run that ends early is charged only the hours it ran, so leave a margin: about "
            f"1.3-1.5x the measured runtime (the session limit is {limit:g}h).")
    if built:
        return note + (" The runner stops its jobs a few minutes before the cap, with their checkpoints saved "
                       "(`gpu build ... --resume-from <kernel>` continues them).")
    return note + (" A kernel of your own has no deadline of its own: save the model before a long inference or "
                   "scoring phase, so a stop costs that phase only.")


def log_entries(text: str) -> list[dict]:
    """The entries ``{stream_name, time, data}`` of a session log as ``kaggle kernels logs`` prints it (a JSON array,
    ``time`` being seconds since the session started); [] when ``text`` is not one. A log cut off mid-way is read line
    by line."""
    text = text or ""
    try:
        rows = json.loads(text[text.find("["):]) if "[" in text else None
    except ValueError:
        rows = []
        for line in text.splitlines():
            try:
                rows.append(json.loads(line.strip().lstrip("[,").rstrip(",]")))
            except ValueError:
                continue
    return [r for r in rows if isinstance(r, dict) and "data" in r] if isinstance(rows, list) else []


def log_tail(entries: list[dict], n: int = 60) -> list[str]:
    """The last ``n`` lines of the text a session log's entries hold."""
    return "".join(str(e.get("data") or "") for e in entries).splitlines()[-n:]


def stopped_by_cap(run: dict, status: str, ran_s: float | None) -> bool:
    """Whether a run that ended as ``status`` after at least ``ran_s`` seconds was killed by its cap."""
    cap_s = float(run.get("hours") or 0) * 3600
    return bool(status == "cancelled" and cap_s and ran_s is not None
                and ran_s >= cap_s - min(G.CAP_SLACK_S, G.CAP_SLACK_FRAC * cap_s))


def stop_lines(kernel: str, run: dict, status: str, ran_s: float | None, files: list[str] | None, more: bool,
               why: str | None) -> list[str]:
    """What to tell about a run that ended as ``cancelled`` or ``error``: whether its cap stopped it, the files it saved
    before the end (Kaggle keeps them) and how to get them, and what to do next. ``ran_s``: how long it is known to
    have run, at least; ``files`` None when they could not be listed (``why``)."""
    cap_h = float(run.get("hours") or 0)
    ran = f"{ran_s / 3600:.2f}h" if ran_s is not None else ""
    built = bool(run.get("cmd"))
    capped = stopped_by_cap(run, status, ran_s)
    out = []
    if capped:
        what = "-t cap" if run.get("via") == "kaggle-cli" else "--hours cap"
        out.append(f"stopped by its {what} ({cap_h:g}h): it ran at least {ran}. The cap is a hard kill - Kaggle ends "
                   "the session there, wherever the script is - not only a quota reservation.")
    elif ran and cap_h:
        out.append(f"ran at least {ran} of its {cap_h:g}h cap; the cap does not look like the cause.")
    get = f"`kaggle kernels output {kernel} -p <dir>` (--file-pattern <regex> picks files)"
    if files is None:
        out.append(f"could not list the files it saved ({why}); {get} downloads them.")
    elif files:
        names = (", ".join(files[:8]) + (f" and {len(files) - 8} more" if len(files) > 8 else "")
                 + (" (list cut off)" if more else ""))
        out.append(f"files it saved before the stop, still downloadable: {names}. Get them with {get} or "
                   f"`kgkit gpu collect {kernel}`"
                   + ("." if built else f" (into {G.kernel_output_dir(kernel)}/, with the hours it used)."))
    else:
        out.append("it saved no files to /kaggle/working before the stop, so nothing is downloadable.")
    if built:
        out.append(f"to continue: `gpu build ... --resume-from {kernel}` (finished folds are skipped, timed-out ones "
                   "continue from their checkpoint).")
    elif capped:
        out.append("to run it again: a cap of about 1.3-1.5x the time it needs (a run that ends early is charged only "
                   "the hours it ran, though the quota check reserves the whole cap while it runs), and have the "
                   "kernel save the model, then the predictions, as soon as each exists, so a stop costs the last "
                   "phase only.")
    return out


def report_stop(root: str | Path, kernel: str, status: str, text: str = "", watched_s: float | None = None,
                tail: bool = True) -> None:
    """Print what a run that ended as ``cancelled`` or ``error`` left (`stop_lines`): the status text, the log's
    tail (``tail``), whether its cap stopped it (recorded on the run as ``stopped_by``) and the files it saved.
    ``watched_s``: how long ``wait`` saw it run, which bounds a log that stops well before the end."""
    if text:
        print(text)
    if G.is_local(kernel):
        run = G.latest_run(root, kernel)
        if tail:
            print("\n".join(G.LR.log_tail(run)))
        print(f"{kernel}: {status} - the run ended without its report (kg_run.json); the log is "
              f"{Path(run.get('dir') or '.') / 'session.log'}. Folds it finished are in {run.get('out')}/artifacts.")
        return
    files, more, log, why = G.session_output(kernel)
    if not log:
        try:
            log = G.kaggle_for_kernel(kernel, ["kernels", "logs", kernel], timeout=300).stdout or ""
        except (OSError, subprocess.SubprocessError):
            pass
    entries = log_entries(log)
    if tail:
        lines = log_tail(entries) if entries else log.splitlines()[-60:]
        if lines:
            print("\n".join(lines))
    times = [e["time"] for e in entries if isinstance(e.get("time"), (int, float))]
    known = [t for t in (max(times, default=None), watched_s) if t is not None]
    ran_s = max(known) if known else None
    run = G.latest_run(root, kernel)
    fields = {"stopped_by": "cap"} if stopped_by_cap(run, status, ran_s) else {}
    if files is not None:
        fields["saved_files"] = len(files) + (1 if more else 0)  # `gpu wait --collect` collects them
    key, h = G.hours_key(G.run_resource(run)), G.session_hours(run, ran_s)
    if run and h is not None and h > (run.get(key) or 0):  # the log can show a run lasted longer than it was watched
        fields[key] = h
    if fields:
        G.update_run(root, kernel, run.get("version"), **fields)
    lines = stop_lines(kernel, run, status, ran_s, files, more, why)
    for i, line in enumerate(lines):
        print((f"{kernel}: " if i == 0 else "  ") + line)
    problem = G.machine_problem(log, run.get("accelerator"))
    if problem:
        print(G.machine_advice(root, kernel, problem))


def _check_curves(root: Path, kernel: str, state: dict, log_text: str | None = None) -> None:
    """While a kernel runs: every CURVE_CHECK_EVERY_S seconds, print its curve lines when they changed, so a wait in
    the background shows a run going wrong (NaN, divergence, past its peak) before it ends. ``log_text``: the log the
    machine check read at this poll, so one poll reads the log once."""
    now = G._now()
    if state.get("last") is not None and (now - state["last"]).total_seconds() < G.CURVE_CHECK_EVERY_S:
        return
    state["last"] = now
    lines = G.live_curve_lines(root, kernel, log_text)
    if lines and lines != state.get("lines"):
        state["lines"] = lines
        for line in lines:
            print(f"{G._iso(G._now())} {kernel} curve: {line}", flush=True)


def _check_machine(root: Path, kernel: str, state: dict) -> str | None:
    """While a GPU kernel runs: read its log every MACHINE_CHECK_EVERY_S seconds in its first MACHINE_CHECK_MIN
    minutes, until it shows the machine is right or wrong; on a bad machine, say so once (`machine_advice`). Returns
    the log it read at this poll, else None."""
    run = G.latest_run(root, kernel)
    if state["known"] or G.run_resource(run) != "GPU":
        return None
    now = G._now()
    state["first"] = state["first"] or now
    if (now - state["first"]).total_seconds() > G.MACHINE_CHECK_MIN * 60:
        state["known"] = True  # no verdict in the first minutes: the log will not tell
        return None
    if state["last"] is not None and (now - state["last"]).total_seconds() < G.MACHINE_CHECK_EVERY_S:
        return None
    state["last"] = now
    try:
        log = G.kaggle_for_kernel(kernel, ["kernels", "logs", kernel], timeout=120).stdout or ""
    except (OSError, subprocess.SubprocessError):
        return None
    verdict, what = G._machine_verdict(log, run.get("accelerator"))
    if verdict:
        state["known"] = True
    if verdict == "bad":
        print(G.machine_advice(root, kernel, what), flush=True)
    return log


from . import gpu as G  # noqa: E402  (imported last: gpu.py imports this module's names at its top)
