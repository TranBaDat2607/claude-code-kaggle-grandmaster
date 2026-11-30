"""SubagentStop of ``data-detective``: record its challenge verdict (kgkit.challenge).

A challenge report ends with ``CHALLENGED: #<n>``, ``VERDICT: GO|PROBE|DROP``, ``PROB: <0-1>`` and ``KILL: <...>``.
The verdict is recorded on backlog idea n, by data-detective: only this agent's report is recorded (Claude Code
names the agent in the payload; a model cannot write that entry by printing the lines). A challenge report without
the lines (one naming a challenge, while a dossier written in this session waits for its verdict) or with a bad one
is sent back once to fix them. An investigation report (no challenge lines, nothing it was asked to challenge) goes
through untouched.

Standard library only; never fails closed. ``run.sh`` starts Python only when the payload names data-detective.
"""

from __future__ import annotations

import json
import re
import sys

import _common as C
from kgkit import challenge as CH

DETECTIVE = "data-detective"
CHALLENGED = re.compile(r"^\W*CHALLENGED:\s*\**\s*(?:idea\s*)?#?\s*(\d+)\W*$", re.IGNORECASE)
VERDICT = re.compile(r"^\W*VERDICT:\s*\**\s*(GO|PROBE|DROP)\b\W*$", re.IGNORECASE)
PROB = re.compile(r"^\W*PROB:\s*\**\s*([0-9]*\.?[0-9]+|-)\W*$", re.IGNORECASE)
PROB_ANY = re.compile(r"^\W*PROB:\s*(.*)$", re.IGNORECASE)
KILL = re.compile(r"^\W*KILL:\s*(.*)$", re.IGNORECASE)
MENTIONS = re.compile(r"challeng", re.IGNORECASE)


def _agent(payload: dict) -> str:
    return str(payload.get("agent_type") or "").rsplit(":", 1)[-1]


def _block(reason: str) -> None:
    sys.stdout.write(json.dumps({"decision": "block", "reason": reason}))
    sys.stdout.flush()


def _clean(text: str) -> str:
    return text.strip().strip("`*").strip()


def parse(message: str) -> dict:
    """The last CHALLENGED / VERDICT / PROB / KILL lines of a report (keys present only when found); ``prob_bad``
    holds a PROB line that is not a number."""
    out: dict = {}
    for raw in str(message or "").splitlines():
        line = _clean(raw)
        if m := CHALLENGED.match(line):
            out["idea"] = int(m.group(1))
        elif m := VERDICT.match(line):
            out["verdict"] = m.group(1).upper()
        elif m := PROB.match(line):
            out["prob"] = None if m.group(1) == "-" else float(m.group(1))
            out.pop("prob_bad", None)
        elif m := PROB_ANY.match(line):
            out["prob_bad"] = _clean(m.group(1))
        elif m := KILL.match(line):
            out["kill"] = _clean(m.group(1))
    return out


def _lines(n) -> str:
    return (f"End your report with these four lines: `CHALLENGED: #{n}`, `VERDICT: GO | PROBE | DROP` (one of them), "
            "`PROB: <0-1>` and `KILL: <PROBE: the cheap run and the result that drops the idea; DROP: the evidence; "
            "GO: ->`.")


def main() -> None:
    payload = C.read_input()
    if payload.get("hook_event_name") != "SubagentStop" or _agent(payload) != DETECTIVE:
        return
    root = C.workspace(payload)
    if root is None:
        return
    again = bool(payload.get("stop_hook_active"))
    msg = payload.get("last_assistant_message") or ""
    got = parse(msg)
    if "idea" in got:
        n = got["idea"]
        problem = None
        if "verdict" not in got:
            problem = "the VERDICT line is missing or not one of GO, PROBE, DROP"
        elif "prob_bad" in got:
            problem = f"prob must be a number between 0 and 1, not {got['prob_bad']!r}"
        else:
            try:
                CH.record(root, n, got["verdict"], prob=got.get("prob"), kill=got.get("kill", ""), by=DETECTIVE)
                return
            except ValueError as e:
                problem = str(e)
        if not again and C.once(payload, f"{payload.get('agent_id') or 'main'}:{n}:{msg[-200:]}", kind="challenge"):
            _block(f"Your challenge of idea #{n} was not recorded: {problem}. {_lines(n)}")
        return
    waiting = CH.pending(root, C.session_started(payload)) if MENTIONS.search(msg) else []
    if waiting and not again and C.once(payload, f"{payload.get('agent_id') or 'main'}:{waiting}", kind="challenge"):
        n = waiting[0] if len(waiting) == 1 else "<n>"
        _block(f"Idea {', '.join(f'#{w}' for w in waiting)} waits for your verdict and the report has no challenge "
               f"lines. {_lines(n)}")


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001  - a hook never blocks on its own error
        pass
    sys.exit(0)
