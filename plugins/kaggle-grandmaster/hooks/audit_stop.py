"""Stop and SubagentStop: the experiment audit (kgkit.dag, kgkit.edgecheck).

- SubagentStop of ``validation-auditor``: its report ends with ``AUDITED: <id> against <parent>`` (``<id> full``,
  ``<id> blend``) and ``VERDICT: CLEAN|SUSPICIOUS|LEAKING``. The verdict is recorded in ``.kaggle-gm/audits.jsonl``,
  by validation-auditor: only this agent's report is recorded as its verdict (Claude Code names the agent in the
  payload; a model cannot write that entry by printing the lines). A report without the lines, or naming no record,
  is sent back once to add them.
- Stop (the main conversation) and SubagentStop of ``experiment-runner``: a backstop. A run logged in this session
  (since session_start.py marked it) that is not discarded and still owes its audit (the edge checks gave tier 1 or
  2 and no verdict is recorded), or was never checked, holds the turn once, naming the run and the call to make.
  Once per run and per agent, so it never loops.

Standard library only; never fails closed.
"""

from __future__ import annotations

import json
import re
import sys

import _common as C
from kgkit import dag as D

AUDITOR, RUNNER = "validation-auditor", "experiment-runner"
AUDITED = re.compile(r"^\W*AUDITED:\s*(\S+?)\W*\s+(?:(against)\s+(\S+?)|(full|blend|edge))\W*$", re.IGNORECASE)
VERDICT = re.compile(r"^\W*VERDICT:\s*\**\s*(CLEAN|SUSPICIOUS|LEAKING)\b\W*$", re.IGNORECASE)
FINDING = re.compile(r"^\s*\d+[.)]\s+(\[(?:LEAK|RISK|NIT)\].*)$")


def _agent(payload: dict) -> str:
    return str(payload.get("agent_type") or "").rsplit(":", 1)[-1]


def _block(reason: str) -> None:
    sys.stdout.write(json.dumps({"decision": "block", "reason": reason}))
    sys.stdout.flush()


def parse(message: str) -> tuple[str, str | None, str, str] | None:
    """``(id, against, scope, verdict)`` from the last AUDITED and VERDICT lines of a report, or None."""
    audited = verdict = None
    for line in str(message or "").splitlines():
        line = line.strip().strip("`")
        if m := AUDITED.match(line):
            audited = m
        elif m := VERDICT.match(line):
            verdict = m.group(1).upper()
    if audited is None or verdict is None:
        return None
    against = audited.group(3)
    scope = "edge" if against else audited.group(4).lower()
    return audited.group(1), against, scope, verdict


def record_report(root, payload: dict) -> None:
    msg = payload.get("last_assistant_message") or ""
    parsed = parse(msg)
    again = bool(payload.get("stop_hook_active"))
    if parsed is None:
        if not again:
            _block("End the report with the two lines the dossier gives, exactly, as the last lines: `AUDITED: <id> "
                   "against <parent>` (or `AUDITED: <id> full`, `AUDITED: <id> blend`), then `VERDICT: CLEAN`, "
                   "`VERDICT: SUSPICIOUS` or `VERDICT: LEAKING`. They are how the verdict is recorded.")
        return
    rid, against, scope, verdict = parsed
    findings = [m.group(1).strip() for line in msg.splitlines() if (m := FINDING.match(line))]
    try:
        D.append_audit(root, rid, verdict, scope, against=against, findings=findings, by=AUDITOR)
    except ValueError as e:
        if not again:
            _block(f"The verdict was not recorded: {e}. Correct the AUDITED line (the record ids are in the "
                   "dossier's title) and end the report with it and the VERDICT line again.")


def _owed(root, g: D.Graph, rec: dict) -> str | None:
    """What a run logged this session still owes before it can be kept, or None."""
    if rec.get("decision") in ("discard", "inconclusive") or rec.get("unaudited"):
        return None
    if rec.get("control_of") or rec.get("replica_of") or rec.get("recheck"):
        return None
    node = rec["id"]
    parent = g.parent(node)
    scope = "blend" if g.is_blend(node) else "edge" if parent and D.code_of(rec) else "full"
    facts = g.facts(node, parent if scope == "edge" else None, scope)
    if facts is None:
        return f"{node}: its edge checks never ran: `kgkit audit check {node}` (they say whether it needs an audit)"
    if facts.get("tier") == 0:
        return None
    if g.verdict(node, None, "full") or g.verdict(node, parent if scope == "edge" else None, scope):
        return None
    return (f"{node}: tier {facts.get('tier')}, {scope} audit not recorded "
            f"({'; '.join(facts.get('reasons') or []) or 'see `kgkit audit check`'}): `kgkit audit dossier {node} "
            f"--out work/audit/{node}.md`, then the validation-auditor agent on that file")


def backstop(root, payload: dict) -> None:
    started = C.session_started(payload)
    if not started:
        return
    g = D.load(root)
    who = payload.get("agent_id") or "main"
    owed = []
    for node in g.ids():
        rec = g.node(node)
        if str(rec.get("time") or "") < started:
            continue
        why = _owed(root, g, rec)
        if why and C.once(payload, f"{who}:{node}", kind="audit"):
            owed.append(why)
    if owed:
        _block("Runs logged in this session still owe their audit before they can be kept (`kgkit exp finish` refuses "
               "keep until then; discard and inconclusive never wait). Do this before stopping, or say why not:\n- "
               + "\n- ".join(owed))


def main() -> None:
    payload = C.read_input()
    root = C.workspace(payload)
    if root is None:
        return
    event = payload.get("hook_event_name")
    agent = _agent(payload)
    if event == "SubagentStop" and agent == AUDITOR:
        record_report(root, payload)
    elif event == "Stop" or (event == "SubagentStop" and agent == RUNNER):
        backstop(root, payload)


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001  - a hook never blocks on its own error
        pass
    sys.exit(0)
