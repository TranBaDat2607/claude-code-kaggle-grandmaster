"""SubagentStop: an agent that ends its turn with its own background commands still running is sent back once (#176).

Claude Code keeps an agent with running background work open, and a later report from it can be lost: in #176 a grep
waiting on stdin kept data-detective "running" for an hour and its second report never reached the main session.
`background_tasks` lists what still runs in the session (every agent's, the main conversation's too); hooks/post_tool.py
recorded which of those this agent started (`_common.record_job`). Those still running hold the turn once (per agent
and set of jobs), each named with how to end it: read its output, stop it with TaskStop, or name it in the report when it must outlive
the agent (a training run the main conversation will follow). The main conversation's Stop is not held: it keeps
background work on purpose.

Standard library only; never fails closed.
"""

from __future__ import annotations

import json
import sys

import _common as C

ENDED = {"completed", "failed", "killed", "stopped", "done", "cancelled", "canceled"}


def running_jobs(payload: dict, agent: str) -> list[dict]:
    """This agent's recorded background commands that `background_tasks` still lists as running."""
    tasks = payload.get("background_tasks")
    if not isinstance(tasks, list):
        return []
    mine = C.agent_jobs(payload, agent)
    out = []
    for t in tasks:
        if not isinstance(t, dict) or str(t.get("id")) not in mine:
            continue
        if str(t.get("status") or "running").lower() in ENDED:
            continue
        out.append({"id": str(t["id"]), "command": t.get("command") or mine[str(t["id"])].get("command") or ""})
    return out


def reason(jobs: list[dict]) -> str:
    lines = "\n".join(f"- {j['id']}: {' '.join(str(j['command']).split())[:200]}" for j in jobs)
    return ("You are ending your turn with background commands you started still running:\n" + lines + "\n"
            "Claude Code keeps an agent with running background work open, and a later report from you can be lost. "
            "Before your final report, for each one: read its output (the file named when it started). Stop it with "
            "the TaskStop tool (task_id as above) when its output shows no progress (a command stuck waiting, as one "
            "left with no input file does) or you no longer need it; wait only for one that is about to finish. One "
            "that must outlive you (a training run the main conversation will follow) may stay: name its task id and "
            "output file in your report. Then give your report again.")


def main() -> None:
    payload = C.read_input()
    if payload.get("hook_event_name") != "SubagentStop" or payload.get("stop_hook_active"):
        return
    agent = str(payload.get("agent_id") or "")
    if not agent or not payload.get("session_id"):
        return
    jobs = running_jobs(payload, agent)
    # once per agent and set of jobs: the same jobs never hold it twice; a resumed agent that starts others does
    if jobs and C.once(payload, agent + ":" + ",".join(sorted(j["id"] for j in jobs)), kind="jobs"):
        sys.stdout.write(json.dumps({"decision": "block", "reason": reason(jobs)}))
        sys.stdout.flush()


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001  - a hook never blocks on its own error
        pass
    sys.exit(0)
