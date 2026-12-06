"""PreCompact: what the summary of a competition session must keep, and what it can drop (#188).

Claude Code adds what this hook prints to the instructions of the summary it writes when it compacts (auto or
/compact). Inside a workspace it asks to keep the decisions and the user's answers with their ledger ids, and a
/kg-grind in progress with its budget, grants and the runs in flight with their commands (read from grind.json, so
they are right even if the conversation blurred them), and to drop what kgkit and files hold anyway: command
output, file contents, logs. Outside a workspace it prints nothing.

Standard library only; never fails closed.
"""

from __future__ import annotations

import sys

import _common as C

KEEP = ("Keep in the summary, for this Kaggle competition workspace ({slug}): each decision taken in this conversation "
        "with its ledger id and why (keep, discard, baseline, what to try next), the user's instructions and answers "
        "in their own words, the questions still open to the user, and what was about to be done next.")
DROP = ("Drop: kgkit and Kaggle CLI output, file contents, training logs and tracebacks already dealt with. The "
        "ledger, the backlog and .kaggle-gm/grind.json keep them, and `kgkit grind next` or `kgkit status` reads them "
        "back in one call.")


def grind_lines(root) -> list[str]:
    from kgkit import grind as GR

    g = GR.load(root)
    if g is None:
        return []
    budget = ", ".join(f"{v:g} h" if k == "hours" else f"{v} experiments" for k, v in g.get("budget", {}).items())
    out = [f"Keep the /kg-grind in progress word for word: grind {g['id']}, budget {budget or '?'}"
           + (f", focus {g['focus']}" if g.get("focus") else "") + "; " + GR.grants_line(root, g)
           + "; it continues after the summary (`kgkit grind next --session <this session>`)."]
    for r in g.get("in_flight") or []:
        out.append(f"- run in flight: {r.get('name')}: `{r.get('cmd')}`")
    return out


def main() -> None:
    payload = C.read_input()
    if payload.get("hook_event_name") != "PreCompact":
        return
    root = C.workspace(payload)
    if root is None:
        return
    st = C.S.load(root)
    lines = [KEEP.format(slug=getattr(st, "slug", None) or root.name)]
    try:
        lines += grind_lines(root)
    except Exception:  # noqa: BLE001  - the rest still helps
        pass
    lines.append(DROP)
    sys.stdout.write("\n".join(lines)[:9_000] + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001  - a hook never blocks on its own error
        pass
    sys.exit(0)
