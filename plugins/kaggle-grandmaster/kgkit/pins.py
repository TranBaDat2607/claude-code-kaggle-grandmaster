"""Pins: what every session must keep in mind and no tool can tell, one short line each, rendered into the workspace
CLAUDE.md (docs/design: tracking at scale).

CLAUDE.md loads into every session and most subagents. Its ``## Current state`` was written by hand and grew into a
log (a workspace had 67 lines, 7.7 KB, much of it about runs long finished). A pin is one line with a kind, kept in
``.kaggle-gm/pins.jsonl`` and rendered between two markers inside ``## Current state``:

    kgkit pin add "Submit every validated candidate after its commit run, without asking" --kind policy --by user
    kgkit pin add "Kaggle CLI: prefix PATH=<env>/bin" --kind gotcha
    kgkit pin add "Stage 2 of #117 = 0140; audit before it becomes a final" --kind plan --idea 117 --expires 2026-12-20
    kgkit pin list | rm 3 [4 ...] | render | import

- ``policy``: a standing decision of the user, in their words; ``gotcha``: a lasting trap or fact of the setup;
  ``plan``: what is being done now (give it ``--expires`` or ``--idea``, so it is flagged once it is over).
- At most ``MAX_PINS`` pins of at most ``TEXT_MAX`` characters: ``add`` refuses past either and names the oldest plan
  pins to remove. ``add`` and ``rm`` render the block again; ``render`` does it on demand.
- The session brief names stale pins: past their date, or tied to an idea that is done or dropped.
- ``import`` prints proposed ``pin add`` commands from the hand-written lines of ``## Current state``; it changes
  nothing.

The markers are HTML comments, which Claude Code strips before CLAUDE.md reaches the model: only the pins cost
context. Hooks show pins, they do not enforce them. Standard library only: the session hook imports it.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import time
from pathlib import Path

from . import filelock as FL
from . import state as S
from . import textcap as TC

FILE = "pins.jsonl"
KINDS = ("policy", "gotcha", "plan")
MAX_PINS = 15
TEXT_MAX = TC.HEADLINE_CHARS
BEGIN = "<!-- kg:pins: written by `kgkit pin` (add | rm | render); edits here are overwritten -->"
END = "<!-- /kg:pins -->"
_BEGIN_RE = re.compile(r"^<!-- kg:pins\b.*?-->[ \t]*$", re.MULTILINE)
_END_RE = re.compile(r"^<!-- /kg:pins -->[ \t]*$", re.MULTILINE)
STATE_HEADING = "## Current state"


def path(root) -> Path:
    return Path(root) / S.STATE_DIR / FILE


def _events(root) -> list[dict]:
    p = path(root)
    if not p.is_file():
        return []
    out = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if isinstance(e, dict) and isinstance(e.get("id"), int):
            out.append(e)
    return out


def _fold(events: list[dict]) -> dict[int, dict]:
    pins: dict[int, dict] = {}
    for e in events:
        if e.get("op") == "add":
            pins[e["id"]] = {k: v for k, v in e.items() if k != "op"}
        elif e.get("op") == "rm":
            pins.pop(e["id"], None)
    return pins


def active(root) -> list[dict]:
    """The pins in force, policy first, then gotchas, then plans, each kind in the order added."""
    order = {k: i for i, k in enumerate(KINDS)}
    return sorted(_fold(_events(root)).values(), key=lambda p: (order.get(p.get("kind"), 9), p["id"]))


def _append(root, event: dict) -> None:
    p = path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")


def add(root, text: str, kind: str = "gotcha", expires: str | None = None, idea: int | None = None,
        by: str = "") -> dict:
    """Pin a line; ValueError for a bad kind, date or length, or when MAX_PINS are in force."""
    text = " ".join(str(text or "").split())
    if not text:
        raise ValueError("a pin needs its text")
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    if len(text) > TEXT_MAX:
        raise ValueError(f"a pin is one line of at most {TEXT_MAX} characters (this is {len(text)}): keep the rule or "
                         "the fact; the detail goes in a study README or the ledger")
    if expires:
        try:
            dt.date.fromisoformat(expires)
        except ValueError:
            raise ValueError(f"--expires takes a date (YYYY-MM-DD), not {expires!r}") from None
    p = path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    with FL.locked(p):
        events = _events(root)
        now = _fold(events)
        if len(now) >= MAX_PINS:
            plans = [x for x in sorted(now.values(), key=lambda x: x["id"]) if x.get("kind") == "plan"][:3]
            raise ValueError(f"{MAX_PINS} pins are in force, the most CLAUDE.md should carry: remove one first"
                             + (" (oldest plans: " + "; ".join(f"#{x['id']} {TC.cut(x['text'], 50)}" for x in plans)
                                + f": `kgkit pin rm {plans[0]['id']}`)" if plans else ""))
        pin = {"id": 1 + max((e["id"] for e in events), default=0), "kind": kind, "text": text,
               "expires": expires or None, "idea": int(idea) if idea is not None else None, "by": by or "",
               "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        _append(root, {"op": "add", **pin})
    return pin


def remove(root, ids) -> list[int]:
    """Unpin; returns the ids removed (unknown ones are skipped)."""
    p = path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    with FL.locked(p):
        now = _fold(_events(root))
        gone = [int(i) for i in ids if int(i) in now]
        for i in gone:
            _append(root, {"op": "rm", "id": i, "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    return gone


def line(p: dict) -> str:
    tags = [p.get("kind") or "?"]
    if p.get("expires"):
        tags.append(f"until {p['expires']}")
    if p.get("idea"):
        tags.append(f"idea #{p['idea']}")
    if p.get("by"):
        tags.append(f"by {p['by']}")
    return f"[{', '.join(tags)}] {p['text']}"


def stale(root, today: dt.date | None = None) -> list[tuple[dict, str]]:
    """``[(pin, why)]`` for pins past their date or tied to an idea that is done or dropped."""
    today = today or dt.date.today()
    try:
        from . import backlog as B

        status = {i["id"]: i.get("status") for i in B.Backlog(root).items()}
    except Exception:  # noqa: BLE001 - without the backlog only dates are checked
        status = {}
    out = []
    for p in active(root):
        if p.get("expires"):
            try:
                if dt.date.fromisoformat(p["expires"]) < today:
                    out.append((p, f"expired {p['expires']}"))
                    continue
            except ValueError:
                pass
        if p.get("idea") and status.get(p["idea"]) in ("done", "dropped"):
            out.append((p, f"idea #{p['idea']} {status[p['idea']]}"))
    return out


# ---------------------------------------------------------------------------------------------- CLAUDE.md
def claude_md(root) -> Path | None:
    """The workspace CLAUDE.md Claude Code loads at launch (CLAUDE.md, else .claude/CLAUDE.md); None if neither."""
    for name in ("CLAUDE.md", ".claude/CLAUDE.md"):
        p = Path(root) / name
        if p.is_file():
            return p
    return None


def block(root) -> str:
    pins = active(root)
    body = [f"- {'#' + str(p['id'])} {line(p)}" for p in pins] or ["- (no pins yet: `kgkit pin add \"<one line>\" "
                                                                    "--kind plan|policy|gotcha`)"]
    return "\n".join([BEGIN, *body, END])


def rendered(text: str, blk: str) -> str:
    """``text`` (a CLAUDE.md) with ``blk`` in place of its pins block; without one, at the end of its Current state
    section; without that, in a new section at the end."""
    b, e = _BEGIN_RE.search(text), _END_RE.search(text)
    if b and e and e.start() > b.start():
        return text[: b.start()] + blk + text[e.end():]
    m = re.search(r"^## Current state[^\n]*\n", text, re.MULTILINE)
    if m:
        nxt = re.search(r"^## ", text[m.end():], re.MULTILINE)
        end = m.end() + nxt.start() if nxt else len(text)
        head = text[:end].rstrip("\n")
        return head + "\n\n" + blk + "\n" + ("\n" + text[end:] if end < len(text) else "")
    sep = "" if text.endswith("\n") or not text else "\n"
    return f"{text}{sep}\n{STATE_HEADING}\n\n{blk}\n"


def render(root) -> Path | None:
    """Write the pins into the workspace CLAUDE.md; None when there is no CLAUDE.md (nothing is created)."""
    p = claude_md(root)
    if p is None:
        return None
    raw = p.read_bytes().decode("utf-8")
    crlf = "\r\n" in raw
    text = raw.replace("\r\n", "\n")
    new = rendered(text, block(root))
    if new != text:
        tmp = p.with_suffix(".md.tmp")
        tmp.write_bytes((new.replace("\n", "\r\n") if crlf else new).encode("utf-8"))
        FL.replace(tmp, p)
    return p


def hand_lines(text: str) -> list[str]:
    """The hand-written bullets of ``## Current state`` (outside the pins block)."""
    from .layout import current_state

    sec = current_state(text)
    b, e = _BEGIN_RE.search(sec), _END_RE.search(sec)
    if b and e:
        sec = sec[: b.start()] + sec[e.end():]
    out, cur = [], None
    for ln in sec.splitlines()[1:]:
        if re.match(r"^\s*[-*]\s+", ln):
            cur = re.sub(r"^\s*[-*]\s+", "", ln).strip()
            out.append(cur)
        elif cur is not None and ln.startswith((" ", "\t")) and ln.strip():
            out[-1] += " " + ln.strip()
        else:
            cur = None
    return out


def _guess_kind(text: str) -> str:
    """plan when the line starts with what is being done; policy when it quotes the user's decision; else gotcha."""
    if re.match(r"^\W*(running|next|plan|stage|todo|in flight|now)\b", text, re.IGNORECASE):
        return "plan"
    if re.search(r"\(user\b|\buser (?:said|asked|chose|wants|decided|goal)\b", text, re.IGNORECASE):
        return "policy"
    return "gotcha"


def proposals(root) -> list[str]:
    """`pin add` commands for the hand-written Current state lines, each cut to a pin's length."""
    p = claude_md(root)
    if p is None:
        return []
    out = []
    for text in hand_lines(p.read_text(encoding="utf-8", errors="replace")):
        pin = TC.sentence(text, TEXT_MAX).replace('"', "'")
        out.append(f'kgkit pin add "{pin}" --kind {_guess_kind(text)}')
    return out


def brief_line(root) -> str:
    """The brief's line on stale pins ('' when none)."""
    try:
        old = stale(root)
    except Exception:  # noqa: BLE001 - the brief never fails on it
        return ""
    if not old:
        return ""
    return (f"Pins to renew or remove ({len(old)}): " + "; ".join(f"#{p['id']} {why}: {TC.cut(p['text'], 50)}"
                                                                    for p, why in old[:4])
            + f" (`kgkit pin rm {' '.join(str(p['id']) for p, _ in old[:4])}`).")


def _docs(root) -> list[dict]:
    return [{"kind": "pin", "id": str(p["id"]), "headline": p["text"], "body": p.get("kind") or "", "closed": False,
             "line": f"pin #{p['id']} {line(p)}"} for p in active(root)]


try:
    from . import search as _SE

    _SE.provider("pin")(_docs)
except ImportError:  # pragma: no cover
    pass


def cli_pin(a) -> None:
    root = S.find_root() or Path.cwd()
    try:
        if a.action == "add":
            p = add(root, " ".join(a.args), kind=a.kind or "gotcha", expires=a.expires, idea=a.idea, by=a.by or "")
            print(f"#{p['id']} {line(p)}")
        elif a.action == "rm":
            gone = remove(root, a.args)
            print(f"removed {', '.join('#' + str(i) for i in gone)}" if gone else "no such pin")
        elif a.action == "list":
            pins = active(root)
            old = {p["id"]: why for p, why in stale(root)}
            print("\n".join(f"#{p['id']} {line(p)}" + (f"  <- stale: {old[p['id']]}" if p["id"] in old else "")
                            for p in pins) or "no pins yet")
            return
        elif a.action == "import":
            props = proposals(root)
            print("\n".join(props) if props else "no hand-written lines in ## Current state")
            if props:
                print("(proposals only: edit each to the line worth keeping, run the ones that still hold, then "
                      "delete the hand-written lines from CLAUDE.md)")
            return
    except ValueError as e:
        raise SystemExit(f"pin: {e}")
    out = render(root)
    if a.action == "render" or out is not None:
        print(f"rendered {len(active(root))} pin(s) into {out.relative_to(root).as_posix()}" if out else
              "no CLAUDE.md in this workspace: pins are kept in .kaggle-gm/pins.jsonl")
