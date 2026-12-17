"""Phase cards: a closed phase of the work in a few lines, so a long competition's history costs the same context as a
short one's (docs/design: tracking at scale).

A phase is what ``kgkit ledger phase "<name>"`` names: the records logged until the next one carry it. When the work
moves on, the phase it leaves becomes a card, computed from the ledger and the backlog each time it is shown (so it
is never out of date), plus one stored line, its lesson:

    P3 "native-class readers" 0080..0141, 61 records, 2026-12-04..2026-12-17
    best: 0136 CV 0.77515 (first 0080 CV 0.71390)
    worked: 0136 crowd members post-fusion ...; 0130 exact group posterior ...
    closed: #82 2-epoch WeMM-9B warm-up (done); #87 GLM add-on (dropped)
    lesson: readers are judged by fix ratio on the stack's errors, not by correlation with Q8

The session brief shows one line per closed phase; ``kgkit ledger card <phase>`` the whole card; ``kgkit search``
finds them (kind ``phase``). The lesson is written when the phase closes (``ledger phase "<next>" --lesson ...``) or
later (``ledger card <phase> --lesson ...``), at most 120 characters, in ``.kaggle-gm/phases.jsonl``.

Standard library only: the session hook imports it.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from . import state as S
from . import textcap as TC

FILE = "phases.jsonl"
LESSON_MAX = TC.HEADLINE_CHARS
NO_PHASE = "(no phase)"
SHOWN = 3  # records / ideas per line of a card
BRIEF_PHASES = 6  # closed phases the brief lists, the latest


def path(root) -> Path:
    return Path(root) / S.STATE_DIR / FILE


def lessons(root) -> dict[str, str]:
    """{phase: its lesson}, the last one written for each."""
    out: dict[str, str] = {}
    p = path(root)
    if not p.is_file():
        return out
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if isinstance(e, dict) and e.get("op") == "lesson" and isinstance(e.get("phase"), str):
            out[e["phase"]] = str(e.get("lesson") or "")
    return out


def set_lesson(root, phase: str, lesson: str) -> str:
    """Store ``phase``'s lesson (one sentence, at most LESSON_MAX characters); returns it."""
    lesson = " ".join(str(lesson or "").split())
    if not lesson:
        raise ValueError("a lesson needs its text")
    if len(lesson) > LESSON_MAX:
        raise ValueError(f"a phase's lesson is one sentence (at most {LESSON_MAX} characters, this is {len(lesson)}): "
                         "the detail goes in a study README or the post-mortem")
    p = path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"op": "lesson", "phase": phase, "lesson": lesson,
                            "at": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
    return lesson


def _short(eid: str) -> str:
    return str(eid).split("_", 1)[0]


def _cv(r: dict) -> float | None:
    v = r.get("cv")
    return float(v) if isinstance(v, (int, float)) and not r.get("recheck") else None


def phases(recs: list[dict]) -> list[dict]:
    """``[{"name", "n", "records"}]`` in the order the phases first appear (``Ledger.phases``'s order)."""
    out: dict[str, dict] = {}
    for r in recs:
        name = r.get("phase") or NO_PHASE
        out.setdefault(name, {"name": name, "records": []})["records"].append(r)
    for i, p in enumerate(out.values(), 1):
        p["n"] = len(p["records"])
        p["number"] = i
    return list(out.values())


def card(phase: dict, ideas: list[dict], lesson: str = "", greater_is_better: bool = True) -> dict:
    """The card of one phase (from ``phases``): numbers from its records, the ideas closed on them, its lesson."""
    recs = phase["records"]
    ids = [r.get("id") or "" for r in recs]
    short = {_short(i) for i in ids} | set(ids)
    times = sorted(str(r.get("time") or "")[:10] for r in recs if r.get("time"))
    scored = [r for r in recs if _cv(r) is not None]
    sign = 1 if greater_is_better else -1
    best = max(scored, key=lambda r: sign * _cv(r)) if scored else None
    first = scored[0] if scored else None
    kept = sorted((r for r in recs if r.get("decision") in ("keep", "baseline") and _cv(r) is not None),
                  key=lambda r: -sign * _cv(r))[:SHOWN]
    closed = [i for i in ideas if i.get("status") in ("done", "dropped")
              and any(str(e) in short or _short(str(e)) in short for e in (i.get("exp_ids") or []))][-SHOWN - 1:]
    from .search import exp_headline

    return {
        "number": phase["number"], "name": phase["name"], "n": len(recs),
        "first_id": _short(ids[0]) if ids else "", "last_id": _short(ids[-1]) if ids else "",
        "dates": f"{times[0]}..{times[-1]}" if times else "",
        "best": f"{_short(best['id'])} CV {_cv(best):.5f}" if best else "",
        "start": f"{_short(first['id'])} CV {_cv(first):.5f}" if first and first is not best else "",
        "worked": [f"{_short(r['id'])} {TC.cut(exp_headline(r), 70)}" for r in kept],
        "closed": [f"#{i['id']} {TC.cut(i.get('idea') or '', 50)} ({i.get('status')})" for i in closed],
        "discarded": sum(1 for r in recs if r.get("decision") == "discard"),
        "lesson": lesson,
    }


def lines(c: dict) -> list[str]:
    """A card as text, at most 5 lines."""
    head = (f"P{c['number']} \"{c['name']}\" {c['first_id']}..{c['last_id']}, {c['n']} records"
            + (f", {c['dates']}" if c["dates"] else ""))
    out = [head]
    if c["best"]:
        out.append(f"best: {c['best']}" + (f" (first {c['start']})" if c["start"] else ""))
    if c["worked"]:
        out.append("worked: " + "; ".join(c["worked"]))
    if c["closed"] or c["discarded"]:
        out.append("closed: " + "; ".join(c["closed"] + ([f"{c['discarded']} records discarded"] if c["discarded"]
                                                          else [])))
    if c["lesson"]:
        out.append(f"lesson: {c['lesson']}")
    return out


def one_line(c: dict) -> str:
    """A card in one line, for the brief and lists."""
    bits = [f"P{c['number']} \"{TC.cut(c['name'], 50)}\" {c['first_id']}..{c['last_id']} ({c['n']})"]
    if c["best"]:
        bits.append(f"best {c['best']}")
    if c["lesson"]:
        bits.append(f"lesson: {TC.cut(c['lesson'], 90)}")
    elif c["closed"]:
        bits.append(f"closed {', '.join(x.split(' ', 1)[0] for x in c['closed'])}")
    return "; ".join(bits)


def _context(root):
    from . import backlog as B
    from .search import ledger_records

    st = S.load(root)
    recs = ledger_records(root)
    return st, recs, B.Backlog(root).items(), lessons(root)


def cards(root) -> tuple[list[dict], str]:
    """(every phase's card in order, the current phase's name)."""
    st, recs, ideas, les = _context(root)
    gib = getattr(st, "greater_is_better", True) if st is not None else True
    current = (getattr(st, "phase", "") or "") if st is not None else ""
    return [card(p, ideas, les.get(p["name"], ""), gib) for p in phases(recs)], current


def find(root, ref: str) -> dict | None:
    """The card of the phase named ``ref``, or numbered ``ref`` (3 or P3); None when there is none."""
    cs, _ = cards(root)
    ref = (ref or "").strip()
    num = ref[1:] if ref[:1] in ("P", "p") and ref[1:].isdigit() else ref
    for c in cs:
        if (num.isdigit() and c["number"] == int(num)) or c["name"] == ref:
            return c
    return None


def brief_lines(root) -> list[str]:
    """The brief's lines: the latest closed phases, one line each, and how many older ones there are."""
    try:
        cs, current = cards(root)
    except Exception:  # noqa: BLE001 - the brief never fails on it
        return []
    closed = [c for c in cs if c["name"] != (current or NO_PHASE) and c["name"] != NO_PHASE]
    if not closed:
        return []
    shown = closed[-BRIEF_PHASES:]
    older = len(closed) - len(shown)
    return (["Closed phases (`kgkit ledger card <P#>` for one card" + (f"; {older} older not shown" if older else "")
             + "):"] + [f"  - {one_line(c)}" for c in shown])


def _docs(root) -> list[dict]:
    cs, current = cards(root)
    return [{"kind": "phase", "id": f"P{c['number']}", "headline": f"{c['name']} {c['lesson']}",
             "body": " ".join(c["worked"] + c["closed"]), "closed": c["name"] != current,
             "line": "phase " + one_line(c)} for c in cs]


try:
    from . import search as _SE

    _SE.provider("phase")(_docs)
except ImportError:  # pragma: no cover
    pass
