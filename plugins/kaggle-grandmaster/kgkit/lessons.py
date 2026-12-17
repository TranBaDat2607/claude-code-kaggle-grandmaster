"""Lessons from past competitions (``~/.kaggle-gm/lessons.md``), as the session brief shows them: few, short, and from
competitions of the same kind.

/kg-postmortem appends a section per competition, its heading tagged with the task (``kgkit init --task``)::

    ## playground-series-s6e11 — Credit Card Fraud (private 0.94962, silver) [tabular]
    1. Keep other-split public members out of every final. A 50/50 hedge ... lost 42-49u private, six times of six.

The brief loads into every session, so it shows each lesson's rule (its first sentence, cut to a headline), from
the latest sections whose tag is this workspace's task or that have no tag, at most ``PER_COMPETITION`` from one
competition and ``MAX_LESSONS`` in all, and names the file for the evidence. Lessons of other kinds of competition
are counted, not shown.

Standard library only: the session hook imports it.
"""

from __future__ import annotations

import re
from pathlib import Path

from . import textcap as TC

MAX_LESSONS = 6
PER_COMPETITION = 3
TASKS = ("tabular", "cv", "nlp", "llm", "timeseries", "audio", "rl", "optimization", "recsys", "other")
_TAG = re.compile(r"\[([a-z, ]+)\]", re.IGNORECASE)
_ITEM = re.compile(r"^\s*(?:\d+[.)]|[-*])\s+(?P<text>\S.*)$")
_SENTENCE_END = re.compile(r"(?<=[a-z0-9%)\]])[.!?](?=\s+[A-Z0-9\"'(])")


def path() -> Path:
    return Path.home() / ".kaggle-gm" / "lessons.md"


def sections(text: str) -> list[dict]:
    """``[{title, tags, items}]`` in file order: one per ``## `` heading, ``items`` its numbered or bulleted lines
    (the calibration note ``- calibration: ...`` left out: the brief has its own line for it)."""
    out: list[dict] = []
    for line in (text or "").splitlines():
        if line.startswith("## "):
            head = line[3:].strip()
            tags = {t.strip().lower() for m in _TAG.finditer(head) for t in re.split(r"[,\s]+", m.group(1))
                    if t.strip().lower() in TASKS}
            title = _TAG.sub("", head).strip()
            out.append({"title": title, "tags": tags, "items": []})
        elif out:
            m = _ITEM.match(line)
            if m and not m.group("text").lower().startswith("calibration:"):
                out[-1]["items"].append(m.group("text").strip())
    return out


def rule(item: str) -> str:
    """A lesson's rule: its first sentence (the evidence follows it), cut to a headline."""
    m = _SENTENCE_END.search(item)
    return TC.cut(item[: m.end()] if m else item)


def short_title(title: str) -> str:
    """The competition's name without the result in parentheses or the subtitle after a dash."""
    name = re.split(r"\s+[—–-]\s+|\s+\(", title, maxsplit=1)[0]
    return TC.cut(name, 40)


def brief(text: str, task: str | None) -> str:
    """The brief's lessons block for a workspace of ``task`` ('' when there is nothing to show)."""
    secs = [s for s in sections(text) if s["items"]]
    if not secs:
        return ""
    task = (task or "").lower()
    match = [s for s in secs if not task or not s["tags"] or task in s["tags"]]
    shown: list[str] = []
    for s in reversed(match):  # the latest first: the file is appended to
        for item in s["items"][:PER_COMPETITION]:
            if len(shown) == MAX_LESSONS:
                break
            shown.append(f"- {short_title(s['title'])}: {rule(item)}")
    total = sum(len(s["items"]) for s in secs)
    other = sum(len(s["items"]) for s in secs if s not in match)
    left = total - len(shown)
    if not shown:
        return f"Lessons from past competitions: {other} from other kinds of competition in ~/.kaggle-gm/lessons.md."
    kind = f"{task} and untagged" if task else "latest"
    where = ((f"{left} more" + (f" ({other} from other kinds of competition)" if other else "") + " and ")
             if left else "") + "the evidence in ~/.kaggle-gm/lessons.md"
    return f"Lessons from your past competitions ({kind}, the rule of each; {where}):\n" + "\n".join(shown)


def brief_from_home(task: str | None) -> str:
    """``brief`` of the user's ``~/.kaggle-gm/lessons.md``; '' when it is missing or unreadable."""
    try:
        return brief(path().read_text(encoding="utf-8", errors="replace"), task)
    except OSError:
        return ""
