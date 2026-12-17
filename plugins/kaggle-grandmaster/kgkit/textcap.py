"""What a command prints into Claude's context has a cap; what the workspace stores does not.

A list grows with the competition: hundreds of findings, ideas and experiments by the end. Printed whole, it costs
the context of every session and skill that reads it (a skill's ``!`kgkit findings list``` line runs each time the
skill loads). So a list prints one short line per item, keeps the lines that fit a byte budget in the order it
ranked them, and ends with how many it left out and the command that shows them. It never cuts in silence.

    lines = textcap.fit(lines, textcap.LIST_BYTES, more="kgkit findings list -n 200")
    textcap.cut("a long sentence ...", 120)

Standard library only: the session hook imports the modules that use it.
"""

from __future__ import annotations

import re

# Budgets in bytes of UTF-8 (about 4 bytes per token). One place, so a test can hold every surface to them.
LIST_BYTES = 4000  # a list command's default output (findings, ...)
HEADLINE_CHARS = 120  # one item's text in a list: a sentence, the rest is in `show`
ELLIPSIS = "..."  # ASCII: Windows consoles are often cp1252


def cut(text, n: int = HEADLINE_CHARS) -> str:
    """``text`` on one line (whitespace collapsed), at most ``n`` characters: cut at a word boundary when one is near
    the end, with an ASCII ellipsis."""
    s = " ".join(str(text or "").split())
    if len(s) <= n:
        return s
    keep = s[: max(0, n - len(ELLIPSIS))]
    space = keep.rfind(" ")
    if space >= len(keep) * 0.6:
        keep = keep[:space]
    return keep.rstrip(" ,;:-") + ELLIPSIS


_SENTENCE_END = re.compile(r"(?<=[a-z0-9%)\]])[.!?](?=\s+[A-Z0-9\"'(])")


def sentence(text, n: int = HEADLINE_CHARS) -> str:
    """The first sentence of ``text`` (a rule, a result: what comes after it is the evidence), cut to ``n``."""
    s = " ".join(str(text or "").split())
    m = _SENTENCE_END.search(s)
    return cut(s[: m.end()] if m else s, n)


NOTE_CHARS = 200  # a decision's "why" or an idea's result: a sentence or two with its numbers


def long_note(text, what: str, limit: int = NOTE_CHARS) -> str:
    """A note to print when ``text`` (a decision's why, an idea's result) is past ``limit`` characters ('' when not):
    it is still recorded, but it is what lists and searches show, and the detail belongs elsewhere."""
    n = len(" ".join(str(text or "").split()))
    if n <= limit:
        return ""
    return (f"note: this {what} is {n} characters; keep it under {limit} (the result and its numbers, in a sentence "
            "or two: lists, search and the journal show its first sentence). Put the detail in a study README "
            "(studies/<name>/README.md) and cite it.")


def size(lines) -> int:
    """Bytes the lines take when printed one per line."""
    return sum(len(str(x).encode("utf-8")) + 1 for x in lines)


def fit(lines, budget: int | None = LIST_BYTES, more: str = "") -> list[str]:
    """The leading lines that fit ``budget`` bytes (in the order given: rank them first), then, when some are left
    out, one line saying how many and which command shows them. At least one line is kept, however long. A budget of
    None or 0 keeps every line."""
    lines = [str(x) for x in lines]
    if not budget:
        return lines
    out: list[str] = []
    used = 0
    for i, line in enumerate(lines):
        n = len(line.encode("utf-8")) + 1
        if out and used + n > budget:
            left = len(lines) - i
            out.append(f"... {left} more" + (f": `{more}`" if more else "") + ".")
            return out
        out.append(line)
        used += n
    return out
