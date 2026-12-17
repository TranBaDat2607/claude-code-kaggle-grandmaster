"""Is the workspace still a repository someone could read? Signs of drift from the layout `kgkit init` sets up.

A competition's repository goes public when the competition ends (/kg-showcase): the final pipeline in ``solution/``,
how the ideas developed in ``journey/``. That works when the tree stayed tidy while the work happened, so these
checks run in the session brief and ``kgkit status``, and the hooks catch the two habits that make most of the mess
at the moment they happen:

- a variant written as a copy of a script (``train_v2.py`` beside ``train.py``) instead of a flag of that script;
- a log written next to the code or the reports instead of in ``work/`` (ignored by git).

The workspace ``CLAUDE.md`` is checked too, for a different reason: Claude Code loads it into every session, again
after ``/compact``, and into most subagents, so a dated journal kept there costs context every time and buries the
rules. Its ``## Current state`` holds pins (``kgkit.pins``); the narrative goes in ``kgkit note`` lines, which nothing
loads until it is opened (``claude_md_line``, and the PostToolUse note in ``hooks/post_write.py``).

Nothing here blocks. Standard library only (hooks import it); every check returns quietly when git fails.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

SRC_SCRIPTS_MAX = 15
UNDECIDED_MIN = 3
WORK = "work"
GENERATED = (".kaggle-gm/remote", ".kaggle-gm/build")
# The workspace CLAUDE.md: the template is ~55 lines, so this leaves ~20 for `## Current state` and room for the
# repo's own additions; Claude Code itself targets under 200 lines per CLAUDE.md and warns past that.
CLAUDE_MD = ("CLAUDE.md", ".claude/CLAUDE.md")
CLAUDE_MD_MAX_LINES = 150
# Lines alone miss a file of few, very long lines (a workspace had 137 lines and 14 KB, half of it Current state).
# The template is ~3.8 KB; this leaves room for a short Current state and the repo's own rules.
CLAUDE_MD_MAX_BYTES = 10_000
# `## Current state`, its heading and the template's paragraph of rules included: 15 pins (kgkit.pins) of up to
# 120 characters and a few lines of rules. HTML comments are not counted: Claude Code strips them.
STATE_HEADING = "## Current state"
STATE_MAX_BYTES = 3_000
JOURNAL = "`kgkit note` lines"
# A dated journal entry: "### 2026-11-14 stack v3", "- 2026-11-14: ...", "## Day 3", "- **2026-11-14** ..."
DATED_RE = re.compile(r"^[ \t]*(?:#{2,6}[ \t]+|[-*][ \t]+)(?:\*\*)?[ \t]*(?:\d{4}-\d{2}-\d{2}|day[ \t]+\d+)\b",
                      re.IGNORECASE | re.MULTILINE)
# train_v2, train-new, train_copy, train (2), "train - Copy": a copy of a script, not a script of its own
VARIANT_RE = re.compile(r"^(?P<base>.+?)(?:[_-](?:v\d+|new|copy|old|fixed|final|alt|tmp|bak|backup|\d)"
                        r"|\s*\(\d+\)|\s+-\s+copy|\s+copy)$", re.IGNORECASE)
# `> x.log`, `>> x.log`, `2>&1 > x.log`, `tee [-a] x.log`, PowerShell `Out-File [-FilePath] x.log`, `Tee-Object x.log`
LOG_RE = re.compile(r"(?:\d?>>?|\btee(?:\s+-a)?|\bOut-File(?:\s+-FilePath)?|\bTee-Object(?:\s+-FilePath)?)\s*"
                    r"(['\"]?)(?P<path>[^\s'\";|&<>]+\.(?:log|out))\1", re.IGNORECASE)


def _git(root: Path, *args: str, timeout: float = 5) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(["git", "-c", "core.quotepath=off", *args], cwd=str(root), capture_output=True,
                              timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None


def _tracked(root: Path, *pathspec: str) -> list[str] | None:
    r = _git(root, "ls-files", "-z", "--", *pathspec)
    if r is None or r.returncode != 0:
        return None
    return [p for p in r.stdout.decode("utf-8", "replace").split("\0") if p]


def variant_of(path: str | Path) -> Path | None:
    """The script a file looks like a copy of (``train_v2.py`` -> ``train.py``), when that script is beside it."""
    path = Path(path)
    m = VARIANT_RE.match(path.stem)
    if not m or not m.group("base").strip():
        return None
    base = path.with_name(m.group("base").strip() + path.suffix)
    try:
        return base if base != path and base.is_file() else None
    except OSError:
        return None


def log_targets(command: str) -> list[str]:
    """Log files a shell command writes to with a relative path outside ``work/`` (and outside .kaggle-gm/, whose logs
    kgkit keeps)."""
    out = []
    for m in LOG_RE.finditer(command or ""):
        p = m.group("path").replace("\\", "/")
        if p.startswith(("/", "~", "$")) or re.match(r"^[A-Za-z]:/", p):
            continue  # an absolute or temp path: outside the repository
        p = p[2:] if p.startswith("./") else p
        if p.split("/")[0] in (WORK, ".kaggle-gm", "..") or p in out:
            continue
        out.append(p)
    return out


def drift(root: str | Path) -> list[str]:
    """One sentence per sign of drift, with what to do about it; [] for a tidy workspace."""
    root = Path(root)
    out = []
    src = root / "src"
    try:
        scripts = sorted(p for p in src.glob("*.py")) if src.is_dir() else []
    except OSError:
        scripts = []
    copies = [(p, variant_of(p)) for p in scripts]
    copies = [(p, b) for p, b in copies if b is not None]
    if copies:
        shown = ", ".join(f"{p.name} (of {b.name})" for p, b in copies[:4]) + (" ..." if len(copies) > 4 else "")
        out.append(f"copies of scripts in src/: {shown}. A variant belongs behind a flag of the script it varies, "
                   "so its record's command says what changed")
    if len(scripts) > SRC_SCRIPTS_MAX:
        out.append(f"src/ has {len(scripts)} scripts at its top level. One-off probes go in work/ (ignored by git); an "
                   "analysis a decision rests on goes in studies/<name>/ with a README; group the pipeline by stage")
    logs = _tracked(root, "*.log", f":(exclude){WORK}", ":(exclude).kaggle-gm")
    if logs:
        out.append(f"{len(logs)} log file(s) tracked by git (e.g. {logs[0]}). Logs go in work/; the numbers that "
                   "matter go in the ledger or a study's README (`git rm --cached <file>` untracks one)")
    gen = _tracked(root, *GENERATED)
    if gen:
        dirs = sorted({"/".join(p.split("/")[:2]) for p in gen})
        out.append(f"{len(gen)} generated file(s) under {' and '.join(dirs)} tracked by git (remote-run downloads, "
                   f"built kernels): `git rm -r --cached {' '.join(dirs)}` untracks them, .kaggle-gm/.gitignore "
                   "keeps them out")
    if (root / WORK).is_dir():
        r = _git(root, "check-ignore", "-q", f"{WORK}/")
        if r is not None and r.returncode == 1:
            out.append("work/ is not ignored by git: add `/work/` to .gitignore")
    return out


def claude_md_lines(root: str | Path) -> tuple[str, int] | None:
    """(name, line count) of the workspace CLAUDE.md that Claude Code loads at launch; None when there is none."""
    for name in CLAUDE_MD:
        p = Path(root) / name
        try:
            if p.is_file():
                with p.open("rb") as f:
                    return name, sum(1 for _ in f)
        except OSError:
            return None
    return None


def current_state(text: str) -> str:
    """The ``## Current state`` section of a CLAUDE.md text, heading included, up to the next level-2 heading ('' when
    there is none)."""
    m = re.search(r"^## Current state[^\n]*\n", text or "", re.MULTILINE)
    if not m:
        return ""
    end = re.search(r"^## ", text[m.end():], re.MULTILINE)
    return text[m.start(): m.end() + end.start()] if end else text[m.start():]


def claude_md_size(root: str | Path) -> dict | None:
    """``{name, lines, bytes, state_bytes}`` of the workspace CLAUDE.md Claude Code loads at launch; None when there
    is none (or it cannot be read)."""
    for name in CLAUDE_MD:
        p = Path(root) / name
        try:
            if p.is_file():
                data = p.read_bytes()
                text = data.decode("utf-8", "replace")
                state = re.sub(r"<!--.*?-->", "", current_state(text), flags=re.DOTALL)
                return {"name": name, "lines": data.count(b"\n") + (1 if data and not data.endswith(b"\n") else 0),
                        "bytes": len(data), "state_bytes": len(state.encode("utf-8"))}
        except OSError:
            return None
    return None


def dated_entries(text: str) -> int:
    """How many dated journal entries (headings or bullets that start with a date or "Day N") the text has."""
    return len(DATED_RE.findall(text or ""))


def _kb(n: int) -> str:
    return f"{n / 1000:.1f} KB"


def claude_md_advice(name: str, n: int, nbytes: int | None = None) -> str:
    size = f"{n} lines" + (f" ({_kb(nbytes)})" if nbytes else "")
    return (f"{name} is {size}, and Claude Code loads all of it into every session (again after /compact) and into "
            f"most subagents. Move the dated notes to {JOURNAL} (`kgkit journal` builds the day by day from them and "
            f"the records; never an @import of a journal file, which would load it at launch) and keep in "
            f"`## Current state` only pins (`kgkit pin import` proposes them from the hand-written lines). Results "
            f"already live in the ledger, the backlog `--result` and the studies' READMEs")


def state_advice(name: str, state_bytes: int) -> str:
    return (f"`{STATE_HEADING}` in {name} is {_kb(state_bytes)} (keep it under {_kb(STATE_MAX_BYTES)}), and Claude "
            f"Code loads it into every session and most subagents. Keep in it only pins, what the tools can't tell, "
            f"one line each: `kgkit pin import` proposes them from the hand-written lines, `kgkit pin add` keeps the "
            f"ones that still hold, then delete the hand-written lines. Drop what finished (runs, recipes of done "
            f"work); the narrative goes in {JOURNAL}, results in `kgkit ledger decide` / `kgkit backlog set --result`")


def claude_md_problem(size: dict | None) -> str:
    """The advice for a workspace CLAUDE.md that grew too long (whole file first, else its Current state); ''."""
    if not size:
        return ""
    if size["lines"] > CLAUDE_MD_MAX_LINES or size["bytes"] > CLAUDE_MD_MAX_BYTES:
        return claude_md_advice(size["name"], size["lines"], size["bytes"])
    if size["state_bytes"] > STATE_MAX_BYTES:
        return state_advice(size["name"], size["state_bytes"])
    return ""


def claude_md_line(root: str | Path) -> str:
    """One line of the session brief and `kgkit status` when the workspace CLAUDE.md has grown past
    CLAUDE_MD_MAX_LINES or CLAUDE_MD_MAX_BYTES, or its Current state past STATE_MAX_BYTES; '' otherwise."""
    try:
        problem = claude_md_problem(claude_md_size(root))
    except Exception:
        return ""
    return problem + "." if problem else ""


def brief_line(root: str | Path) -> str:
    """The drift (one line) and a grown CLAUDE.md (one more) for the session brief; '' when there is neither."""
    out = []
    try:
        found = drift(root)
    except Exception:  # the brief must survive anything here
        found = []
    if found:
        out.append("Repo layout (it goes public when the competition ends, /kg-showcase): " + "; ".join(found) + ".")
    notes = claude_md_line(root)
    if notes:
        out.append(notes)
    return "\n".join(out)


def undecided(recs: list[dict]) -> list[dict]:
    """Records that still need a decision: not re-checks, not controls (a screen's reference run is never
    decided) and not seed replicas (a measurement of the training noise)."""
    return [r for r in recs if not r.get("decision") and not r.get("recheck") and not r.get("control_of")
            and not r.get("replica_of")]


def journey_lines(st, recs: list[dict]) -> list[str]:
    """The phase the work is in and the records with no decision: the journey of the finished competition is told
    from both (`kgkit ledger journey`), so the brief asks for them while the work happens rather than having them
    reconstructed at the end."""
    out = []
    phase = getattr(st, "phase", "") or ""
    if phase:
        n = sum(1 for r in recs if r.get("phase") == phase)
        out.append(f"Phase: \"{phase}\" ({n} record(s) so far). When the work changes direction (a new model family, "
                   "new data, ensembling, the final week), name the new phase: `kgkit ledger phase \"<name>\" --lesson "
                   "\"<what this one taught>\"`.")
    elif len(recs) >= UNDECIDED_MIN:
        out.append("No phase named: `kgkit ledger phase \"<what the work is about now>\"` groups the records that "
                   "follow, so the competition's journey can be told phase by phase when it ends.")
    waiting = undecided(recs)
    if len(waiting) >= UNDECIDED_MIN:
        out.append(f"{len(waiting)} record(s) have no decision (oldest {waiting[0]['id']}): decide each, or a sweep "
                   "at once (`kgkit ledger decide 12..20 discard \"<why>\"`), so the lineage shows how each idea "
                   "fared.")
    return out
