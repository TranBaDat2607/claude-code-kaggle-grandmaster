"""PostToolUse (Write|Edit): when model code is written in a competition workspace, put the compute defaults in front
of Claude; when a new script is a copy of one beside it (``train_v2.py`` next to ``train.py``), say that a variant
belongs behind a flag of the script it varies (``kgkit.layout``), once per file and session; when the workspace
``CLAUDE.md`` gets a dated journal entry or grows past ``kgkit.layout``'s limits (lines, bytes, the bytes of its
``## Current state``), say that the narrative goes in ``kgkit note`` lines and Current state holds pins, once per
session.

A skill loads when the model decides to load it; this hook makes the compute-efficiency guidance arrive whenever a
training or inference script is written, by the main session or by a subagent (which may have no Skill tool, so
the note names the reference file's path). It fires for a ``.py`` file inside a workspace that trains or runs a model
(``kgkit.speedcheck.kind``):

- once per session and domain: the domain's defaults and the reference to read;
- each time the file has a slow pattern not reported yet in this session: the pattern, its line and the fix
  (``kgkit.speedcheck.check``, ``warn`` level only).

State is kept in the temp dir, keyed by session_id. Standard library only; exits 0 on any error and never blocks.
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path

try:
    import _common as C
    from kgkit import layout as LY
    from kgkit import speedcheck as SC
except Exception:  # pragma: no cover - fail open
    sys.exit(0)

MAX_BYTES = 1_000_000


def _state_file(payload: dict) -> Path | None:
    sid = re.sub(r"[^A-Za-z0-9_-]", "", str(payload.get("session_id") or ""))[:64]
    return Path(tempfile.gettempdir()) / "kaggle-gm-router" / f"{sid}.compute.json" if sid else None


def _seen(path: Path | None) -> set:
    if path is None:
        return set()
    try:
        return set(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        return set()


def _remember(path: Path | None, seen: set) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(sorted(seen)), encoding="utf-8")
    except OSError:
        pass


def note_for(path: Path, text: str, rel: str, seen: set, task_domain: str | None = None) -> tuple:
    """(note, keys to remember) for a written file; ('', set()) when there is nothing new to say."""
    k = SC.kind(text)
    if k is None:
        return "", set()
    dom = SC.domain(text) or task_domain
    keys, parts = set(), []
    if dom in SC.DOMAINS and f"domain:{dom}" not in seen:
        ref, defaults = SC.DOMAINS[dom]
        ref_path = (C.PLUGIN_ROOT / "skills" / "compute-efficiency" / "references" / ref).as_posix()
        verb = "trains" if k == "train" else "runs"
        parts.append(f"{rel} {verb} a {dom} model. Apply the compute defaults before running it (skill "
                     f"kaggle-grandmaster:compute-efficiency; reference: {ref_path}): {defaults}. Measure before a "
                     f"long run: `--bench` in the plugin's templates, or `kgkit bench --run \"<command>\"`.")
        keys.add(f"domain:{dom}")
    new = [f for f in SC.check(text) if f.level == "warn" and f"{rel}:{f.code}" not in seen]
    if new:
        found = "; ".join(f"line {f.line}: {f.message}" for f in new[:5])
        parts.append(f"Slow patterns in {rel}: {found}. Fix them, or say in a comment why the script differs.")
        keys |= {f"{rel}:{f.code}" for f in new}
    return " ".join(parts), keys


def main() -> None:
    payload = C.read_input()
    ti = payload.get("tool_input") or {}
    name = ti.get("file_path") or ti.get("path") or ""
    if Path(str(name)).name == "CLAUDE.md":
        root = C.workspace(payload)
        note = claude_md_note(payload, root, Path(name)) if root is not None else ""
        if note:
            C.emit("PostToolUse", additionalContext="[kaggle-grandmaster] " + note)
        return
    if not str(name).lower().endswith(".py"):
        return
    root = C.workspace(payload)
    if root is None:
        return
    path = Path(name)
    if not path.is_absolute():
        path = Path(payload.get("cwd") or ".") / path
    try:
        rel = path.resolve().relative_to(root.resolve()).as_posix()
    except (OSError, ValueError):
        return  # a file outside the workspace
    try:
        if path.stat().st_size > MAX_BYTES:
            return
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        text = ti.get("content") or ""
    if not text:
        return
    state_file = _state_file(payload)
    seen = _seen(state_file)
    try:
        st = C.S.load(root)
        task = (st.task or "").strip().lower() if st else ""
    except Exception:
        task = ""
    task_domain = {"cv": "vision", "nlp": "text", "llm": "llm", "tabular": "tabular", "timeseries": "tabular",
                   "audio": "audio"}.get(task)
    note, keys = note_for(path, text, rel, seen, task_domain)
    if note:
        _remember(state_file, seen | keys)
    variant = variant_note(payload, path, rel)
    notes = [n for n in (variant, note) if n]
    if notes:
        C.emit("PostToolUse", additionalContext="[kaggle-grandmaster] " + " ".join(notes))


def variant_note(payload: dict, path: Path, rel: str) -> str:
    """A note when Write made a copy of a script beside it, once per file and session."""
    if payload.get("tool_name") != "Write":
        return ""
    base = LY.variant_of(path)
    if base is None or not C.once(payload, f"variant:{rel}", "layout"):
        return ""
    return (f"{rel} looks like a copy of {base.name}. A variant belongs behind a flag (or a config file) of "
            f"{base.name}, so the ledger record's command says what changed and the repo stays readable when it goes "
            "public; a one-off probe goes in work/ (ignored by git). Keep the copy only if it is a new pipeline, and "
            "then give it a name that says what it is.")


def claude_md_note(payload: dict, root: Path, path: Path) -> str:
    """A note when the workspace CLAUDE.md (the one Claude Code loads at launch) gets a dated journal entry or grows
    past the limit, once per session for each."""
    if not path.is_absolute():
        path = Path(payload.get("cwd") or ".") / path
    try:
        rel = path.resolve().relative_to(root.resolve()).as_posix()
    except (OSError, ValueError):
        return ""
    if rel not in LY.CLAUDE_MD:
        return ""  # a subfolder's CLAUDE.md loads only on demand
    ti = payload.get("tool_input") or {}
    if payload.get("tool_name") == "Edit":
        added = LY.dated_entries(ti.get("new_string") or "") > LY.dated_entries(ti.get("old_string") or "")
    else:
        added = False  # a Write rewrites the file: only its size says anything
    size = LY.claude_md_size(root)
    problem = LY.claude_md_problem(size) if size and size["name"] == rel else ""
    if problem and C.once(payload, f"claude-md-size:{rel}", "layout"):
        return problem + "."
    if added and C.once(payload, f"claude-md-dated:{rel}", "layout"):
        return (f"That edit adds a dated entry to {rel}, which Claude Code loads into every session and most "
                f"subagents, so a journal there grows with every experiment. Put what no record holds in "
                "`kgkit note \"<line>\"` instead (`kgkit journal` builds the day by day from the notes and the "
                "records), and the plan, a closed direction or a standing gotcha in a pin (`kgkit pin add`). Results "
                "belong in `kgkit ledger decide` / `kgkit backlog set --result`.")
    return ""


if __name__ == "__main__":
    try:
        main()
    except Exception:
        pass
    sys.exit(0)
