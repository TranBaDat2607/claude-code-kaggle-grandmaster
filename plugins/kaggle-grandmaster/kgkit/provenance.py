"""Whose work each part of a blend or a stack is (#172): ``kgkit ledger members <id>``.

A final is often a stack of blends whose members are not all ledger records: a custom stack script reads public
OOF columns, a model checkpoint, a notebook's output. To credit them (``/kg-showcase``) every leaf is resolved to a
source ``{kind, ref, owner}``, ``kind`` one of :data:`KINDS`, from the first of:

1. ``member_provenance`` on the stack that lists it: an answer recorded with ``ledger members <stack> --set``;
2. a ledger record: walked down when it has members itself, else its ``provenance`` (``ledger import --from``,
   ``ledger add --from``), else the source its import tagged (``notebook``, ``teammate``, ``external``). An
   ``lb-only`` / ``lb-blend`` record without one is unknown (a fork of public notebooks, a blend with public files),
   any other record is the team's own;
3. the stack's entry for it (``params.members`` items ``{name, path, dataset | kernel | model | kind + ref, owner,
   tags, folds_hash, oof_selection}``, written by the script that built the stack);
4. its path: ``/kaggle/input/...`` or a local folder, matched to the inputs the project mounts or downloaded
   (:func:`registry`).

Anything else is ``unknown``: listed with the stack that holds it, never guessed. Standard library only (``bias``
reads the member entries the same way).
"""

from __future__ import annotations

import fnmatch
import json
import re
from pathlib import Path

from . import evalset as E
from . import state as S

KINDS = ("own", "notebook", "dataset", "model", "teammate", "competition", "external", "unknown")
PUBLIC = ("notebook", "dataset", "model", "external")  # other people's published work
GROUPS = ("own", "public", "teammate", "competition", "unknown")
ENTRY_KEYS = (("dataset", "dataset"), ("kernel", "notebook"), ("notebook", "notebook"), ("model", "model"),
              ("competition", "competition"))
STACK_WORDS = ("stack", "blend", "hedge", "ensemble")  # a record's model or tags that say it is made of others
TAG_KINDS = ("notebook", "teammate", "external")  # the --source an import tags its record with
REGISTRY = "inputs.json"


# ----------------------------------------------------------------------------- one source
def owner_of(kind: str, ref: str | None) -> str | None:
    """The owner a ref names: ``owner/slug`` (a model: ``owner/model/framework/variation/version``); a teammate's
    ref is their name."""
    if not ref:
        return None
    if kind == "teammate":
        return ref
    if kind in PUBLIC and "/" in ref:
        return ref.split("/")[0] or None
    return None


def source(kind: str, ref: str | None = None, owner: str | None = None, via: str = "", why: str = "") -> dict:
    ref = str(ref).strip() if ref else None
    return {"kind": kind, "ref": ref, "owner": owner or owner_of(kind, ref), "via": via, **({"why": why} if why else {})}


def parse(spec: str, default_kind: str | None = None) -> dict:
    """``KIND[:REF]`` (``dataset:alice/oof-bank``, ``teammate:dan``, ``own``) as a source; a bare ref takes
    ``default_kind``. Raises ValueError on a kind it does not know."""
    spec = str(spec).strip()
    kind, _, ref = spec.partition(":")
    if kind not in KINDS:
        if default_kind not in KINDS:
            raise ValueError(f"unknown source kind {kind!r}: one of {', '.join(KINDS)} (KIND[:owner/slug])")
        kind, ref = default_kind, spec
    if kind in PUBLIC and kind != "external" and not ref:
        raise ValueError(f"{kind} needs its ref: {kind}:<owner>/<slug>")
    if kind == "teammate" and not ref:
        raise ValueError("teammate needs a name: teammate:<name>")
    return {k: v for k, v in source(kind, ref or None).items() if k != "via"}


def of_record(rec: dict) -> dict:
    prov = rec.get("provenance")
    if isinstance(prov, dict) and prov.get("kind") in KINDS:
        return source(prov["kind"], prov.get("ref"), prov.get("owner"), via="record")
    tags = set(rec.get("tags") or ())
    model = str(rec.get("model") or "").lower()
    if rec.get("model") == "blend" or tags & set(STACK_WORDS) or any(w in model for w in STACK_WORDS):
        return source("unknown", via="ledger", why="a blend or stack whose members are not on record "
                                                    "(params.members): answer for it as a whole with --set")
    for kind in TAG_KINDS:
        if kind in tags:
            return source(kind, via="import tag", why="imported without --from: its owner is not on record")
    if tags & set(E.LB_ONLY_TAGS):
        return source("unknown", via="tag", why="lb-only / lb-blend: built on public notebooks or files")
    return source("own", via="ledger")


def of_entry(entry: dict) -> dict | None:
    if entry.get("kind") in KINDS:
        return source(entry["kind"], entry.get("ref"), entry.get("owner"), via="member entry")
    for key, kind in ENTRY_KEYS:
        if entry.get(key):
            return source(kind, entry[key], entry.get("owner"), via="member entry")
    if entry.get("owner"):
        return source("external", None, entry["owner"], via="member entry")
    return None


# ----------------------------------------------------------------------------- paths
KAGGLE_INPUT = re.compile(r"/kaggle/input/(?:(competitions)/|datasets/([^/]+)/)?([^/]+)")
LOCAL_EXT = re.compile(r"(?:^|/)data/ext/([^/]+)")


def _metadata_inputs(meta: dict) -> list[dict]:
    """The inputs a ``kernel-metadata.json`` mounts, each with its mount name under ``/kaggle/input``."""
    out = []
    for kind, key in (("dataset", "dataset_sources"), ("notebook", "kernel_sources"),
                      ("competition", "competition_sources"), ("model", "model_sources")):
        for ref in meta.get(key) or []:
            parts = str(ref).strip().split("/")
            if kind == "competition" and len(parts) == 1 and parts[0]:
                out.append({"kind": kind, "ref": parts[0], "mount": parts[0]})
            elif kind == "model" and len(parts) == 5:
                out.append({"kind": kind, "ref": "/".join(parts), "mount": parts[1]})
            elif kind in ("dataset", "notebook") and len(parts) == 2 and all(parts):
                out.append({"kind": kind, "ref": "/".join(parts), "mount": parts[1]})
    return out


SKIP_DIRS = {".git", "data", "artifacts", "node_modules", ".venv", "venv", "__pycache__", S.STATE_DIR}


def registry(root: str | Path | None) -> list[dict]:
    """The inputs this project knows the source of: ``.kaggle-gm/inputs.json`` (what ``kgkit datasets pull`` and
    ``kgkit kernels inputs --download`` fetched, by local folder) and every ``kernel-metadata.json`` up to three
    folders deep (by mount name). Each: ``{kind, ref, local?, mount?}``."""
    if root is None:
        return []
    root = Path(root)
    out: list[dict] = []
    try:
        data = json.loads((root / S.STATE_DIR / REGISTRY).read_text(encoding="utf-8"))
        out += [e for e in data if isinstance(e, dict) and e.get("kind") in KINDS and e.get("ref")]
    except (OSError, ValueError, TypeError):
        pass
    for depth in ("*/kernel-metadata.json", "*/*/kernel-metadata.json", "*/*/*/kernel-metadata.json"):
        for p in sorted(root.glob(depth)):
            if SKIP_DIRS & set(p.relative_to(root).parts[:-1]):
                continue
            try:
                out += _metadata_inputs(json.loads(p.read_text(encoding="utf-8")))
            except (OSError, ValueError, AttributeError):
                continue
    return out


def record_input(root: str | Path, local: str | Path, kind: str, ref: str) -> None:
    """Remember that ``local`` (a folder under ``root``) holds ``ref``: member paths inside it resolve to it."""
    root = Path(root)
    path = root / S.STATE_DIR / REGISTRY
    try:
        local = Path(local).resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        local = Path(local).as_posix()
    try:
        data = [e for e in json.loads(path.read_text(encoding="utf-8")) if isinstance(e, dict)]
    except (OSError, ValueError, TypeError):
        data = []
    data = [e for e in data if e.get("local") != local] + [{"kind": kind, "ref": ref, "local": local}]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


def remember_input(local: str | Path, kind: str, ref: str, root: str | Path | None = None) -> None:
    """:func:`record_input` in the project around ``local`` (default: the one the current folder is in); outside a
    project, or when the file cannot be written, nothing: a download never fails on it."""
    root = root or S.find_root(".")
    if root is None:
        return
    try:
        record_input(root, local, kind, ref)
    except OSError:
        pass


def of_path(path: str, reg: list[dict]) -> dict | None:
    p = str(path).replace("\\", "/")
    m = KAGGLE_INPUT.search(p)
    if m and m.group(1):
        return source("competition", m.group(3), via="path")
    if m and m.group(2):
        return source("dataset", f"{m.group(2)}/{m.group(3)}", via="path")
    local = [e for e in reg if e.get("local") and (p == e["local"] or p.startswith(e["local"].rstrip("/") + "/"))]
    if local:
        e = max(local, key=lambda e: len(e["local"]))
        return source(e["kind"], e["ref"], via="path")
    mount = m.group(3) if m else (LOCAL_EXT.search(p).group(1) if LOCAL_EXT.search(p) else None)
    hit = next((e for e in reg if mount and e.get("mount") == mount), None)
    return source(hit["kind"], hit["ref"], via="path") if hit else None


# ----------------------------------------------------------------------------- the walk
def _members(rec: dict) -> list[str]:
    params = rec.get("params") or {}
    raw = params.get("members") or params.get("weights") or ()
    if isinstance(raw, str):
        return []
    return list(dict.fromkeys(r for r in (E.member_ref(m) for m in raw) if r))


def _resolve_id(ref: str, by_id: dict, recs: list[dict]) -> str | None:
    hit = E.resolve_members({"params": {"members": [ref]}}, recs)
    return hit[0] if hit and hit[0] in by_id else None


def walk(rec: dict, recs: list[dict], root: str | Path | None = None, reg: list[dict] | None = None) -> dict:
    """``rec`` as a tree: a stack ``{name, stack: True, children}``, a leaf ``{name, kind, ref, owner, tags, via,
    stack, record}`` (``stack``: the record that lists it, where ``--set`` records its source)."""
    by_id = {r.get("id"): r for r in recs}
    reg = registry(root) if reg is None else reg

    def leaf(name: str, src: dict, holder: str | None, tags=(), record=False) -> dict:
        return {"name": name, **src, "tags": list(tags or ()), "stack": holder, "record": record}

    def node(r: dict, holder: str | None, path: tuple) -> dict | None:
        if r.get("id") in path:
            return None
        refs = _members(r)
        if not refs:
            return leaf(r["id"], of_record(r), holder, r.get("tags"), record=True)
        entries = E.member_entries(r)
        answers = r.get("member_provenance") or {}
        kids = []
        for ref in refs:
            rid = _resolve_id(ref, by_id, recs)
            if ref in answers or rid in answers:
                a = answers.get(ref) or answers[rid]
                kids.append(leaf(rid or ref, source(a.get("kind", "unknown"), a.get("ref"), a.get("owner"),
                                                    via="set"), r["id"], by_id[rid].get("tags") if rid else (),
                                 record=bool(rid)))
            elif rid:
                child = node(by_id[rid], r["id"], (*path, r["id"]))
                if child is not None:
                    kids.append(child)
            else:
                entry = entries.get(ref) or {}
                src = of_entry(entry) or of_path(entry.get("path") or ref, reg) or source(
                    "unknown", via="", why="not a ledger record, and no source is on record for it")
                kids.append(leaf(ref, src, r["id"], entry.get("tags")))
        return {"name": r["id"], "stack": True, "children": kids, "tags": list(r.get("tags") or ())}

    return node(rec, None, ()) or leaf(rec["id"], of_record(rec), None, rec.get("tags"), record=True)


def leaves(tree: dict) -> list[dict]:
    """The tree's leaves, each once (a member in two stacks: the first place it appears)."""
    out: dict[str, dict] = {}

    def go(n: dict) -> None:
        if n.get("stack") is True:
            for c in n["children"]:
                go(c)
        else:
            out.setdefault(n["name"], n)

    go(tree)
    return list(out.values())


def group(leaf: dict) -> str:
    return "public" if leaf["kind"] in PUBLIC else leaf["kind"]


def to_confirm(leaf: dict) -> bool:
    """A leaf the user must answer for: unknown, or someone else's work whose owner is not on record."""
    return leaf["kind"] == "unknown" or (leaf["kind"] in (*PUBLIC, "teammate") and not leaf.get("owner"))


def summary(found: list[dict]) -> dict:
    out = {g: sum(1 for leaf in found if group(leaf) == g) for g in GROUPS}
    out["owners"] = sorted({leaf["owner"] for leaf in found if leaf.get("owner") and leaf["kind"] != "own"})
    out["to_confirm"] = [leaf["name"] for leaf in found if to_confirm(leaf)]
    return out


def report(rec: dict, recs: list[dict], root: str | Path | None = None) -> dict:
    tree = walk(rec, recs, root)
    found = leaves(tree)
    return {"id": rec["id"], "tree": tree, "leaves": found, "summary": summary(found)}


def _line(leaf: dict) -> str:
    who = f" by {leaf['owner']}" if leaf.get("owner") and leaf["kind"] != "own" else ""
    tags = f" [{', '.join(leaf['tags'])}]" if leaf.get("tags") else ""
    why = f" ({leaf['why']})" if leaf.get("why") else ""
    return f"{leaf['name']}: {leaf['kind']}" + (f" {leaf['ref']}" if leaf.get("ref") else "") + who + tags + why


PREFIX = re.compile(r"^([A-Za-z0-9]+[_:.-])")


def _grouped(names: list[str], most: int = 12) -> list[str]:
    """Names sharing a prefix (``bank_``, ``ser:``) three times or more as one glob with its count: a public bank is
    usually answered by one --set."""
    groups: dict[str, list[str]] = {}
    for n in names:
        m = PREFIX.match(n)
        groups.setdefault(m.group(1) if m else n, []).append(n)
    out = []
    for key, members in groups.items():
        out += [f"{key}* ({len(members)})"] if len(members) >= 3 and key not in members else members
    return out[:most] + ([f"... and {len(out) - most} more"] if len(out) > most else [])


def format_report(rep: dict) -> str:
    lines = [f"{rep['id']}: {len(rep['leaves'])} leaves"]

    def go(n: dict, depth: int) -> None:
        pad = "  " * depth
        if n.get("stack") is True:
            lines.append(f"{pad}{n['name']} (stack of {len(n['children'])})")
            for c in n["children"]:
                go(c, depth + 1)
        else:
            lines.append(pad + _line(n))

    go(rep["tree"], 0)
    s = rep["summary"]
    lines += ["", f"own {s['own']}, public {s['public']}" + (f" (by {', '.join(s['owners'])})" if s["owners"] else "")
              + f", teammate {s['teammate']}, competition {s['competition']}, unknown {s['unknown']}"]
    pending = [leaf for leaf in rep["leaves"] if to_confirm(leaf)]
    if pending:
        lines.append(f"to confirm ({len(pending)}): ask the user whose work each is; never guess:")
        for holder in dict.fromkeys(leaf["stack"] or rep["id"] for leaf in pending):
            names = _grouped([leaf["name"] for leaf in pending if (leaf["stack"] or rep["id"]) == holder])
            lines.append(f"  {', '.join(names)}: kgkit ledger members {holder} --set '<name or glob>=<kind>[:<ref>]'")
        lines.append(f"  kinds: {', '.join(KINDS)}; ref: owner/slug (a teammate: their name)")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- answers
def set_answers(led, rec_id: str, specs: list[str]) -> list[str]:
    """Record ``NAME_OR_GLOB=KIND[:REF]`` answers on ``rec_id``: a member that is a ledger record gets the source as
    its own ``provenance``; any other member is answered in the stack's ``member_provenance``. ``rec_id`` itself
    (a plain record) can be named too. Returns what was set; raises ValueError when a pattern matches nothing."""
    rec = led.get(rec_id)
    recs = led.records()
    by_id = {r.get("id"): r for r in recs}
    refs = _members(rec)
    names = {ref: _resolve_id(ref, by_id, recs) for ref in refs} if refs else {rec["id"]: rec["id"]}
    answers = dict(rec.get("member_provenance") or {})
    done = []
    for spec in specs:
        pattern, eq, value = str(spec).partition("=")
        if not eq or not pattern.strip():
            raise ValueError(f"--set {spec!r}: expected <name or glob>=<kind>[:<ref>]")
        src = parse(value)
        hits = [ref for ref, rid in names.items()
                if fnmatch.fnmatchcase(ref, pattern.strip()) or (rid and fnmatch.fnmatchcase(rid, pattern.strip()))]
        if not hits:
            raise ValueError(f"--set {pattern!r} matches no member of {rec['id']}: "
                             + ", ".join(list(names)[:20]) + (" ..." if len(names) > 20 else ""))
        for ref in hits:
            rid = names[ref]
            if rid:
                led.update(rid, provenance=src)
                answers.pop(rid, None)
            else:
                answers[ref] = src
            done.append(f"{rid or ref}: {src['kind']}" + (f" {src['ref']}" if src.get("ref") else ""))
    if refs:
        led.update(rec["id"], member_provenance=answers)
    return done
