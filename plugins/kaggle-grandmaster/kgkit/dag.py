"""The experiment DAG: a read-only graph over the ledger, and the audit log on its nodes and edges.

Every ledger record is a node. Its edges are already in the ledger:

- ``parent``: the run it was compared with (its nearest kept ancestor, usually the accepted baseline then);
- ``member``: a blend's members (``params.members``, or the keys of ``params.weights``);
- ``control``: a control screen of a baseline (``control_of``), never a change of its own;
- ``replica``: a seed re-run of a record (``replica_of``), the same change again.

Siblings are the other runs compared with the same parent, controls and seed re-runs left out: the family
``Ledger.tries`` counts for the best-of-N correction.

The audit log, ``.kaggle-gm/audits.jsonl``, is append-only. An entry audits

- an ``edge``: what a run changed against its parent, read as a diff (``validation-auditor`` with its dossier);
- a ``full`` node: the whole pipeline as the run ran it, which stands for every edge above it (a root, a record with
  no exact code such as an imported or teammate run, a final pick);
- a ``blend`` step: how a blend was built (weights or a stacker fitted on the OOF it reports).

An entry is keyed by the code it read (``kgkit.snapshot.code_ref``: the snapshot, else a clean commit) and by the
command that ran it, so runs of the same code and arguments (seed re-runs, one variant at several rungs) share one
audit, and one variant's audit never covers another's. The latest verdict on the same key wins (a re-audit appends).

A node is **covered** when its own audit and every audit on its way to the root are there (a full audit ends the
walk; an edge the edge checks put at tier 0 needs none) and none says LEAKING; a blend when its own step and every member are. A LEAKING verdict **taints** every node
built on it.

Standard library only: the Stop and SubagentStop hooks read and write the audit log through it.
"""

from __future__ import annotations

import json
import re
import shlex
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import filelock as FL
from . import snapshot as SN

STATE_DIR = ".kaggle-gm"
AUDITS = "audits.jsonl"
VERDICTS = ("CLEAN", "SUSPICIOUS", "LEAKING")
SCOPES = ("edge", "full", "blend")
CHECKS_BY = "edge-checks"  # who wrote an entry that holds the edge checks' facts, not a verdict
# what one experiment changes (`change.kind` on its record). The leak-prone kinds are where leaks come from: they are
# audited at any gain, the others when the numbers look wrong
KINDS = ("features", "preprocessing", "data", "postproc", "inference", "model", "training", "hparams", "seed", "speed",
         "blend")
LEAK_PRONE = ("features", "preprocessing", "data", "postproc", "inference")
CHANGE_ENV, CHANGE_KIND_ENV = "KG_CHANGE", "KG_CHANGE_KIND"
# a run's own label and bookkeeping, not part of what it changed
_IGNORED_OPTIONS = ("--name", "--parent", "--notes", "--change", "--change-kind")
_OPTION = re.compile(r"^--?[A-Za-z]")


def audits_path(root: str | Path) -> Path:
    return Path(root) / STATE_DIR / AUDITS


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(d, dict):
                out.append(d)
    return out


def check_change(change) -> dict | None:
    """``{"summary", "kind"}`` from a dict, a summary string or None; ValueError for a kind not in KINDS."""
    if change is None:
        return None
    if isinstance(change, str):
        change = {"summary": change}
    summary = str(change.get("summary") or "").strip() or None
    kind = change.get("kind") or None
    if kind is not None and kind not in KINDS:
        raise ValueError(f"change kind must be one of {', '.join(KINDS)}, not {kind!r}")
    return {"summary": summary, "kind": kind} if summary or kind else None


def code_of(rec: dict) -> str | None:
    """The exact code a record ran from, or None when it is not known (no snapshot and a dirty or unknown tree)."""
    ref, exact = SN.code_ref(rec)
    return ref if exact else None


def _split_cmd(cmd: str | None) -> tuple[list[str], list[list[str]]] | None:
    """(the words before the first option, [[option, value...], ...]) of a command, or None when it cannot be split."""
    if not cmd:
        return None
    try:
        words = shlex.split(cmd)
    except ValueError:
        return None
    head, groups, cur = [], [], None
    for w in words:
        if _OPTION.match(w):
            cur = [w]
            groups.append(cur)
        elif cur is None:
            head.append(w)
        else:
            cur.append(w)
    return head, [g for g in groups if g[0].split("=", 1)[0] not in _IGNORED_OPTIONS]


def cmd_options(cmd: str | None) -> dict[str, str]:
    """The options a command ran with, ``{"--lr": "3e-4", "--amp": ""}``, its own name, parent, notes and change
    left out."""
    parts = _split_cmd(cmd)
    out: dict[str, str] = {}
    for g in (parts[1] if parts else []):
        name, _, inline = g[0].partition("=")
        out[name] = " ".join(([inline] if inline else []) + g[1:])
    return out


def cmd_key(cmd: str | None) -> str | None:
    """The command as a change: the run's own name, parent, notes and change dropped, options in a fixed order (the
    same flags typed in another order are the same run)."""
    if not cmd:
        return None
    parts = _split_cmd(cmd)
    if parts is None:
        return cmd
    head, groups = parts
    return " ".join(head + [" ".join(g) for g in sorted(groups)])


def _blend_refs(rec: dict) -> list[str]:
    params = rec.get("params") or {}
    members = params.get("members")
    if not members and isinstance(params.get("weights"), dict):
        members = list(params["weights"])
    if not isinstance(members, (list, tuple)):
        return []
    from . import evalset as E

    return [r for r in (E.member_ref(m) for m in members) if r]


@dataclass
class Coverage:
    """What a node still needs before it counts as audited: ``missing`` is ``(node, against, scope)`` root first,
    ``leaking`` the nodes on its way whose audit said LEAKING, ``suspicious`` those that said SUSPICIOUS.
    ``external`` is ``(member, blend)`` for each blend member no ledger record holds (a public OOF file): it has no
    code and no dossier of its own, so the audit of the blend that lists it judges it (#180)."""

    missing: list[tuple[str, str | None, str]] = field(default_factory=list)
    external: list[tuple[str, str]] = field(default_factory=list)
    leaking: list[str] = field(default_factory=list)
    suspicious: list[str] = field(default_factory=list)

    @property
    def covered(self) -> bool:
        return not self.missing and not self.leaking


class Graph:
    def __init__(self, records: list[dict], audits: list[dict]):
        self._recs = [r for r in records if isinstance(r.get("id"), str)]
        self._nodes = {r["id"]: r for r in self._recs}
        self._audits = audits

    # ------------------------------------------------------------------------------------------ nodes and edges
    def ids(self) -> list[str]:
        return [r["id"] for r in self._recs]

    def node(self, ref: str) -> dict:
        return self._nodes[self.resolve(ref)]

    def resolve(self, ref: str) -> str:
        """The id for ``ref``, as ``Ledger.get`` finds it: the id, else a record's name, else its number."""
        ref = str(ref)
        if ref in self._nodes:
            return ref
        named = next((r["id"] for r in self._recs if r.get("name") == ref), None)
        if named:
            return named
        if ref.isdigit():
            same = [r["id"] for r in self._recs if r["id"].split("_")[0].isdigit()
                    and int(r["id"].split("_")[0]) == int(ref)]
            if len(same) == 1:
                return same[0]
        raise KeyError(f"experiment {ref!r} not found in the ledger")

    def _ref(self, ref) -> str | None:
        try:
            return self.resolve(ref) if ref else None
        except KeyError:
            return None

    def parent(self, ref: str) -> str | None:
        return self._ref(self.node(ref).get("parent"))

    def children(self, ref: str) -> list[str]:
        me = self.resolve(ref)
        return [r["id"] for r in self._recs if self._ref(r.get("parent")) == me]

    def siblings(self, ref: str) -> list[str]:
        """The other runs compared with the same parent: controls, seed re-runs and re-checks on re-drawn folds are
        not changes of their own."""
        me = self.resolve(ref)
        parent = self.parent(me)
        if parent is None:
            return []
        return [c for c in self.children(parent) if c != me and self._is_change(self._nodes[c])]

    @staticmethod
    def _is_change(rec: dict) -> bool:
        return not (rec.get("control_of") or rec.get("replica_of") or rec.get("recheck"))

    def members(self, ref: str) -> list[str]:
        """A blend's members as ids (a member the ledger does not hold, such as a public file, as given)."""
        return [self._ref(m) or m for m in _blend_refs(self.node(ref))]

    def is_blend(self, ref: str) -> bool:
        return bool(_blend_refs(self.node(ref)))

    def path(self, ref: str) -> list[str]:
        """The parent chain from the root down to ``ref``."""
        chain, cur = [], self.resolve(ref)
        while cur is not None and cur not in chain:
            chain.append(cur)
            cur = self.parent(cur)
        return chain[::-1]

    def edges(self) -> list[tuple[str, str, str]]:
        """``(child, parent, kind)`` for every edge: kind ``parent``, ``member``, ``control`` or ``replica``."""
        out = []
        for r in self._recs:
            if (p := self._ref(r.get("parent"))) is not None:
                out.append((r["id"], p, "parent"))
            for m in (self.members(r["id"]) if _blend_refs(r) else []):
                if m in self._nodes:
                    out.append((r["id"], m, "member"))
            if (c := self._ref(r.get("control_of"))) is not None:
                out.append((r["id"], c, "control"))
            if (o := self._ref(r.get("replica_of"))) is not None:
                out.append((r["id"], o, "replica"))
        return out

    # ------------------------------------------------------------------------------------------ audits
    def _key(self, node: str, against: str | None, scope: str) -> dict:
        rec = self._nodes[node]
        par = self._nodes.get(against) if against else None
        return {"code": {"node": code_of(rec), "against": code_of(par) if par else None},
                "cmd": {"node": cmd_key(rec.get("cmd")), "against": cmd_key(par.get("cmd")) if par else None}}

    def _matches(self, e: dict, node: str, against: str | None, scope: str, facts: bool = False) -> bool:
        if e.get("scope") != scope:
            return False
        if (e.get("by") != CHECKS_BY or e.get("verdict") is not None) if facts else e.get("verdict") not in VERDICTS:
            return False
        key = self._key(node, against, scope)
        code, cmd = e.get("code") or {}, e.get("cmd") or {}
        if scope == "blend" or key["code"]["node"] is None:  # keyed by the record itself
            return e.get("id") == node and code.get("node") == key["code"]["node"]
        same_node = code.get("node") == key["code"]["node"] and cmd.get("node") == key["cmd"]["node"]
        if scope == "full":
            return same_node
        return same_node and code.get("against") == key["code"]["against"] \
            and cmd.get("against") == key["cmd"]["against"]

    def verdict(self, ref: str, against: str | None = None, scope: str = "edge") -> dict | None:
        """The latest audit of ``ref`` (against ``against``, in ``scope``) on the code it ran, or None."""
        node = self.resolve(ref)
        hits = [e for e in self._audits if self._matches(e, node, against, scope)]
        return hits[-1] if hits else None

    def facts(self, ref: str, against: str | None = None, scope: str = "edge") -> dict | None:
        """The latest edge-check facts on ``ref`` (``kgkit.edgecheck``: no verdict, a tier) on the code it ran."""
        node = self.resolve(ref)
        hits = [e for e in self._audits if self._matches(e, node, against, scope, facts=True)]
        return hits[-1] if hits else None

    def cleared(self, ref: str, against: str | None) -> bool:
        """True when the edge checks put this edge at tier 0 (nothing for the auditor to read) on the code it ran."""
        f = self.facts(ref, against, "edge")
        return f is not None and f.get("tier") == 0

    def audits(self, ref: str) -> list[dict]:
        """Every audit entry written for ``ref``, oldest first."""
        node = self.resolve(ref)
        return [e for e in self._audits if e.get("id") == node]

    def own_verdict(self, ref: str) -> dict | None:
        """The audit that speaks for the node itself: its full audit, else its blend step, else its edge."""
        node = self.resolve(ref)
        return (self.verdict(node, None, "full") or (self.verdict(node, None, "blend") if self.is_blend(node) else None)
                or (self.verdict(node, self.parent(node), "edge") if self.parent(node) else None))

    def coverage(self, ref: str) -> Coverage:
        cov, seen = Coverage(), set()

        def note(entry: dict, node: str) -> None:
            if entry["verdict"] == "LEAKING":
                cov.leaking.append(node)
            elif entry["verdict"] == "SUSPICIOUS":
                cov.suspicious.append(node)

        def need(node: str, blend: str | None = None) -> None:
            if node not in self._nodes:  # a blend member the ledger does not hold: its blend's audit judges it
                if (node, blend) not in cov.external:
                    cov.external.append((node, blend))
                return
            if node in seen:
                return
            seen.add(node)
            if self.is_blend(node):
                e = self.verdict(node, None, "blend")
                if e:
                    note(e, node)
                else:
                    cov.missing.append((node, None, "blend"))
                for m in self.members(node):
                    need(m, node)
                return
            full = self.verdict(node, None, "full")
            if full:
                note(full, node)
                return
            parent = self.parent(node)
            if parent is None or code_of(self._nodes[node]) is None:
                cov.missing.append((node, None, "full"))
                return
            need(parent)
            e = self.verdict(node, parent, "edge")
            if e:
                note(e, node)
            elif not self.cleared(node, parent):
                cov.missing.append((node, parent, "edge"))

        need(self.resolve(ref))
        return cov

    def tainted(self, ref: str) -> list[str]:
        """The nodes audited LEAKING that ``ref`` is built on (itself included)."""
        return self.coverage(ref).leaking


def load(root: str | Path) -> Graph:
    root = Path(root)
    return Graph(_read_jsonl(root / STATE_DIR / "ledger.jsonl"), _read_jsonl(audits_path(root)))


def append_audit(root: str | Path, ref: str, verdict: str | None, scope: str, against: str | None = None,
                 findings: list[str] | None = None, by: str = "", why: str = "", **extra) -> dict:
    """Append one audit to ``.kaggle-gm/audits.jsonl`` and return it. ``against`` defaults to the record's parent for
    an edge; the code and command each side ran are filled in from the ledger. ``verdict`` None records facts
    without a judgement (the edge checks). Raises ValueError for what cannot be keyed."""
    if verdict is not None and verdict not in VERDICTS:
        raise ValueError(f"verdict must be one of {', '.join(VERDICTS)}, not {verdict!r}")
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {', '.join(SCOPES)}, not {scope!r}")
    g = load(root)
    try:
        node = g.resolve(ref)
    except KeyError as e:
        raise ValueError(str(e.args[0])) from None
    if scope == "edge":
        try:
            against = g.resolve(against) if against else g.parent(node)
        except KeyError as e:
            raise ValueError(str(e.args[0])) from None
        if against is None:
            raise ValueError(f"{node} has no parent: audit it whole (scope full)")
        if verdict is not None and (code_of(g.node(node)) is None or code_of(g.node(against)) is None):
            raise ValueError(f"{node} or {against} has no exact code (no snapshot, and the tree was not clean): "
                             "there is no diff to audit; audit it whole (scope full)")
    else:
        against = None
        if scope == "blend" and not g.is_blend(node):
            raise ValueError(f"{node} is not a blend (no members in its params): scope edge or full")
    entry = {"id": node, "against": against, "scope": scope, **g._key(node, against, scope), "verdict": verdict,
             "findings": [str(f) for f in (findings or [])], "by": by, "why": why,
             "at": time.strftime("%Y-%m-%dT%H:%M:%S"), **extra}
    path = audits_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with FL.locked(path):
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    return entry


# ---------------------------------------------------------------------------------------------- display
def _status(g: Graph, node: str) -> str:
    e = g.own_verdict(node)
    if e is None:
        return "not audited"
    return f"{e['scope']} {e['verdict']}"


def _css(g: Graph, node: str) -> str:
    e = g.own_verdict(node)
    return "unaudited" if e is None else e["verdict"].lower()


def _subset(g: Graph, ref: str | None) -> list[str]:
    if ref is None:
        return g.ids()
    me = g.resolve(ref)
    keep = set(g.path(me)) | set(g.siblings(me)) | set(g.children(me))
    keep |= {m for m in (g.members(me) if g.is_blend(me) else []) if m in g._nodes}
    return [i for i in g.ids() if i in keep]


def _label(g: Graph, node: str) -> str:
    r = g.node(node)
    cv = r.get("cv")
    bits = [f"CV {cv:.5g}" if isinstance(cv, (int, float)) else "no CV", r.get("decision") or "-"]
    if r.get("control_of"):
        bits.append("control")
    if r.get("replica_of"):
        bits.append("seed re-run")
    return "  ".join(bits)


def render(g: Graph, ref: str | None = None) -> str:
    """The graph as an indented tree (each run under the run it was compared with), with each node's audit."""
    nodes = _subset(g, ref)
    inside = set(nodes)
    lines: list[str] = []

    def walk(node: str, depth: int) -> None:
        tail = [_status(g, node)]
        bad = [t for t in g.tainted(node) if t != node]
        if bad:
            tail.append(f"built on LEAKING {', '.join(bad)}")
        if g.is_blend(node):
            tail.append(f"members {', '.join(g.members(node))}")
        lines.append(f"{'  ' * depth}{node}  {_label(g, node)}  [{'; '.join(tail)}]")
        for c in g.children(node):
            if c in inside:
                walk(c, depth + 1)

    for n in nodes:
        p = g.parent(n)
        if p is None or p not in inside:
            walk(n, 0)
    return "\n".join(lines) if lines else "(ledger is empty)"


def _mid(node: str) -> str:
    return "n" + re.sub(r"[^A-Za-z0-9_]", "_", node)


def mermaid(g: Graph, ref: str | None = None) -> str:
    """The graph as a Mermaid flowchart: parent edges solid, blend members dotted, nodes coloured by audit."""
    nodes = _subset(g, ref)
    inside = set(nodes)
    out = ["flowchart TD",
           "  classDef clean fill:#d8f0dc,stroke:#2e7d32,color:#000",
           "  classDef suspicious fill:#fff4c2,stroke:#c9a400,color:#000",
           "  classDef leaking fill:#fde2e2,stroke:#c0392b,color:#000",
           "  classDef unaudited fill:#eeeeee,stroke:#888,color:#000"]
    for n in nodes:
        out.append(f'  {_mid(n)}["{n}<br/>{_label(g, n)}"]')
    for child, other, kind in g.edges():
        if child in inside and other in inside:
            if kind == "parent":
                out.append(f"  {_mid(other)} --> {_mid(child)}")
            elif kind == "member":
                out.append(f"  {_mid(other)} -.->|member| {_mid(child)}")
    for n in nodes:
        out.append(f"  class {_mid(n)} {_css(g, n)}")
    return "\n".join(out)
