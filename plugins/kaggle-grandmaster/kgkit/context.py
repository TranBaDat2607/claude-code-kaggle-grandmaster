"""Context packs: what one task needs from everything the workspace tracks, in a few KB (docs/design: tracking at scale).

A skill or an agent starting a task used to read the reports, the journal and full lists to find what bears on it.
A pack gathers it for the task, ranked, each part cut to its share of a byte budget, and ends with the commands
that show more:

    kgkit context 118          # an idea: it, the runs on it and their parents, its findings, what was closed nearby,
                               # the user's standing decisions
    kgkit context --now        # where the work is (also with no argument): the phase, its card, closed phases, top ideas, open questions,
                               # recent decisions, pins
    kgkit context --ideas      # for deciding what to try next: findings no idea uses yet, closed directions

Nothing here writes anything. Standard library only: hooks may import it.
"""

from __future__ import annotations

from pathlib import Path

from . import state as S
from . import textcap as TC

BUDGET = 4000


def _section(title: str, items: list[str], share: int, more: str = "") -> list[str]:
    """A titled part cut to ``share`` bytes ('' parts are dropped)."""
    if not items:
        return []
    return [f"{title}:"] + [f"  {x}" for x in TC.fit(items, max(share - len(title) - 2, 200), more=more)]


def _pack(parts: list[tuple[str, list[str], float, str]], budget: int, footer: str) -> str:
    """Join the parts, each with its share of ``budget`` (shares of parts left empty go to the others)."""
    live = [p for p in parts if p[1]]
    total = sum(p[2] for p in live) or 1.0
    room = budget - len(footer) - 1
    out: list[str] = []
    for title, items, weight, more in live:
        out += _section(title, items, int(room * weight / total), more)
    return "\n".join(out + [footer])


def _data(root):
    from . import backlog as B
    from . import findings as F
    from . import phasecard as PC
    from . import pins as PN
    from .search import ledger_records

    return S.load(root), ledger_records(root), B.Backlog(root), F, PC, PN


def _exp_line(r: dict) -> str:
    from .search import exp_headline

    cv = f"CV {r['cv']:.5f}" if isinstance(r.get("cv"), (int, float)) else "CV ?"
    return f"{r['id']} [{r.get('decision') or 'undecided'}; {cv}] {exp_headline(r)}"


def _by_id(recs: list[dict]) -> dict[str, dict]:
    out = {}
    for r in recs:
        rid = str(r.get("id") or "")
        out[rid] = r
        out.setdefault(rid.split("_", 1)[0], r)
    return out


def _policy_lines(PN, root) -> list[str]:
    return [f"#{p['id']} {PN.line(p)}" for p in PN.active(root) if p.get("kind") == "policy"]


def idea_pack(root, n: int, budget: int = BUDGET) -> str:
    """The pack for backlog idea ``n``; KeyError when there is no such idea."""
    from . import search as SE

    st, recs, bl, F, PC, PN = _data(root)
    item = next((i for i in bl.items() if i["id"] == int(n)), None)
    if item is None:
        raise KeyError(f"no backlog idea #{n}")
    head = [f"#{item['id']} [{item.get('status')}] {TC.cut(item.get('idea'), 240)}",
            f"gain {item.get('gain', 0):g}, prob {item.get('prob', 0):g}, human h {item.get('cost', 0):g}, "
            f"GPU h {item.get('gpu_hours') or 0:g}; source {item.get('source') or '-'}"]
    skill = S.domain_skill(st.task if st else "")
    if skill:
        head.append(f"playbook: the {skill} skill (read it before writing the code)")
    try:
        from . import challenge as CH

        v = CH.latest(root, item)
        if v:
            head.append(f"challenge: {v.get('verdict')} (prob {v.get('prob')}) {TC.cut(v.get('kill') or '', 160)}")
    except Exception:  # noqa: BLE001 - the pack works without it
        pass
    if item.get("evidence"):
        head.append("evidence: " + TC.cut(item["evidence"], 300))
    if item.get("result"):
        head.append("result: " + TC.cut(item["result"], 300))
    byid = _by_id(recs)
    runs, seen = [], set()
    for e in item.get("exp_ids") or []:
        r = byid.get(str(e)) or byid.get(str(e).split("_", 1)[0])
        depth = 0
        while r is not None and r["id"] not in seen and depth < 4:
            seen.add(r["id"])
            runs.append(("  " * depth + ("parent " if depth else "")) + _exp_line(r))
            r = byid.get(str(r.get("parent") or "")) if r.get("parent") else None
            depth += 1
    text = f"{item.get('idea')} {item.get('evidence') or ''}"
    linked = [i for i in F.items(root) if i.get("idea") == item["id"]]
    rel = [d for d in SE.search(root, text, kinds=["finding"], n=8) if int(d["id"]) not in {i["id"] for i in linked}]
    finds = [F.short(i) for i in linked] + [d["line"].removeprefix("finding ") for d in rel]
    closed = [d["line"] for d in SE.search(root, text, kinds=["idea", "exp", "phase"], closed=True, n=10)
              if not (d["kind"] == "idea" and d["id"] == str(item["id"]))]
    parts = [
        (f"Idea #{item['id']}", head, 0.25, ""),
        ("Runs on it (and their parents)", runs, 0.2, "kgkit ledger lineage <id>"),
        ("Findings (linked, then related)", finds, 0.2, "kgkit search <words> --kind finding"),
        ("Closed nearby (do not repeat without new evidence)", closed, 0.25, "kgkit search <words> --closed"),
        ("User's standing decisions", _policy_lines(PN, root), 0.1, "kgkit pin list"),
    ]
    return _pack(parts, budget, "More: `kgkit findings show <id>`, `kgkit ledger show <id>`, `kgkit search <words>`.")


def phase_pack(root, budget: int = BUDGET) -> str:
    """Where the work is: the pack a loop or a new session starts from."""
    from . import evalset as EV

    st, recs, bl, F, PC, PN = _data(root)
    cards, current = PC.cards(root)
    now = []
    if st is not None:
        now.append(f"{st.slug}: metric {st.metric or '?'} ({'higher' if st.greater_is_better else 'lower'} is "
                   f"better), {S.deadline_line(st)}")
    acc = EV.accepted_baseline(recs) if recs else None
    if acc:
        now.append("accepted baseline " + _exp_line(acc))
    cur = next((c for c in cards if c["name"] == current), None)
    if cur:
        now += PC.lines(cur)
    closed = [PC.one_line(c) for c in reversed(cards) if c is not cur and c["name"] != PC.NO_PHASE]
    ideas = [f"#{i['id']} [{i.get('status')}; score {bl.score(i):.2f}] {TC.cut(i.get('idea'), 100)}"
             for i in bl.ranked()]
    qs = [F.short(i) for i in F.actionable(F.items(root))]
    decided = sorted((r for r in recs if r.get("decision")), key=lambda r: r.get("decision_seq") or 0)
    recent = [_exp_line(r) for r in reversed(decided)]
    pins = [f"#{p['id']} {PN.line(p)}" for p in PN.active(root)]
    parts = [
        ("Now", now, 0.2, ""),
        ("Closed phases, latest first", closed, 0.12, "kgkit ledger card"),
        ("Top ideas", ideas, 0.18, "kgkit backlog list"),
        ("Open questions, then findings no idea uses", qs, 0.18, "kgkit findings list"),
        ("Recent decisions", recent, 0.17, "kgkit ledger list"),
        ("Pins", pins, 0.15, "kgkit pin list"),
    ]
    return _pack(parts, budget, "More: `kgkit context <idea>`, `kgkit search <words>`, `kgkit ledger card <P#>`.")


def ideas_pack(root, budget: int = BUDGET) -> str:
    """For deciding what to try next: findings no idea uses yet, and what was closed (not to propose again)."""
    st, recs, bl, F, PC, PN = _data(root)
    cards, current = PC.cards(root)
    qs = [F.short(i) for i in F.actionable(F.items(root))]
    done = sorted((i for i in bl.items() if i.get("status") in ("done", "dropped")),
                  key=lambda i: str(i.get("updated") or i.get("created") or ""), reverse=True)
    closed_ideas = [f"#{i['id']} [{i.get('status')}] {TC.cut(i.get('idea'), 80)}"
                    + (f" => {TC.sentence(i.get('result') or '', 80)}" if i.get("result") else "") for i in done]
    phases = [PC.one_line(c) for c in reversed(cards) if c["name"] != current and c["name"] != PC.NO_PHASE]
    parts = [
        ("Open questions, then confirmed findings no idea uses yet", qs, 0.45,
         "kgkit findings list -n 100"),
        ("Ideas closed, latest first (do not propose again without new evidence)", closed_ideas, 0.35,
         "kgkit search <words> --closed"),
        ("Closed phases", phases, 0.2, "kgkit ledger card"),
    ]
    return _pack(parts, budget, "Before adding an idea: `kgkit search <its words> --closed`; "
                                "`kgkit findings show <id>` for one finding in full.")


def cli_context(a) -> None:
    root = S.find_root() or Path.cwd()
    budget = a.budget or BUDGET
    if sum(bool(x) for x in (a.idea is not None, a.ideas, a.now)) > 1:
        raise SystemExit("context: give one of an idea, --ideas or --now")
    try:
        if a.idea is not None:
            print(idea_pack(root, a.idea, budget))
        elif a.ideas:
            print(ideas_pack(root, budget))
        else:
            print(phase_pack(root, budget))
    except KeyError as e:
        raise SystemExit(f"context: {e.args[0] if e.args else e}")
