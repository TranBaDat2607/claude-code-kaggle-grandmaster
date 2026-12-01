"""Bias flags: what inflates a member's or a stack's CV by construction, at any data size (#165).

A noise threshold never catches these: in UAT the largest fake gain (+136 units of 1e-5 AUC, a distilled student
leaking through members built on another split) passed any size threshold, and six hedges with a leaky public stack
gained on CV and lost on private, 6 of 6. So a member or a final is checked for bias *before* its size is judged:

* ``other-split``: a member trained on another fold split than the stack it is in (its OOF rows saw other rows);
* ``scored-fold-stop``: early stopping (or the best iteration) chosen on the fold the OOF is scored on;
* ``public-fit``: a component fitted to, or tuned on, the public leaderboard (``public-lb-fitted``, ``public-tuned``);
* ``oof-teacher``: a teacher, a kNN or a pseudo-labeller fitted on the full stack's OOF (tag ``oof-teacher``);
* ``in-sample-stack``: stack weights fitted on the OOF they report (``kgkit blend`` without ``--folds``).

The flags are derived from fields the records already carry (``folds_hash``, ``oof_selection``, the training
params, tags, a blend's ``params.oof``), so they never go stale. A stack's member with no ledger record (a public
column a stack script reads) is checked on the same fields of its entry in ``params.members`` (``kgkit.provenance``). A plain run is a *direction* and is not gated: its
early stopping is compared like for like (``experiment.selection_note``). Standard library only.
"""

from __future__ import annotations

from collections import Counter

from . import evalset as E

CODES = ("other-split", "scored-fold-stop", "public-fit", "oof-teacher", "in-sample-stack")
TEACHER_TAGS = ("oof-teacher",)


def _own(rec: dict) -> list[tuple[str, str]]:
    params = rec.get("params") or {}
    out = []
    if rec.get("oof_selection") == "scored-fold" or params.get("early_stopping_on") == "scored-fold":
        out.append(("scored-fold-stop", "early stopping chose its iterations on the fold its OOF is scored on"))
    if E.lb_fitted(rec) or E.public_tuned(rec):
        out.append(("public-fit", "fitted to, or tuned on, the public leaderboard"))
    if set(rec.get("tags") or ()) & set(TEACHER_TAGS):
        out.append(("oof-teacher", "fitted on the full stack's OOF (a teacher, a kNN or pseudo-labels): it saw the "
                                   "rows it is scored on"))
    if params.get("oof") == "in-sample" and E.resolve_members(rec, []):
        out.append(("in-sample-stack", "its weights were fitted on the OOF it reports (`kgkit blend --folds` fits "
                                       "them nested)"))
    return out


def is_stack(rec: dict) -> bool:
    """A blend or a stack: a record made of other records (``params.members``, else its weights' keys)."""
    params = rec.get("params") or {}
    return rec.get("model") == "blend" or bool(params.get("members") or isinstance(params.get("weights"), dict))


def flags(rec: dict, recs: list[dict]) -> list[dict]:
    """Every bias flag of ``rec`` and of its members, down to the leaves of a stack of blends:
    ``{"code", "member", "why"}``, the member being the record that carries it."""
    by_id = {r.get("id"): r for r in recs}
    out: list[dict] = []
    seen: set = set()

    def walk(node: dict) -> None:
        if node.get("id") in seen:
            return
        seen.add(node.get("id"))
        out.extend({"code": c, "member": node.get("id"), "why": w} for c, w in _own(node))
        entries = E.member_entries(node)  # a column with no record: its entry carries the same fields (#172)
        members = [by_id[m] if m in by_id else {**entries[m], "id": m}
                   for m in E.resolve_members(node, recs) if m in by_id or m in entries]
        hashes = Counter(m.get("folds_hash") for m in members if m.get("folds_hash"))
        ref = node.get("folds_hash") or (hashes.most_common(1)[0][0] if hashes else None)
        for m in members:
            if ref and m.get("folds_hash") and m["folds_hash"] != ref:
                out.append({"code": "other-split", "member": m.get("id"),
                            "why": "trained on another fold split than the stack: its OOF rows saw other rows"})
        for m in members:
            walk(m)

    walk(rec)
    return out


def gated(rec: dict, member: bool = False) -> bool:
    """Whether keeping ``rec`` is a member or final decision, which bias flags block: a stack, or a keep as a
    member. Anything else is a direction."""
    return bool(member or rec.get("member") or is_stack(rec))


def labels(found: list[dict]) -> list[str]:
    return list(dict.fromkeys(f"{f['code']} {f['member']}" for f in found))


FIX = ("Fix the member (re-run it on the shared folds, early-stop on an inner slice, drop it), or keep it with the "
       "reason: `--accept-bias \"<why>\"`")


def refusal(rec_id: str, found: list[dict], decision: str = "keep") -> str:
    lines = [f"{rec_id} cannot be {decision} while it carries bias flags (they inflate its CV at any gain):"]
    lines += [f"  {f['code']} on {f['member']}: {f['why']}" for f in found]
    return "\n".join([*lines, FIX])


def blocked(rec_id: str, found: list[dict]) -> str:
    """What `kgkit blend` prints for a new stack with bias flags, compared or not."""
    lines = [f"BLOCKED: {rec_id} carries bias flags, so it is not kept whatever its gain:"]
    lines += [f"  {f['code']} on {f['member']}: {f['why']}" for f in found]
    return "\n".join([*lines, FIX])
