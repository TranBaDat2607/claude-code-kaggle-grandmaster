"""The idea backlog: ``.kaggle-gm/backlog.json``, ranked by (expected gain x probability) / effective cost.

Grandmasters never wonder what to run next: they keep a ranked list of hypotheses with the
evidence behind each, and they record what happened to every idea, so failed ideas are not
re-tried and their sources (error analysis, forum, prior art, brainstorm) can be judged.

    kgkit backlog add "OOF target encoding of city x month" --gain 3 --prob 0.5 --cost 1 \\
        --evidence "error slice: city with < 50 rows, logloss 0.61 vs 0.48" --source error-analysis
    kgkit backlog add "S6-recipe retrain, 4th leg" --gain 3 --prob 0.35 --cost 2 --gpu-hours 28
    kgkit backlog list
    kgkit backlog set 4 --status done --exp 0012 --result "KEEP +0.0021" --screen-gain 0.003 --full-gain 0.0021
    kgkit backlog fidelity      # do cheap 1-fold screens rank ideas like full CV does?
    kgkit backlog render        # reports/backlog.md

``gain`` is on a 1-5 scale (1 = within noise, 3 = a solid step, 5 = a jump like a leak or a new
data source); ``prob`` is the chance it works at all; ``cost`` is hours of hands-on work (writing,
debugging, local runs you wait for); ``gpu_hours`` is unattended Kaggle GPU time. Background GPU hours
that fit in the quota left before the deadline cost little (unused quota expires at the weekly reset),
so they count at GPU_WEIGHT of a human hour; only hours beyond that budget count in full. Without a
cached quota every GPU hour counts at GPU_WEIGHT.
Standard library only.
"""

from __future__ import annotations

import functools
import json
import time
from pathlib import Path
from typing import Any

from . import dag as D
from . import filelock as FL
from . import state as S

STATUSES = ("todo", "running", "done", "dropped")
# challenge / prob_before / kill: the data-detective's verdict on the idea (kgkit.challenge), the proposer's
# probability before the challenge revised it, and the run and result that would drop the idea. kind: what the idea
# changes (kgkit.dag.KINDS), which the run that tests it takes when it declares none
FIELDS = ("idea", "evidence", "source", "gain", "prob", "cost", "gpu_hours", "status", "first_experiment",
          "result", "screen_gain", "full_gain", "challenge", "prob_before", "kill", "kind")
NUMERIC = ("gain", "prob", "cost", "gpu_hours", "screen_gain", "full_gain", "prob_before")
GPU_WEIGHT = 0.1  # one unattended Kaggle GPU hour, inside the quota, vs one hour of hands-on work


def effective_cost(item: dict, gpu_budget: float | None = None) -> float:
    """Human hours + GPU hours weighted by GPU_WEIGHT, the part beyond ``gpu_budget`` counted in full."""
    gpu = float(item.get("gpu_hours") or 0.0)
    over = max(0.0, gpu - gpu_budget) if gpu_budget is not None else 0.0
    human = item.get("cost")
    human = float(human) if human is not None else (0.0 if gpu else 1.0)
    return max(human + GPU_WEIGHT * (gpu - over) + over, 0.05)


def score(item: dict, gpu_budget: float | None = None) -> float:
    return float(item.get("gain") or 0) * float(item.get("prob") or 0) / effective_cost(item, gpu_budget)


def gpu_budget(root: Path) -> float | None:
    """Kaggle GPU hours available until the deadline: plannable now + weekly resets before it."""
    from . import gpu as G

    try:
        q = G.cached_quota(root)
        if q is None:
            return None
        avail = max(0.0, G.available_hours(root, q) or 0.0)
        st = S.load(root)
        return avail + G.resets_before(q, st.deadline if st else "") * (q.get("total_h") or 0.0)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _check_kind(kind: str | None) -> None:
    if kind and kind not in D.KINDS:
        raise ValueError(f"kind must be one of {', '.join(D.KINDS)}")


def _locked(method):
    """Run a Backlog method that writes while holding backlog.json's lock file (#126): parallel agents adding ideas
    or setting results no longer overwrite each other's change."""
    @functools.wraps(method)
    def run(self, *args, **kwargs):
        with FL.locked(self.path):
            return method(self, *args, **kwargs)
    return run


class Backlog:
    def __init__(self, root: str | Path | None = None):
        root = Path(root) if root is not None else (S.find_root() or Path.cwd())
        self.root = root
        self.path = root / S.STATE_DIR / "backlog.json"

    def items(self) -> list[dict]:
        if not self.path.is_file():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        return data if isinstance(data, list) else []

    def _save(self, items: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(items, indent=1), encoding="utf-8")
        FL.replace(tmp, self.path)

    @_locked
    def add(self, idea: str, gain: float = 2, prob: float = 0.3, cost: float = 1, evidence: str = "",
            source: str = "", first_experiment: str = "", gpu_hours: float = 0.0, status: str = "todo",
            result: str = "", kind: str | None = None) -> dict:
        if status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        _check_kind(kind)
        items = self.items()
        dup = next((i for i in items if i["idea"].strip().lower() == idea.strip().lower()), None)
        if dup is not None:
            return dup
        item = {"id": 1 + max([i["id"] for i in items] or [0]), "idea": idea, "evidence": evidence,
                "source": source, "gain": float(gain), "prob": float(prob), "cost": float(cost),
                "gpu_hours": float(gpu_hours or 0.0), "status": status,
                "first_experiment": first_experiment, "exp_ids": [], "result": result or "", "screen_gain": None,
                "full_gain": None, "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
        if kind:
            item["kind"] = kind
        items.append(item)
        self._save(items)
        return item

    @_locked
    def set(self, item_id: int, exp: str | None = None, **fields: Any) -> dict:
        items = self.items()
        for i in items:
            if i["id"] == int(item_id):
                for k, v in fields.items():
                    if v is None:
                        continue
                    if k not in FIELDS:
                        raise ValueError(f"unknown backlog field {k!r}")
                    if k == "status" and v not in STATUSES:
                        raise ValueError(f"status must be one of {STATUSES}")
                    if k == "kind":
                        _check_kind(v)
                    i[k] = float(v) if k in NUMERIC else v
                if exp and exp not in i["exp_ids"]:
                    i["exp_ids"].append(exp)
                i["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                self._save(items)
                return i
        raise KeyError(f"backlog item {item_id} not found")

    def get(self, item_id: int) -> dict:
        for i in self.items():
            if i["id"] == int(item_id):
                return i
        raise KeyError(f"backlog item {item_id} not found")

    def gpu_budget(self) -> float | None:
        if not hasattr(self, "_gpu_budget"):
            self._gpu_budget = gpu_budget(self.root)
        return self._gpu_budget

    def score(self, item: dict) -> float:
        return score(item, self.gpu_budget() if item.get("gpu_hours") else None)

    def ranked(self, statuses: tuple[str, ...] = ("todo", "running")) -> list[dict]:
        return sorted((i for i in self.items() if i.get("status") in statuses), key=self.score, reverse=True)

    def fidelity(self) -> dict | None:
        """Agreement between cheap screens and full CV on ideas that went through both.
        Low agreement means the screen (1 fold, low resolution, few epochs) is not a faithful proxy:
        screen at higher fidelity, or on two folds."""
        pairs = [(i["screen_gain"], i["full_gain"]) for i in self.items()
                 if i.get("screen_gain") is not None and i.get("full_gain") is not None]
        if len(pairs) < 3:
            return None
        sign = sum(1 for a, b in pairs if (a > 0) == (b > 0)) / len(pairs)
        return {"n": len(pairs), "sign_agreement": sign, "spearman": _spearman([a for a, _ in pairs],
                                                                                [b for _, b in pairs])}

    def outcome(self, item: dict, recs: dict[str, dict] | None = None) -> str:
        """What the runs linked to an idea gave, read from the ledger (one fact, one place): its last two runs with
        their decision and CV change over their parent, e.g. ``0138 keep +0.0063; 0141 inconclusive -0.0005``."""
        if recs is None:
            recs = _ledger_by_id(self.root)
        out = []
        for e in (item.get("exp_ids") or [])[-2:]:
            r = recs.get(str(e)) or recs.get(str(e).split("_", 1)[0])
            if r is None:
                continue
            p = recs.get(str(r.get("parent") or ""))
            delta = (f" {r['cv'] - p['cv']:+.4f}" if p and isinstance(r.get("cv"), (int, float))
                     and isinstance(p.get("cv"), (int, float)) else "")
            out.append(f"{str(r['id']).split('_', 1)[0]} {r.get('decision') or 'undecided'}{delta}")
        return "; ".join(out)

    def table(self, include_closed: bool = False, n: int = 30) -> str:
        every = self.ranked(STATUSES if include_closed else ("todo", "running"))
        items = every[:n]
        if not items:
            return "(backlog is empty: run /kg-ideas, or `kgkit backlog add`)"
        recs = _ledger_by_id(self.root)
        lines = ["| # | score | idea | gain | prob | human h | GPU h | status | source | result |",
                 "|---|---|---|---|---|---|---|---|---|---|"]
        for i in items:
            idea = i["idea"].replace("|", "/")[:70]
            gpu = f"{i['gpu_hours']:g}" if i.get("gpu_hours") else ""
            lines.append(f"| {i['id']} | {self.score(i):.2f} | {idea} | {i['gain']:g} | {i['prob']:g} | "
                         f"{i['cost']:g} | {gpu} | {i['status']}{', ' + i['challenge'] if i.get('challenge') else ''} | "
                         f"{i.get('source') or ''} | "
                         f"{(self.outcome(i, recs) or (i.get('result') or '')[:40]).replace('|', '/')} |")
        if len(every) > n:  # never cut in silence (kgkit.textcap)
            lines.append(f"... {len(every) - n} more: `kgkit backlog list{' --all' if include_closed else ''} "
                         f"-n {len(every)}`.")
        if any(i.get("gpu_hours") for i in items):
            b = self.gpu_budget()
            lines.append(f"\nscore = gain x prob / (human h + {GPU_WEIGHT:g} x GPU h within the quota + GPU h beyond "
                         "it); " + (f"GPU budget until the deadline ~{b:.0f}h (cached quota)" if b is not None
                                    else "GPU quota unknown (`kgkit gpu quota`): GPU hours counted as background"))
        return "\n".join(lines)

    def render(self, out: str | Path | None = None) -> Path:
        out = Path(out) if out else self.root / "reports" / "backlog.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        open_items = self.ranked()
        closed = [i for i in self.items() if i.get("status") in ("done", "dropped")]
        parts = ["# Backlog", "", "Ranked by (gain x prob) / (human hours + background GPU hours, weighted). Generated by `kgkit backlog render`; edit via the CLI.",
                 "", "## Open", "", self.table()]
        for i in open_items:
            if i.get("evidence") or i.get("first_experiment"):
                parts.append(f"- **#{i['id']}** evidence: {i.get('evidence') or '-'}; first experiment: "
                             f"{i.get('first_experiment') or '-'}")
        parts += ["", "## Tried", ""]
        parts += [f"- #{i['id']} {i['idea']} -> {i['status']}: {i.get('result') or '-'} "
                  f"(exps {', '.join(i.get('exp_ids') or []) or '-'})" for i in closed] or ["(none yet)"]
        fid = self.fidelity()
        if fid:
            parts += ["", f"Screen fidelity over {fid['n']} promoted ideas: sign agreement "
                          f"{fid['sign_agreement']:.0%}, spearman {fid['spearman']:.2f}"]
        out.write_text("\n".join(parts) + "\n", encoding="utf-8")
        return out


def _ledger_by_id(root) -> dict[str, dict]:
    """The ledger's records by id and by short id (0012), read as plain JSON; {} when unreadable."""
    p = Path(root) / S.STATE_DIR / "ledger.jsonl"
    out: dict[str, dict] = {}
    try:
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines() if p.is_file() else []
    except OSError:
        return out
    for line in lines:
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if isinstance(r, dict) and r.get("id"):
            out[str(r["id"])] = r
            out.setdefault(str(r["id"]).split("_", 1)[0], r)
    return out


def _ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def _spearman(a: list[float], b: list[float]) -> float:
    ra, rb = _ranks(a), _ranks(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra) ** 0.5
    vb = sum((y - mb) ** 2 for y in rb) ** 0.5
    return cov / (va * vb) if va and vb else float("nan")
