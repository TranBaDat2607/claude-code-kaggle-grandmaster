"""GPU hours planned to the deadline: run lengths, the regime of each run, and `gpu plan`.

Split out of gpu.py, which re-exports every name here: code here reaches gpu.py's names as ``G.name``
when it runs, so a test's monkeypatch of ``gpu.name`` reaches it too."""
from __future__ import annotations

from pathlib import Path

from . import state as S


# ----------------------------------------------------------------------------- planning
def run_table(root: str | Path | None = None, n: int = 20) -> str:
    root = G._root(root)
    rs = G.runs(root)[-n:]
    if not rs:
        return "(no remote GPU runs logged yet)"
    lines = ["| kernel | v | name | acc | cap h | used h | folds | status | result |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rs:
        res = ""
        if r.get("cv") is not None:
            res = f"CV {r['cv']:.5f} ({', '.join(r.get('exp_ids') or [])})"
        elif r.get("fold_scores"):
            res = "; ".join(f"{n} " + ", ".join(f"f{k}:{v:.4f}" for k, v in sorted(fs.items()))
                            for n, fs in r["fold_scores"].items() if fs)
        elif r.get("outputs"):
            res = f"files in {r['outputs']}"
        used_h = G.used_hours(r)
        used = f"{used_h:.2f}" if used_h is not None else ""
        lines.append(f"| {r.get('kernel', '').split('/')[-1]} | {r.get('version') or ''} | "
                     f"{', '.join(r.get('jobs') or [r.get('name') or ''])} | "
                     f"{(r.get('accelerator') or '').replace('NvidiaTesla', '')} | {r.get('hours')} | {used} | "
                     f"{r.get('folds')} | {r.get('status')}{' (cap)' if r.get('stopped_by') == 'cap' else ''} | {res} |")
    every = G.runs(root)
    total = sum(G.used_hours(r) or 0 for r in every if G.run_resource(r) == "GPU")
    lines.append(f"\ntotal GPU-hours accounted: {total:.2f}")
    tpu = sum(G.used_hours(r) or 0 for r in every if G.run_resource(r) == "TPU")
    if tpu:
        lines.append(f"total TPU-hours accounted: {tpu:.2f} (separate quota)")
    return "\n".join(lines)


def run_lengths(root: str | Path, n: int = 5) -> list[float]:
    """Session hours of the last ``n`` ended GPU runs that trained for at least an hour (smoke and bench runs left
    out): how long one experiment keeps a session busy."""
    hs = [G.session_hours(r) for r in G.runs(root) if G.run_resource(r) == "GPU" and r.get("status") in G.ENDED]
    return [h for h in hs if h is not None and h >= 1.0][-n:]


TIME_BOUND_RUN_H = 6.0  # a run this long on one T4 leaves only a few decide-then-run cycles a week


def regime_lines(root: str | Path, hours: float, days: float, others: dict[str, float | None], weekly: float,
                 resets: int) -> list[str]:
    """Quota-bound or time-bound (skill kaggle-gpu, section 1): can the GPU-hours until the deadline keep a session
    running nonstop, and does one run fill most of a session? ``hours`` counts the active account; ``others`` are the
    other registered accounts with their GPU-hours until the deadline (`gpu quota --all`), None where never read."""
    known = {a: h for a, h in others.items() if h is not None}
    if known:
        lines = [f"Other registered accounts: {len(known)} read ("
                 + ", ".join(f"{a} ~{h:.0f}h" for a, h in list(known.items())[:8])
                 + (", ..." if len(known) > 8 else "") + " until the deadline)."]
        hours += sum(known.values())
    else:
        lines = []
    others = [a for a, h in others.items() if h is None]
    lens = sorted(run_lengths(root))
    run_h = lens[len(lens) // 2] if lens else None
    nonstop = max(0.0, days * 24)

    def bound(h: float) -> str:
        if h < nonstop:
            return "QUOTA-BOUND"
        return "TIME-BOUND" if run_h is None or run_h >= TIME_BOUND_RUN_H else "QUOTA TO SPARE"

    reg = bound(hours)
    if run_h is None:
        run = "no GPU run of an hour or more measured yet"
    else:
        cycles = nonstop / run_h if run_h else 0
        run = (f"one run takes ~{run_h:.1f} h (median of {len(lens)} measured GPU session(s)), "
               f"so ~{cycles:.0f} decide-then-run cycle(s) are left")
    scope = " (without the unread accounts)" if others and known else " (this account only)" if others else ""
    where = f"across {len(known) + 1} accounts" if known else "on this account"
    lines.append(f"Regime{scope}: {reg}. ~{hours:.0f} GPU-hours {where} vs {nonstop:.0f} h of wall time to the "
                 f"deadline (one session running nonstop); {run}.")
    if others:
        low, high = hours + len(others) * resets * weekly, hours + len(others) * (resets + 1) * weekly
        shown = ", ".join(others[:8]) + (", ..." if len(others) > 8 else "")
        lines.append(f"Not counted: {len(others)} other registered account(s) ({shown}, from "
                     "~/.kaggle/kg_accounts.json), quota never read. "
                     f"With them it is ~{low:.0f}-{high:.0f} GPU-hours (their future weeks, plus this week's if "
                     "unused): `kgkit gpu quota --all` reads every account's quota before planning." +
                     (f" With them the regime is {bound(low)}." if bound(low) == bound(high) != reg else
                      f" The regime depends on them: {bound(low)} at ~{low:.0f} h, {bound(high)} at ~{high:.0f} h."
                      if bound(low) != bound(high) else ""))
        reg = bound(low) if bound(low) == bound(high) else f"{bound(low)} or {bound(high)}"
    if "TIME-BOUND" in reg:
        lines.append(("Time-bound" if reg == "TIME-BOUND" else "If time-bound") +
                     ": optimise time to the next result, not score per GPU-hour. Run each screen (or final-week "
                     "model) as one model on both T4s (DDP, `torchrun --nproc_per_node 2`: the result 1.6-1.9x "
                     "sooner for the same GPU-hours), keep the effective batch of the one-GPU recipe, train extra "
                     "copies/seeds only for promoted ideas, and put this trade-off to the user (skill kaggle-gpu, "
                     "section 3 item 10).")
    elif "QUOTA TO SPARE" in reg:
        lines.append("Quota to spare and short runs: wall time is not the limit either. Run more screens side by "
                     "side (both T4s, two sessions per account), not longer ones.")
    elif run_h is not None and run_h >= TIME_BOUND_RUN_H:
        lines.append("Quota-bound: score per GPU-hour, both T4s on separate folds/screens. Re-check the regime when an "
                     "account is added or the quota resets.")
    return lines


def _other_hours(root: Path, refresh: bool, deadline: str) -> dict[str, float | None]:
    """The other registered accounts' GPU-hours until the deadline: this week's left plus a full week per reset
    before it; None for an account whose quota was never read. Read live with ``refresh``, else from the cache."""
    others = G.other_accounts(G.kaggle_username(probe=refresh))
    if not others:
        return {}
    accs = G.fetch_account_quotas(root) if refresh else G.cached_account_quotas(root)
    out: dict[str, float | None] = {}
    for a in others:
        q = (accs.get(a) or {}).get("quota")
        out[a] = (G.account_hours(root, accs[a])[2] + G.resets_before(q, deadline) * (q.get("total_h") or 30.0)) if q else None
    return out


def plan(root: str | Path | None = None, refresh: bool = True, deadline: str | None = None) -> str:
    """Budget the GPU hours left until the deadline (weekly resets, final-week reserve, measured costs)."""
    root = G._root(root)
    st = S.load(root)
    if refresh:
        G.refresh_runs(root)
    q, note = G.current_quota(root, refresh)
    lines = (G._quota_lines(root, q, note, "NOT LIVE" if refresh else "cached") if q else
             [f"GPU quota unknown: {note} (run `kaggle quota` to see why)."])
    deadline = deadline or (st.deadline if st else "")
    dl = G._parse_time(deadline[:10] + "T23:59:00Z") if deadline else None
    now = G._now()
    if q and dl:
        weekly = q.get("total_h") or 30.0
        avail_now = max(0.0, G.available_hours(root, q))
        resets = G.resets_before(q, deadline)
        total = avail_now + resets * weekly
        days = (dl - now).total_seconds() / 86400
        lines.append(f"Until the deadline ({dl.date()}, {days:.1f} days): {avail_now:.1f}h now + {resets} weekly "
                     f"reset(s) x {weekly:.0f}h = ~{total:.0f} GPU-hours in total.")
        lines += regime_lines(root, total, days, _other_hours(root, refresh, deadline), weekly, resets)
        if st and st.code_competition:
            lines.append("Code competition: committing each GPU inference notebook version spends your quota "
                         "(it runs on the public test) - keep a few hours for the final inference kernels and "
                         "their reruns.")
        if days <= 7:
            lines.append("FINAL WEEK: no new ideas. Spend on (1) full-fold/extra-seed runs of the chosen ensemble "
                         "members, (2) inference kernels; keep 1-2 sessions of slack for failures.")
        else:
            final_reserve = min(total, weekly)
            lines.append(f"Reserve ~{final_reserve:.0f}h (the final week's quota) for final models + inference; "
                         f"~{max(0.0, total - final_reserve):.0f}h for exploration. Exploration = 1-fold screens "
                         "at reduced resolution/epochs with pruning; promote only ideas that beat the baseline "
                         "fold by more than its fold std.")
    tq = G.tpu_of(q)
    if tq is not None:
        tpu_left = max(0.0, G.available_hours(root, tq, "TPU"))
        gpu_left = max(0.0, G.available_hours(root, q)) if q else None
        if tpu_left >= 1.0:
            lines.append(f"TPU: {tpu_left:.1f}h of {tq.get('total_h', 0):.0f}h plannable (separate weekly quota, also "
                         "lost at the reset). Batch TPU jobs wait 10-24h in the queue (one at a time per account, "
                         "9h sessions), so a TPU run finishes at ~now + 13h + 20 min start + its T4 time / 5 "
                         "(measured for a bandwidth-bound ConvNeXt). Worth it for training longer than a GPU "
                         "session, or when the GPU quota is gone; validate the XLA port first (skill kaggle-gpu, "
                         "TPU section).")
            if gpu_left is not None and gpu_left < 1.0:
                lines.append("GPU quota is used up: queue validated multi-hour training on the TPU now, about half a "
                             "day before it is needed, and keep a GPU fallback for after the reset.")
    lines += G.local_gpu_lines(root)
    rs = [r for r in G.runs(root) if r.get("gpu_hours") and isinstance(r.get("folds_done"), dict)]
    rs = [r for r in rs if sum(len(v) for v in r["folds_done"].values())]
    for local in (False, True):  # a local GPU's speed is not a T4's: its costs never budget Kaggle hours
        mine = [r for r in rs if (G.run_resource(r) == "LOCAL") == local]
        if not mine:
            continue
        lines.append("Measured costs on the local GPU (wall hours per completed fold; not a T4's):" if local else
                     "Measured costs (quota-hours per completed fold, sessions packed as run):")
        by = {}
        for r in mine:
            n = sum(len(v) for v in r["folds_done"].values())
            by.setdefault(", ".join(r["folds_done"]), []).append(r["gpu_hours"] / n)
        for k, v in list(by.items())[-8:]:
            lines.append(f"  {k}: {sum(v) / len(v):.2f}h/fold")
    lines.append("Rules: both T4s busy every session; preprocessing in CPU kernels; smoke-test locally before "
                 "pushing; cap every push with --hours ~1.3x the estimate; never leave an interactive GPU "
                 "session idle (it burns quota); queue long jobs before the weekly reset.")
    return "\n".join(lines)


from . import gpu as G  # noqa: E402  (imported last: gpu.py imports this module's names at its top)
