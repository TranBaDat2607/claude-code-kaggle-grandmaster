"""GPU and TPU quota: `kaggle quota` read and cached, the hours runs in flight hold, what is left, the report.

Split out of gpu.py, which re-exports every name here: code here reaches gpu.py's names as ``G.name``
when it runs, so a test's monkeypatch of ``gpu.name`` reaches it too."""
from __future__ import annotations

import datetime as dt
import json
import re
import subprocess
from pathlib import Path

from . import kaggle_cli as KC
from . import state as S


# ----------------------------------------------------------------------------- quota
def _hours(v) -> float:
    if isinstance(v, (int, float)):
        return float(v)
    m = re.match(r"\s*([0-9.]+)\s*h?", str(v))
    return float(m.group(1)) if m else 0.0


def _quota_row(r: dict) -> dict:
    refresh = G._parse_time(r.get("refreshAt") or r.get("refresh_at"))
    return {"used_h": _hours(r.get("used")), "remaining_h": _hours(r.get("remaining")),
            "total_h": _hours(r.get("total")), "refresh_at": G._iso(refresh) if refresh else None,
            "fetched_at": G._iso(G._now())}


def parse_quota(text: str) -> dict | None:
    """Parse ``kaggle quota --format json``: the GPU row, with the TPU row (if any) under ``tpu``."""
    try:
        rows = json.loads(text[text.find("["):] if "[" in text else text)
    except ValueError:
        return None
    by = {str(r.get("resource", "")).upper(): r for r in (rows if isinstance(rows, list) else [])
          if isinstance(r, dict)}
    if "GPU" not in by:
        return None
    q = _quota_row(by["GPU"])
    if "TPU" in by:
        q["tpu"] = _quota_row(by["TPU"])
    return q


def quota_path(root: Path) -> Path:
    return root / S.STATE_DIR / G.QUOTA_FILE


def _cli_failure(r: subprocess.CompletedProcess) -> str:
    """What a failed CLI call says went wrong, on one line: Kaggle's reason when `run_kaggle` printed it, else the
    last line of output (a traceback ends in its exception), else the exit status."""
    lines = [l.strip() for l in f"{r.stdout or ''}\n{r.stderr or ''}".splitlines() if l.strip()]
    why = next((l for l in lines if l.startswith(KC.REASON)), lines[-1] if lines else f"exit status {r.returncode}")
    return why if len(why) <= 200 else why[:197] + "..."


def live_quota(root: str | Path | None = None) -> tuple[dict | None, str | None]:
    """(quota, None) from the Kaggle API, cached in .kaggle-gm/gpu_quota.json; (None, why) when the CLI failed
    ``QUOTA_TRIES`` times, ``why`` being 'failed twice (<its last line>)'. A call that timed out or could not start is
    not repeated: a hung network or a missing CLI does not recover in seconds."""
    root = G._root(root)
    why = "(not tried)"
    for i in range(G.QUOTA_TRIES):
        if i:
            G.time.sleep(G.QUOTA_RETRY_S)
        try:
            r = G.run_kaggle(["quota", "--format", "json"], timeout=60)
        except subprocess.TimeoutExpired:
            return None, "timed out after 60 s"
        except (OSError, subprocess.SubprocessError) as e:
            return None, f"could not run the Kaggle CLI ({type(e).__name__}: {e})"
        q = parse_quota(r.stdout) if r.returncode == 0 else None
        if q is not None:
            if G.active_user():
                q["user"] = G.active_user()  # whose quota: the pane may switch accounts before the next read
            p = quota_path(root)
            try:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(q, indent=1), encoding="utf-8")
            except OSError:  # a read-only workspace: the live value is still good for this call
                pass
            return q, None
        why = f"({_cli_failure(r) if r.returncode else 'no GPU row in its output'})"
    return None, f"failed{' twice' if G.QUOTA_TRIES == 2 else f' {G.QUOTA_TRIES} times'} {why}"


def fetch_quota(root: str | Path | None = None) -> dict | None:
    """Live quota from the Kaggle API (`live_quota`), cached in .kaggle-gm/gpu_quota.json. None when the CLI fails."""
    return live_quota(root)[0]


def _rolled(q: dict) -> dict:
    """``q`` as of now: when the week rolled over since it was taken, a full quota as of the latest reset that has
    passed (``reset_at``, also ``as_of``), with ``refresh_at`` the next one."""
    refresh = G._parse_time(q.get("refresh_at"))
    now = G._now()
    if refresh is None or now < refresh:
        return q
    reset = refresh + dt.timedelta(days=7) * ((now - refresh) // dt.timedelta(days=7))
    return {**q, "remaining_h": q.get("total_h", 0.0), "used_h": 0.0, "stale_reset": True, "reset_at": G._iso(reset),
            "as_of": G._iso(reset), "refresh_at": G._iso(reset + dt.timedelta(days=7))}


def _as_of(q: dict) -> dt.datetime:
    """When ``q``'s figures were true: when it was fetched, or the reset it rolled over to."""
    return G._parse_time(q.get("as_of")) or G._parse_time(q.get("fetched_at")) or G._now()


def _read_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def cached_quota(root: str | Path, resource: str = "GPU") -> dict | None:
    """The active account's last quota reading, as of now: .kaggle-gm/gpu_quota.json unless it was read for another
    account (before the Kaggle pane switched), or that account's line of `gpu quota --all`, whichever is newer."""
    me = G.active_user()
    q = _read_json(quota_path(Path(root)))
    cands = [q] if isinstance(q, dict) and (me is None or str(q.get("user") or me).lower() == me) else []
    accs = _read_json(G.accounts_quota_path(Path(root))) if me else None
    for rec in ((accs or {}).get("accounts") or {}).values() if isinstance(accs, dict) else []:
        if isinstance(rec, dict) and str(rec.get("user") or "").lower() == me and isinstance(rec.get("quota"), dict):
            cands.append(rec["quota"])
    if not cands:
        return None
    q = max(cands, key=lambda c: G._parse_time(c.get("fetched_at")) or dt.datetime.min.replace(tzinfo=dt.timezone.utc))
    if resource == "TPU":
        q = q.get("tpu") if isinstance(q.get("tpu"), dict) else None
        if q is None:
            return None
    return _rolled(q)


def _stale(r: dict, now: dt.datetime) -> bool:
    """An active-looking entry that must have ended: started (or, never seen running, pushed) longer ago
    than its cap plus the queue allowance."""
    res = G.run_resource(r)
    cap = float(r.get("hours") or G.session_limit(res))
    started = G._parse_time(r.get("started_at"))
    if started is not None:
        return (now - started).total_seconds() / 3600 > cap + 1
    pushed = G._parse_time(r.get("pushed_at"))
    if pushed is None:
        return False
    return (now - pushed).total_seconds() / 3600 > cap + G.QUEUE_ALLOWANCE_H.get(res, 1.0)


def active_runs(root: str | Path, resource: str | None = None) -> list[dict]:
    """Runs the log still has as pushed/queued/running, minus entries that must have ended long ago."""
    now = G._now()
    return [r for r in G.runs(root) if r.get("status") in G.ACTIVE and not _stale(r, now)
            and (resource is None or G.run_resource(r) == resource)]


def run_label(r: dict) -> str:
    return f"{r.get('kernel', '?')}" + (f" v{r['version']}" if r.get("version") else "")


def reserved_hours(r: dict, fetched: dt.datetime | None = None) -> float:
    """Quota an active run may still spend after the quota snapshot taken at ``fetched``. A queued run
    (TPU jobs wait for hours) or a pending push reserves its whole cap; a running one its cap minus the time it
    has run."""
    res = G.run_resource(r)
    cap = float(r.get("hours") or G.session_limit(res))
    start = G._parse_time(r.get("started_at"))
    if start is None and res != "TPU" and r.get("status") not in ("queued", G.PENDING):
        start = G._parse_time(r.get("pushed_at"))  # GPU batch sessions usually start within minutes
    if start is None:
        return cap
    used = max(0.0, ((fetched or G._now()) - start).total_seconds() / 3600)
    return max(0.0, cap - used)


def hours_key(resource: str) -> str:
    """The run-log field that holds the quota hours a run used."""
    return "tpu_hours" if resource == "TPU" else "gpu_hours"


def session_hours(r: dict, ran_s: float | None = None) -> float | None:
    """The hours the session of a run that has ended lasted, as far as the log can tell: from when it was seen running
    (a GPU or CPU run never seen running: from its push, as `spent_since` does) to when it was seen ended, and at least
    ``ran_s``, how long its session log shows it ran. Never more than its cap: Kaggle kills the session there. None
    when neither is known (a TPU run never seen running, and no log)."""
    start = G._parse_time(r.get("started_at"))
    if start is None and G.run_resource(r) != "TPU":
        start = G._parse_time(r.get("pushed_at"))
    end = G._parse_time(r.get("finished_at")) or G._parse_time(r.get("collected_at"))
    h = max(0.0, (end - start).total_seconds() / 3600) if start is not None and end is not None else None
    if ran_s is not None:
        h = max(h or 0.0, ran_s / 3600)
    if h is None:
        return None
    cap = float(r.get("hours") or 0)
    return round(min(h, cap) if cap else h, 3)


def used_hours(r: dict) -> float | None:
    """The quota hours a run used: the figure recorded for it (`collect`, or the session time when the log saw it end),
    else, for a run that ended without one (an older kgkit, or an entry closed by hand), its `session_hours`."""
    v = r.get(hours_key(G.run_resource(r)))
    if v is not None:
        return float(v)
    return session_hours(r) if r.get("status") in G.ENDED else None


def spent_since(r: dict, t: dt.datetime) -> float:
    """The most quota hours a run that is no longer in flight may have spent after ``t``, the time of a quota
    snapshot: its measured hours (``collect``), else its cap, less what it ran before ``t``, and never more than the
    time between ``t`` (or its start) and when the log last saw it end. A TPU run never seen running spent nothing
    unless collected: it may have sat in the queue."""
    res = G.run_resource(r)
    pushed = G._parse_time(r.get("pushed_at"))
    start = G._parse_time(r.get("started_at")) or (pushed if res != "TPU" else None)
    end = G._parse_time(r.get("finished_at")) or G._parse_time(r.get("collected_at")) or G._now()
    from_t = max(t, start or pushed or t)
    window = (end - from_t).total_seconds() / 3600
    if pushed is None or window <= 0:
        return 0.0
    measured = r.get(hours_key(res))
    if measured is None and start is None:
        return 0.0
    total = float(measured if measured is not None else r.get("hours") or G.session_limit(res))
    before = max(0.0, (t - start).total_seconds() / 3600) if start is not None else 0.0
    return min(window, max(0.0, total - before))


def _when(q: dict) -> tuple[str, str]:
    """('2026-10-24 06:27 UTC', '3.0 days'): when ``q`` was fetched and how long ago."""
    t = G._parse_time(q.get("fetched_at"))
    if t is None:
        return "an unknown time", "unknown age"
    h = max(0.0, (G._now() - t).total_seconds() / 3600)
    return t.strftime("%Y-%m-%d %H:%M UTC"), "<1h" if h < 1 else f"{h:.0f}h" if h < 48 else f"{h / 24:.1f} days"


def quota_age(q: dict) -> str:
    """'cached 2026-10-24 06:27 UTC, 3.0 days ago' for a quota read from the cache, with the reset that passed since
    when its week is over."""
    when, age = _when(q)
    s = f"cached {when}, {age} ago"
    if q.get("stale_reset"):
        s += f"; the weekly reset at {G._iso(_as_of(q))} has passed since, so a full week is counted"
    return s


def _since_note(root: str | Path, q: dict, resource: str) -> str:
    unseen = G.unseen_spend(root, q, resource)
    return (f"; {len(unseen)} run(s) logged since then count {sum(h for _, h in unseen):.2f}h against it"
            if unseen else "")


def tpu_of(q: dict | None) -> dict | None:
    """The TPU quota in a GPU quota dict, as of now."""
    t = (q or {}).get("tpu")
    return _rolled(t) if isinstance(t, dict) else None


def quota_line(root: str | Path) -> str:
    """Cached Kaggle GPU quota (no network) and remote runs that may still be in flight, for the session brief
    and `kgkit status`; empty when neither is on file."""
    q = cached_quota(root)
    active = active_runs(root)
    if q is None and not active:
        return accounts_line(root)
    s = ""
    if q is not None:
        avail = G.available_hours(root, q)
        s = f"Kaggle GPU quota ({quota_age(q)}): {avail:.1f}h plannable of {q.get('total_h', 0):.0f}h"
        unseen = G.unseen_spend(root, q)
        if unseen:
            s += f" ({len(unseen)} run(s) logged since then counted, {sum(h for _, h in unseen):.1f}h)"
        refresh = G._parse_time(q.get("refresh_at"))
        if refresh is not None:
            h = (refresh - G._now()).total_seconds() / 3600
            s += f", resets in {h:.0f}h"
            if 0 < h <= 36 and avail >= 1:
                s += " - USE IT OR LOSE IT: queue long useful runs before the reset"
        s += "."
    if active:
        s += (f" Remote runs not yet seen finished: {', '.join(run_label(r) for r in active)} "
              "(`kgkit gpu status` checks them and releases their quota reservations).")
    acc = accounts_line(root)
    return f"{s.strip()} {acc}".strip()


def accounts_line(root: str | Path) -> str:
    """The registered accounts and their cached GPU hours (no network), for the session brief; '' with one account
    or none."""
    reg = G.registry()
    if len(reg) < 2:
        return ""
    accs = G.cached_account_quotas(root)
    if not accs:
        return (f"{len(reg)} Kaggle accounts are registered in the Kaggle pane ({', '.join(list(reg)[:8])}); their "
                "quota is not read yet: `kgkit gpu quota --all` before planning GPU runs.")
    parts, total, unread, oldest, reset = [], 0.0, [], None, None
    for alias in reg:
        q = (accs.get(alias) or {}).get("quota")
        if not q:
            unread.append(alias)
            continue
        h = G.account_hours(root, accs[alias])[2]
        parts.append(f"{alias} {h:.1f}h")
        total += h
        t = G._parse_time(q.get("fetched_at"))
        oldest = t if oldest is None or (t and t < oldest) else oldest
        r = G._parse_time(q.get("refresh_at"))
        reset = r if reset is None or (r and r < reset) else reset
    s = (f"Registered Kaggle accounts, GPU hours left after their runs in flight (`gpu quota --all`, read "
         f"{oldest.strftime('%Y-%m-%d %H:%M UTC') if oldest else 'at an unknown time'}): " + " · ".join(parts)
         + (f"; not read: {', '.join(unread)}" if unread else "") + f" = {total:.1f}h in total")
    if reset is not None:
        h = (reset - G._now()).total_seconds() / 3600
        s += f", next reset in {h:.0f}h"
        if 0 < h <= 36 and total >= 1:
            s += " - USE IT OR LOSE IT across the accounts"
    return f"{s}. {G.ACCOUNTS_HOWTO}"


TORCH_VERSION_RE = re.compile(r"""^__version__\s*=\s*["']([^"']+)["']""", re.M)


TORCH_CUDA_RE = re.compile(r"""^cuda\s*(?::[^=\n]*)?=\s*(?:None|["']([^"']*)["'])""", re.M)


def installed_torch(paths: list[str] | None = None) -> dict | None:
    """The torch this interpreter would import (``paths``: where to look, default sys.path), read from its
    version.py without importing it (an import takes seconds): {"version", "cuda" (None for a CPU-only build),
    "dir"}. None when torch is not installed or its version.py is unreadable."""
    from importlib.machinery import PathFinder
    try:
        spec = PathFinder.find_spec("torch", paths)
    except (ImportError, ValueError, OSError):
        return None
    if spec is None or not spec.origin:
        return None
    try:
        text = (Path(spec.origin).parent / "version.py").read_text(encoding="utf-8")
    except OSError:
        return None
    v, c = TORCH_VERSION_RE.search(text), TORCH_CUDA_RE.search(text)
    if c is None:
        return None
    return {"version": v.group(1) if v else "?", "cuda": c.group(1) or None, "dir": str(Path(spec.origin).parent)}


def local_gpu_lines(root: str | Path) -> list[str]:
    """`gpu plan`: the GPU(s) on this machine as a second place to train (`gpu push --backend local`), the local
    runs still going, and a CPU-only torch that would leave them unused. Nothing on a machine without one."""
    gpus = G.local_gpus()
    if not gpus:
        return []
    names = ", ".join(f"{n} ({m / 1024:.0f} GB)" for n, m in gpus)
    going = [r for r in active_runs(root, "LOCAL")]
    lines = [f"Local GPU: {names}. Free hours, no queue, no session limit: a run that fits its memory goes there "
             "first (`gpu push <build dir> --backend local`), Kaggle takes runs that need more memory (a T4 has "
             "16 GB) or run in parallel" + (f". Running now: {', '.join(run_label(r) for r in going)} (one local "
                                             "run at a time)" if going else "") + "."]
    warn = G.cpu_torch_line()
    if warn:
        lines.append(warn)
    return lines


def resets_before(q: dict, deadline: str | None) -> int:
    """Weekly resets from the quota's refreshAt (7-day steps) that land before the deadline day ends."""
    if not deadline:
        return 0
    dl = G._parse_time(deadline[:10] + "T23:59:00Z")
    if dl is None:
        return 0
    t = G._parse_time(q.get("refresh_at")) or G._now() + dt.timedelta(days=7)
    n = 0
    while t < dl:
        n += 1
        t += dt.timedelta(days=7)
    return n


def _reservation_lines(root: Path, q: dict, resource: str) -> list[str]:
    fetched, me = _as_of(q), G.active_user()
    out = []
    for r in active_runs(root, resource):
        if not G._counts_for(r, me):
            continue
        out.append(f"    - {run_label(r)} [{r.get('status')}, cap {float(r.get('hours') or 0):g}h"
                   + (", via kaggle CLI" if r.get("via") == "kaggle-cli" else "")
                   + f"]: ~{reserved_hours(r, fetched):.2f}h reserved")
    if out:
        out.append("    finished early or never ran? `kgkit gpu status` re-checks them; "
                   "`kgkit gpu release <kernel>` drops a reservation by hand")
    return out


def _others_line(root: Path, resource: str) -> list[str]:
    """The other accounts' runs in flight: they spend their own quota, not the active account's."""
    me = G.active_user()
    others = [run_label(r) for r in active_runs(root, resource) if not G._counts_for(r, me)]
    return [f"  other accounts' runs in flight (their own quota): {', '.join(others)}"] if others else []


def _quota_lines(root: Path, q: dict, note: str = "", label: str = "cached") -> list[str]:
    """The quota report for ``q``: its figures, where they come from (``note``, from `current_quota`, under
    ``label``), the runs logged since it was taken and the ones still in flight, the reset, and the TPU quota."""
    unseen = G.unseen_spend(root, q)
    spent = sum(h for _, h in unseen)
    inflight = G.in_flight_hours(root, q)
    left = q["remaining_h"] - spent - inflight
    lines = [f"Kaggle GPU quota: {q['used_h']:.2f}h used, {q['remaining_h']:.2f}h of {q['total_h']:.2f}h left"]
    if note:
        lines.append(f"  {label}: {note}")
    if unseen:
        lines.append("  logged since then: " + ", ".join(f"{run_label(r)} ~{h:.2f}h" for r, h in unseen)
                     + " (spent after the figures above were taken)")
    if inflight:
        lines.append(f"  in flight: up to {inflight:.2f}h more for running kernels -> {left:.2f}h plannable")
        lines += _reservation_lines(root, q, "GPU")
    elif unseen:
        lines.append(f"  -> {left:.2f}h plannable")
    lines += _others_line(root, "GPU")
    refresh_at = G._parse_time(q.get("refresh_at"))
    if refresh_at:
        h = (refresh_at - G._now()).total_seconds() / 3600
        lines.append(f"  resets {G._iso(refresh_at)} (in {h:.1f}h). Unused quota does NOT roll over.")
        if 0 < h <= 36 and left >= 1.0:
            lines.append(f"  USE IT OR LOSE IT: {left:.1f}h expire in {h:.0f}h - queue long, useful jobs now "
                         "(extra seeds / full-fold runs of the current best, final-resolution models).")
    tq = tpu_of(q)
    if tq is not None:
        tin = G.in_flight_hours(root, tq, "TPU")
        tleft = G.available_hours(root, tq, "TPU")
        lines.append(f"Kaggle TPU quota: {tq['remaining_h']:.2f}h of {tq['total_h']:.2f}h left"
                     + (f", up to {tin:.2f}h in flight" if tin else "")
                     + (f" -> {tleft:.2f}h plannable" if tleft != tq["remaining_h"] else "")
                     + " (separate quota; 9h sessions, one batch TPU session at a time, queued 10-24h)")
        if tin:
            lines += _reservation_lines(root, tq, "TPU")
        lines += _others_line(root, "TPU")
    return lines


def quota_report(root: str | Path | None = None, refresh: bool = True) -> str:
    root = G._root(root)
    if refresh:
        G.refresh_runs(root)
    q, note = G.current_quota(root, refresh)
    if q is None:
        return f"GPU quota unknown: {note} (is the Kaggle CLI >= 2.2 installed and authenticated?)"
    return "\n".join(_quota_lines(root, q, note, "NOT LIVE" if refresh else "cached"))


from . import gpu as G  # noqa: E402  (imported last: gpu.py imports this module's names at its top)
