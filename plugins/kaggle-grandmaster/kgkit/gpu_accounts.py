"""Which account a push goes to: the registered accounts and their quota, best fit, private dataset copies.

Split out of gpu.py, which re-exports every name here: code here reaches gpu.py's names as ``G.name``
when it runs, so a test's monkeypatch of ``gpu.name`` reaches it too."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from . import safety
from . import state as S


# ----------------------------------------------------------------------------- the account a push goes to
@dataclass
class PushTarget:
    """The account a push runs as: ``user`` its username (None: the active one, when it cannot be told), ``env`` the
    CLI environment for it (None: the session's own login), ``alias``/``entry`` its registry entry, if any."""
    user: str | None
    env: dict[str, str] | None = None
    alias: str | None = None
    entry: dict | None = None

    @property
    def label(self) -> str:
        return f"{self.alias} ({self.user})" if self.alias else ""


def resolve_account(name: str) -> tuple[str, dict]:
    """(alias, entry) of the registered account named ``name`` (an alias, or a username)."""
    reg = registry()
    if name in reg:
        return name, reg[name]
    hit = G.account_of(name)
    if hit is None:
        raise SystemExit(f"--account {name}: not registered in the Kaggle pane (registered: {', '.join(reg) or 'none'}"
                         "; /kaggle-monitor accounts adds one)")
    return hit


def push_target(account: str | None) -> PushTarget:
    """Where a push goes: ``account`` (alias or username), else the active account."""
    me = G.active_user()
    if account is None or account == AUTO:
        hit = G.account_of(me) if me else None
        return PushTarget(me, None, *(hit or (None, None)))
    alias, entry = resolve_account(account)
    user = str(entry.get("user") or "").lower()
    if not user:
        raise SystemExit(f"--account {alias}: the Kaggle pane has no username for it; add its token again there")
    return PushTarget(user, None if user == me else account_env(entry), alias, entry)


def account_quota(root: Path, alias: str | None, entry: dict | None, resource: str = "GPU"
                  ) -> tuple[dict | None, str]:
    """(quota, note) of ``resource`` for a registered account, read live as that account (its line of
    .kaggle-gm/gpu_quota_accounts.json is updated); its cached line, with a note, when the read fails."""
    why = "it is not registered"
    if entry is not None:
        try:
            r = G.run_kaggle(["quota", "--format", "json"], timeout=60, env=account_env(entry))
            q = G.parse_quota(r.stdout) if r.returncode == 0 else None
            why = "" if q else (G._cli_failure(r) if r.returncode else "no GPU row in its output")
        except (OSError, subprocess.SubprocessError) as e:
            q, why = None, f"could not run the Kaggle CLI ({type(e).__name__})"
        if q is not None:
            path = accounts_quota_path(root)
            data = G._read_json(path)
            data = data if isinstance(data, dict) else {}
            data.setdefault("accounts", {})[alias] = {"user": entry.get("user"), "quota": q, "error": None}
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(data, indent=1), encoding="utf-8")
            except OSError:
                pass
            q = G._rolled(q)
            return (q.get("tpu") if resource == "TPU" else q), ""
    cached = (cached_account_quotas(root).get(alias) or {}).get("quota") if alias else None
    if cached is None:
        return None, f"`kaggle quota` as {alias}: {why}, and nothing is cached"
    return (cached.get("tpu") if resource == "TPU" else cached), f"`kaggle quota` as {alias}: {why}; using its cached line"


def entered_competition(slug: str, env: dict[str, str] | None) -> bool | None:
    """Whether the account ``env`` runs as has joined competition ``slug`` (accepted its rules): a kernel of an
    account that has not runs without the competition's data. None when the CLI cannot tell."""
    try:
        r = G.run_kaggle(["competitions", "list", "--group", "entered", "--search", slug], timeout=120, **G._env_kw(env))
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    return re.search(rf"(?<![\w-]){re.escape(slug)}(?![\w-])", r.stdout or "") is not None


def readable_inputs(kdir: Path, target: PushTarget, force: bool = False) -> None:
    """Refuse a push whose inputs ``target`` cannot read: the private output of a kernel of another registered
    account, or a competition the account has not joined (checked for an account other than the active one)."""
    try:
        meta = json.loads((kdir / "kernel-metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if target.user is None:
        return
    for src in meta.get("kernel_sources") or []:
        owner = G.kernel_owner(src)
        hit = G.account_of(owner) if owner and owner != target.user else None
        if hit is not None and not force:
            raise SystemExit(f"refusing to push {kdir}: it reads the output of {src}, a kernel of {hit[0]} ({owner}), "
                             f"which {target.label or target.user} cannot read if it is private. Push it as {hit[0]} "
                             f"(--account {hit[0]}), or pass --force if that kernel is public.")
    if target.env is None:
        return
    for slug in meta.get("competition_sources") or []:
        joined = entered_competition(str(slug), target.env)
        if joined is None:
            print(f"warning: could not tell whether {target.label} has joined {slug}; if it has not, the run starts "
                  "without the competition's data")
        elif not joined and not force:
            raise SystemExit(f"refusing to push {kdir}: {target.label} has not joined {slug}, so its kernel would run "
                             f"without the competition's data. Sign in to Kaggle as {target.user} and accept the rules "
                             f"at https://www.kaggle.com/competitions/{slug}/rules, or push it to another account.")


# ----------------------------------------------------------------------------- private dataset copies
COPIES_FILE = "dataset_copies.json"  # source dataset -> its private copies under other registered accounts


COPY_READY_S = 1800  # how long a push waits for Kaggle to process a new copy


def copies_path(root: Path) -> Path:
    return root / S.STATE_DIR / COPIES_FILE


def dataset_updated(ref: str, env: dict[str, str] | None) -> str | None:
    """When dataset ``ref`` last changed (its ``lastUpdated``, as the account ``env`` sees it); None when the CLI
    cannot tell."""
    owner, slug = ref.split("/", 1)
    try:
        r = G.run_kaggle(["datasets", "list", "--user", owner, "--search", slug, "--format", "json"], timeout=120,
                       **G._env_kw(env))
    except (OSError, subprocess.SubprocessError):
        return None
    text = r.stdout or ""
    try:
        rows = json.loads(text[text.find("["):]) if r.returncode == 0 and "[" in text else []
    except ValueError:
        return None
    hit = next((x for x in rows if isinstance(x, dict) and str(x.get("ref", "")).lower() == ref.lower()), None)
    return str(hit["lastUpdated"]) if hit and hit.get("lastUpdated") else None


def _copy_dataset(root: Path, src: str, dst: str, src_env: dict[str, str] | None, dst_env: dict[str, str] | None,
                  exists: bool) -> str | None:
    """Download ``src`` as its owner and upload it, private, as ``dst`` (a new dataset, else a new version of it) as
    the pushing account, then wait until Kaggle has it ready; None when done, else what went wrong."""
    work = root / S.STATE_DIR / "dataset-copies" / dst.replace("/", "__")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    try:
        r = G.run_kaggle(["datasets", "download", src, "-p", str(work), "--unzip", "-q"], timeout=4 * 3600,
                       **G._env_kw(src_env))
        if r.returncode != 0:
            return f"downloading it failed: {G._cli_failure(r)}"
        bad = safety.scan_upload(work)
        if bad:
            return f"its files look like credentials or links out of the folder ({', '.join(bad[:5])})"
        (work / "dataset-metadata.json").write_text(json.dumps(
            {"title": dst.split("/", 1)[1].replace("-", " ")[:50], "id": dst, "licenses": [{"name": "other"}]}),
            encoding="utf-8")
        args = (["datasets", "version", "-p", str(work), "-m", f"copy of {src}"] if exists else
                ["datasets", "create", "-p", str(work)]) + ["--dir-mode", "zip", "-q"]
        r = G.run_kaggle(args, timeout=4 * 3600, **G._env_kw(dst_env))
        if r.returncode != 0:
            return f"uploading it failed: {G._cli_failure(r)}"
    finally:
        shutil.rmtree(work, ignore_errors=True)
    t0 = G.time.time()
    while True:
        r = G.run_kaggle(["datasets", "status", dst], timeout=120, **G._env_kw(dst_env))
        status = (r.stdout or "").strip().lower()
        if r.returncode == 0 and "ready" in status:
            return None
        if r.returncode == 0 and ("error" in status or "fail" in status):
            return f"Kaggle could not process it ({status[:200]})"
        if G.time.time() - t0 > COPY_READY_S:
            return f"Kaggle had not made it ready after {COPY_READY_S // 60} min"
        G.time.sleep(15)


def copy_private_datasets(root: Path, kdir: Path, target: "PushTarget") -> dict[str, str]:
    """{source: copy} for the datasets ``kdir`` reads that belong to another registered account than ``target``:
    each is copied, private, under ``target`` with the same slug (the runner finds an input by its slug), once per
    version of the source. SystemExit when a copy cannot be made."""
    try:
        meta = json.loads((kdir / "kernel-metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if target.user is None:
        return {}
    book = G._read_json(copies_path(root))
    book = book if isinstance(book, dict) else {}
    out = {}
    for src in meta.get("dataset_sources") or []:
        owner = G.kernel_owner(src)
        hit = G.account_of(owner) if owner and owner != target.user else None
        if hit is None:
            continue
        src_env = None if owner == G.active_user() else account_env(hit[1])
        dst = f"{target.user}/{src.split('/', 1)[1]}"
        updated = dataset_updated(src, src_env)
        prev = (book.get(src) or {}).get(target.user) or {}
        if prev and (updated is None or prev.get("updated") == updated):
            out[src] = prev["ref"]
            print(f"using {prev['ref']}, the private copy of {src} made {prev.get('copied_at')}"
                  + ("" if updated else " (could not tell whether the source changed since)"))
            continue
        print(f"copying {src} to {dst} (private), as {target.label or target.user} cannot read it ...")
        why = _copy_dataset(root, src, dst, src_env, target.env, bool(prev))
        if why:
            raise SystemExit(f"refusing to push {kdir}: it reads {src}, a private dataset of {hit[0]} ({owner}), and "
                             f"kgkit could not copy {src} to {target.label or target.user}: {why}. Push it as "
                             f"{hit[0]} (--account {hit[0]}), or make the copy by hand.")
        book.setdefault(src, {})[target.user] = {"ref": dst, "updated": updated, "copied_at": G._iso(G._now())}
        try:
            copies_path(root).parent.mkdir(parents=True, exist_ok=True)
            copies_path(root).write_text(json.dumps(book, indent=1), encoding="utf-8")
        except OSError:
            pass
        print(f"copied {src} to {dst} (private)")
        out[src] = dst
    return out


def retarget(kdir: Path, kernel: str, copies: dict[str, str] | None = None):
    """Make ``kdir``'s kernel-metadata.json (and kg-train.json) name ``kernel``, the pushing account's, and read the
    private ``copies`` of datasets in place of their sources; returns the function that puts the files back."""
    saved = {}
    for name, key in (("kernel-metadata.json", "id"), ("kg-train.json", "kernel")):
        p = kdir / name
        try:
            text = p.read_text(encoding="utf-8")
            data = json.loads(text)
        except (OSError, ValueError):
            continue
        srcs = data.get("dataset_sources") if name == "kernel-metadata.json" else None
        new_srcs = [(copies or {}).get(x, x) for x in srcs] if isinstance(srcs, list) else srcs
        if (data.get(key) and data[key] != kernel) or new_srcs != srcs:
            saved[p] = text
            if data.get(key):
                data[key] = kernel
            if new_srcs != srcs:
                data["dataset_sources"] = new_srcs
            p.write_text(json.dumps(data, indent=1), encoding="utf-8")
    if saved:
        print(f"kernel id set to {kernel} in {kdir.as_posix()} (the account it is pushed as)")

    def undo():
        for p, text in saved.items():
            p.write_text(text, encoding="utf-8")
    return undo


AUTO = "auto"  # `gpu push --account auto`, the default for a `gpu build` folder


def _session_taken(root: Path, resource: str, env: dict[str, str] | None) -> int | None:
    """How many of the account's batch ``resource`` sessions are taken when all are, else None."""
    busy = G.busy_sessions(env=env) or []
    known = {r.get("kernel"): G.run_resource(r) for r in G.runs(root)}
    n = sum(known.get(k) == resource for k, _ in busy)
    return n if n >= G.SESSION_SLOTS.get(resource, 2) else None


def best_fit_account(root: Path, kdir: Path, tm: dict, force: bool = False) -> str | None:
    """The registered account a run goes to: of those whose plannable hours cover its cap, the one with the fewest
    (the tightest fit, so a fuller week stays whole for a longer run; the active account on a tie) that has joined
    the competition, has a batch session free and can read the run's inputs. None (the active account) with fewer
    than two accounts, or none that fits and ``force``."""
    res, hours, reg = G.resource_of(tm["accelerator"]), float(tm["hours"]), registry()
    if res == "CPU" or len(reg) < 2:
        return None
    me = G.active_user()
    try:
        meta = json.loads((kdir / "kernel-metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}
    owners = {G.kernel_owner(src) for src in meta.get("kernel_sources") or []}
    pinned = {hit[0] for hit in map(G.account_of, owners) if hit is not None}  # their private outputs: theirs alone
    accs = fetch_account_quotas(root)
    cands = []
    for alias, rec in accs.items():
        user, q = str(rec.get("user") or "").lower(), rec.get("quota")
        q = q.get("tpu") if q and res == "TPU" else q
        if not user or not q or (pinned and alias not in pinned):
            continue
        cands.append((G.available_hours(root, q, res, user), user != me, alias, user))
    for avail, _, alias, user in sorted(c for c in cands if c[0] >= hours):
        env, label = (None if user == me else account_env(reg[alias])), f"{alias} ({user})"
        if env is not None:
            left_out = next((slug for slug in meta.get("competition_sources") or []
                             if entered_competition(str(slug), env) is False), None)
            if left_out:
                print(f"account: {label} skipped: it has not joined {left_out}")
                continue
        taken = _session_taken(root, res, env)
        if taken:
            print(f"account: {label} skipped: its {taken} batch {res} session(s) are taken")
            continue
        rest = ", ".join(f"{a} {h:.1f}h" for h, _, a, _ in cands if a != alias)
        print(f"account: {label}, the best fit: {avail:.2f}h of {res} quota plannable for a {hours:g}h cap"
              + (f" (others: {rest})" if rest else ""))
        return alias
    if force:
        print(f"warning: no registered account can take this {hours:g}h run; pushing as the active account (--force)")
        return None
    hours_of = ", ".join(f"{a} ({u}) {h:.2f}h" for h, _, a, u in cands) or "none read"
    raise SystemExit(f"refusing to push: no registered account has {hours:.2f}h of {res} quota plannable: {hours_of}"
                     + (f" (only {', '.join(sorted(pinned))} can read its input kernels)" if pinned else "")
                     + ". Lower --hours, wait for a reset (`kgkit gpu quota --all`), or pass --force to push as the "
                     "active account.")


def registry() -> dict[str, dict]:
    """The registered accounts, alias -> entry (``user``, ``token_file``); {} when there is no registry or it cannot be
    read. A token file's path is used to run the CLI as that account, never printed, and its content never read."""
    try:
        reg = json.loads(G.accounts_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {str(a): v for a, v in reg.items() if isinstance(v, dict)} if isinstance(reg, dict) else {}


def other_accounts(me: str | None) -> list[str]:
    """Aliases of the registered Kaggle accounts other than ``me`` (the active username, when known)."""
    users = {a: v.get("user") for a, v in registry().items()}
    if me and me in users.values():
        return [a for a, u in users.items() if u != me]
    return list(users)


def account_env(entry: dict) -> dict[str, str]:
    """The environment that runs the Kaggle CLI as a registered account, as the Kaggle pane does: KAGGLE_API_TOKEN at
    its token file (``token_file``, else ``~/.kaggle/access_token``) and KAGGLE_USERNAME its user."""
    env = safety.kaggle_env()
    tok = entry.get("token_file")
    path = Path(os.path.expanduser(tok.strip())) if isinstance(tok, str) and tok.strip() else (
        Path.home() / ".kaggle" / "access_token")
    if path.is_file():
        env["KAGGLE_API_TOKEN"] = str(path)
    else:  # no token file (a kaggle.json login): the CLI's own default
        env.pop("KAGGLE_API_TOKEN", None)
    if entry.get("user"):
        env["KAGGLE_USERNAME"] = str(entry["user"])
    else:
        env.pop("KAGGLE_USERNAME", None)
    return env


def accounts_quota_path(root: Path) -> Path:
    return root / S.STATE_DIR / G.ACCOUNTS_QUOTA_FILE


def cached_account_quotas(root: str | Path) -> dict[str, dict]:
    """alias -> {"user", "quota" (as `parse_quota`, rolled over past a reset; None if never read), "error"} from the
    last `gpu quota --all`, for the accounts still registered."""
    try:
        data = json.loads(accounts_quota_path(Path(root)).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    reg = registry()
    out = {}
    for alias, rec in (data.get("accounts") or {}).items() if isinstance(data, dict) else []:
        if alias in reg and isinstance(rec, dict):
            q = rec.get("quota")
            out[alias] = {**rec, "quota": G._rolled(q) if isinstance(q, dict) else None}
    return out


def fetch_account_quotas(root: str | Path | None = None) -> dict[str, dict]:
    """Every registered account's quota from the Kaggle API (one `kaggle quota` per account, 4 at a time), cached in
    .kaggle-gm/gpu_quota_accounts.json. An account whose call fails keeps its last reading, with the error."""
    from concurrent.futures import ThreadPoolExecutor

    root = G._root(root)
    reg = registry()
    if not reg:
        return {}
    old = cached_account_quotas(root)

    def one(item):
        alias, entry = item
        try:
            r = G.run_kaggle(["quota", "--format", "json"], timeout=60, env=account_env(entry))
            q = G.parse_quota(r.stdout) if r.returncode == 0 else None
            why = None if q else (G._cli_failure(r) if r.returncode else "no GPU row in its output")
        except (OSError, subprocess.SubprocessError) as e:
            q, why = None, f"could not run the Kaggle CLI ({type(e).__name__})"
        prev = (old.get(alias) or {}).get("quota")
        return alias, {"user": entry.get("user"), "quota": q or prev, "error": why}

    with ThreadPoolExecutor(max_workers=4) as ex:
        out = dict(ex.map(one, reg.items()))
    p = accounts_quota_path(root)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"fetched_at": G._iso(G._now()), "accounts": out}, indent=1), encoding="utf-8")
    except OSError:
        pass
    return {a: {**v, "quota": G._rolled(v["quota"]) if v.get("quota") else None} for a, v in out.items()}


def account_hours(root: str | Path, rec: dict) -> tuple[float, float, float]:
    """(left, in flight, plannable) GPU hours of a registered account's reading ``rec`` (`cached_account_quotas`):
    its quota less what its own runs still in flight may spend and what its runs logged since the reading spent."""
    q, user = rec["quota"], rec.get("user")
    if not user:  # whose runs are its own cannot be told
        return q["remaining_h"], 0.0, q["remaining_h"]
    inflight = G.in_flight_hours(root, q, "GPU", user)
    return q["remaining_h"], inflight, G.available_hours(root, q, "GPU", user)


def accounts_report(root: str | Path | None = None, refresh: bool = True) -> str:
    """`gpu quota --all`: GPU and TPU hours left on every registered account, the total and the next reset."""
    root = G._root(root)
    if not registry():
        return (f"No accounts registered ({G.accounts_file().name} not found in ~/.kaggle): register them in the Kaggle "
                "pane (/kaggle-monitor accounts). `kgkit gpu quota` shows the active account.")
    if refresh:
        G.refresh_runs(root)  # each account's runs, asked with its own token
    accs = fetch_account_quotas(root) if refresh else cached_account_quotas(root)
    me = G.kaggle_username(probe=False)
    lines = [f"Registered Kaggle accounts ({len(accs)}), hours left this week:"]
    gpu = tpu = plannable = 0.0
    resets = []
    for alias, rec in accs.items():
        q = rec.get("quota")
        mark = " (active)" if me and rec.get("user") == me else ""
        if not q:
            lines.append(f"  {alias}{mark}: unknown ({rec.get('error') or 'never read'})")
            continue
        t = G.tpu_of(q)
        _, inflight, avail = account_hours(root, rec)
        gpu += q["remaining_h"]
        plannable += avail
        tpu += t["remaining_h"] if t else 0.0
        if G._parse_time(q.get("refresh_at")):
            resets.append(G._parse_time(q.get("refresh_at")))
        when, age = G._when(q)
        lines.append(f"  {alias}{mark}: GPU {q['remaining_h']:.1f}h of {q['total_h']:.0f}h"
                     + (f", up to {inflight:.1f}h in flight" if inflight >= 0.05 else "")
                     + (f" -> {avail:.1f}h plannable" if abs(avail - q["remaining_h"]) >= 0.05 else "")
                     + (f", TPU {t['remaining_h']:.1f}h" if t else "")
                     + (f" (cached {when}, {age} old" + (f"; read failed: {rec['error']}" if rec.get("error") else "")
                        + ")" if not refresh or rec.get("error") else "")
                     + (" - reset passed since, full week counted" if q.get("stale_reset") else ""))
    lines.append(f"Total: GPU {gpu:.1f}h" + (f" left, {plannable:.1f}h plannable" if abs(plannable - gpu) >= 0.05 else "")
                 + f", TPU {tpu:.1f}h left across accounts"
                 + (f"; next reset {G._iso(min(resets))}" if resets else "") + ".")
    lines.append(G.ACCOUNTS_HOWTO)
    return "\n".join(lines)


from . import gpu as G  # noqa: E402  (imported last: gpu.py imports this module's names at its top)
