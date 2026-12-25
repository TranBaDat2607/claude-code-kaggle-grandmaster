"""Training on Kaggle's GPUs (and TPUs): quota, remote training kernels, and accelerator-hour accounting.

Kaggle gives each account a weekly GPU quota (``kaggle quota``; 30 h/week at the time of writing) and a
separate TPU quota (20 h/week), neither of which rolls over, with a per-session limit of 12 h (GPU) or
9 h (TPU). This module turns a local training command into a kernel that runs it on Kaggle (both T4s
busy, or one process per TPU chip; deadline-aware, resumable), and keeps ``.kaggle-gm/gpu_runs.jsonl``
so every accelerator-hour can be traced to the experiment it bought::

    kgkit gpu quota                                   # live GPU + TPU quota, reset countdown
    kgkit gpu quota --all                             # every account registered in the Kaggle pane
    kgkit gpu build --name cnx384 --hours 6 \\
        --cmd "python src/train_image.py --name cnx384 --img-size 384 --folds {fold}"
    kgkit gpu push .kaggle-gm/build/cnx384-train      # asks nothing; check quota first
    kgkit gpu push kernels/my-notebook --hours 1      # any kernel folder (kernel-metadata.json)
    kgkit gpu wait <user>/cnx384-train                # poll until done (run in background)
    kgkit gpu collect <user>/cnx384-train             # outputs -> ledger + GPU-hour log
    kgkit gpu collect <user>/my-notebook              # any kernel: files -> data/ext/kout-my-notebook/
    kgkit gpu plan                                    # budget until the deadline
    kgkit gpu release <user>/<kernel>                 # drop the reservation of a finished run

Standard library only: hooks import it to read the cached quota and the run log.
"""

from __future__ import annotations

import datetime as dt
import difflib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import bench as B
from . import evalset as E
from . import kaggle_cli as KC
from . import safety
from . import state as S

try:
    from . import localrun as LR
except ImportError:  # a remote run's bundle leaves it out (BUNDLE_KGKIT_LOCAL_ONLY): no local runs there
    LR = None

# Most sections of this module live in gpu_<area>.py (quota, runs, build, push, accounts, wait, collect, plan).
# Their names are re-exported here, so callers and tests keep using gpu.<name>; the names tests patch stay here,
# and the moved code reaches them as G.<name> when it runs.
from .gpu_quota import (  # noqa: E402
    TORCH_CUDA_RE as TORCH_CUDA_RE, TORCH_VERSION_RE as TORCH_VERSION_RE, _as_of as _as_of, _cli_failure as
    _cli_failure, _hours as _hours, _others_line as _others_line, _quota_lines as _quota_lines, _quota_row as
    _quota_row, _read_json as _read_json, _reservation_lines as _reservation_lines, _rolled as _rolled,
    _since_note as _since_note, _stale as _stale, _when as _when, accounts_line as accounts_line, active_runs as
    active_runs, cached_quota as cached_quota, fetch_quota as fetch_quota, hours_key as hours_key,
    installed_torch as installed_torch, live_quota as live_quota, local_gpu_lines as local_gpu_lines,
    parse_quota as parse_quota, quota_age as quota_age, quota_line as quota_line, quota_path as quota_path,
    quota_report as quota_report, reserved_hours as reserved_hours, resets_before as resets_before, run_label as
    run_label, session_hours as session_hours, spent_since as spent_since, tpu_of as tpu_of, used_hours as
    used_hours,
)
from .gpu_runs import (  # noqa: E402
    _machine_verdict as _machine_verdict, _same_push as _same_push, _write_runs as _write_runs, expected_gpus as
    expected_gpus, log_run as log_run, machine_advice as machine_advice, machine_problem as machine_problem,
    note_deleted as note_deleted, note_status as note_status, queue_advice as queue_advice, queued_minutes as
    queued_minutes, record_push as record_push, refresh_runs as refresh_runs, release as release, runs as runs,
    runs_path as runs_path, update_run as update_run,
)
from .gpu_build import (  # noqa: E402
    _accepted_or_best as _accepted_or_best, _add_tree as _add_tree, _as_codes as _as_codes, _as_range as
    _as_range, _batches as _batches, _cells as _cells, _csv_header as _csv_header, _resolve_baseline as
    _resolve_baseline, _same_columns as _same_columns, _size as _size, _split_rows as _split_rows,
    _training_files as _training_files, build_bundle as build_bundle, build_kernel as build_kernel, bundle_parts
    as bundle_parts, input_sources as input_sources, kernel_output_dir as kernel_output_dir, pack_split as
    pack_split, script_size_warning as script_size_warning, split_summary as split_summary,
)
from .gpu_push import (  # noqa: E402
    DROPPED_RE as DROPPED_RE, PUSHED_URL_RE as PUSHED_URL_RE, REFUSED_RE as REFUSED_RE, STATUS_WORDS as
    STATUS_WORDS, _add_monitor as _add_monitor, _one_line as _one_line, _rel_dir as _rel_dir, _session_preflight
    as _session_preflight, _truthy as _truthy, busy_sessions as busy_sessions, cancel_advice as cancel_advice,
    dropped_sources as dropped_sources, dropped_sources_warning as dropped_sources_warning, is_local as
    is_local, kernel_meta_accelerator as kernel_meta_accelerator, kernel_source as kernel_source, latest_run as
    latest_run, normalize_status as normalize_status, pending_sources as pending_sources, push_failure_hint as
    push_failure_hint, push_local as push_local, push_spec as push_spec, recent_kernels as recent_kernels,
    refusal_causes as refusal_causes, repush as repush, source_problem as source_problem,
)
from .gpu_accounts import (  # noqa: E402
    AUTO as AUTO, COPIES_FILE as COPIES_FILE, COPY_READY_S as COPY_READY_S, PushTarget as PushTarget,
    _copy_dataset as _copy_dataset, _session_taken as _session_taken, account_env as account_env, account_hours
    as account_hours, account_quota as account_quota, accounts_quota_path as accounts_quota_path,
    accounts_report as accounts_report, best_fit_account as best_fit_account, cached_account_quotas as
    cached_account_quotas, copies_path as copies_path, copy_private_datasets as copy_private_datasets,
    dataset_updated as dataset_updated, entered_competition as entered_competition, fetch_account_quotas as
    fetch_account_quotas, other_accounts as other_accounts, push_target as push_target, readable_inputs as
    readable_inputs, registry as registry, resolve_account as resolve_account, retarget as retarget,
)
from .gpu_wait import (  # noqa: E402
    STOP_RULE_HOURS as STOP_RULE_HOURS, STOP_RULE_RE as STOP_RULE_RE, _check_curves as _check_curves,
    _check_machine as _check_machine, cap_note as cap_note, log_entries as log_entries, log_tail as log_tail,
    report_stop as report_stop, stop_lines as stop_lines, stop_rule_warning as stop_rule_warning, stopped_by_cap
    as stopped_by_cap,
)
from .gpu_collect import (  # noqa: E402
    MIN_DIAG_S as MIN_DIAG_S, MIN_DIAG_SAMPLES as MIN_DIAG_SAMPLES, _baseline_fold_score as
    _baseline_fold_score, _collect_without_report as _collect_without_report, _import_ledger as _import_ledger,
    _merge_tree as _merge_tree, _move_tree as _move_tree, _next_exp_num as _next_exp_num, _raw_log_tail as
    _raw_log_tail, _session_log as _session_log, _status_of as _status_of, diagnose as diagnose, import_ledger
    as import_ledger, report_resource as report_resource,
)
from .gpu_plan import (  # noqa: E402
    TIME_BOUND_RUN_H as TIME_BOUND_RUN_H, _other_hours as _other_hours, plan as plan, regime_lines as
    regime_lines, run_lengths as run_lengths, run_table as run_table,
)

# The runner is part of the package, not of the plugin around it: `kgkit vendor` copies only the package, and a copy
# must fill in the runner its own config format was written for (the plugin's may be another version's).
KGKIT_DIR = Path(__file__).resolve().parent


RUNNER = KGKIT_DIR / "kaggle_gpu_runner.py"


RUNS_FILE = "gpu_runs.jsonl"


QUOTA_FILE = "gpu_quota.json"


ACCOUNTS_QUOTA_FILE = "gpu_quota_accounts.json"  # every account registered in the Kaggle pane (`gpu quota --all`)


SESSION_LIMIT_H = 12.0


SESSION_LIMITS = {"GPU": 12.0, "TPU": 9.0, "CPU": 12.0}


# Batch sessions an account may run at once; a push beyond this fails ("Maximum batch GPU session count
# of 2 reached", printed with exit status 0).
SESSION_SLOTS = {"GPU": 2, "TPU": 1}


# How long a pushed run may sit in the queue before an entry that never reported "running" is stale.
QUEUE_ALLOWANCE_H = {"GPU": 1.0, "TPU": 36.0, "CPU": 1.0}


# A GPU batch session normally starts within a minute or two of its push; one queued longer than this is stuck
# more often than waiting (#110). TPU jobs queue for hours by design: no warning for them.
GPU_QUEUE_WARN_MIN = 5


# `kaggle quota` is tried this many times, this many seconds apart: the CLI fails now and then on a flaky network.
QUOTA_TRIES, QUOTA_RETRY_S = 2, 3.0


# A run logged since a cached quota counts against it when it may have spent at least this many hours of it.
UNSEEN_MIN_H = 0.01


# The `-t` of a push is a hard kill: Kaggle ends the session at the cap, wherever the script is, and reports the run as
# cancelled. A cancelled run that got within this many seconds of its cap (or this fraction of it, if that is less) was
# stopped by it; the log's last line is up to one progress message earlier than the kill.
CAP_SLACK_S, CAP_SLACK_FRAC = 600.0, 0.1


OUTPUT_TIMEOUT = 180.0  # seconds for the request that lists a stopped session's files and log


ACCELERATORS = {
    "NvidiaTeslaT4": "2x T4 16 GB (two GPUs per quota hour: run two folds in parallel)",
    "NvidiaTeslaP100": "1x P100 16 GB (one GPU; no Triton/torch.compile, sm_60)",
    "TpuV5E8": "TPU v5e-8, 8 chips (bf16; TPU quota; queued for hours; one process per chip for {fold} tasks)",
    "TpuV6E8": "TPU v6e-8, 8 chips (separate pool, often no capacity)",
}


TPU_CHIPS = {"TpuV5E8": 8, "TpuV6E8": 8}


# The GPUs a machine shape promises. Kaggle sometimes starts a 2x T4 push on a machine with one GPU (#113): the runner
# and the monitor cell stop such a session at once (KG_BAD_MACHINE), and `gpu wait` and the pane say so.
GPU_COUNT = {"NvidiaTeslaT4": 2, "NvidiaTeslaP100": 1}


BAD_MACHINE_TAG = "KG_BAD_MACHINE"


# `gpu wait` reads a running GPU kernel's log for a bad machine every MACHINE_CHECK_EVERY_S seconds, in the first
# MACHINE_CHECK_MIN minutes it runs, until the log tells: a bad machine shows within seconds of the start.
MACHINE_CHECK_MIN, MACHINE_CHECK_EVERY_S = 15, 120


CURVE_CHECK_EVERY_S = 300  # how often `gpu wait` reads a running kernel's log for its training curves


# Kaggle stores these as TpuV5E8 (verified Oct 2026): ask for the shape that will actually run.
TPU_REWRITTEN = {"TpuV5E1", "TpuV5E4", "TpuV6E1"}


# What a push may ask for (`--accelerator`, or machine_shape in kernel-metadata.json; verified Oct 2026): the shapes
# `gpu build` targets, and Tpu1VmV38 (TPU v3-8, its own queue). Kaggle answers any other name with a bare 400, such
# as one `kaggle kernels pull -m` wrote: the shape of the kernel's last session, which can carry hardware details a
# push cannot ask for (NvidiaTeslaT4Highmem).
MACHINE_SHAPES = {"NvidiaTeslaT4": "2x T4", "NvidiaTeslaP100": "1x P100", "TpuV5E8": "TPU v5e-8",
                  "TpuV6E8": "TPU v6e-8", "Tpu1VmV38": "TPU v3-8"}


WEIGHT_RE = r"\.(pt|pth|bin|ckpt|safetensors)$"


BUNDLE_EXCLUDE_DIRS = {"__pycache__", ".git", ".ipynb_checkpoints", "wandb", ".venv", "venv"}


# kgkit modules a remote run never imports: they look at the local git repository and GitHub, at the private
# leaderboard after the deadline, or at other users' public notebooks; edgecheck diffs the local repository (its
# line after a logged run is left out there); scans, findings and challenge are the data-detective's, run in the
# session, as are errors (where a finished run fails) and unitprofile (the raw data's attributes; a split or a vault is
# made from them on the user's machine); permissions (Claude Code's settings), update (the plugin's), grind (a Claude session's loop) and the
# Kaggle-CLI helpers (no credentials in a kernel) serve the session only, through the CLI's own commands. Left out of
# the bundle, which counts toward Kaggle's source limit (SOURCE_MAX_BYTES); `kgkit vendor` copies still have them.
BUNDLE_KGKIT_LOCAL_ONLY = {"audit.py", "predictiveness.py", "journey.py", "layout.py", "monitor.py",
                           "kaggle_monitor_cell.py", "localrun.py", "repoguard.py", "kernels.py", "kaggle_web.py",
                           "edgecheck.py", "scans.py", "findings.py", "challenge.py", "permissions.py", "update.py",
                           "grind.py", "kaggle_submissions.py", "kaggle_outputs.py", "errors.py", "unitprofile.py"}


BUNDLE_EXCLUDE_SUFFIXES = {".pyc", ".pt", ".pth", ".bin", ".ckpt", ".safetensors", ".npy", ".npz", ".pkl",
                           ".parquet", ".feather", ".zip", ".png", ".jpg", ".jpeg", ".dcm"}


# Kaggle refuses a kernel source of 1 MB or more with a bare 400 Bad Request from SaveKernel (its editor says it "must
# be less than 1 megabytes"; Oct 2026: a 2.6 MB `gpu build` script refused, the same kernel at 0.57 MB taken). The code
# bundle is in the script as base64, 4/3 of its size.
SOURCE_MAX_BYTES = 1_000_000


# The fold split goes in the bundle column by column (`pack_split`); the runner writes data/folds.csv back from it.
SPLIT_FILE, SPLIT_ARC = "data/folds.csv", "_kg/split"


SPLIT_CODES_MAX = 256  # a column with at most this many distinct values (the folds) takes one byte per row


SPLIT_REF_KB = 64  # a column bigger than this as (compressed) text is read from a training file in the session instead


# Where `gpu build` links attached datasets and kernel outputs in the run (competition data is always in data/).
INPUT_LAYOUTS = {"flat": "into data/, beside the competition data",
                 "nested": "each in its own folder: data/ext/<slug>/, kernel outputs data/ext/kout-<slug>/"}


# A push in a command that went on in the background: Kaggle's reply (and the version) came after the hook ran,
# so the run may not have started. It reserves its whole cap and takes no status from Kaggle, which still reports
# an earlier version, until Kaggle lists a version of the kernel run after it (`confirm_pending`).
PENDING = "pending"


ACTIVE = (PENDING, "pushed", "queued", "running")


FINISHED = ("complete", "error", "cancelled")


# The statuses of a run whose session is over (`collect` adds the last three): the runs whose hours count.
ENDED = (*FINISHED, "collected", "partial", "failed")


# Two log entries of one kernel version pushed at most this far apart are one push logged twice (a hook re-run on the
# same command); further apart, the kernel was deleted on Kaggle and created again by the later push (#114).
DUPLICATE_PUSH_S = 600


DELETED = "deleted"  # the kernel was deleted on Kaggle (`gpu repush`, or `kaggle kernels delete` seen by the hook)


# `kaggle kernels delete` answers this (Kaggle CLI 2.x) when the kernel is gone
DELETED_RE = re.compile(r"Kernel ([\w.-]+/[\w.-]+) deleted successfully", re.IGNORECASE)


CLOCK_SKEW_S = 60  # this machine's clock vs Kaggle's, when a pending push is matched to the kernel's last run


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _iso(t: dt.datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_time(s: str | None) -> dt.datetime | None:
    if not s:
        return None
    try:
        t = dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)


def _slug(s: str, n: int = 50) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:n].strip("-") or "run"


def _root(root: str | Path | None) -> Path:
    if root is not None:
        return Path(root)
    return S.find_root() or Path.cwd()


def resource_of(accelerator: str | None) -> str:
    """'TPU', 'CPU' or 'GPU' for an accelerator / machine_shape name (unknown names count as GPU)."""
    a = str(accelerator or "").strip().lower()
    if a.startswith("tpu"):
        return "TPU"
    if a in ("none", "cpu", "no"):
        return "CPU"
    return "GPU"


def run_resource(r: dict) -> str:
    return r.get("resource") or resource_of(r.get("accelerator"))


def session_limit(resource: str) -> float:
    return SESSION_LIMITS.get(resource, SESSION_LIMIT_H)


def machine_shape_problem(shape: str | None) -> str | None:
    """Why a push must not ask Kaggle for ``shape`` (a machine_shape or --accelerator), with the shape to ask for
    instead; None when Kaggle takes it, or when it asks for no accelerator."""
    s = str(shape or "").strip()
    if not s or s in MACHINE_SHAPES or s.lower() in ("none", "cpu", "no"):
        return None
    if s in TPU_REWRITTEN:
        return f"machine_shape {s} is stored by Kaggle as TpuV5E8: ask for TpuV5E8"
    low = s.lower()
    # an accepted name with hardware details after it (a recorded shape), the one accepted name holding it (T4), else
    # the closest name (a typo)
    near = max((k for k in MACHINE_SHAPES if low.startswith(k.lower())), key=len, default=None)
    holding = [k for k in MACHINE_SHAPES if low in k.lower()]
    near = near or (holding[0] if len(holding) == 1 else None)
    if near is None:
        score = {k: difflib.SequenceMatcher(None, low, k.lower()).ratio() for k in MACHINE_SHAPES}
        near = max(score, key=score.get)
        near = near if score[near] >= 0.6 else None
    return (f"machine_shape {s!r} is not one Kaggle's kernel push is known to take (Kaggle answers an unknown shape "
            "with a bare 400 Bad Request)" + (f": ask for {near}" if near else "") + ". Shapes a push can ask for: "
            + ", ".join(f"{k} ({v})" for k, v in MACHINE_SHAPES.items()))


# ----------------------------------------------------------------------------- kaggle CLI
PY_NAME_RE = re.compile(r"(?:python|pypy)[\d.]*(?:\.exe)?", re.IGNORECASE)


PIP_SH_RE = re.compile(r"""'''exec' (["']?)(.+?)\1 "\$0" "\$@"\s*$""")  # pip's #!/bin/sh line 2, for long paths


_PLAIN: set[str] = set()  # interpreters the Kaggle CLI cannot be imported from: the plain CLI runs instead


def kaggle_cmd() -> list[str]:
    if os.environ.get("KGKIT_KAGGLE"):
        return shlex.split(os.environ["KGKIT_KAGGLE"], posix=os.name != "nt")
    exe = shutil.which("kaggle")
    return [exe] if exe else [sys.executable, "-m", "kaggle"]


def kaggle_python() -> str | None:
    """The Python the Kaggle CLI on PATH runs on, from its script's #! line (`#!/usr/bin/env python3` and pip's
    `#!/bin/sh` form included), or this Python when the CLI is not on PATH (it then runs as `python -m kaggle`).
    None when that cannot be told: a Windows .exe launcher, or a #! line naming no Python (a .py file must never be
    handed to a shell)."""
    exe = shutil.which("kaggle")
    if exe is None:
        return sys.executable
    try:
        lines = Path(exe).read_bytes()[:1024].decode("utf-8", "replace").splitlines()
    except OSError:
        return None
    words = lines[0][2:].split() if lines and lines[0].startswith("#!") else []
    if len(words) > 1 and Path(words[0]).name == "env":
        words = [shutil.which(words[1]) or ""]
    elif words and Path(words[0]).name == "sh":
        m = PIP_SH_RE.match(lines[1]) if len(lines) > 1 else None
        words = [m.group(2)] if m else []
    py = words[0] if words else ""
    return py if PY_NAME_RE.fullmatch(Path(py).name) and Path(py).is_file() else None


def _run_cli(cmd: list[str], timeout: float, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace",
                          env=env or safety.kaggle_env())


def run_kaggle(args: list[str], timeout: float = 600, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    """Run the Kaggle CLI: through `kaggle_cli.py` under the CLI's own Python when `kaggle_python` can tell it, so a
    refused request shows Kaggle's reason; otherwise as `KGKIT_KAGGLE` (used as given), or plain. ``env``: the whole
    environment (`account_env`), default `safety.kaggle_env()`."""
    py = None if os.environ.get("KGKIT_KAGGLE") else kaggle_python()
    if py and py not in _PLAIN:
        try:
            r = _run_cli([py, str(Path(KC.__file__).resolve()), *args], timeout, env)
        except OSError:
            r = None
        if r is not None and r.returncode != KC.NO_CLI:
            return r
        _PLAIN.add(py)
    return _run_cli([*kaggle_cmd(), *args], timeout, env)


_USERNAME: dict[str, str | None] = {}


def kaggle_username(probe: bool = True) -> str | None:
    """The Kaggle username, never the key or token: KAGGLE_USERNAME, else the ``username`` field of
    kaggle.json, else (``probe``) the ``username`` line of ``kaggle config view``, which the CLI resolves
    for access-token and OAuth logins too (CLI 2.x; it prints no secret)."""
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    cfg_dir = Path(os.environ.get("KAGGLE_CONFIG_DIR") or Path.home() / ".kaggle")
    try:
        user = json.loads((cfg_dir / "kaggle.json").read_text(encoding="utf-8")).get("username")
        if user:
            return str(user)
    except (OSError, ValueError, AttributeError):
        pass
    if not probe:
        return None
    if "probe" not in _USERNAME:
        user = None
        try:
            r = run_kaggle(["config", "view"], timeout=60)
            m = re.search(r"^\s*-\s*username:\s*(\S+)\s*$", r.stdout or "", re.MULTILINE)
            user = m.group(1) if m and m.group(1) != "None" else None
        except (OSError, subprocess.SubprocessError):
            pass
        _USERNAME["probe"] = user
    return _USERNAME["probe"]


# ----------------------------------------------------------------------------- whose kernel
# A run belongs to the account that owns its kernel, `<owner>/<slug>`: Kaggle gives each account its own weekly
# quota, and a private kernel is readable by its owner alone. The session's active account is the one the Kaggle pane
# switched to (it sets KAGGLE_USERNAME); the others registered there are reached with their own token files.
PARTIAL_EXIT = 3  # `gpu wait --collect`: the run stopped before its end (cap, cancel, error), and what it saved is collected


ACTIVE_USER = "<active>"  # `user` default of the quota sums: the active account


ACCOUNTS_HOWTO = ("`kgkit gpu push` sends a `gpu build` run to the registered account whose plannable hours fit its cap "
                  "best, as that account, without switching; any other kernel folder goes to the active account unless "
                  "`--account <alias>` (or `auto`) is given. Never change KAGGLE_API_TOKEN or KAGGLE_USERNAME yourself.")


def active_user() -> str | None:
    """The active account's username, lower-cased, without asking the CLI; None when it cannot be told."""
    u = kaggle_username(probe=False)
    return u.lower() if u else None


def kernel_owner(kernel: str | None) -> str | None:
    """The account that owns ``kernel`` (`<owner>/<slug>`), lower-cased; None for a local run or a bare name."""
    k = str(kernel or "")
    if "/" not in k or is_local(k):
        return None
    return k.split("/", 1)[0].lower() or None


def _counts_for(r: dict, user: str | None) -> bool:
    """Whether run ``r`` spends ``user``'s quota (None: anyone's, when the account is not known)."""
    if user is None:
        return True
    owner = kernel_owner(r.get("kernel"))
    return owner is None or owner == user


def _whose(user: str | None) -> str | None:
    return active_user() if user == ACTIVE_USER else (user.lower() if user else None)


def account_of(user: str | None) -> tuple[str, dict] | None:
    """(alias, entry) of the registered account of ``user``."""
    for alias, entry in registry().items():
        if user and str(entry.get("user") or "").lower() == user.lower():
            return alias, entry
    return None


def owner_access(kernel: str | None) -> tuple[dict[str, str] | None, str | None]:
    """(env, None) to run the Kaggle CLI on ``kernel`` as its owner: None for the session's own login (the owner is
    the active account, or unknown), else the owner's registered token (`account_env`). (None, why) when the owner is
    another account that is not registered: its private kernel is not readable with the active one's token."""
    owner, me = kernel_owner(kernel), active_user()
    if owner is None or owner == me:
        return None, None
    hit = account_of(owner)
    if hit is not None:
        return account_env(hit[1]), None
    if me is None:
        return None, None
    return None, (f"{kernel} is owned by {owner}, an account not registered in the Kaggle pane (the active one is "
                  f"{me}), so it cannot be read from here: register {owner} there (/kaggle-monitor accounts) or switch "
                  "to it to check this run. Kaggle stops it at its cap anyway, and its reservation lapses then.")


def _env_kw(env: dict[str, str] | None) -> dict:
    return {"env": env} if env is not None else {}


def kaggle_for_kernel(kernel: str, args: list[str], timeout: float = 600) -> subprocess.CompletedProcess:
    """`run_kaggle` ``args`` about ``kernel`` as the account that owns it (`owner_access`); SystemExit when that
    account cannot be reached."""
    env, why = owner_access(kernel)
    if why:
        raise SystemExit(why)
    return run_kaggle(args, timeout=timeout, **_env_kw(env))


def in_flight_hours(root: str | Path, quota: dict | None = None, resource: str = "GPU",
                    user: str | None = ACTIVE_USER) -> float:
    """Upper bound of quota that kernels still running will consume after the quota snapshot: those of ``user``
    (default the active account; None: every account's, when it is not known)."""
    fetched, who = _as_of(quota or {}), _whose(user)
    return sum(reserved_hours(r, fetched) for r in active_runs(root, resource) if _counts_for(r, who))


def unseen_spend(root: str | Path, quota: dict, resource: str = "GPU",
                 user: str | None = ACTIVE_USER) -> list[tuple[dict, float]]:
    """(run, hours) for runs of ``resource`` that are no longer in flight but may have spent quota after ``quota``
    was taken, so its figure is too high by that much: ``user``'s runs (as `in_flight_hours`). Nothing for a quota
    fetched live just now: every run it could not see had ended before it."""
    t, now, who = _as_of(quota), _now(), _whose(user)
    out = []
    for r in runs(root):
        if r.get("status") == PENDING or run_resource(r) != resource or not _counts_for(r, who):
            continue
        if r.get("status") in ACTIVE and not _stale(r, now):  # still in flight: `in_flight_hours`
            continue
        h = spent_since(r, t)
        if h >= UNSEEN_MIN_H:
            out.append((r, h))
    return out


def available_hours(root: str | Path, quota: dict | None = None, resource: str = "GPU",
                    user: str | None = ACTIVE_USER) -> float | None:
    """Quota hours left to plan with: what ``quota`` (``user``'s, default the active account's) says, less what its
    running kernels may still spend and what its runs logged since the snapshot spent."""
    q = quota or cached_quota(root, resource)
    if q is None:
        return None
    return (q["remaining_h"] - in_flight_hours(root, q, resource, user)
            - sum(h for _, h in unseen_spend(root, q, resource, user)))


def current_quota(root: str | Path | None = None, refresh: bool = True, resource: str = "GPU"
                  ) -> tuple[dict | None, str]:
    """(quota, note) of ``resource`` (its dict also carries ``tpu`` for the GPU one). With ``refresh`` the live quota
    (note ''); when the live call fails, or without ``refresh``, the cached one with a note saying so, why, and how
    old it is. (None, note) when there is nothing to show."""
    root = _root(root)
    why = None
    if refresh:
        live, why = live_quota(root)
        if live is not None:
            q = live.get("tpu") if resource == "TPU" else live
            return (q, "") if q is not None else (None, "`kaggle quota` lists no TPU quota for this account")
    q = cached_quota(root, resource)
    if q is None:
        return None, (f"`kaggle quota` {why} and nothing is cached" if why else
                      "no quota cached yet (`kgkit gpu quota` fetches it)")
    when, age = _when(q)
    note = (f"`kaggle quota` {why}; showing the cached value from {when} ({age} old, may be stale)" if why else
            f"{when} ({age} old; not checked live)")
    if q.get("stale_reset"):
        note += f"; the weekly reset at {_iso(_as_of(q))} has passed since, so a full week is counted"
    return q, note + _since_note(root, q, resource)


def cpu_torch_line(paths: list[str] | None = None) -> str:
    """A warning when the machine has an NVIDIA driver (nvidia-smi on PATH) but the installed torch is a CPU-only
    build: local training then runs on the CPU, many times slower, and nothing fails to say so. '' otherwise.
    No subprocess and no torch import, so the session brief can afford it."""
    if not shutil.which("nvidia-smi"):
        return ""
    t = installed_torch(paths)
    if t is None or t["cuda"] is not None:
        return ""
    return (f"LOCAL GPU UNUSED: this machine has an NVIDIA GPU (nvidia-smi is on PATH) but torch {t['version']} in "
            f"{sys.executable} is a CPU-only build, so local training runs on the CPU. Tell the user and offer to "
            "install the CUDA build of the same torch version (and the matching torchvision) from "
            "https://download.pytorch.org/whl/cu<XYZ> (pick a CUDA version the driver supports, see `nvidia-smi`; "
            "an RTX 50-series GPU needs CUDA 12.8 or newer); installing changes their environment, so ask first.")


def local_gpus(timeout: float = 15) -> list[tuple[str, int]]:
    """(name, memory MiB) of each NVIDIA GPU on this machine, from nvidia-smi; [] without one."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return []
    try:
        r = subprocess.run([exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return []
    out = []
    for line in (r.stdout or "").splitlines():
        name, _, mem = line.rpartition(",")
        try:
            out.append((name.strip(), int(float(mem))))
        except ValueError:
            continue
    return out


def confirm_pending(root: str | Path, kernels: list[str] | None = None) -> list[dict]:
    """Pending pushes (of ``kernels``, default all) whose kernel Kaggle lists as run after the background command
    started: the push went through, so each becomes an ordinary entry timed from that run, and Kaggle's status is
    its own from then on. One listing call, made only when the log has a pending entry. Returns those confirmed."""
    recs = runs(root)
    pend = [r for r in recs if r.get("status") == PENDING and (kernels is None or r.get("kernel") in kernels)]
    if not pend:
        return []
    ran = {}
    for owner in dict.fromkeys(kernel_owner(r.get("kernel")) for r in pend):  # each owner's own listing
        env, why = owner_access(f"{owner}/-") if owner else (None, None)
        if not why:
            ran.update({ref.lower(): t for ref, t in recent_kernels(20, env) or [] if t is not None})
    done = []
    for r in pend:
        t, since = ran.get(str(r.get("kernel")).lower()), _parse_time(r.get("pushed_at"))
        if t is not None and since is not None and t >= since - dt.timedelta(seconds=CLOCK_SKEW_S):
            r.update(status="pushed", pushed_at=_iso(t))
            done.append(r)
    if done:
        _write_runs(root, recs)
    return done


def push(root: str | Path | None, kdir: str | Path, force: bool = False, hours: float | None = None,
         check_sources: bool = True, check_sessions: bool = True, account: str | None = None) -> dict:
    """Push the kernel folder ``kdir`` to Kaggle as ``account`` (a registered alias or username; default the active
    account): the kernel becomes that account's (`<user>/<slug>`), and its quota, sessions and inputs are checked."""
    root = _root(root)
    kdir = Path(kdir)
    tm = push_spec(kdir, hours)
    if account is None and (kdir / "kg-train.json").is_file():
        account = AUTO  # a `gpu build` run: any registered account may take it
    if account == AUTO:
        account = best_fit_account(root, kdir, tm, force)
    target = push_target(account)
    if target.user:
        tm["kernel"] = f"{target.user}/{str(tm['kernel']).split('/')[-1]}"
    hours, acc = float(tm["hours"]), tm["accelerator"]
    res = resource_of(acc)
    problem = machine_shape_problem(acc)  # before any Kaggle call: Kaggle would answer a bare 400
    if problem and (acc in TPU_REWRITTEN or not force):
        spec = "kg-train.json" if (kdir / "kg-train.json").is_file() else "kernel-metadata.json"
        raise SystemExit(f"refusing to push {kdir} ({spec}): {problem}"
                         + ("" if acc in TPU_REWRITTEN else ". If Kaggle has added that shape, --force pushes it."))
    if problem:
        print(f"warning: {problem}; pushing it anyway (--force)")
    big = source_problem(kdir)  # before any Kaggle call too
    if big and not force:
        built = (kdir / "kg-train.json").is_file()
        raise SystemExit(f"refusing to push {kdir}: {big}. "
                         + ("Rebuild it: `gpu build` prints its biggest parts. Data belongs in a dataset (--dataset), "
                            "not in --include; a fold split too big to pack, in --split-from. " if built else
                            "Move data, weights and images out of the source into a dataset, and read them from "
                            "/kaggle/input. ")
                         + "If Kaggle takes bigger sources now, --force pushes it.")
    if big:
        print(f"warning: {big}; pushing it anyway (--force)")
    limit = session_limit(res)
    if not 0 < hours <= limit:
        raise SystemExit(f"--hours must be in (0, {limit:g}] (Kaggle {res} session limit)")
    readable_inputs(kdir, target, force)
    if check_sources:
        pend = pending_sources(kdir)
        if pend and not force:
            raise SystemExit("refusing to push: inputs are bound when a kernel is pushed, not when it starts, and "
                             + ", ".join(f"{k} is still {s}" for k, s in pend) + ". The run would start without "
                             "their new output (or with an older version). Wait for them (`kgkit gpu wait <kernel>`), "
                             "or pass --force.")
    if res != "CPU":
        if check_sessions:
            _session_preflight(root, res, force, target.env, target.label or "your account")
        refresh_runs(root)
        q, note = (current_quota(root, True, res) if target.env is None else
                   account_quota(root, target.alias, target.entry, res))
        avail = available_hours(root, q, res, target.user or ACTIVE_USER) if q else None
        on = f" on {target.label}" if target.label else ""
        if avail is None:
            print(f"warning: {res} quota{on} unknown - {note}; pushing without a budget check")
        elif avail < hours and not force:
            raise SystemExit(f"refusing to push: run is capped at {hours:.2f}h but only {avail:.2f}h of {res} quota "
                             f"is plannable{on} before {q.get('refresh_at')}"
                             + (f" (a cached quota: {note})" if note else "")
                             + ". Lower --hours, wait for the reset, check the reservations (`kgkit gpu quota`), "
                             "or pass --force.")
        else:
            if note:
                print(f"warning: {res} budget checked against a cached quota, not a live one: {note}")
            print(f"{res} budget: run capped at {hours:.2f}h; {avail:.2f}h plannable -> "
                  f"{avail - hours:.2f}h left in the worst case")
    prev = latest_run(root, tm["kernel"])
    if prev.get("stopped_by") == "cap" and hours <= float(prev.get("hours") or 0):
        print(f"warning: the last run of {tm['kernel']}" + (f" (v{prev['version']})" if prev.get("version") else "")
              + f" was stopped by its {float(prev['hours']):g}h cap and this push caps at {hours:g}h: unless the "
              "script got faster, it stops at the same point again. Raise --hours, or have the kernel save its "
              "results earlier.")
    nostop = stop_rule_warning(kdir, hours, res)
    if nostop:
        print(f"warning: {nostop}")
    if not (kdir / "kg-train.json").is_file():  # gpu build kernels report through the runner
        _add_monitor(kdir, acc)
    args = ["kernels", "push", "-p", str(kdir), "-t", str(int(hours * 3600))]
    if acc != "none":
        args += ["--accelerator", acc]
    undo = retarget(kdir, tm["kernel"], copy_private_datasets(root, kdir, target))
    r = run_kaggle(args, timeout=900, **_env_kw(target.env))
    out = (r.stdout or "") + (r.stderr or "")
    print(out.strip())
    m = re.search(r"version\s+(\d+)\s+successfully pushed", out, re.IGNORECASE)
    ok = r.returncode == 0 and m is not None
    if not ok:
        undo()
        hint = push_failure_hint(out, acc, kdir)
        raise SystemExit("kernel push failed (see output above); nothing was started." + (f" {hint}" if hint else ""))
    rec = {"kernel": tm["kernel"], "version": int(m.group(1)), "name": tm["name"],
           "jobs": tm.get("jobs") or [tm["name"]], "accelerator": acc, "resource": res, "hours": hours,
           "folds": tm.get("folds"), "cmd": tm.get("cmd"), "build_id": tm.get("build_id"), "prune": tm.get("prune"),
           "resume_from": tm.get("resume_from"), "pushed_at": _iso(_now()), "status": "pushed",
           "dir": _rel_dir(root, kdir)}
    print(cap_note(hours, res, bool(tm.get("cmd"))))
    dropped = [s for v in dropped_sources(out).values() for s in v]
    if dropped:
        rec["dropped_sources"] = dropped
        print(f"WARNING: {dropped_sources_warning(out)}")
    record_push(root, rec)
    return rec


def kernel_status(kernel: str) -> tuple[str, str]:
    if is_local(kernel):  # a run on this machine (`gpu push --backend local`): its process and its report
        s = LR.status(latest_run(_root(None), kernel))
        return s, f"{kernel}: {s} (local run)"
    env, why = owner_access(kernel)
    if why:
        return "unknown", why
    r = run_kaggle(["kernels", "status", kernel], timeout=120, **_env_kw(env))
    text = (r.stdout or "") + (r.stderr or "")
    return (normalize_status(text) if r.returncode == 0 else "unknown"), text.strip()


def session_output(kernel: str, timeout: float = OUTPUT_TIMEOUT) -> tuple[list[str] | None, bool, str, str | None]:
    """(file names, more files than listed, log text, None) of the last session of ``kernel``, without downloading
    anything (`kgkit.kaggle_outputs`, in a child process); (None, False, '', why) when Kaggle could not be asked.
    Never raises."""
    env, why = owner_access(kernel)
    if why:
        return None, False, "", why
    try:
        r = subprocess.run([kaggle_python() or sys.executable, "-m", "kgkit.kaggle_outputs"],
                           input=json.dumps({"kernel": kernel, "max_pages": 5}), capture_output=True,
                           encoding="utf-8", errors="replace", timeout=timeout, cwd=str(KGKIT_DIR.parent),
                           env=env or safety.kaggle_env())
    except subprocess.TimeoutExpired:
        return None, False, "", "the request to Kaggle timed out"
    except OSError as e:
        return None, False, "", f"the request to Kaggle did not start: {e}"
    try:
        res = json.loads((r.stdout or "").strip().splitlines()[-1])
        error, files = res.get("error"), [str(f) for f in res.get("files") or []]
        more, log = bool(res.get("more")), str(res.get("log") or "")
    except (ValueError, IndexError, TypeError, AttributeError):
        tail = (r.stderr or r.stdout or "").strip().splitlines()
        return None, False, "", ("the request to Kaggle failed" + (f": {safety.clean(tail[-1])[:300]}" if tail
                                                                    else f" (exit {r.returncode})"))
    if error:
        return None, False, "", safety.clean(str(error))[:300]
    return files, more, log, None


def live_curve_lines(root: str | Path, kernel: str, log_text: str | None = None) -> list[str]:
    """The training curves a running kernel's log shows so far (`kgkit.curves.from_log`), one line per fold; [] when
    the log has none or cannot be read. A local run reads its session.log, a remote one `kaggle kernels logs`."""
    from . import curves as C

    if log_text is None:
        if is_local(kernel):
            run = latest_run(_root(root), kernel)
            try:
                log_text = (Path(run.get("dir") or "") / "session.log").read_text(encoding="utf-8", errors="replace")
            except OSError:
                return []
        else:
            try:
                log_text = kaggle_for_kernel(kernel, ["kernels", "logs", kernel], timeout=120).stdout or ""
            except (OSError, subprocess.SubprocessError):
                return []
    try:
        entries = log_entries(log_text)  # `kaggle kernels logs` prints a JSON list of entries; session.log is text
        if entries:
            log_text = "".join(str(e.get("data") or "") for e in entries)
        return C.live_lines(C.from_log(log_text))
    except Exception:  # noqa: BLE001  - a curve that does not read never stops a wait or a status
        return []


def wait(root: str | Path | None, kernel: str, interval: float = 60, max_hours: float = SESSION_LIMIT_H + 1) -> str:
    """Poll ``kernel`` until its run ends. A pending push is waited for first: until Kaggle runs it, the status
    Kaggle reports is an earlier version's."""
    root = _root(root)
    t_end = time.time() + max_hours * 3600
    last = None
    seen_running = None  # when a poll last found it running: it ran at least until then
    warned = False
    machine = {"first": None, "last": None, "known": False}  # the bad-machine check (#113)
    curve_state: dict = {}
    while True:
        pend = next((r for r in runs(root) if r.get("kernel") == kernel and r.get("status") == PENDING), None)
        if pend is not None and confirm_pending(root, [kernel]):
            pend = None
        if pend is not None:
            s, text = PENDING, ""
        else:
            try:
                s, text = kernel_status(kernel)
            except (OSError, subprocess.SubprocessError) as e:
                s, text = "unknown", str(e)
        if s != last:
            print(f"{_iso(_now())} {kernel}: {s}" + (" (waiting for its push from a background command to reach "
                                                     "Kaggle)" if pend is not None else ""), flush=True)
            note_status(root, kernel, s)
            last = s
        if s == "running":
            seen_running = _now()
            _check_curves(root, kernel, curve_state, _check_machine(root, kernel, machine))
        if s == "queued" and not warned:
            run = latest_run(root, kernel)
            mins = queued_minutes(run)
            if run_resource(run) == "GPU" and mins is not None and mins > GPU_QUEUE_WARN_MIN:
                print(queue_advice(root, kernel, mins), flush=True)
                warned = True
        if pend is not None and _stale(pend, _now()):
            print(f"no version of {kernel} has run on Kaggle since its push from a background command at "
                  f"{pend.get('pushed_at')}: that push most likely failed (read that command's output). "
                  f"`kgkit gpu release {kernel}` drops its reservation.")
            return s
        if s in FINISHED:
            if s != "complete":
                started = _parse_time(latest_run(root, kernel).get("started_at"))
                watched = (seen_running - started).total_seconds() if seen_running and started else None
                report_stop(root, kernel, s, text, watched)
            return s
        if time.time() > t_end:
            print("stopped waiting (max time reached); the kernel may still be running")
            return s
        time.sleep(max(30.0, interval))


def collect(root: str | Path | None, kernel: str, from_dir: str | Path | None = None, weights: bool = False,
            version: int | None = None) -> dict:
    """Bring the output of ``kernel`` back and account the hours its session used. A kernel that `gpu build` made
    reports through its runner (kg_run.json): its experiments go into the ledger and its artifacts into the project.
    For any other kernel the outcome is Kaggle's status and its files go to ``kernel_output_dir``
    (`_collect_without_report`). ``from_dir``: an output folder downloaded already. A kernel still queued or running
    is not collected."""
    root = _root(root)
    confirm_pending(root, [kernel])  # a push from a background command that Kaggle ran is the run collected here
    kslug = kernel.split("/")[-1]
    kstatus = None  # what Kaggle reports for the kernel; `status` below is the runner's account of its jobs
    if from_dir is None and is_local(kernel):  # its output is on this machine already
        lrun = latest_run(root, kernel)
        kstatus = LR.status(lrun)
        if kstatus in ("running", "unknown"):
            raise SystemExit(f"{kernel} is {kstatus}" + (f": `kgkit gpu wait {kernel} --collect` collects "
                                                         "when it ends." if kstatus == "running" else
                                                         " (no local run of it in the run log)"))
        from_dir = lrun["out"]
    if from_dir is None:
        kstatus = _status_of(kernel)
        if kstatus in ("queued", "running"):
            raise SystemExit(f"{kernel} is still {kstatus}: what it has output so far is an earlier version's, or "
                             f"partial. `kgkit gpu wait {kernel} --collect` collects when it ends.")
        out = root / S.STATE_DIR / "remote" / kslug
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        args = ["kernels", "output", kernel, "-p", str(out), "-o", "-q", "--page-size", "200"]
        if not weights:
            args += ["--file-pattern", r"^(?!.*" + WEIGHT_RE + ")"]
        r = kaggle_for_kernel(kernel, args, timeout=3600)
        if r.returncode != 0:
            raise SystemExit(f"kaggle kernels output failed:\n{r.stdout}{r.stderr}")
    else:
        out = Path(from_dir)
    # bench records the session saved (`--bench`, `kgkit bench`): into the local history, with their speed-ups
    bench_lines = B.merge(out / "reports" / "bench.jsonl", B.bench_path(root))
    if bench_lines:
        print("\n".join(bench_lines))
    rp = out / "kg_run.json"
    if not rp.is_file():
        return _collect_without_report(root, kernel, out, kstatus, from_dir is None, weights)
    report = json.loads(rp.read_text(encoding="utf-8"))
    jobs = report.get("jobs", [])
    for j in jobs:
        if (out / "artifacts" / j["name"]).is_dir():
            _merge_tree(out / "artifacts" / j["name"], root / "artifacts" / j["name"])
    # older still-open entries of this kernel ended before this output
    note_status(root, kernel, kstatus if kstatus in FINISHED else "complete")
    # a push still pending is not on Kaggle yet: this output is an earlier version's
    run = latest_run(root, kernel)
    version = version or run.get("version")
    imported = import_ledger(root, out, report, kernel, version)
    gpu_h = round(report.get("elapsed_s", 0) / 3600, 3)
    res = report_resource(report)
    used_key = hours_key(res)
    by_name = {r["name"]: r for r in imported}
    status = ("complete" if jobs and all(j["complete"] for j in jobs)
              else "partial" if any(j["folds_done"] for j in jobs) else "failed")
    fold_scores = {j["name"]: {k: s.get("best") for k, s in j["fold_status"].items() if s.get("best") is not None}
                   for j in jobs}
    fields = dict(status="collected" if status == "complete" else status, **{used_key: gpu_h},
                  collected_at=_iso(_now()), fold_scores=fold_scores,
                  folds_done={j["name"]: j["folds_done"] for j in jobs},
                  exp_ids=[r["id"] for r in imported] or run.get("exp_ids"),
                  cv=imported[0]["cv"] if len(imported) == 1 else run.get("cv"),
                  gpu_util=report.get("gpu_util"), deadline_hit=report.get("deadline_hit"))
    if run:
        update_run(root, kernel, run.get("version"), **fields)
    else:
        log_run(root, {"kernel": kernel, "version": version, "name": jobs[0]["name"] if jobs else kslug,
                       "jobs": [j["name"] for j in jobs], "accelerator": report.get("accelerator"),
                       "resource": res, "hours": report.get("budget_h"), **fields})
    lines = [f"collected {kernel}: {status}, {gpu_h:.2f} {res if res != 'CPU' else 'CPU'}-hours (session wall time)"]
    prune = run.get("prune") or {}
    for j in jobs:
        state = "complete" if j["complete"] else f"folds done {j['folds_done']}, incomplete {j['folds_incomplete']}"
        lines.append(f"- {j['name']}: {state}")
        rec = by_name.get(j["name"])
        if rec is not None:
            lines.append(f"    ledger {rec['id']} CV {rec['cv']:.5f}"
                         + (f" +/- {E.fmt_se(rec['cv_std'])}" if rec.get("cv_std") is not None else "")
                         + (f", submission {rec['submission']}" if rec.get("submission") else ""))
            continue
        for k, v in sorted(fold_scores[j["name"]].items()):
            bid, base, std = _baseline_fold_score(root, prune.get("baseline"), int(k))
            extra = ""
            if base is not None:
                sd = f", baseline fold std {E.fmt_se(std)}" if std is not None else ""
                extra = f" vs {bid} fold {k} {base:.5f} (delta {E.fmt_gain(v - base)}{sd})"
            lines.append(f"    fold {k}: best {v:.5f} [{j['fold_status'][k].get('status')}]{extra}")
        for k, txt in (j.get("errors") or {}).items():
            lines.append(f"    fold {k} FAILED - last lines:\n" + "\n".join("      " + l for l in txt.splitlines()[-15:]))
    for d in diagnose(report):
        lines.append(f"  * {d}")
    summary = "\n".join(lines)
    print(summary)
    return {"report": report, "imported": imported, "status": status, "summary": summary}


def accounts_file() -> Path:
    """The Kaggle pane's account registry (``/kaggle-monitor``): alias -> username and token file
    (``KGKIT_ACCOUNTS_FILE`` overrides it)."""
    return Path(os.environ.get("KGKIT_ACCOUNTS_FILE") or Path.home() / ".kaggle" / "kg_accounts.json")
