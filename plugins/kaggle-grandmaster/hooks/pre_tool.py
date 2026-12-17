"""PreToolUse guard for Bash/PowerShell.

1. Blocks commands that would print Kaggle credentials: a file reader run on kaggle.json, ~/.kaggle/access_token
   or credentials.json; Python that loads one and prints anything but the username field; KAGGLE_KEY /
   KAGGLE_API_TOKEN; `kaggle auth print-access-token`; and Kaggle CLI calls with VERBOSE / VERBOSE_OUTPUT on
   for that call (the CLI then prints request headers, bearer token included). Text that only mentions the
   file (a heredoc saved with cat/tee, a commit message) passes; `kgkit whoami` gives the username.
2. Blocks a dataset or model upload whose folder holds credential-like files or links to files outside it.
3. Before each `kaggle competitions submit -f FILE` in the command: validates FILE against sample_submission
   (deny with reasons when invalid), and asks for confirmation when the same file was already submitted, when
   the command's submits would take today's local count past the daily limit, or when Kaggle reported fewer
   submissions left today for the team than the command makes. A heredoc that is only text (an issue body
   that cat saves, a commit message) is not read for submits.
4. Before each GPU or TPU `kaggle kernels push` in the command: asks for confirmation when the cached
   weekly quota of that accelerator (minus kernels still running) is exhausted or smaller than the -t cap.
5. Before each `kaggle kernels push` the command runs (not one quoted in a message): adds the hardware monitor
   (kgkit/kaggle_monitor_cell.py) to the kernel's .py or .ipynb unless the file mentions kgmon already (a block an
   earlier push added is brought up to date), so the /kaggle-monitor pane shows the session's CPU, RAM, disk and
   GPUs, and a session on a machine with fewer GPUs than its shape stops at once. Claude is told what changed
   (additionalContext).
7. Before a `git add`, `git commit` or `git push` (kgkit/repoguard.py): denies one that would send credentials (a
   credentials file, a token inside a file) or the competition's data (data/, input/, an exact copy of a competition
   file), and asks before one that would send other never-public files (outputs, weights, logs, kernel outputs,
   a submission file). A push is checked on every file version its commits send. The git hooks that `kgkit init`
   installs run the same checks for the user's own commits.
8. Before `kgkit kernels inputs <ref> --download`: asks, naming the notebook and the --max-gb limit, so the user
   agrees to the size before a public notebook's datasets, models and outputs (often many GB) are downloaded.
6. Blocks a command that names the sealed vault's folder (~/.kaggle-gm/vault/, kgkit.vault): its labels must never
   reach the agent. `kgkit vault check` reads them itself and names no path. (hooks/pre_file.py guards the file
   tools.)
9. Blocks a plain `python` (python3, py, ...) that imports kgkit, in -c code, a heredoc or the script file it runs
   (#176): kgkit is a folder of the plugin, not a package of any environment, so the command would fail (in a
   `$(...)`, silently). The reason gives the same command with `kgkit python`, which runs the same interpreter with
   kgkit importable. A command that sets PYTHONPATH, code that changes `sys.path`, or a vendored kgkit/ beside the
   code passes.
Relative paths (-p, -f) are read from where the command's own `cd` steps put the shell at that point.
Valid submissions produce no output, so the normal permission flow is unchanged.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

try:
    import _common as C
except Exception:  # pragma: no cover - fail open
    sys.exit(0)

CONTEXT: list[str] = []  # notes for Claude, sent with whatever this run outputs
EMITTED: list[bool] = []  # a hook prints one JSON object: set once it is out


def decide(**fields) -> None:
    """Emit the PreToolUse output (a decision, or none), with the notes gathered so far."""
    EMITTED.append(True)
    if CONTEXT:
        fields["additionalContext"] = "\n".join("kaggle-grandmaster: " + n for n in CONTEXT)
    C.emit("PreToolUse", **fields)


def add_monitors(payload: dict, cmd: str) -> None:
    try:
        import _kgmon
        CONTEXT.extend(_kgmon.add_monitors(payload, cmd))
    except Exception:  # a monitor must never stop a push
        pass

CRED_FILE = r"(?:kaggle\.json|\.kaggle[/\\](?:access_token(?:\.txt)?|credentials\.json))"
CRED_ENV = r"\$?(?:env:)?KAGGLE_(?:KEY|API_TOKEN)\b"
# A program name only counts where a command starts: prose that merely mentions the file (a commit
# message, an issue body) is not a read.
CMD_POS = r"(?:^|[;&|(`'\"\n{]|\$\()\s*(?:sudo\s+|command\s+)?"
READERS = (r"(?:cat|type|more|less|head|tail|bat|get-content|gc|nl|strings|xxd|od|hexdump|base64|jq|grep|egrep|"
           r"findstr|select-string|sed|awk|code|notepad|python\S*\s+-m\s+json\.tool)")
SECRET_READ = re.compile(
    rf"(?:{CMD_POS}{READERS}\b[^|;&\n]*{CRED_FILE})"
    rf"|(?:{CMD_POS}(?:echo|printf|printenv|print|write-output|write-host)\b[^|;&\n]*{CRED_ENV})"
    r"|(?:\benv\b\s*\|\s*(?:grep|findstr|select-string)\b[^|;&\n]*KAGGLE)",
    re.IGNORECASE | re.MULTILINE,
)
# Python that loads a credential file and prints: allowed only when it picks the username field alone.
CRED_REF = re.compile(rf"{CRED_FILE}|{CRED_ENV}", re.IGNORECASE)
PY_PRINT = re.compile(r"\b(?:print|pprint|sys\.stdout\.write|json\.dumps?)\s*\(", re.IGNORECASE)
USERNAME_ONLY = re.compile(r"""\[\s*['"]username['"]\s*\]|\.get\(\s*['"]username['"]""")
SECRET_FIELD = re.compile(r"""['"](?:key|token|access_token|api_token)['"]|\.read\(\)|KAGGLE_(?:KEY|API_TOKEN)""",
                          re.IGNORECASE)
HEREDOC = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_]\w*)\1")
TEXT_SINK = re.compile(r"^\s*(?:cat|tee)\b")


def strip_text_heredocs(cmd: str) -> str:
    """Drop the bodies of heredocs that `cat`/`tee` write to a file: they are text being saved (an issue
    body, notes), not commands. A heredoc fed to an interpreter is kept."""
    lines, out, i = cmd.split("\n"), [], 0
    while i < len(lines):
        line = lines[i]
        out.append(line)
        i += 1
        m = HEREDOC.search(line)
        if not m or not TEXT_SINK.match(line):
            continue
        redirect = ">" in line[:m.start()] or ">" in line[m.end():] or re.match(r"\s*tee\s+[^-\s<]", line)
        if not redirect or "|" in line[m.end():]:
            continue
        while i < len(lines) and lines[i].strip() != m.group(2):
            i += 1
    return "\n".join(out)


def python_prints_secret(cmd: str) -> bool:
    if not CRED_REF.search(cmd) or not PY_PRINT.search(cmd):
        return False
    return not (USERNAME_ONLY.search(cmd) and not SECRET_FIELD.search(cmd))
PRINT_TOKEN = re.compile(r"\bkaggle(?:\.exe)?\s+auth\s+print-access-token\b", re.IGNORECASE)
# kaggle 2.2.4 / kagglesdk: VERBOSE or VERBOSE_OUTPUT = 1|true|yes prints every request's headers unmasked.
# kgkit drops both from the environment of its own Kaggle CLI calls (kgkit.safety.kaggle_env), so only a
# direct `kaggle ...` call or the kaggle Python package is at risk.
VERBOSE_ON = re.compile(r"\bVERBOSE(?:_OUTPUT)?[\"']?\s*=\s*[\"']?(?:1|true|yes)\b", re.IGNORECASE)
# Set for the rest of the command (bash export, cmd set/setx, PowerShell $env:) rather than one program.
VERBOSE_EXPORT = re.compile(r"(?:^|\s)(?:export|set|setx)\s+[^;&|\n]*\bVERBOSE|\$env:VERBOSE", re.IGNORECASE)
KAGGLE_CALL = re.compile(r"\bkaggle(?:\.exe)?\s+[a-z]|\b(?:import|from)\s+kaggle", re.IGNORECASE)
SEGMENT_SPLIT = re.compile(r"&&|\|\||[;|\n]")


def verbose_kaggle_call(cmd: str) -> bool:
    """A Kaggle CLI call that runs with VERBOSE on: set inline on that program, or exported earlier."""
    exported = False
    for seg in SEGMENT_SPLIT.split(cmd):
        on = VERBOSE_ON.search(seg) is not None
        if on and VERBOSE_EXPORT.search(seg):
            exported = True
        if KAGGLE_CALL.search(seg) and (on or exported):
            return True
    return False


def secret_reason(cmd: str) -> str | None:
    text = strip_text_heredocs(cmd)
    if SECRET_READ.search(text) or python_prints_secret(text):
        return ("this command would print Kaggle API credentials. Never display or copy the key; check auth with "
                "`kaggle competitions list`, and get the username alone with `kgkit whoami`.")
    if PRINT_TOKEN.search(cmd):
        return "`kaggle auth print-access-token` prints a live access token. Never display it."
    if verbose_kaggle_call(cmd):
        return ("with VERBOSE / VERBOSE_OUTPUT on, the Kaggle CLI prints every request's headers, including the "
                "bearer token. Run it without them; read the error body instead (snippet in skill `kaggle-cli`).")
    return None


# An interpreter where a command starts (after VAR=x, env, nohup, time, or `uv run` / `conda run -n x` and the like).
PY_CALL = re.compile(r"(?:^|(?<=[;&|(\n]))[ \t]*(?:(?:[A-Za-z_]\w*=(?:'[^']*'|\"[^\"]*\"|\S*)|env|nohup|time|nice|exec|"
                     r"command)[ \t]+)*(?:(?:uv|poetry|pipenv|conda|mamba|micromamba|pixi)[ \t]+run[ \t]+"
                     r"(?:-[-\w]+(?:[ \t]+(?!python|py\b)[^\s-]\S*)?[ \t]+)*)?"
                     r"(?P<py>(?:[^\s;&|()'\"<>]*/)?(?:python[\d.]*|py)(?:\.exe)?)(?=[ \t]|$)",
                     re.IGNORECASE | re.MULTILINE)
KGKIT_IMPORT = re.compile(r"(?:^|[;\s])(?:from\s+kgkit(?:\.\w+)*\s+import\b|import\s+(?:[\w.]+\s*,\s*)*kgkit\b)",
                          re.MULTILINE)
PY_VALUE_OPTS = {"-W", "-X", "-Q"}  # interpreter options that take a value


def _python_source(payload: dict, text: str, m: re.Match) -> tuple[str, Path | None] | None:
    """(code, folder) of the interpreter call `m`: its -c code, heredoc body or script file, and the folder Python
    puts first on sys.path (the current one, or the script's). None for `-m`, piped input, or what cannot be read."""
    toks = C._tokens(text[m.end("py"):])
    script, i = None, 0
    while i < len(toks):
        t = toks[i]
        if t == "-c" or (t.startswith("-c") and not t.startswith("--")):
            code = toks[i + 1] if t == "-c" and i + 1 < len(toks) else t[2:]
            return code, C.path_at(payload, None, m.start("py"))
        if t.startswith("-m"):
            return None
        if t == "-" or t.startswith("<"):
            break  # the code comes on stdin
        if not t.startswith("-"):
            script = t
            break
        i += 2 if t in PY_VALUE_OPTS else 1
    if script is not None:
        path = C.path_at(payload, script, m.start("py"))
        try:
            if (path is None or path.suffix.lower() != ".py" or not path.is_file()
                    or path.stat().st_size > C.SCRIPT_MAX_BYTES):
                return None
            return path.read_text(encoding="utf-8", errors="replace"), path.parent
        except OSError:
            return None
    eol = text.find("\n", m.end("py"))
    doc = C.HEREDOC_RE.search(text, m.end("py"), eol) if eol >= 0 else None
    if doc is None:
        return None  # piped input, or no code
    end = re.compile(rf"^[ \t]*{re.escape(doc.group(2))}[ \t]*\r?$", re.MULTILINE).search(text, eol + 1)
    return text[eol + 1:end.start() if end else len(text)], C.path_at(payload, None, m.start("py"))


def plain_python_imports_kgkit(payload: dict, cmd: str) -> bool:
    """Deny a plain `python` call that imports kgkit, which cannot work (#176); True when it emitted a decision."""
    if "PYTHONPATH" in cmd:
        return False  # the command makes its own path: kgkit may well be on it
    text = C._text_heredocs_blanked(cmd)
    calls = []
    for m in PY_CALL.finditer(text):
        found = _python_source(payload, text, m)
        if found is None:
            continue
        code, folder = found
        if not KGKIT_IMPORT.search(code) or "sys.path" in code:
            continue
        if folder is None or (folder / "kgkit" / "__init__.py").is_file():
            continue  # the folder cannot be told, or a vendored copy there is what it imports
        calls.append(m)
    if not calls:
        return False
    fixed = cmd
    for m in reversed(calls):
        fixed = fixed[:m.start("py")] + "kgkit python" + fixed[m.end("py"):]
    head, heredoc = fixed.split("\n", 1)[0], False
    if "<<" in head:  # the body stays as it is: show the line that changes
        fixed, heredoc = head, True
    shown = fixed if len(fixed) <= 800 else fixed[:800] + " ..."
    decide(permissionDecision="deny",
           permissionDecisionReason="kaggle-grandmaster: plain `python` cannot import kgkit: it is a folder of the "
                                    "plugin, not a package of this environment, so this command would fail (inside "
                                    "`$(...)`, silently). Run the same thing with `kgkit python`, which runs the "
                                    "active environment's python (or KGKIT_PYTHON) with kgkit importable:\n" + shown
                                    + ("\n(the heredoc's body stays as it is)" if heredoc else ""))
    return True


def upload_guard(payload: dict, up: dict) -> bool:
    """Deny a dataset/model upload that would send credential files; True when it emitted a decision."""
    folder = C.path_at(payload, up.get("path"), up.get("at", 0))
    if folder is None or not folder.is_dir():
        return False
    found = C.SF.scan_upload(folder, recursive=str(up.get("dir_mode")).lower() in ("zip", "tar"),
                             ignore=up.get("ignore"))
    if not found:
        return False
    shown = [C.SF.clean(f) for f in found[:20]] + ([f"... and {len(found) - 20} more"] if len(found) > 20 else [])
    decide(permissionDecision="deny",
           permissionDecisionReason="kaggle-grandmaster: this upload would send credential-like files or links to "
                                    "files outside the folder (the Kaggle CLI uploads everything in it except "
                                    ".git, .cache and .huggingface):\n- " + "\n- ".join(shown) +
                                    "\nMove them out of the folder or add --ignore-patterns. If they really are "
                                    "meant to be published, the user can run the command themselves.")
    return True


INPUTS_RX = re.compile(r"\bkgkit\s+kernels\s+inputs\b([^;&|\n]*)")


def inputs_download_guard(cmd: str) -> bool:
    """Ask before `kgkit kernels inputs <ref> --download`; True when it emitted a decision."""
    for m in INPUTS_RX.finditer(strip_text_heredocs(cmd)):
        args = m.group(1).split()
        if "--download" not in args:
            continue
        gb = next((a.split("=", 1)[1] for a in args if a.startswith("--max-gb=")), None)
        if gb is None and "--max-gb" in args and args.index("--max-gb") + 1 < len(args):
            gb = args[args.index("--max-gb") + 1]
        ref = next((a for a in args if not a.startswith("-") and "/" in a), "a public notebook")
        limit = f"up to {gb} GB" if gb else "no --max-gb given, so kgkit will refuse"
        decide(permissionDecision="ask",
               permissionDecisionReason=f"kaggle-grandmaster: this downloads the inputs of {ref} (datasets, models, "
                                        f"notebook outputs) into data/ext/: {limit}. `kgkit kernels inputs {ref}` "
                                        "without --download lists each one's size. Download them?")
        return True
    return False


def _grind(root):
    """The /kg-grind loop in progress in this workspace, with the grants the user gave it; None without one, or for a
    grind started before kgkit kept them (#185)."""
    if root is None:
        return None
    try:
        from kgkit import grind as GR

        g = GR.load(root)
    except Exception:  # a hook never fails closed
        return None
    return g if g and g.get("grants") else None


def grind_push_ask(root, kernel: str, cap: float | None, res: str) -> str | None:
    """Why a push needs the user's yes while a grind is in progress: more hours than the grind was granted are left."""
    g = _grind(root)
    if g is None:
        return None
    from kgkit import grind as GR

    left = GR.gpu_hours_left(root, g)
    need = cap if cap is not None else C.G.session_limit(res)
    if left is None or need <= left + 1e-6:
        return None
    granted = float(g["grants"].get("gpu_hours") or 0)
    return (f"kaggle-grandmaster: the /kg-grind in progress was granted {granted:g}h of remote GPU; its runs have used "
            f"or reserved all but {left:.2f}h, and {kernel} may take {need:.2f}h. Push anyway? (`kgkit grind start "
            "--resume --gpu-hours <h>` records a larger grant)")


def gpu_push_guard(payload: dict, push: dict) -> bool:
    """Ask before a GPU/TPU kernel push when the cached weekly quota cannot cover it; True when it emitted a
    decision."""
    target = C.push_target(payload, push)
    root = C.workspace(payload)
    res = C.push_resource(push, target[1]) if target is not None else None
    if root is None or res is None:
        return False
    try:
        cap = float(push["timeout"]) / 3600 if push.get("timeout") else None
    except ValueError:
        cap = None
    kernel = target[1].get("id") or target[0].name
    grind_ask = grind_push_ask(root, kernel, cap, res)  # before the quota: it applies with no quota cached too
    if grind_ask:
        decide(permissionDecision="ask", permissionDecisionReason=grind_ask)
        return True
    q = C.G.cached_quota(root, res)
    if q is None:
        sys.stderr.write(f"kaggle-grandmaster: {res} quota unknown - run `kgkit gpu quota` before pushing.\n")
        return False
    avail = C.G.available_hours(root, q, res)
    since = len(C.G.unseen_spend(root, q, res))
    when = (f" (quota {C.G.quota_age(q)}" + (f", {since} run(s) logged since then counted" if since else "")
            + f", resets {q.get('refresh_at')})")
    if avail <= 0.05:
        decide(permissionDecision="ask",
               permissionDecisionReason=f"kaggle-grandmaster: the weekly Kaggle {res} quota looks exhausted: "
                                        f"{avail:.2f}h plannable after running kernels{when}. Push {kernel} anyway? "
                                        "(`kgkit gpu quota` re-checks runs that already finished)")
        return True
    if cap is not None and cap > avail:
        decide(permissionDecision="ask",
               permissionDecisionReason=f"kaggle-grandmaster: {kernel} is capped at {cap:.2f}h but only "
                                        f"{avail:.2f}h of {res} quota is plannable{when}. Push anyway?")
        return True
    if cap is None:
        sys.stderr.write(f"kaggle-grandmaster: {res} push without -t: a hung session can burn up to "
                         f"{C.G.session_limit(res):g}h of quota. Prefer `kgkit gpu push <dir> [--hours H]` "
                         "(quota check + cap + run log).\n")
    return False


def submit_checks(payload: dict, root, records: list[dict], sub: dict) -> tuple[list, list, list]:
    """(problems, notes, asks) for one parsed submit: its -f file against sample_submission and the log."""
    problems, notes, asks = [], [], []
    if sub.get("file") and not sub.get("kernel"):
        f = C.path_at(payload, sub["file"], sub.get("at", 0))
        if f is None:
            notes.append("the -f file was not checked: the hook cannot tell which folder it is in (a `cd` with a "
                         "variable, in a loop or in a pipe)")
        elif not f.is_file():
            problems.append(f"submission file not found: {f}")
        elif root is not None and (prev := C.previous_submission(root, f, records)):
            asks.append(f"this exact file was already submitted at {prev.get('time_utc')} "
                        f"(message {prev.get('message')!r}); Kaggle would score it the same and it uses a daily slot")
        if f is not None and f.is_file() and f.suffix.lower() == ".csv" and root is not None:
            sample = C.find_sample(root)
            if sample is not None:
                errs, warns = C.validate_csv(f, sample)
                problems += errs
                notes += warns
    if not sub.get("message"):
        notes.append("no -m message: include the ledger experiment id and CV, e.g. -m \"0012_lgbm-te | CV 0.8123\"")
    return problems, notes, asks


def account_asks(root, records: list[dict], subs: list[dict]) -> list[str]:
    """Asks for a submit from an account other than the one the competition's earlier submissions came from (a
    compute account outside the team, say), and for a notebook of another account than the submitting one."""
    me = C.G.active_user()
    if not me:
        return []
    asks = []
    before = sorted({str(r["account"]).lower() for r in records if r.get("account") and r.get("status") != "failed"})
    if root is not None and before and me not in before:
        st = C.S.load(root)
        slug = (st.slug if st else None) or next((s.get("competition") for s in subs if s.get("competition")), "it")
        asks.append(f"this submits as {me}, but the earlier submissions to {slug} came from {', '.join(before)}: "
                    "Kaggle counts a submission for the team of the account that makes it, and an account outside "
                    f"the team cannot submit for it. If {me} is not meant to submit here, switch accounts in the "
                    "Kaggle pane (/kaggle-monitor use <alias>) first")
    for sub in subs:
        owner = C.G.kernel_owner(sub.get("kernel"))
        if owner and owner != me:
            asks.append(f"the notebook {sub['kernel']} belongs to {owner}, not {me}, the account this submits as: "
                        "Kaggle scores a notebook of the submitting account's own (push it as that account, "
                        "`kgkit gpu push <dir> --account <alias>`, or switch accounts in the Kaggle pane)")
    return asks


def main() -> None:
    payload = C.read_input()
    cmd = C.command_of(payload)
    if not cmd:
        return

    reason = secret_reason(cmd)
    if reason:
        decide(permissionDecision="deny", permissionDecisionReason="kaggle-grandmaster: " + reason)
        return
    if C.V.names_vault(strip_text_heredocs(cmd)):
        decide(permissionDecision="deny", permissionDecisionReason="kaggle-grandmaster: " + C.V.DENY_REASON)
        return
    if plain_python_imports_kgkit(payload, cmd):
        return

    add_monitors(payload, cmd)
    try:
        checks(payload, cmd)
    finally:
        if CONTEXT and not EMITTED:
            decide()


def git_guard(payload: dict) -> bool:
    """Deny a `git add`, `git commit` or `git push` that would send credentials or the competition's data, ask before
    one that would send other never-public files (kgkit/repoguard.py). True when a decision was emitted."""
    calls = [g for g in C.parse_gits(payload) if g["sub"] in ("add", "commit", "push") and g["cwd"] is not None]
    by_top: dict = {}
    for g in calls:
        top = C.RG.toplevel(g["cwd"])
        if top is None:
            continue
        items, pushes = by_top.setdefault(top, ({}, []))
        if g["sub"] == "add":
            new = C.RG.would_add(top, g["args"], cwd=g["cwd"])
        elif g["sub"] == "commit":
            new = C.RG.commit_items(top, g["args"], cwd=g["cwd"])
        else:
            new = C.RG.push_items(top, g["args"])
            pushes.append(True)
        for it in new:
            items.setdefault((it.path, it.oid), it)
    refused, asked, pushing = [], [], False
    for top, (items, pushes) in by_top.items():
        r, a = C.RG.check(top, list(items.values()))
        refused += r
        asked += a
        pushing = pushing or bool(pushes)
    if not (refused or asked):
        return False
    text = C.RG.report(refused, asked, staged_files=not pushing)
    if refused:
        decide(permissionDecision="deny", permissionDecisionReason=text)
    else:
        decide(permissionDecision="ask", permissionDecisionReason=text + "\nSend them anyway?")
    return True


def checks(payload: dict, cmd: str) -> None:
    # One command can chain an upload, a push and a submit: check each until one emits a decision.
    if inputs_download_guard(cmd):
        return
    if git_guard(payload):
        return
    up = C.parse_upload(cmd)
    if up is not None and upload_guard(payload, up):
        return

    for push in C.parse_pushes(cmd):
        if gpu_push_guard(payload, push):
            return

    subs = C.parse_submits(cmd)
    from_script = not subs
    if from_script:
        subs = C.script_submits(payload, cmd)  # a wrapper script's submit: its arguments are inferred
    if not subs:
        return
    root = C.workspace(payload)
    records = C.submission_records(root) if root is not None else []
    problems, notes, asks = [], [], []
    # A script's submit gets only the daily budget check below: the script may change the file or message first.
    for n, sub in enumerate([] if from_script else subs, 1):
        tag = f"submit {n} ({C.submit_label(sub)}): " if len(subs) > 1 else ""
        for out, found in zip((problems, notes, asks), submit_checks(payload, root, records, sub)):
            out += [tag + x for x in found]

    if problems:
        decide(permissionDecision="deny",
               permissionDecisionReason="kaggle-grandmaster blocked an invalid submission (it would waste a daily slot):\n- "
                                        + "\n- ".join(problems + notes))
        return

    asks += account_asks(root, records, [] if from_script else subs)
    g = _grind(root)
    if g is not None and not g["grants"].get("submit"):
        asks.append("the /kg-grind in progress was not granted submissions (`kgkit grind start --resume --submit "
                    "yes` records it)")
    if root is not None:
        st = C.S.load(root)
        limit = st.daily_submissions if st else 5
        used = C.submissions_today(root, records)
        left = C.server_remaining_today(root, records)
        more = f" and this command submits {len(subs)} times" if len(subs) > 1 else ""
        if used + len(subs) > limit:
            asks.append(f"{used}/{limit} submissions already logged today (UTC){more}; submitting may fail or spend "
                        "tomorrow's planning budget")
        elif left is not None and left < len(subs):
            asks.append(f"after the last submit Kaggle reported {left} submission{'' if left == 1 else 's'} left "
                        f"today for the team{more} (teammates' and website submissions count too)")
    if asks:
        decide(permissionDecision="ask",
               permissionDecisionReason="kaggle-grandmaster: " + "; ".join(asks) + ". Submit anyway?")
        return
    # otherwise: no output → normal permission flow
    if notes:
        sys.stderr.write("kaggle-grandmaster: " + "; ".join(notes) + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        pass
    sys.exit(0)
