#!/bin/sh
# Launch a kaggle-grandmaster hook script with a working Python 3.
# - Tool hooks (pre/post) bail out before starting Python unless the command mentions kaggle,
#   and post_write.py unless the written file is a .py file or a CLAUDE.md,
#   so ordinary shell commands pay no measurable cost. A wrapper script that submits (`bash go.sh x.csv`) shows
#   neither in its command, so a payload that mentions a submit, or Kaggle's "N submissions remaining today" reply,
#   passes too. post_tool.py also starts for a command that writes a .log/.out file (to say logs go in work/);
#   pre_tool.py for a git add, commit or push (the repo guard: what would go to GitHub, kgkit/repoguard.py), and for
#   `kgkit kernels inputs ... --download` (asks before a public notebook's inputs are downloaded), and for code that
#   imports kgkit or a Python script (#176: a plain `python` cannot import kgkit; post_tool.py gives the same hint
#   when one failed with "No module named 'kgkit'"), and for a shell script it runs (`bash go.sh x.csv`, `./go.sh`:
#   a wrapper that submits, read by C.script_submits).
#   The payload's own paths (cwd, transcript_path, scratchpad_dir) name the workspace, often ~/kaggle/<slug>: a payload
#   that passes is checked again without them (one sed), so the command or its output must match (#195).
# - challenge_stop.py starts only for a payload naming data-detective (its challenge verdicts).
# - jobs_stop.py starts only for a payload listing a shell task (a subagent's background command may still run), and
#   post_tool.py also for a command that went on in the background (a subagent's is recorded for it, #176).
# - On Windows `python3` may be the Microsoft Store stub, so every candidate is test-run.
# - Hooks fail open: any problem here exits 0 and never blocks the user.
DIR="$(cd "$(dirname "$0")" && pwd)"
SCRIPT="$1"
INPUT="$(cat)"

tool_gate() {  # $1: payload text. Status 0 when the tool hook ($SCRIPT) has something to check in it
  case "$SCRIPT" in
    pre_tool.py)
      case "$1" in
        *kaggle*|*KAGGLE*|*Kaggle*|*submit*|*Submit*|*SUBMIT*|*"remaining today"*) ;;
        *git*add*|*git*commit*|*git*push*) ;;
        *kernels*inputs*--download*) ;;
        *kgkit*import*|*import*kgkit*|*python*.py*|*'py '*.py*) ;;
        *'.sh '*|*'.sh"'*|*'.sh;'*|*'.sh&'*|*'.sh|'*|*'.bash'*|*'.zsh'*) ;;
        *) return 1 ;;
      esac
      ;;
    post_tool.py)
      case "$1" in
        *kaggle*|*KAGGLE*|*Kaggle*|*submit*|*Submit*|*SUBMIT*|*"remaining today"*) ;;
        *'.log '*|*'.log"'*|*'.log;'*|*'.log&'*|*'.log|'*|*'.out '*|*'.out"'*|*'.out;'*|*'.out&'*|*'.out|'*) ;;
        *"No module named"*kgkit*) ;;
        *backgroundTaskId*|*"in background with ID"*|*"moved to the background"*) ;;
        *) return 1 ;;
      esac
      ;;
  esac
  return 0
}

case "$SCRIPT" in
  challenge_stop.py)
    # only data-detective's stop can carry a challenge verdict
    case "$INPUT" in
      *data-detective*) ;;
      *) exit 0 ;;
    esac
    ;;
  jobs_stop.py)
    case "$INPUT" in
      *shell*) ;;
      *) exit 0 ;;
    esac
    ;;
  pre_tool.py|post_tool.py)
    tool_gate "$INPUT" || exit 0
    # without the payload's paths; if sed is missing, the whole payload (the hook starts, as before)
    GATE="$(printf '%s' "$INPUT" \
      | sed -E 's/"(cwd|transcript_path|agent_transcript_path|scratchpad_dir)"[[:space:]]*:[[:space:]]*"([^\\"]|[\\].)*"//g')" \
      || GATE="$INPUT"
    tool_gate "$GATE" || exit 0
    ;;
  pre_file.py)
    # only a path in the sealed vault's folder is denied: anything else never starts Python
    case "$INPUT" in
      *kaggle-gm*|*KG_VAULT_HOME*) ;;
      *) [ -n "$KG_VAULT_HOME" ] || exit 0 ;;
    esac
    ;;
  post_write.py)
    # only a written Python file can be model code; a CLAUDE.md is checked for a growing journal
    case "$INPUT" in
      *'.py"'*|*'.PY"'*|*'CLAUDE.md"'*) ;;
      *) exit 0 ;;
    esac
    ;;
esac

for py in python3 python py; do
  if command -v "$py" >/dev/null 2>&1 && "$py" -c "import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)" >/dev/null 2>&1; then
    printf '%s' "$INPUT" | "$py" "$DIR/$SCRIPT"
    exit $?
  fi
done
exit 0
