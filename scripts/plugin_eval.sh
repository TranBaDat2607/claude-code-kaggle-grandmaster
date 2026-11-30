#!/usr/bin/env bash
# Runs `claude plugin eval` on this plugin with a sandbox kgkit can work in (Linux, macOS, WSL2):
#   scripts/plugin_eval.sh --tag shell --scaffold --allow-tools Bash --model haiku --judge-model sonnet --no-publish
# Every argument goes to `claude plugin eval .` run from plugins/kaggle-grandmaster. `--print-env` prints what it sets.
#
# The eval runs shell commands under Claude Code's OS sandbox, which on its own leaves kgkit unusable:
#   - it denies writes below /tmp, /var/tmp and /dev/shm, and a run made under $TMPDIR=/tmp gets a read-only
#     workspace (only the run's HOME and temp folder are allowed; its cwd and session folder fall under the deny):
#     the run's root goes to $KGKIT_EVAL_TMP (default ~/.cache/kgkit-eval-tmp) instead;
#   - it reads nothing in your home folder but the PATH directories, so a conda env or venv there shows only bin/
#     and its Python cannot start: the Python's whole install (prefix and base prefix) goes on PATH;
#   - it does not put the plugin's bin/ on PATH as Claude Code does: bin/ goes first, so `kgkit` works.
# The Python is KGKIT_PYTHON, else the first python / python3 on PATH; it needs numpy and pandas (kgkit's own).
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
PLUGIN="$REPO/plugins/kaggle-grandmaster"

PY="${KGKIT_PYTHON:-$(command -v python || command -v python3 || true)}"
if [ -z "$PY" ] || ! "$PY" -c 'import numpy, pandas' 2>/dev/null; then
  echo "plugin_eval.sh: need a Python with numpy and pandas (set KGKIT_PYTHON); got '${PY:-none}'" >&2
  exit 2
fi
PY="$("$PY" -c 'import sys; print(sys.executable)')"
ROOTS="$("$PY" -c 'import sys; print(":".join(dict.fromkeys([sys.prefix, sys.base_prefix])))')"

EVAL_TMP="${KGKIT_EVAL_TMP:-$HOME/.cache/kgkit-eval-tmp}"
case "$EVAL_TMP" in
  /tmp|/tmp/*|/var/tmp|/var/tmp/*|/dev/shm|/dev/shm/*)
    echo "plugin_eval.sh: KGKIT_EVAL_TMP=$EVAL_TMP is below a folder the sandbox denies writes to" >&2; exit 2 ;;
esac
export TMPDIR="$EVAL_TMP"
export PATH="$PLUGIN/bin:$(dirname "$PY"):$ROOTS:$PATH"
if [ "${1:-}" = "--print-env" ]; then
  printf 'TMPDIR=%s\nPATH=%s\nPYTHON=%s\n' "$TMPDIR" "$PATH" "$PY"
  exit 0
fi
mkdir -p "$EVAL_TMP"
cd "$PLUGIN"
exec claude plugin eval . "$@"
