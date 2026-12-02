"""`kgkit python ...`: run Python with kgkit importable, in whatever environment is active (#176).

kgkit is not installed in any environment: it is a folder of the plugin (or a copy `kgkit vendor` made), so a plain
`python -c "import kgkit"` fails. This runs the interpreter running kgkit (bin/kgkit's pick: KGKIT_PYTHON, else the
active environment's python) with the same arguments, kgkit's folder in front of the user's own PYTHONPATH.

bin/kgkit sets PYTHONPATH to the plugin for kgkit itself and passes the user's value in KGKIT_ORIG_PYTHONPATH;
``restore_user_path`` puts the two together again, so whatever kgkit starts (this command, a training script) keeps
the user's paths.

Standard library only: it runs before cli.py, which imports numpy and pandas.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ORIG = "KGKIT_ORIG_PYTHONPATH"
HOME = str(Path(__file__).resolve().parent.parent)  # the folder kgkit is imported from: the plugin or a vendored copy


def _same(a: str, b: str) -> bool:
    try:
        return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))
    except (OSError, ValueError):
        return a == b


def joined(user: str | None) -> str:
    """kgkit's folder, then the user's PYTHONPATH entries (without a second kgkit folder), in the platform's form."""
    rest = [p for p in (user or "").split(os.pathsep) if p and not _same(p, HOME)]
    return os.pathsep.join([HOME, *rest])


def restore_user_path(env=None) -> None:
    """Merge the user's PYTHONPATH that bin/kgkit set aside back behind kgkit's folder, for kgkit's children."""
    env = os.environ if env is None else env
    if ORIG in env:
        env["PYTHONPATH"] = joined(env.pop(ORIG))


def run(args: list[str]) -> int:
    """Run ``python <args>`` with kgkit importable; the exit code is the program's (POSIX: it replaces this process)."""
    restore_user_path()
    env = dict(os.environ, PYTHONPATH=joined(os.environ.get("PYTHONPATH")))
    cmd = [sys.executable, *args]
    if os.name != "nt":
        sys.stdout.flush()
        sys.stderr.flush()
        os.execve(sys.executable, cmd, env)
    try:
        return subprocess.call(cmd, env=env)
    except KeyboardInterrupt:
        return 130
