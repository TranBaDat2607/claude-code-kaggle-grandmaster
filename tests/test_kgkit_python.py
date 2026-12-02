"""`kgkit python ...` (#176): ad-hoc Python with kgkit importable, in whatever environment is active.

kgkit is not installed in any environment: it is a folder of the plugin (or a vendored copy), and only kgkit's own
process had it on PYTHONPATH. `kgkit python` runs the interpreter bin/kgkit picked with the same arguments and
kgkit's folder in front of the user's own PYTHONPATH, which bin/kgkit no longer overwrites for kgkit's children.
"""

import os
import shutil
import subprocess
import sys

import pytest

SH = shutil.which("sh")


def _env(**extra) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "KGKIT_ORIG_PYTHONPATH")}
    env["KGKIT_PYTHON"] = sys.executable  # the interpreter running the tests: it has numpy and pandas
    env.update(extra)
    return env


def _kgkit(plugin_root, *args, cwd, env=None, input=None):
    if SH is None:
        pytest.skip("needs sh")
    return subprocess.run([SH, str(plugin_root / "bin" / "kgkit"), *args], cwd=cwd, capture_output=True, text=True,
                          timeout=120, env=env or _env(), input=input)


def test_it_imports_the_plugins_kgkit_from_anywhere(plugin_root, tmp_path):
    r = _kgkit(plugin_root, "python", "-c", "import kgkit, os; print(os.path.realpath(kgkit.__file__))", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == os.path.realpath(plugin_root / "kgkit" / "__init__.py")


def test_it_reads_code_from_stdin(plugin_root, tmp_path):
    r = _kgkit(plugin_root, "python", "-", cwd=tmp_path, input="from kgkit import metrics\nprint('ok', 2 + 3)\n")
    assert r.returncode == 0 and r.stdout.strip() == "ok 5", r.stderr


def test_it_runs_a_script_with_its_arguments_and_passes_the_exit_code_back(plugin_root, tmp_path):
    script = tmp_path / "check.py"
    script.write_text("import sys\nimport kgkit\nprint(sys.argv[1:])\nraise SystemExit(3)\n", encoding="utf-8")
    r = _kgkit(plugin_root, "python", "check.py", "--a", "b c", cwd=tmp_path)
    assert r.returncode == 3, r.stderr
    assert r.stdout.strip() == "['--a', 'b c']"


def test_the_users_pythonpath_is_kept_behind_kgkits(plugin_root, tmp_path):
    lib = tmp_path / "mylib"
    lib.mkdir()
    (lib / "mymod.py").write_text("X = 7\n", encoding="utf-8")
    code = "import os, mymod, kgkit; print(mymod.X); print(os.environ['PYTHONPATH']); " \
           "print(os.environ.get('KGKIT_ORIG_PYTHONPATH'))"
    r = _kgkit(plugin_root, "python", "-c", code, cwd=tmp_path, env=_env(PYTHONPATH=str(lib)))
    assert r.returncode == 0, r.stderr
    x, path, orig = r.stdout.strip().splitlines()
    assert x == "7" and orig == "None"
    parts = path.split(os.pathsep)
    assert os.path.realpath(parts[0]) == os.path.realpath(plugin_root) and str(lib) in parts[1:]


def test_kgkits_own_commands_hand_the_users_pythonpath_to_their_children(plugin_root, tmp_path):
    """bin/kgkit used to overwrite PYTHONPATH: a training script a kgkit command started lost the user's paths. (A real
    folder: Git Bash turns a made-up /x/y into X:/y on its way to a Windows Python.)"""
    lib = tmp_path / "lib"
    lib.mkdir()
    r = _kgkit(plugin_root, "python", "-c", "import os, subprocess, sys; "
               "print(subprocess.run([sys.executable, '-c', 'import os; print(os.environ[\"PYTHONPATH\"])'], "
               "capture_output=True, text=True).stdout.strip())", cwd=tmp_path, env=_env(PYTHONPATH=str(lib)))
    assert r.returncode == 0, r.stderr
    parts = [os.path.normcase(os.path.realpath(p)) for p in r.stdout.strip().split(os.pathsep)]
    assert os.path.normcase(os.path.realpath(lib)) in parts


def test_a_vendored_copy_runs_its_own_kgkit(plugin_root, tmp_path):
    shutil.copytree(plugin_root / "kgkit", tmp_path / "src" / "kgkit",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    work = tmp_path / "work"
    work.mkdir()
    r = subprocess.run([sys.executable, "-m", "kgkit", "python", "-c",
                        "import kgkit, os; print(os.path.realpath(kgkit.__file__))"], cwd=work, capture_output=True,
                       text=True, timeout=120, env=_env(PYTHONPATH=str(tmp_path / "src")))
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == os.path.realpath(tmp_path / "src" / "kgkit" / "__init__.py")


def test_help_lists_it(plugin_root, tmp_path):
    r = _kgkit(plugin_root, "--help", cwd=tmp_path)
    assert r.returncode == 0 and "python" in r.stdout


def test_cli_main_runs_it_too(plugin_root, tmp_path):
    """cli.main(["python", ...]) (what `python -m kgkit.cli` would do) reaches the same runner."""
    r = subprocess.run([sys.executable, "-c", "import sys; from kgkit.cli import main; "
                        "main(['python', '-c', 'import kgkit; raise SystemExit(4)'])"], cwd=tmp_path,
                       capture_output=True, text=True, timeout=120, env=_env(PYTHONPATH=str(plugin_root)))
    assert r.returncode == 4, r.stderr


def test_it_is_never_pre_approved():
    """It runs any code it is given: approving it would approve that code."""
    from kgkit import permissions as PM

    assert "python" in PM.NEVER
    assert not any(r.startswith("Bash(kgkit python") for r in PM.rules())
