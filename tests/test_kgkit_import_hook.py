"""#176: a plain `python` that imports kgkit is denied before it runs, with the `kgkit python` rewrite.

kgkit is a folder of the plugin, not a package of any environment, so such a command always fails: in the issue a
`$(python -c "import kgkit; ...")` came out empty, grep got no folder and read stdin forever. hooks/pre_tool.py
denies it (inline code, a heredoc, or a script file that imports kgkit) unless something makes kgkit importable: a
PYTHONPATH in the command, `sys.path` in the code, a vendored kgkit/ beside it. A script that still fails with "No
module named 'kgkit'" gets the same hint on PostToolUseFailure (hooks/post_tool.py).
"""

import json
from pathlib import Path

import pytest
from test_hooks import SH, bash, hook

pytestmark = pytest.mark.skipif(SH is None, reason="needs a POSIX sh")
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "hook_payloads"


def _denied(out) -> str:
    assert out is not None and out.get("permissionDecision") == "deny", out
    return out["permissionDecisionReason"]


@pytest.mark.parametrize("cmd, rewrite", [
    ('python -c "import kgkit; print(kgkit.__file__)"', 'kgkit python -c "import kgkit; print(kgkit.__file__)"'),
    ("python3 -c 'from kgkit import metrics as M'", "kgkit python -c 'from kgkit import metrics as M'"),
    ("py -c \"from kgkit.cv import split_indices\"", "kgkit python -c \"from kgkit.cv import split_indices\""),
    ("cd work && python3.11 -c 'import os, kgkit'", "cd work && kgkit python -c 'import os, kgkit'"),
    ("python - <<'EOF'\nimport pandas as pd\nfrom kgkit.cv import split_indices\nprint(1)\nEOF",
     "kgkit python - <<'EOF'"),
    ("python <<EOF\nimport kgkit\nEOF", "kgkit python <<EOF"),
    ('grep -rn "def assign_folds" $(python -c "import kgkit,os;print(os.path.dirname(kgkit.__file__))")',
     'grep -rn "def assign_folds" $(kgkit python -c "import kgkit,os;print(os.path.dirname(kgkit.__file__))")'),
])
def test_inline_code_importing_kgkit_is_denied_with_the_rewrite(plugin_root, tmp_path, cmd, rewrite):
    (tmp_path / "work").mkdir()
    reason = _denied(hook(plugin_root, "pre_tool.py", bash(cmd, tmp_path)))
    assert "kgkit python" in reason and rewrite in reason


def test_a_background_command_is_denied_too(plugin_root, tmp_path):
    p = bash('python -c "import kgkit"', tmp_path)
    p["tool_input"]["run_in_background"] = True
    _denied(hook(plugin_root, "pre_tool.py", p))


def test_a_script_file_that_imports_kgkit_is_denied(plugin_root, tmp_path):
    (tmp_path / "src" / "eda").mkdir(parents=True)
    (tmp_path / "src" / "eda" / "check.py").write_text("import pandas as pd\nfrom kgkit import scans\nprint(1)\n",
                                                       encoding="utf-8")
    reason = _denied(hook(plugin_root, "pre_tool.py", bash("python src/eda/check.py --top 5", tmp_path)))
    assert "kgkit python src/eda/check.py --top 5" in reason


@pytest.mark.parametrize("cmd", [
    'kgkit python -c "import kgkit"',
    'PYTHONPATH=/opt/kg python -c "import kgkit"',
    'export PYTHONPATH=/opt/kg; python -c "import kgkit"',
    'python -c "import sys; sys.path.insert(0, \'third_party\'); import kgkit"',
    'python -c "import numpy"',
    'python -m pytest tests -q',
    "cat > notes.md <<'EOF'\nUse python -c \"import kgkit\" never.\nEOF",
    'git commit -m "python -c \\"import kgkit\\" fails"',
    'echo "import kgkit"',
    "kgkit status",
])
def test_commands_that_can_import_it_or_only_mention_it_pass(plugin_root, tmp_path, cmd):
    assert hook(plugin_root, "pre_tool.py", bash(cmd, tmp_path)) is None


def test_a_vendored_copy_beside_the_code_passes(plugin_root, tmp_path):
    (tmp_path / "kgkit").mkdir()
    (tmp_path / "kgkit" / "__init__.py").write_text("", encoding="utf-8")
    assert hook(plugin_root, "pre_tool.py", bash('python -c "import kgkit"', tmp_path)) is None
    (tmp_path / "src" / "kgkit").mkdir(parents=True)
    (tmp_path / "src" / "kgkit" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "src" / "train.py").write_text("from kgkit import cv\n", encoding="utf-8")
    assert hook(plugin_root, "pre_tool.py", bash("python src/train.py", tmp_path)) is None


def test_a_script_that_sets_its_own_path_or_does_not_import_kgkit_passes(plugin_root, tmp_path):
    (tmp_path / "a.py").write_text("import sys\nsys.path.insert(0, 'third_party')\nfrom kgkit import cv\n",
                                   encoding="utf-8")
    (tmp_path / "b.py").write_text("# uses kgkit later\nimport numpy\n", encoding="utf-8")
    for cmd in ("python a.py", "python b.py", "python missing.py"):
        assert hook(plugin_root, "pre_tool.py", bash(cmd, tmp_path)) is None, cmd


def test_a_script_that_cannot_import_kgkit_gets_the_hint_after_it_fails(plugin_root, tmp_path):
    payload = json.loads((FIXTURES / "post_tool_use_failure_bash.json").read_text(encoding="utf-8"))
    payload["cwd"] = str(tmp_path)
    out = hook(plugin_root, "post_tool.py", payload)
    assert out["hookEventName"] == "PostToolUseFailure"
    assert "kgkit python" in out["additionalContext"]
    other = dict(payload, error="Exit code 1\nModuleNotFoundError: No module named 'lightgbm'")
    assert hook(plugin_root, "post_tool.py", other) is None


def test_hooks_json_sends_bash_failures_to_post_tool(plugin_root):
    hooks = json.loads((plugin_root / "hooks" / "hooks.json").read_text(encoding="utf-8"))["hooks"]
    entry = next(e for e in hooks["PostToolUseFailure"] if "Bash" in e["matcher"])
    assert any("post_tool.py" in h["command"] for h in entry["hooks"])
