"""plugin.json says which Claude Code the plugin needs and which network hosts it reaches."""

import json
import re

# What the plugin's code reaches: the Kaggle CLI/SDK and kgkit's own Kaggle calls, Kaggle's signed downloads
# (`kaggle_web.remote_size`), and GitHub's API (`kgkit update`, `kgkit audit` asking whether a repo is public).
REACHED = {"www.kaggle.com", "api.kaggle.com", "storage.googleapis.com", "api.github.com"}
# Named in printed advice or links, never opened by the plugin's code.
NAMED_ONLY = {"github.com", "docs.github.com", "download.pytorch.org"}
HOST_RE = re.compile(r"https?://([A-Za-z0-9.-]+)")


def _manifest(plugin_root):
    return json.loads((plugin_root / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))


def test_needs_the_claude_code_whose_mod_calls_it_makes(plugin_root):
    """The kaggle-monitor mod writes kg_accounts.json with `ifVersion` and keys bar toasts: Claude Code 2.1.333."""
    assert _manifest(plugin_root)["engines"] == {"claude-code": ">=2.1.333"}


def test_declares_the_hosts_it_reaches(plugin_root):
    assert set(_manifest(plugin_root)["network"]["hosts"]) == REACHED


def test_every_host_its_code_names_is_declared_or_only_named(plugin_root):
    files = [*plugin_root.joinpath("kgkit").glob("*.py"), *plugin_root.joinpath("hooks").rglob("*.py"),
             *(p for p in plugin_root.joinpath("hooks", "monitor").glob("*.ts*") if ".test." not in p.name),
             *plugin_root.joinpath("bin").iterdir()]
    named = {h for p in files for h in HOST_RE.findall(p.read_text(encoding="utf-8", errors="replace"))}
    assert named - REACHED - NAMED_ONLY == set(), "declare it under network.hosts, or list it in NAMED_ONLY"
