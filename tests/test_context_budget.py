"""What the plugin prints into Claude's context does not grow with the competition (docs/design: tracking at scale).

A workspace ends a competition with thousands of experiments and hundreds of findings and ideas. The session brief
loads into every session, and a skill's `!` lines run each time the skill loads, so each of them must stay under a
byte budget, and the same size at 10x the records: a surface that grows with them is the bug this test catches
(a list printed whole, a lessons file shown in full). Budgets only go down.
"""

import json
import os
import random
import re
import shlex
import subprocess
import sys

from kgkit import cli
from kgkit import state as S
from kgkit import textcap as TC

# Bytes of UTF-8. The brief here has no GPU quota, submissions or repo lines; those are bounded on their own.
BUDGETS = {
    "brief": 4_000,
    "status": 4_000,
    "backlog list": 6_000,
    "findings list": TC.LIST_BYTES + 400,  # the list, then its "more" and "not listed" lines
    "search": 2_200,  # kgkit.search.SEARCH_BYTES and its "more" line
    "context": 4_200,  # kgkit.context.BUDGET, every pack
    "context --now": 4_200,
    "context <idea>": 4_200,
    "journal": 4_200,  # kgkit.textcap.LIST_BYTES and its "more" line
}
GROWTH = 64  # bytes a surface may gain at 10x the records: wider counts and ids, nothing per record
SCALE = {"experiments": 500, "findings": 100, "ideas": 50, "lessons": 10}


def _workspace(root, k: int):
    """A workspace with k x SCALE records of every kind, each as long as real ones get."""
    S.CompetitionState(slug="demo", metric="auc", deadline="2099-01-01", task="tabular").save(root)
    d = root / S.STATE_DIR
    rnd = random.Random(0)
    n = {key: v * k for key, v in SCALE.items()}
    with open(d / "ledger.jsonl", "w", encoding="utf-8") as f:
        for i in range(1, n["experiments"] + 1):
            f.write(json.dumps({
                "id": f"{i:04d}_exp-{i}", "name": f"exp-{i}", "time": "2026-11-19T16:05:10", "metric": "auc",
                "cv": 0.7 + rnd.random() * 0.05, "cv_std": 0.01, "fold_scores": [0.7] * 5, "model": "lgbm",
                "params": {"lr": 0.05}, "tags": [], "parent": None if i == 1 else "0001_exp-1",
                "notes": "what changed and why, " * 8, "decision_note": "the paired difference was small, " * 6,
                "decision": "baseline" if i == 1 else ("keep", "discard", "inconclusive")[i % 3],
                "phase": f"phase {i * 20 // (n['experiments'] + 1)}", "decided_at": "2026-11-19T16:05:19",
                "decision_seq": i, "folds_hash": "abc"}) + "\n")
    ideas = [{"id": i, "idea": f"Idea {i}: a different encoding of the rare slice " * 2, "evidence": "e" * 300,
              "source": "eda", "gain": 2.0, "prob": 0.3, "cost": 1.0, "gpu_hours": 0.0,
              "status": ("todo", "done", "dropped")[i % 3], "first_experiment": "", "exp_ids": [],
              "result": "what the run showed " * 20, "screen_gain": None, "full_gain": None,
              "created": "2026-11-19T16:05:19"} for i in range(1, n["ideas"] + 1)]
    (d / "backlog.json").write_text(json.dumps(ideas), encoding="utf-8")
    with open(d / "findings.jsonl", "w", encoding="utf-8") as f:
        for i in range(1, n["findings"] + 1):
            f.write(json.dumps({
                "op": "add", "id": i, "kind": "finding", "status": ("open", "confirmed", "confirmed", "refuted")[i % 4],
                "text": f"Question {i} on how a slice behaves across the folds " * 3, "answer": "",
                "evidence": "AUC 0.61 vs 0.58 on 5 folds, " * 19, "script": "src/eda/x.py",
                "implication": ["ideas"], "lens": "scan", "idea": i if i % 2 else None, "by": "",
                "at": "2026-11-19T16:05:19"}) + "\n")
    home = root / "home"
    (home / ".kaggle-gm").mkdir(parents=True)
    (home / ".kaggle-gm" / "lessons.md").write_text("".join(
        f"## comp-{c} - Some Competition (private 0.9, rank 100/3,000) [tabular]\n"
        + "".join(f"{j}. Rule {c}.{j} holds on this kind of data. " + "Evidence and numbers. " * 12 + "\n"
                  for j in range(1, 6)) + "\n" for c in range(n["lessons"])), encoding="utf-8")
    return root, home


def _brief(plugin_root, root, home) -> str:
    env = dict(os.environ, HOME=str(home), USERPROFILE=str(home))
    r = subprocess.run([sys.executable, str(plugin_root / "hooks" / "session_start.py")],
                       input=json.dumps({"hook_event_name": "SessionStart", "cwd": str(root)}),
                       capture_output=True, text=True, timeout=120, env=env)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"]


# The kgkit commands the skills' `!` lines run, as this test runs them (status offline: no network in tests), and the
# ones skills and agents are told to run instead of reading files.
SKILL_COMMANDS = {
    "status": ["status", "--offline", "-n", "15"],
    "backlog list": ["backlog", "list", "--all"],
    "findings list": ["findings", "list"],
    "search": ["search", "slice", "folds", "encoding"],
    "context": ["context", "--ideas"],
    "context --now": ["context", "--now"],
    "context <idea>": ["context", "7"],
    "journal": ["journal"],
}


def test_each_surface_fits_its_budget_and_does_not_grow_with_the_records(plugin_root, tmp_path, monkeypatch,
                                                                         capsys):
    sizes = {}
    for k in (1, 10):
        root, home = _workspace(tmp_path / f"x{k}", k)
        sizes[k] = {"brief": len(_brief(plugin_root, root, home).encode("utf-8"))}
        monkeypatch.chdir(root)
        capsys.readouterr()
        for name, argv in SKILL_COMMANDS.items():
            cli.main(argv)
            sizes[k][name] = len(capsys.readouterr().out.encode("utf-8"))
    bad = [f"{s}: {sizes[10][s]} bytes at 10x the records, budget {BUDGETS[s]}" for s in BUDGETS
           if sizes[10][s] > BUDGETS[s]]
    bad += [f"{s} grows with the records: {sizes[1][s]} -> {sizes[10][s]} bytes" for s in BUDGETS
            if sizes[10][s] - sizes[1][s] > GROWTH]
    assert not bad, "\n".join(bad)


def _subcommand(cmd: str) -> str:
    words = [w for w in shlex.split(cmd.split("||")[0]) if not w.startswith("-")]
    assert words[0] == "kgkit", cmd
    return " ".join(words[1:3]) if len(words) > 2 and words[1] in ("backlog", "findings") else words[1]


def test_every_skill_command_run_at_load_is_measured(plugin_root):
    """A new `!` line in a skill runs each time the skill loads: name it in SKILL_COMMANDS so its size is held."""
    found = {_subcommand(cmd) for p in plugin_root.glob("skills/*/SKILL.md")
             for cmd in re.findall(r"^!`([^`]+)`", p.read_text(encoding="utf-8"), re.MULTILINE)}
    assert found and found <= set(SKILL_COMMANDS), (
        f"measure these in tests/test_context_budget.py: {found - set(SKILL_COMMANDS)}")
