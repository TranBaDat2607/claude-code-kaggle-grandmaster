"""kgkit.lessons: the brief shows the rule of each recent lesson of the same kind of competition, not the file."""

import json
import os
import subprocess
import sys

from kgkit import lessons as L
from kgkit import state as S

TEXT = """# Lessons

## rsna-knee - Knee Abnormality (private 0.943, bronze) [cv]
1. Spend first on better labels. Compare label sources on the gold set before training more.
2. A small gold set is a gate for large effects.

## playground-s6e10 - Airline Satisfaction (private 0.962) [tabular]
1. Set goals on honest CV, never on public rank. A "public top N" goal turned 6 of 14 days into tilting.
2. On synthetic data, public was anti-correlated with private (Spearman -0.59, n=26). Pick finals by nested CV.
- calibration: 1 of 2 keeps beat their parent on private

## old-comp (2025)
- Freeze the folds on day one. We changed them twice and lost the comparisons.
"""


def test_sections_read_tags_items_and_skip_the_calibration_note():
    secs = L.sections(TEXT)
    assert [s["tags"] for s in secs] == [{"cv"}, {"tabular"}, set()]
    assert secs[0]["title"] == "rsna-knee - Knee Abnormality (private 0.943, bronze)"
    assert len(secs[1]["items"]) == 2 and not any("calibration" in i for i in secs[1]["items"])
    assert L.short_title(secs[0]["title"]) == "rsna-knee" and L.short_title("old-comp (2025)") == "old-comp"


def test_rule_is_the_first_sentence_cut_to_a_headline():
    assert L.rule("Set goals on honest CV, never on public rank. A goal turned 6 of 14 days.") == (
        "Set goals on honest CV, never on public rank.")
    assert L.rule("Spearman -0.59 (n=26). Pick finals by nested CV.") == "Spearman -0.59 (n=26)."
    assert L.rule("Use 0.5 thresholds. Then tune.") == "Use 0.5 thresholds."
    assert len(L.rule("word " * 80)) <= 120


def test_brief_shows_same_task_and_untagged_lessons_latest_first():
    out = L.brief(TEXT, "tabular")
    lines = out.splitlines()
    assert lines[0].startswith("Lessons from your past competitions (tabular and untagged")
    assert "2 from other kinds of competition" in lines[0] and "~/.kaggle-gm/lessons.md" in lines[0]
    assert lines[1] == "- old-comp: Freeze the folds on day one."
    assert lines[2] == "- playground-s6e10: Set goals on honest CV, never on public rank."
    assert "rsna" not in out and "tilting" not in out
    assert "rsna-knee: Spend first on better labels." in L.brief(TEXT, "cv")
    assert "playground" not in L.brief(TEXT, "cv")


def test_brief_caps_lessons_per_competition_and_in_all():
    text = "".join(f"## comp{c} [nlp]\n" + "".join(f"{k}. Rule {c}.{k} holds. Evidence.\n" for k in range(1, 6))
                   for c in range(5))
    lines = L.brief(text, "nlp").splitlines()[1:]
    assert len(lines) == L.MAX_LESSONS
    assert [ln.split(":")[0] for ln in lines] == ["- comp4"] * 3 + ["- comp3"] * 3
    assert lines[0] == "- comp4: Rule 4.1 holds."


def test_brief_without_lessons_of_this_kind_only_counts_them():
    assert L.brief(TEXT.split("## old-comp")[0], "audio") == (
        "Lessons from past competitions: 4 from other kinds of competition in ~/.kaggle-gm/lessons.md.")
    assert L.brief("", "nlp") == "" and L.brief("# Lessons\n", "nlp") == ""
    assert L.brief(TEXT, None).startswith("Lessons from your past competitions (latest")


def test_session_brief_shows_lessons_of_the_workspace_task(plugin_root, tmp_path):
    home = tmp_path / "home"
    (home / ".kaggle-gm").mkdir(parents=True)
    (home / ".kaggle-gm" / "lessons.md").write_text(TEXT, encoding="utf-8")
    ws = tmp_path / "ws"
    ws.mkdir()
    S.CompetitionState(slug="demo", metric="auc", deadline="2099-01-01", task="cv").save(ws)
    env = dict(os.environ, HOME=str(home), USERPROFILE=str(home))
    r = subprocess.run([sys.executable, str(plugin_root / "hooks" / "session_start.py")],
                       input=json.dumps({"hook_event_name": "SessionStart", "cwd": str(ws)}),
                       capture_output=True, text=True, timeout=60, env=env)
    assert r.returncode == 0, r.stderr
    ctx = json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"]
    assert "- rsna-knee: Spend first on better labels." in ctx and "Airline" not in ctx and "tilting" not in ctx
