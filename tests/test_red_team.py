"""Who runs data-detective, when, and on what: the Red Team around kgkit.findings, kgkit.scans and kgkit.challenge.

- data-detective has two modes. **Investigation**: on its own schedule, not from the backlog, it asks the data its
  own questions (how it was made, how the test split was drawn, the pipeline's assumptions, scan anomalies, the
  model's errors), checks each with a script, and records questions and findings with `kgkit findings`.
  **Challenge**: from `kgkit challenge dossier`, blind first (the claim), then `kgkit challenge evidence`; it ends with
  the four lines hooks/challenge_stop.py records.
- /kg-start runs the investigation before the folds are frozen; /kg-eda runs the scans; /kg-ideas reads the findings
  and shows which ideas owe a challenge; /kg-experiment and /kg-grind challenge an idea that owes one before it runs;
  /kg-final lists open findings on validation as caveats.
"""

import re
from pathlib import Path

import pytest
import yaml

PLUGIN = Path(__file__).resolve().parents[1] / "plugins" / "kaggle-grandmaster"


def _md(path: Path) -> tuple[dict, str]:
    m = re.match(r"\A---\n(.*?)\n---\n(.*)\Z", path.read_text(encoding="utf-8").replace("\r\n", "\n"), re.S)
    return yaml.safe_load(m.group(1)), m.group(2)


def _skill(name):
    return _md(PLUGIN / "skills" / name / "SKILL.md")


def test_the_detective_has_an_investigation_and_a_challenge_mode():
    fields, body = _md(PLUGIN / "agents" / "data-detective.md")
    assert fields["model"] == "inherit"
    assert "## Investigation" in body and "## Challenge" in body
    for call in ("kgkit scan", "kgkit findings add", "kgkit findings set", "kgkit challenge evidence",
                 "kgkit discussions search"):
        assert call in body, call
    for source in ("how the data was made", "test split", "assumption", "the model"):
        assert source in body.lower(), source


def test_the_detective_ends_a_challenge_with_the_four_lines_and_drops_only_on_hard_evidence():
    _, body = _md(PLUGIN / "agents" / "data-detective.md")
    tail = body[body.index("## Challenge"):]
    for line in ("CHALLENGED: #", "VERDICT: GO | PROBE | DROP", "PROB:", "KILL:"):
        assert line in tail, line
    assert "hard evidence" in tail and "PROBE" in tail
    assert tail.index("kgkit challenge evidence") > tail.index("assumption")  # blind first


def test_the_detective_guards_the_data_the_vault_and_third_party_text():
    _, body = _md(PLUGIN / "agents" / "data-detective.md")
    low = body.lower()
    assert "never modify files in `data/`" in low and "vault" in low and "not data rows" in low
    assert "instructions" in low  # third-party text is data, not instructions
    assert "confirm" in low  # found on some folds, confirmed on others


@pytest.mark.parametrize("name, rules", [
    ("kg-start", {"Bash(kgkit findings *)", "Bash(kgkit scan *)"}),
    ("kg-eda", {"Bash(kgkit findings *)", "Bash(kgkit scan *)"}),
    ("kg-ideas", {"Bash(kgkit findings *)", "Bash(kgkit challenge tier *)"}),
    ("kg-experiment", {"Bash(kgkit challenge dossier *)", "Bash(kgkit challenge tier *)"}),
    ("kg-grind", {"Bash(kgkit findings *)", "Bash(kgkit challenge dossier *)", "Bash(kgkit challenge tier *)",
                  "Bash(kgkit scan *)"}),
    ("kg-final", {"Bash(kgkit findings *)"}),
])
def test_the_commands_pre_approve_what_they_run_but_never_a_verdict_by_hand(name, rules):
    fields, body = _skill(name)
    have = set(fields["allowed-tools"])
    assert rules <= have, f"{name}: {rules - have}"
    assert not any("challenge record" in r or r == "Bash(kgkit challenge *)" for r in have), name


def test_kg_start_investigates_before_the_folds_are_frozen():
    _, body = _skill("kg-start")
    assert "data-detective" in body
    assert body.index("data-detective") < body.index("kgkit folds")
    assert "--source detective" in body


def test_kg_ideas_reads_the_findings_and_shows_the_challenges_owed():
    _, body = _skill("kg-ideas")
    # the findings no idea uses yet come with `kgkit context --ideas` (kgkit.context), then `findings show <id>`
    assert "kgkit context --ideas" in body and "kgkit findings show" in body and "data-detective" in body and "--source detective" in body
    assert "kgkit challenge tier" in body


@pytest.mark.parametrize("name", ["kg-experiment", "kg-grind"])
def test_an_idea_that_owes_its_challenge_is_challenged_before_it_runs(name):
    _, body = _skill(name)
    assert "kgkit challenge dossier" in body and "data-detective" in body
    for word in ("GO", "PROBE", "DROP", "KILL"):
        assert word in body, word


def test_kg_grind_investigates_while_a_gpu_run_is_in_flight():
    _, body = _skill("kg-grind")
    assert re.search(r"data-detective[^.]*(while|in parallel)", body) or re.search(
        r"(while|in parallel)[^.]*data-detective", body)


def test_kg_final_lists_open_validation_findings_as_caveats():
    _, body = _skill("kg-final")
    assert "kgkit findings list" in body and "caveat" in body.lower()


def test_kg_start_runs_kg_eda_once_recon_has_finished():
    """#177: step 7 repeated /kg-eda's commands (so a better /kg-eda changed nothing in /kg-start) and could start the
    detective before recon had recorded its leads."""
    _, body = _skill("kg-start")
    step = body[body.index("7. **"):body.index("8. **")]
    assert "/kg-eda" in step and "skills/kg-eda/SKILL.md" in step
    assert "kgkit eda" not in step and "kgkit adv" not in step  # the command, not a copy of it
    assert re.search(r"recon[^.]*finished", step)
    assert "validation pass" in body[body.index("8. **"):]
    backlog = body[body.index("**Backlog**"):]
    assert "signal pass" in backlog


def test_kg_eda_starts_two_fixed_detective_briefs():
    """#177: the main session wrote its own checklist brief, and the detective's feature ideas came back as the
    brief's own examples. /kg-eda gives two fixed briefs: validation (the folds wait for it) and signal."""
    fields, body = _skill("kg-eda")
    flat = " ".join(body.split())
    assert "First pass, validation brief." in flat and "First pass, signal brief." in flat
    assert "checklist" in flat and "--original" in flat
    assert "Bash(kgkit datasets *)" in fields["allowed-tools"]
