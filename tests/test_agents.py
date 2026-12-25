"""#124: the plugin's agents get the skills they rely on, and a model chosen for their work.

A subagent inherits no skills from the conversation that starts it, and these agents have no Skill tool, so a
skill their instructions point to reached them only when it was preloaded (``skills:``, its full text injected at
startup) or read from its file. Reading and assembling agents run on Sonnet; agents that judge, write training
code or can let a leak through run on the session's model."""

import re
from pathlib import Path

import pytest
import yaml

PLUGIN = Path(__file__).resolve().parents[1] / "plugins" / "kaggle-grandmaster"
AGENTS = sorted((PLUGIN / "agents").glob("*.md"))
SKILLS = {p.parent.name for p in (PLUGIN / "skills").glob("*/SKILL.md")}

PRELOAD = {
    "competition-analyst": ["competition-recon", "competition-strategy"],
    "solution-researcher": ["competition-recon"],
    "data-detective": ["validation-strategy"],
    "validation-auditor": ["validation-strategy", "cv-lb-debugging"],
    "error-analyst": [],  # #192: its procedure is self-contained
    "feature-engineer": ["tabular-mastery"],
    "experiment-runner": [],  # #192: the judging rules of the playbook's §2 are in its prompt
    "ensemble-architect": ["ensembling"],
    "kernel-packager": ["code-competitions"],
}
MODEL = {  # sonnet: reading, summarising, assembling; inherit: judgement, training code, leak-sensitive work
    "competition-analyst": "sonnet", "solution-researcher": "sonnet", "kernel-packager": "sonnet",
    "validation-auditor": "inherit", "data-detective": "inherit", "error-analyst": "inherit", "ensemble-architect": "inherit",
    "experiment-runner": "inherit", "feature-engineer": "inherit",
}
# #190: a ceiling on every agent (at maxTurns Claude Code returns its output marked partial, and it can be resumed);
# effort: medium for the Sonnet agents that read, summarise or assemble, the session's effort for the others
LIMITS = {
    "competition-analyst": (60, "medium"), "solution-researcher": (60, "medium"), "kernel-packager": (80, "medium"),
    "validation-auditor": (40, None), "data-detective": (80, None), "error-analyst": (50, None),
    "ensemble-architect": (80, None), "feature-engineer": (120, None), "experiment-runner": (150, None),
}
PRELOAD_BUDGET = 17_500  # characters of preloaded SKILL.md per agent, paid every time it starts


def _agent(path: Path) -> tuple[dict, str]:
    m = re.match(r"\A---\n(.*?)\n---\n(.*)\Z", path.read_text(encoding="utf-8").replace("\r\n", "\n"), re.S)
    assert m, f"{path.name}: no frontmatter"
    return yaml.safe_load(m.group(1)), m.group(2)


def _skill_fields(name: str) -> dict:
    text = (PLUGIN / "skills" / name / "SKILL.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    return yaml.safe_load(re.match(r"\A---\n(.*?)\n---\n", text, re.S).group(1))


def test_every_agent_is_covered():
    assert {p.stem for p in AGENTS} == set(PRELOAD) == set(MODEL) == set(LIMITS)


@pytest.mark.parametrize("path", AGENTS, ids=lambda p: p.stem)
def test_agent_has_a_turn_ceiling_and_its_effort(path):
    fields, _ = _agent(path)
    turns, effort = LIMITS[path.stem]
    assert fields.get("maxTurns") == turns and fields.get("effort") == effort, (fields.get("maxTurns"),
                                                                              fields.get("effort"))
    assert effort is None or MODEL[path.stem] == "sonnet"  # a judge or a trainer keeps the session's effort


@pytest.mark.parametrize("path", AGENTS, ids=lambda p: p.stem)
def test_agent_preloads_its_skills_and_runs_on_its_model(path):
    fields, _ = _agent(path)
    assert (fields.get("skills") or []) == PRELOAD[path.stem], f"{path.stem}: skills {fields.get('skills')!r}"
    assert fields.get("model") == MODEL[path.stem], f"{path.stem}: model {fields.get('model')!r}"


@pytest.mark.parametrize("path", AGENTS, ids=lambda p: p.stem)
def test_preloaded_skills_exist_can_be_preloaded_and_fit_the_budget(path):
    fields, _ = _agent(path)
    size = 0
    for name in fields.get("skills") or []:
        assert name in SKILLS, f"{path.stem}: no skill {name!r}"
        # the subagent docs: a skill with disable-model-invocation cannot be preloaded
        assert _skill_fields(name).get("disable-model-invocation") is not True, f"{path.stem}: {name} is slash-only"
        size += len((PLUGIN / "skills" / name / "SKILL.md").read_text(encoding="utf-8"))
    assert size <= PRELOAD_BUDGET, f"{path.stem}: {size} characters of skills preloaded at every start"


@pytest.mark.parametrize("path", AGENTS, ids=lambda p: p.stem)
def test_every_skill_an_agent_names_reaches_it(path):
    """Preloaded, or read from its file (``${CLAUDE_PLUGIN_ROOT}`` is substituted in agent files): an agent without
    the Skill tool cannot load one by name."""
    fields, body = _agent(path)
    preloaded = set(fields.get("skills") or [])
    named = {m for m in re.findall(r"`([a-z][a-z0-9-]+)`", body) if m in SKILLS}
    for name in sorted(named - preloaded):
        assert f"${{CLAUDE_PLUGIN_ROOT}}/skills/{name}/SKILL.md" in body, (
            f"{path.stem} names the `{name}` skill but neither preloads it nor gives its path")
    for name in re.findall(r"\$\{CLAUDE_PLUGIN_ROOT\}/skills/([a-z0-9-]+)/", body):
        assert name in SKILLS, f"{path.stem}: path to a skill that does not exist: {name}"


SHELL_RULES = (  # #176: in every agent that runs commands, word for word
    "Ad-hoc Python that imports kgkit runs as `kgkit python",
    "Before your final report, read the output of every command you started in the background",
)


@pytest.mark.parametrize("path", AGENTS, ids=lambda p: p.stem)
def test_an_agent_that_runs_commands_can_end_its_background_jobs_and_import_kgkit(path):
    """#176: data-detective's `python -c "import kgkit"` failed (plain python cannot import it), and a job it left
    running in the background cost its next report. An agent needs TaskStop to end such a job (hooks/jobs_stop.py
    sends it back to)."""
    fields, body = _agent(path)
    tools = [t.strip() for t in str(fields.get("tools") or "").split(",")]
    if "Bash" not in tools:
        pytest.skip("runs no commands")
    assert "TaskStop" in tools, f"{path.stem}: tools {tools}"
    body = " ".join(body.split())
    for rule in SHELL_RULES:
        assert rule in body, f"{path.stem}: missing {rule!r}"


@pytest.mark.parametrize("name", ["experiment-runner", "error-analyst"])
def test_an_agent_that_writes_code_or_ranks_ideas_has_the_playbook_of_every_task(name):
    """It has no Skill tool: without the table it writes audio or ranking code from general knowledge."""
    from kgkit.state import TASK_DOMAIN

    body = (PLUGIN / "agents" / f"{name}.md").read_text(encoding="utf-8")
    table = {m[0]: m[1] for m in re.findall(r"^\| (`.+?`) \| `\$\{CLAUDE_PLUGIN_ROOT\}/skills/(.+?)/SKILL\.md` \|$",
                                            body, re.M)}
    rows = {t: skill for cell, skill in table.items() for t in re.findall(r"`(\w+)`", cell)}
    assert rows == TASK_DOMAIN
    assert "`other`" in body


def test_the_detective_can_open_every_domain_skill():
    from kgkit.state import TASK_DOMAIN

    body = (PLUGIN / "agents" / "data-detective.md").read_text(encoding="utf-8")
    missing = [s for s in set(TASK_DOMAIN.values()) if f"${{CLAUDE_PLUGIN_ROOT}}/skills/{s}/SKILL.md" not in body]
    assert not missing


def test_recon_leads_reach_the_detective_as_open_questions():
    """#177: recon found a forum thread that rebuilt the data's generator, but the lead reached the data-detective only
    as prose in reports/recon.md and no finding touched it. The analyst records each lead about the data as an open
    question; the detective settles every open question before it reports."""
    _, analyst = _agent(PLUGIN / "agents" / "competition-analyst.md")
    analyst = " ".join(analyst.split())
    assert "kgkit findings add" in analyst and "--by competition-analyst" in analyst
    _, detective = _agent(PLUGIN / "agents" / "data-detective.md")
    detective = " ".join(detective.split())
    assert "kgkit findings list --by competition-analyst" in detective
    assert "confirm, refute or leave open" in detective


def test_the_detective_investigates_the_signal_too():
    """#177: the detective's first pass came back as "no" answers about validation safety: nothing in its brief asked
    how the target depends on the features. It has a signal source (the leads `kgkit eda` ends with), reads the skill
    for the kind of data by path, records with every lens kgkit accepts, and a first pass has two briefs: validation
    (the folds wait for it) and signal (it feeds the backlog while the baseline trains)."""
    from kgkit.findings import LENSES

    fields, body = _agent(PLUGIN / "agents" / "data-detective.md")
    flat = " ".join(body.split())
    assert "**The signal**" in flat and "reports/eda.md" in flat
    assert "${CLAUDE_PLUGIN_ROOT}/skills/" in flat
    m = re.search(r"--lens <([a-z|-]+)>", flat)
    assert m and tuple(m.group(1).split("|")) == LENSES
    assert "## First pass" in body and "**validation**" in flat and "**signal**" in flat
    assert "how the target depends on the features" in fields["description"]
