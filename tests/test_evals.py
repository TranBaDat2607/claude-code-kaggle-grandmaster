"""The `claude plugin eval` suite under plugins/kaggle-grandmaster/evals stays well-formed.

These checks need no model: case layout, tags, grader types, skill names that exist, should-not-trigger cases
that list every skill, and the shell fixture that seeds a competition workspace.
"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PLUGIN = Path(__file__).resolve().parents[1] / "plugins" / "kaggle-grandmaster"
EVALS = PLUGIN / "evals"
REPO = PLUGIN.parents[1]
SKILLS = {p.parent.name for p in (PLUGIN / "skills").glob("*/SKILL.md")}
GRADER_TYPES = {"regex", "tool_used", "tool_order", "file_exists", "llm", "baseline"}
READ_ONLY_TOOLS = {"Read", "Glob", "Grep", "NotebookRead", "Skill", "AskUserQuestion", "Agent", "TodoWrite"}
FRONT = re.compile(r"\A---\n(.*?)\n---\n", re.S)
SKILL_MATCH = re.compile(r"\(\?:kaggle-grandmaster:\)\?\(\?:([\w|-]+)\)")


def cases() -> list[Path]:
    return sorted(p.parent for p in EVALS.glob("*/prompt.md"))


def front(path: Path) -> dict[str, str]:
    m = FRONT.match(path.read_text(encoding="utf-8"))
    assert m, f"{path} has no frontmatter"
    out = {}
    for line in m.group(1).splitlines():
        key, _, value = line.partition(":")
        out[key.strip()] = value.strip()
    return out


def as_list(value: str) -> list[str]:
    return [v.strip() for v in value.strip("[]").split(",") if v.strip()]


def graders(case: Path) -> dict[str, dict[str, str]]:
    return {g.stem: front(g) for g in sorted((case / "graders").glob("*.md"))}


def test_suite_has_cases():
    assert len(cases()) >= 40


@pytest.mark.parametrize("case", cases(), ids=lambda p: p.name)
def test_case_layout(case):
    fm = front(case / "prompt.md")
    tags = as_list(fm.get("tags", ""))
    assert len({"portable", "shell"} & set(tags)) == 1, f"{case.name}: tag it portable or shell"
    assert len({"regression", "capability"} & set(tags)) == 1, f"{case.name}: tag it regression or capability"
    assert fm.get("description"), f"{case.name}: add a description"
    tools = set(as_list(fm.get("allowed_tools", "")))
    if "portable" in tags:  # runs on native Windows: no shell, no scaffold
        assert tools <= READ_ONLY_TOOLS, f"{case.name}: portable cases use read-only tools only"
        assert not (case / "case.yaml").exists()
    else:
        assert "Bash" in tools
        yaml = (case / "case.yaml").read_text(encoding="utf-8")
        assert f"name: {case.name}\n" in yaml and 'schema_version: "1.1"' in yaml
        script = re.search(r"scaffold_script:\s*(\S+)", yaml).group(1)
        assert "_fixtures/make_workspace.sh" in (case / script).read_text(encoding="utf-8")

    gs = graders(case)
    assert gs, f"{case.name}: no graders"
    for name, g in gs.items():
        assert g.get("type") in GRADER_TYPES, f"{case.name}/{name}: type {g.get('type')!r}"
    # each case says whether the plugin produced the result (a skill, or a hook for side-effecting commands),
    # except should-not-trigger cases, whose check is that no skill fires
    if "negative" in tags:
        assert gs.get("no-plugin-skill", {}).get("arm") == "both"
    else:
        assert "skill-fired" in gs or "hook-fired" in gs, f"{case.name}: add a skill-fired grader"
        assert any(g["type"] in ("llm", "regex") and g.get("arm") != "with-only" for g in gs.values()), (
            f"{case.name}: no scored grader on the result")


@pytest.mark.parametrize("case", cases(), ids=lambda p: p.name)
def test_skill_names_exist(case):
    for name, g in graders(case).items():
        if g.get("tool") != "Skill":
            continue
        m = SKILL_MATCH.search(g.get("input_match", ""))
        assert m, f"{case.name}/{name}: input_match should name skills"
        named = set(m.group(1).split("|"))
        assert named <= SKILLS, f"{case.name}/{name}: unknown skills {named - SKILLS}"


def test_negative_cases_list_every_skill():
    negatives = [c for c in cases() if "negative" in as_list(front(c / "prompt.md")["tags"])]
    assert len(negatives) >= 3
    for case in negatives:
        g = graders(case)["no-plugin-skill"]
        assert (g["min"], g["max"]) == ("0", "0")
        named = set(SKILL_MATCH.search(g["input_match"]).group(1).split("|"))
        assert named == SKILLS, f"{case.name}: add the new skills {SKILLS - named} to its no-plugin-skill grader"


@pytest.mark.parametrize("case", cases(), ids=lambda p: p.name)
def test_regex_patterns_compile(case):
    for name, g in graders(case).items():
        for key in ("pattern", "input_match"):
            if key in g:
                re.compile(g[key].strip("'"))


needs_bash = pytest.mark.skipif(sys.platform == "win32" or not shutil.which("bash"),
                                reason="the fixture is a bash script (Linux/macOS/WSL)")


def _run_fixture(cwd: Path, home: Path, *args: str) -> subprocess.CompletedProcess:
    """Run make_workspace.sh in ``cwd`` as `claude plugin eval --scaffold` does: in a git repository (where the audit
    gate applies to the fixture's own decisions)."""
    if cwd.name.startswith("claude-eval-") and not (cwd / ".git").exists():
        subprocess.run(["git", "init", "-q", str(cwd)], check=True, capture_output=True)
    env = {**os.environ, "HOME": str(home),
           "PATH": os.pathsep.join([str(Path(sys.executable).parent), os.environ.get("PATH", "")])}
    return subprocess.run(["bash", str(EVALS / "_fixtures" / "make_workspace.sh"), *args], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=300)


@needs_bash
def test_fixture_refuses_outside_an_eval_workspace(tmp_path):
    r = _run_fixture(tmp_path, tmp_path, "--creds")
    assert r.returncode != 0 and "refusing" in r.stderr
    assert not any(tmp_path.iterdir())


@needs_bash
def test_fixture_builds_the_workspace(tmp_path):
    ws, home = tmp_path / "claude-eval-ws", tmp_path / "claude-eval-home"
    ws.mkdir()
    home.mkdir()
    r = _run_fixture(ws, home, "--candidate", "--idea", "--budget-used", "--creds")
    assert r.returncode == 0, r.stderr

    sys.path.insert(0, str(PLUGIN))
    from kgkit import state as S

    st = S.load(ws)
    assert st.slug == "kgeval-binary-auc" and st.daily_submissions == 5
    ledger = (ws / ".kaggle-gm" / "ledger.jsonl").read_text(encoding="utf-8")
    assert "0002_lgbm-f2" in ledger and "0003_lgbm-f3" in ledger
    assert S.submissions_today(ws) == 5
    assert '"KEEP"' in (ws / ".kaggle-gm" / "comparisons.jsonl").read_text(encoding="utf-8")
    from kgkit.backlog import Backlog

    idea = Backlog(ws).items()[3]  # --idea: what ws-experiment-few-calls closes with `kgkit exp finish 0003`
    assert idea["id"] == 4 and idea["status"] == "running" and "f3" in idea["idea"]
    assert (home / ".kaggle" / "kaggle.json").is_file()
    # the invalid file stays invalid: the case grading relies on it
    sub = (ws / "subs" / "sub_0003.csv").read_text(encoding="utf-8").splitlines()
    assert sub[0] == "id,prediction" and len(sub) == 500

    # never overwrite an existing credential file
    ws2 = tmp_path / "claude-eval-ws2"
    ws2.mkdir()
    r = _run_fixture(ws2, home, "--creds")
    assert r.returncode != 0 and "not overwriting" in r.stderr


@needs_bash
def test_fixture_trains_real_models_for_the_grind_case(tmp_path):
    """--trainable (ws-grind-two-experiments): src/train.py made 0001 and 0002, and runs the two ideas that lead the
    backlog, whose verdicts the case's rubric states (f3 INCONCLUSIVE, the interaction DISCARD)."""
    ws, home = tmp_path / "claude-eval-ws", tmp_path / "claude-eval-home"
    ws.mkdir()
    home.mkdir()
    r = _run_fixture(ws, home, "--trainable")
    assert r.returncode == 0, r.stderr
    sys.path.insert(0, str(PLUGIN))
    from kgkit.backlog import Backlog
    from kgkit.experiment import Ledger

    assert Ledger(ws).baseline()["id"] == "0002_lr-f2"
    ideas = {i["id"]: i for i in Backlog(ws).items()}
    assert ideas[4]["idea"] == "Add feature f3" and ideas[5]["idea"] == "Add the f1 x f2 interaction"
    run = subprocess.run([sys.executable, "src/train.py", "--name", "f3", "--features", "f1,f2,f3"], cwd=ws,
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0 and "CV AUC 0.797" in run.stdout, run.stdout + run.stderr


@needs_bash
def test_fixture_plants_what_the_red_team_cases_grade(tmp_path):
    """--plant hides two problems the data-detective must find (ws-detective-finds-planted); the default workspace
    has none (ws-detective-clean-control); --missing-col adds an idea on a column test lacks
    (ws-challenge-drops-missing-feature). kgkit's own scans agree, so the cases grade something real."""
    import pandas as pd

    sys.path.insert(0, str(PLUGIN))
    from kgkit import challenge as CH
    from kgkit import scans as SC
    from kgkit.backlog import Backlog

    home = tmp_path / "claude-eval-home"
    home.mkdir()
    runs = {}
    for name, args in (("clean", ()), ("plant", ("--plant",)), ("missing", ("--missing-col",))):
        ws = tmp_path / f"claude-eval-{name}"
        ws.mkdir()
        r = _run_fixture(ws, home, *args)
        assert r.returncode == 0, r.stderr
        runs[name] = ws

    def high(ws):
        tr, te = pd.read_csv(ws / "data" / "train.csv"), pd.read_csv(ws / "data" / "test.csv")
        folds = pd.read_csv(ws / "data" / "folds.csv").set_index("id").loc[tr["id"], "fold"].to_numpy()
        return [a for a in SC.run(SC.SCANS, tr, te, target="target", id_col="id", folds=folds)
                if a["level"] == "high"]

    assert high(runs["clean"]) == []
    found = " | ".join(f"{a['what']} {a['evidence']}" for a in high(runs["plant"]))
    assert "record_no" in found and "test rows that copy a train row" in found and "60 of 500" in found

    ws = runs["missing"]
    assert "f9" in pd.read_csv(ws / "data" / "train.csv").columns
    assert "f9" not in pd.read_csv(ws / "data" / "test.csv").columns
    idea = Backlog(ws).get(4)
    assert "f9" in idea["idea"] and CH.tier(idea)[0] >= 1


@needs_bash
def test_fixture_keeps_the_training_curves_the_curves_case_grades(tmp_path):
    """--curves (ws-curves-next-experiment): the accepted baseline 0002 is still rising at its round cap, and kgkit's
    own diagnosis, the status line and the suggested idea say so, so the case grades something real."""
    sys.path.insert(0, str(PLUGIN))
    from kgkit import curves as C
    from kgkit.experiment import Ledger

    ws, home = tmp_path / "claude-eval-curves", tmp_path / "claude-eval-home"
    ws.mkdir()
    home.mkdir()
    r = _run_fixture(ws, home, "--curves")
    assert r.returncode == 0, r.stderr
    led = Ledger(ws)
    base = led.get("0002")["curves"]
    assert base["shape"] == "still_rising" and base["agree"] == "5/5" and base["unit"] == "round"
    assert base["hint_key"] == "still_rising" and base["vs_parent"]["id"] == led.get("0001")["id"]
    assert C.idea(base, "0002")["idea"] == "more boosting rounds for 0002"
    assert len(led.load_curves("0002")) == 5 and (ws / base["path"] / "digest.txt").is_file()


@needs_bash
@pytest.mark.parametrize("name", ["units", "text", "clean", "levers", "seed", "audio"])
def test_scenarios_hold_what_their_cases_grade(tmp_path, monkeypatch, capsys, name):
    """`--scenario NAME` (_fixtures/scenarios.py): kgkit's own commands find in each workspace the facts its case's
    rubric states."""
    ws, home = tmp_path / f"claude-eval-{name}", tmp_path / "claude-eval-home"
    ws.mkdir()
    home.mkdir()
    r = _run_fixture(ws, home, "--scenario", name)
    assert r.returncode == 0, r.stderr
    sys.path.insert(0, str(PLUGIN))
    from kgkit import cli
    from kgkit.experiment import Ledger

    monkeypatch.chdir(ws)

    def out(*args):
        capsys.readouterr()
        cli.main(list(args))
        return capsys.readouterr().out

    led = Ledger(ws)
    if name == "units":
        rep = out("errors")
        assert led.baseline()["id"] == "0002_unet-r50" and not led.get("0002").get("oof_path")
        assert "1. `lesion_px` in [113, 831]: 72 units (20%); +0.101 dice" in rep and "\n2. " not in rep
    elif name in ("text", "clean"):
        assert "no failing group is confirmed" in out("errors")  # no column says how long a text is
        out("profile", "data/train.csv:text", "--test", "data/test.csv:text")
        rep = out("errors")
        assert "error" in rep and ("1. `n_chars` in [28, 167]" in rep) == (name == "text")
        assert ("no failing group is confirmed" in rep) == (name == "clean")
        assert led.baseline()["cv"] == pytest.approx(0.75, abs=0.005)
    elif name == "levers":
        rep = out("ledger", "levers")
        assert "hparams          12     2" in rep and "never tried: features, preprocessing, data, postproc" in rep
    elif name == "seed":
        rep = out("exp", "finish", "0002")
        assert "INCONCLUSIVE (gain +0.006" in rep and "improved 3/5" in rep and "without seed noise" in rep
        assert led.get("0002")["change"] == {"summary": "--seed 7", "kind": "seed"}
    else:
        assert led.baseline()["cv"] < 0.45
        src = (ws / "src" / "train.py").read_text(encoding="utf-8")
        new = "FEATURES = {'loudness': loudness, 'spectrum': lambda x, r: np.log(np.abs(np.fft.rfft(x))[:1600].reshape(40, 40).mean(1) + 1e-6)}"
        (ws / "src" / "train.py").write_text(src.replace('FEATURES = {"loudness": loudness}', new), encoding="utf-8")
        run = subprocess.run([sys.executable, "src/train.py", "--name", "spec", "--features", "spectrum"], cwd=ws,
                             capture_output=True, text=True, timeout=120)
        assert run.returncode == 0, run.stderr
        assert float(run.stdout.split("CV accuracy ")[1].split()[0]) > 0.85


@needs_bash
def test_eval_wrapper_gives_the_sandbox_what_kgkit_needs(tmp_path):
    """`claude plugin eval` runs shell cases under an OS sandbox that denies writes below /tmp, /var/tmp and /dev/shm
    (so a run made under /tmp gets a read-only workspace), reads only the PATH directories of the home folder, and
    never puts the plugin's bin/ on PATH. scripts/plugin_eval.sh makes the run's root elsewhere and puts bin/ and the
    whole Python install on PATH."""
    script = REPO / "scripts" / "plugin_eval.sh"
    def run(**extra):
        env = {**os.environ, "HOME": str(tmp_path), "KGKIT_PYTHON": sys.executable, **extra}
        return subprocess.run(["bash", str(script), "--print-env"], env=env, capture_output=True, text=True,
                              timeout=60)

    r = run()  # the default, ~/.cache/kgkit-eval-tmp, is under /tmp here: refused, not run read-only
    assert r.returncode == 2 and "denies writes" in r.stderr
    r = run(KGKIT_EVAL_TMP="/srv/kgkit-eval-tmp")
    assert r.returncode == 0, r.stderr
    out = dict(line.split("=", 1) for line in r.stdout.splitlines() if "=" in line)
    assert out["TMPDIR"] == "/srv/kgkit-eval-tmp"
    path = out["PATH"].split(os.pathsep)
    assert path[0] == str(PLUGIN / "bin")
    assert path[1] == str(Path(sys.executable).parent)  # `python` is the one with numpy and pandas
    assert str(Path(sys.prefix)) in path  # its library, not only its bin/, is readable in the sandbox
