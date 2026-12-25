"""What kind of change each run is (`change.kind`): asked for when a run is kept, taken from its backlog idea, and the
playbook a competition's `task` points every agent to (docs: kgkit/levers.py, kgkit.state.TASK_DOMAIN)."""

import numpy as np
import pytest

from kgkit import cli
from kgkit import dag as D
from kgkit import levers as LV
from kgkit import state as S
from kgkit.backlog import Backlog
from kgkit.experiment import Ledger

SPEC = ["--truth", "data/train.csv:target", "--folds", "data/folds.csv:fold"]


@pytest.fixture
def ws(tmp_path, monkeypatch, binary_df, capsys):
    """0001_base (accepted) and 0002_new, a real gain that declares no kind of change."""
    monkeypatch.chdir(tmp_path)
    cli.main(["init", "demo", "--metric", "auc", "--target", "target", "--id-col", "id", "--task", "tabular"])
    binary_df.to_csv(tmp_path / "data" / "train.csv", index=False)
    cli.main(["folds", "data/train.csv", "--target", "target", "--id-col", "id", "--out", "data/folds.csv"])
    rng = np.random.default_rng(3)
    signal = 1.5 * binary_df["x1"] - binary_df["x2"]
    for name, noise in (("base", 1.0), ("new", 0.5)):
        np.save(tmp_path / f"{name}.npy", signal + rng.normal(0, noise, len(signal)))
        cli.main(["ledger", "import", name, f"{name}.npy", *SPEC])
        if name == "base":
            cli.main(["ledger", "decide", "0001", "baseline"])
    Ledger(tmp_path).update("0002", parent="0001_base")
    capsys.readouterr()
    return tmp_path


def test_a_keep_needs_the_kind_of_change_before_anything_is_compared(ws):
    with pytest.raises(SystemExit) as e:
        cli.main(["exp", "finish", "0002", "keep", "less noise"])
    msg = str(e.value)
    assert "--change-kind" in msg and all(k in msg for k in D.KINDS)
    assert Ledger(ws).get("0002").get("decision") is None
    assert not (ws / ".kaggle-gm" / "comparisons.jsonl").is_file()


@pytest.mark.parametrize("decision", ["discard", "inconclusive"])
def test_another_decision_is_recorded_and_only_says_how_to_add_the_kind(ws, capsys, decision):
    cli.main(["exp", "finish", "0002", decision, "why"])
    out = capsys.readouterr().out
    assert "kgkit ledger change 0002_new --change-kind" in out
    assert Ledger(ws).get("0002")["decision"] == decision


def test_a_run_takes_the_kind_of_the_idea_it_tests(ws, capsys):
    cli.main(["backlog", "add", "drop the noisy column", "--kind", "preprocessing", "--status", "running"])
    cli.main(["exp", "finish", "0002", "--backlog", "1"])
    out = capsys.readouterr().out
    assert "--change-kind" not in out  # the idea already says it
    assert LV.kind_of(Ledger(ws).get("0002")) is None  # no decision: nothing recorded
    cli.main(["exp", "finish", "0002", "keep", "less noise", "--backlog", "1"])
    assert Ledger(ws).get("0002")["change"] == {"summary": "drop the noisy column", "kind": "preprocessing"}


def test_what_the_run_declared_wins_over_its_idea_and_the_option_over_both(ws):
    cli.main(["backlog", "add", "idea", "--kind", "model", "--status", "running"])
    cli.main(["ledger", "change", "0002", "bigger trees", "--change-kind", "hparams"])
    cli.main(["exp", "finish", "0002", "inconclusive", "x", "--backlog", "1"])
    assert Ledger(ws).get("0002")["change"]["kind"] == "hparams"
    cli.main(["exp", "finish", "0002", "keep", "x", "--backlog", "1", "--change-kind", "training"])
    assert Ledger(ws).get("0002")["change"] == {"summary": "bigger trees", "kind": "training"}


def test_a_missing_baseline_is_said_before_a_missing_kind(ws):
    Ledger(ws).update("0001", decision=None)
    Ledger(ws).update("0002", parent=None)
    with pytest.raises(SystemExit, match="no accepted baseline"):
        cli.main(["exp", "finish", "0002", "keep"])


def test_the_kind_of_an_idea_is_one_of_the_known_ones(tmp_path):
    bl = Backlog(tmp_path)
    with pytest.raises(ValueError, match="kind must be one of"):
        bl.add("x", kind="magic")
    i = bl.add("y", kind="postproc")
    with pytest.raises(ValueError, match="kind must be one of"):
        bl.set(i["id"], kind="magic")
    assert bl.set(i["id"], kind="inference")["kind"] == "inference"


def test_blends_and_seed_re_runs_have_a_kind_without_declaring_it():
    assert LV.kind_of({"params": {"members": ["0001", "0002"]}}) == "blend"
    assert LV.kind_of({"model": "blend"}) == "blend"
    assert LV.kind_of({"replica_of": "0001"}) == "seed"
    assert LV.kind_of({"change": {"kind": "features"}, "replica_of": "0001"}) == "features"
    assert LV.kind_of({"params": {"lr": 0.1}}) is None and LV.kind_of({"change": "words only"}) is None


# --------------------------------------------------------------------------------------------- the task's playbook
def test_every_task_but_other_has_a_domain_skill_that_exists():
    from pathlib import Path

    skills = Path(cli.__file__).parents[1] / "skills"
    assert set(S.TASKS) - set(S.TASK_DOMAIN) == {"other"}
    for task, name in S.TASK_DOMAIN.items():
        assert (skills / name / "SKILL.md").is_file(), task
    assert S.domain_skill("Recsys ") == "recsys-and-ranking"
    assert S.domain_skill("other") is None and S.domain_skill(None) is None


def test_the_command_line_offers_exactly_the_known_tasks():
    p = cli.build_parser()
    sub = next(a for a in p._actions if hasattr(a, "choices") and isinstance(a.choices, dict))
    for name in ("init", "adopt"):
        opt = next(a for a in sub.choices[name]._actions if "--task" in a.option_strings)
        assert tuple(opt.choices) == S.TASKS


def test_an_ideas_context_names_the_playbook(ws, capsys):
    cli.main(["backlog", "add", "city x month encoding", "--kind", "features"])
    capsys.readouterr()
    cli.main(["context", "1"])
    assert "playbook: the tabular-mastery skill" in capsys.readouterr().out
    cli.main(["config", "task=other"])
    capsys.readouterr()
    cli.main(["context", "1"])
    assert "playbook" not in capsys.readouterr().out
