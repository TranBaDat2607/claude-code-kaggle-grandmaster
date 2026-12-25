"""What kind of change each run is (`change.kind`): asked for when a run is kept, taken from its backlog idea, and the
playbook a competition's `task` points every agent to (docs: kgkit/levers.py, kgkit.state.TASK_DOMAIN)."""

import numpy as np
import pytest

from kgkit import cli
from kgkit import dag as D
from kgkit import levers as LV
from kgkit import state as S
from kgkit import textcap as TC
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


# ------------------------------------------------------------------------------------------- `kgkit ledger levers`
def _ledger(tmp_path, monkeypatch, kinds, metric="auc"):
    """A baseline, then one run per entry of ``kinds`` ('kind', 'kind keep' or '' for a run that says nothing)."""
    monkeypatch.chdir(tmp_path)
    cli.main(["init", "demo", "--metric", metric, "--target", "target", "--id-col", "id"])
    led = Ledger(tmp_path)
    parent = led.log("base", 0.70, decision="baseline")["id"]
    for i, spec in enumerate(kinds):
        kind, _, decision = spec.partition(" ")
        kw = {"change": {"summary": f"try {i}", "kind": kind}} if kind else {"notes": f"run number {i}. More."}
        led.log(f"r{i}", 0.70 + 0.001 * (i + 1), parent=parent, decision=decision or "discard", **kw)
    return led


def _levers(capsys, *args) -> str:
    capsys.readouterr()
    cli.main(["ledger", "levers", *args])
    out = capsys.readouterr().out
    out.encode("ascii")
    return out


def test_levers_counts_the_kinds_and_names_the_untried_ones(tmp_path, monkeypatch, capsys):
    _ledger(tmp_path, monkeypatch, ["model keep", *["model"] * 4, "features keep", "seed"])
    cli.main(["backlog", "add", "per-group scaling", "--kind", "preprocessing"])
    out = _levers(capsys)
    rows = {ln.split()[0]: ln.split()[1:] for ln in out.splitlines()[1:5]}
    assert rows["model"] == ["5", "1", "+0.001", "0"]
    assert rows["features"] == ["1", "1", "-", "0"]  # one lucky keep is no gain to compare kinds by
    assert rows["preprocessing"] == ["0", "0", "-", "1"]
    assert "never tried: preprocessing, data, postproc, inference, training, hparams" in out
    assert "blend" not in out.split("never tried")[1].splitlines()[0]  # speed, seed and blend are never asked for


def test_runs_without_a_kind_stand_beside_every_never(tmp_path, monkeypatch, capsys):
    _ledger(tmp_path, monkeypatch, ["model", "", ""])
    out = _levers(capsys)
    assert "never tried" not in out and "2 of 3 runs have no kind, so they may have been tried" in out
    out = _levers(capsys, "--unlabelled")
    assert out.index("0004_r2: run number 2.") < out.index("0003_r1: run number 1.")
    assert "0001_base" not in out  # the first model is a change of nothing
    cli.main(["ledger", "change", "0003", "--change-kind", "data"])
    cli.main(["ledger", "change", "0004", "--change-kind", "data"])
    assert "every run has a kind" in _levers(capsys, "--unlabelled") and "never tried: features" in _levers(capsys)


def test_a_kind_that_cannot_help_here_is_marked_once(tmp_path, monkeypatch, capsys):
    _ledger(tmp_path, monkeypatch, ["model"] * 2)
    with pytest.raises(SystemExit, match="say why postproc cannot help"):
        cli.main(["ledger", "levers", "--skip", "postproc"])
    with pytest.raises(SystemExit, match="one kind of change"):
        cli.main(["ledger", "levers", "--skip", "thresholds", "no use"])
    cli.main(["ledger", "levers", "--skip", "postproc", "a", "threshold", "does not move AUC"])
    out = _levers(capsys)
    assert "postproc" not in out.split("never tried")[1].splitlines()[0]
    assert "skipped: postproc (a threshold does not move AUC)" in out
    with pytest.raises(SystemExit, match="ledger levers --skip"):
        cli.main(["config", "skip_kinds=postproc"])
    assert S.load(tmp_path).skip_kinds == {"postproc": "a threshold does not move AUC"}


def test_a_long_ledger_stays_under_the_cap(tmp_path, monkeypatch, capsys):
    _ledger(tmp_path, monkeypatch, [""] * 150)
    out = _levers(capsys, "--unlabelled")
    assert len(out.encode()) <= TC.LIST_BYTES + 200 and "more:" in out


def test_kept_gain_follows_the_metric_and_the_logged_comparison(tmp_path, monkeypatch, capsys):
    led = _ledger(tmp_path, monkeypatch, [*["model"] * 4, "model keep"], metric="rmse")
    recs = led.records()
    assert LV.table(recs, greater_is_better=False)[0]["gain"] == pytest.approx(-0.005)
    comps = [{"new": recs[-1]["id"], "gain": 0.02}, {"new": recs[-1]["id"], "gain": 0.004}]  # the last one counts
    assert LV.table(recs, comps=comps)[0]["gain"] == pytest.approx(0.004)


def test_the_grind_hears_of_untried_kinds_once_per_session_from_ten_runs(tmp_path, monkeypatch, capsys):
    led = _ledger(tmp_path, monkeypatch, ["model"] * 9)
    cli.main(["grind", "start", "--session", "s1", "--budget", "4h"])

    def heard(session="s1"):
        capsys.readouterr()
        cli.main(["grind", "next", "--session", session])
        return "kinds of change (`kgkit ledger levers`" in capsys.readouterr().out

    assert not heard()
    led.log("r9", 0.71, parent="0001_base", change={"summary": "x", "kind": "model"}, decision="discard")
    assert heard() and not heard()
    led.log("r10", 0.71, parent="0001_base", change={"summary": "x", "kind": "data"}, decision="discard")
    assert not heard()  # another list, the same reminder
    cli.main(["grind", "yield", "--session", "s1"])
    cli.main(["grind", "start", "--resume", "--session", "s2"])
    assert heard("s2")


def test_a_plateau_names_the_untried_kinds(tmp_path, monkeypatch):
    import datetime as dt

    from kgkit import progress as PG

    led = _ledger(tmp_path, monkeypatch, ["model"] * 12)
    for i, r in enumerate(led.records()):
        led.update(r["id"], time=f"2026-01-{i + 1:02d}T00:00:00",
                   **({"decided_at": "2026-01-01T00:00:00"} if i == 0 else {}))
    line = PG.plateau_line(tmp_path, S.load(tmp_path), led.records(), dt.datetime(2026, 3, 1))
    assert line.startswith("PLATEAU") and "never tried: features, preprocessing" in line
