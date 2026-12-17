"""Regression tests from UAT reports (#15, #111): Backlog costs and the fields `backlog set` changes."""
from __future__ import annotations

import datetime as dt

import pytest

from kgkit import backlog as B
from kgkit import gpu as G
from uat_support import _quota
from uat_support import ws  # noqa: F401  (pytest fixtures)


# ----------------------------------------------------------------------------- #15 backlog
def test_backlog_add_keeps_status_and_result(ws):
    bl = B.Backlog(ws)
    i = bl.add("S6 as a 4th equal leg", gain=1, prob=0.05, cost=2, status="dropped", result="too correlated")
    assert i["status"] == "dropped" and i["result"] == "too correlated"
    assert bl.ranked() == []  # a dropped idea never enters the ranked to-do list
    with pytest.raises(ValueError):
        bl.add("x", status="maybe")


def test_backlog_background_gpu_hours_rank_against_the_quota(ws):
    _quota(ws, gpu_left=18.0, refresh=G._iso(G._now() + dt.timedelta(hours=32)))  # + 3 resets before the deadline
    bl = B.Backlog(ws)
    bl.add("re-decide final picks", gain=3, prob=0.6, cost=0.5)
    bl.add("R7 OOF teacher", gain=2, prob=0.4, cost=8)
    retrain = bl.add("S6-recipe retrain", gain=3, prob=0.35, cost=2, gpu_hours=28)
    ranked = [i["idea"] for i in bl.ranked()]
    assert ranked.index("S6-recipe retrain") < ranked.index("R7 OOF teacher")
    assert bl.gpu_budget() == pytest.approx(18 + 3 * 30)
    # 28 GPU hours fit in the budget, so they count at GPU_WEIGHT
    assert bl.score(retrain) == pytest.approx(3 * 0.35 / (2 + B.GPU_WEIGHT * 28))
    # beyond the budget the hours count in full
    assert B.score(retrain, gpu_budget=10) == pytest.approx(3 * 0.35 / (2 + B.GPU_WEIGHT * 10 + 18))
    table = bl.table()
    assert "| human h | GPU h |" in table and "GPU budget until the deadline" in table


def test_backlog_cli_add_status(ws, monkeypatch, capsys):
    from kgkit import cli

    monkeypatch.chdir(ws)
    cli.main(["backlog", "add", "idea", "--gain", "2", "--cost", "1", "--status", "dropped", "--result", "no"])
    assert "status dropped" in capsys.readouterr().out
    assert B.Backlog(ws).items()[0]["result"] == "no"


# ----------------------------------------------------------------------------- #111 backlog set fields
def test_backlog_set_updates_every_field_add_records(ws, monkeypatch, capsys):
    """kg-experiment marks an idea running with `backlog set` when it designs the first experiment: every field
    `add` records (the command of the first experiment, its source, ...) must be settable on an existing idea."""
    from kgkit import cli

    add_flags = set(cli._BACKLOG_ACTIONS["add"][2].split())
    set_flags = set(cli._BACKLOG_ACTIONS["set"][2].split())
    assert add_flags <= set_flags, f"backlog set lacks {sorted(add_flags - set_flags)}"

    monkeypatch.chdir(ws)
    cli.main(["backlog", "add", "idea", "--gain", "2", "--prob", "0.5", "--cost", "1"])
    cmd = "python src/train.py --flag"
    cli.main(["backlog", "set", "1", "--first-experiment", cmd, "--source", "forum", "--status", "running"])
    i = B.Backlog(ws).items()[0]
    assert (i["first_experiment"], i["source"], i["status"]) == (cmd, "forum", "running")
    # an option left out keeps the stored value
    cli.main(["backlog", "set", "1", "--result", "ok"])
    i = B.Backlog(ws).items()[0]
    assert (i["first_experiment"], i["source"], i["result"]) == (cmd, "forum", "ok")
    capsys.readouterr()
