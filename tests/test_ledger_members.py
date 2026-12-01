"""`kgkit ledger members <id>` (#172): resolve a blend or a stack, recursively, to its leaves, and say for each leaf
whose work it is (own record, imported notebook, dataset, model, teammate) and its owner, from the ledger, the
stack's own member entries and the inputs the project mounts. Whatever cannot be resolved is listed as unknown,
never guessed, and `--set` records the answer."""

import datetime as dt
import json

import pytest

from kgkit import cli
from kgkit import dag as D
from kgkit import evalset as E
from kgkit import provenance as P
from kgkit import state as S
from kgkit.experiment import Ledger


@pytest.fixture
def led(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    S.CompetitionState(slug="demo", metric="auc", deadline=(dt.date.today() + dt.timedelta(days=20)).isoformat()
                       ).save(tmp_path)
    return Ledger(tmp_path)


def _stack(led, name, members, **params):
    return led.log(name, 0.9, model="blend", params={"members": members, "oof": "nested", **params})


def _leaves(led, rec):
    return {leaf["name"]: leaf for leaf in P.leaves(P.walk(led.get(rec["id"]), led.records(), root=led.root))}


# ----------------------------------------------------------------------------- the walk
def test_a_plain_record_is_its_own_single_leaf(led):
    a = led.log("a", 0.8)
    leaves = _leaves(led, a)
    assert list(leaves) == [a["id"]]
    assert leaves[a["id"]]["kind"] == "own"


def test_a_stack_of_blends_resolves_to_its_leaves_with_their_sources(led):
    own = led.log("own", 0.8)
    nb = led.log("nb", 0.8, tags=["notebook"], model="notebook")
    inner = _stack(led, "inner", [own["id"], nb["id"], "ser:wide_lm_stack"])
    hedge = _stack(led, "hedge", [inner["id"], own["id"]])
    leaves = _leaves(led, hedge)
    assert set(leaves) == {own["id"], nb["id"], "ser:wide_lm_stack"}
    assert leaves[own["id"]]["kind"] == "own"
    assert leaves[nb["id"]]["kind"] == "notebook" and leaves[nb["id"]]["owner"] is None
    assert leaves["ser:wide_lm_stack"]["kind"] == "unknown"
    assert leaves["ser:wide_lm_stack"]["stack"] == inner["id"]  # where to `--set` it


def test_an_lb_only_record_is_not_assumed_to_be_own_work(led):
    """`lb-only`: a fork of public notebooks or a blend with public files; who wrote it is not on record."""
    fork = led.log("fork", None)
    assert _leaves(led, fork)[fork["id"]]["kind"] == "unknown"


def test_a_member_entry_carries_its_own_provenance(led):
    """A custom stack script lists its columns as entries: no ledger record per column."""
    stack = _stack(led, "stack", [
        {"name": "bank_ebm", "path": "data/ext/bank/oof_ebm.npy", "dataset": "alice/oof-bank"},
        {"name": "lm7", "kernel": "bob/compact-lm"},
        {"name": "gemma", "model": "carol/gemma/pytorch/2b/1"},
        {"name": "mate", "kind": "teammate", "ref": "dan"},
        {"name": "mystery"},
    ])
    leaves = _leaves(led, stack)
    assert (leaves["bank_ebm"]["kind"], leaves["bank_ebm"]["ref"], leaves["bank_ebm"]["owner"]) == \
        ("dataset", "alice/oof-bank", "alice")
    assert (leaves["lm7"]["kind"], leaves["lm7"]["owner"]) == ("notebook", "bob")
    assert (leaves["gemma"]["kind"], leaves["gemma"]["owner"]) == ("model", "carol")
    assert (leaves["mate"]["kind"], leaves["mate"]["owner"]) == ("teammate", "dan")
    assert leaves["mystery"]["kind"] == "unknown"


def test_the_weights_keys_are_the_members_when_no_list_is_given(led):
    a = led.log("a", 0.8)
    stack = led.log("stack", 0.9, model="stack_logreg", params={"weights": {a["id"]: 0.6, "bank_gb": 0.4}})
    assert set(_leaves(led, stack)) == {a["id"], "bank_gb"}


def test_a_cycle_does_not_loop(led):
    a = led.log("a", 0.8)
    s1 = _stack(led, "s1", [a["id"]])
    s2 = _stack(led, "s2", [s1["id"]])
    led.update(s1["id"], params={"members": [a["id"], s2["id"]], "oof": "nested"})
    assert set(_leaves(led, s2)) == {a["id"]}


def test_member_entries_do_not_break_the_other_readers_of_members(led):
    a = led.log("a", 0.8)
    stack = _stack(led, "stack", [a["id"], {"name": "bank_gb", "dataset": "alice/oof-bank"}, {"id": a["id"]}])
    assert E.resolve_members(led.get(stack["id"]), led.records()) == [a["id"], "bank_gb"]
    g = D.Graph(led.records(), [])
    assert g.members(stack["id"]) == [a["id"], "bank_gb", a["id"]]


# ----------------------------------------------------------------------------- the command
def test_the_command_prints_the_tree_the_leaves_and_what_is_left_to_confirm(led, capsys):
    own = led.log("own", 0.8)
    stack = _stack(led, "stack", [own["id"], {"name": "bank_ebm", "dataset": "alice/oof-bank"}, "ser:wide"])
    cli.main(["ledger", "members", stack["id"]])
    out = capsys.readouterr().out
    assert stack["id"] in out and own["id"] in out and "bank_ebm" in out
    assert "alice/oof-bank" in out and "alice" in out
    assert "own 1" in out and "public 1" in out and "unknown 1" in out
    assert f"kgkit ledger members {stack['id']} --set" in out  # how to record the unknown one


def test_the_command_has_a_json_form(led, capsys):
    own = led.log("own", 0.8)
    stack = _stack(led, "stack", [own["id"], {"name": "bank_ebm", "dataset": "alice/oof-bank"}])
    cli.main(["ledger", "members", stack["id"], "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["id"] == stack["id"]
    assert {leaf["name"]: leaf["kind"] for leaf in data["leaves"]} == {own["id"]: "own", "bank_ebm": "dataset"}
    assert data["summary"]["owners"] == ["alice"]
