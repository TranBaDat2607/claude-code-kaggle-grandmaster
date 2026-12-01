"""`kgkit ledger members <id>` (#172): resolve a blend or a stack, recursively, to its leaves, and say for each leaf
whose work it is (own record, imported notebook, dataset, model, teammate) and its owner, from the ledger, the
stack's own member entries and the inputs the project mounts. Whatever cannot be resolved is listed as unknown,
never guessed, and `--set` records the answer."""

import datetime as dt
import json
from pathlib import Path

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


def test_a_stack_whose_members_are_not_on_record_is_not_own_work(led):
    """S6E11: a stack script logged its members under keys of its own (`added`, `pool`); the record is a stack, not
    a leaf of the team's own work."""
    by_model = led.log("s1", 0.9, model="stack_cbag", params={"pool": "0023's 108 members", "added": ["x"]})
    by_tag = led.log("s2", 0.9, model="avg", tags=["blend"], params={"recipe": "equal ranks"})
    for rec in (by_model, by_tag):
        leaf = _leaves(led, rec)[rec["id"]]
        assert leaf["kind"] == "unknown" and "members" in leaf["why"]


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


def test_a_public_bank_left_to_confirm_is_grouped_by_prefix(led, capsys):
    cols = {f"bank_m{i}": 0.01 for i in range(40)} | {f"ms_m{i}": 0.01 for i in range(5)} | {"solo": 0.1}
    stack = led.log("stack", 0.9, model="stack_logreg", params={"weights": cols})
    cli.main(["ledger", "members", stack["id"]])
    out = capsys.readouterr().out
    assert "bank_* (40)" in out and "ms_* (5)" in out and "solo" in out
    assert "bank_m39" not in out.split("to confirm")[1]  # the groups, not every name


def test_the_command_has_a_json_form(led, capsys):
    own = led.log("own", 0.8)
    stack = _stack(led, "stack", [own["id"], {"name": "bank_ebm", "dataset": "alice/oof-bank"}])
    cli.main(["ledger", "members", stack["id"], "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["id"] == stack["id"]
    assert {leaf["name"]: leaf["kind"] for leaf in data["leaves"]} == {own["id"]: "own", "bank_ebm": "dataset"}
    assert data["summary"]["owners"] == ["alice"]


# ----------------------------------------------------------------------------- recording the answers
def test_set_answers_a_stack_column_by_glob(led, capsys):
    """S6E11: 108 public columns named only by the stack's weights keys; one --set per bank records them."""
    own = led.log("own", 0.8)
    stack = led.log("stack", 0.9, model="stack_logreg",
                    params={"weights": {own["id"]: 0.5, "bank_ebm": 0.2, "bank_gb": 0.2, "ser:wide": 0.1}})
    cli.main(["ledger", "members", stack["id"], "--set", "bank_*=dataset:alice/oof-bank",
              "--set", "ser:*=notebook:bob/wide-stack"])
    out = capsys.readouterr().out
    assert "unknown 0" in out and "to confirm" not in out
    leaves = _leaves(led, stack)
    assert {n: (leaf["kind"], leaf["owner"]) for n, leaf in leaves.items()} == {
        own["id"]: ("own", None), "bank_ebm": ("dataset", "alice"), "bank_gb": ("dataset", "alice"),
        "ser:wide": ("notebook", "bob")}
    assert led.get(stack["id"])["member_provenance"]["bank_gb"]["ref"] == "alice/oof-bank"


def test_set_on_a_member_record_writes_that_records_provenance(led):
    nb = led.log("nb", 0.8, tags=["notebook"])
    stack = _stack(led, "stack", [nb["id"]])
    cli.main(["ledger", "members", stack["id"], "--set", f"{nb['id']}=notebook:megayak/realmlp-member"])
    assert led.get(nb["id"])["provenance"] == {"kind": "notebook", "ref": "megayak/realmlp-member",
                                               "owner": "megayak"}
    assert "member_provenance" not in led.get(stack["id"]) or not led.get(stack["id"])["member_provenance"]
    other = _stack(led, "other", [nb["id"]])  # the record's answer holds in every stack it is in
    assert _leaves(led, other)[nb["id"]]["owner"] == "megayak"


def test_set_on_a_plain_record_and_bad_answers(led):
    fork = led.log("fork", None)
    cli.main(["ledger", "members", fork["id"], "--set", f"{fork['id']}=own"])
    assert _leaves(led, fork)[fork["id"]]["kind"] == "own"
    stack = _stack(led, "stack", [fork["id"], "bank_gb"])
    with pytest.raises(SystemExit, match="matches no member"):
        cli.main(["ledger", "members", stack["id"], "--set", "nothing*=own"])
    with pytest.raises(SystemExit, match="unknown source kind"):
        cli.main(["ledger", "members", stack["id"], "--set", "bank_gb=forum:alice/x"])
    with pytest.raises(SystemExit, match="needs its ref"):
        cli.main(["ledger", "members", stack["id"], "--set", "bank_gb=dataset"])


@pytest.fixture
def ws(tmp_path, monkeypatch, binary_df):
    monkeypatch.chdir(tmp_path)
    cli.main(["init", "demo", "--metric", "auc", "--target", "target", "--id-col", "id"])
    binary_df.to_csv(tmp_path / "data" / "train.csv", index=False)
    cli.main(["folds", "data/train.csv", "--target", "target", "--id-col", "id", "--out", "data/folds.csv"])
    return tmp_path


def test_import_and_add_record_where_the_work_came_from(ws, binary_df, capsys):
    import numpy as np

    np.save(ws / "oof.npy", binary_df["x1"].to_numpy())
    spec = ["--truth", "data/train.csv:target", "--folds", "data/folds.csv:fold"]
    cli.main(["ledger", "import", "pub", "oof.npy", *spec, "--source", "notebook", "--from", "megayak/realmlp"])
    cli.main(["ledger", "import", "bank", "oof.npy", *spec, "--from", "dataset:alice/oof-bank"])
    cli.main(["ledger", "import", "mate", "oof.npy", *spec, "--source", "teammate", "--from", "dan"])
    cli.main(["ledger", "add", "fork", "lb-only", "--from", "notebook:bob/fork-me"])
    led = Ledger(ws)
    prov = {r["name"]: r.get("provenance") for r in led.records()}
    assert prov == {"pub": {"kind": "notebook", "ref": "megayak/realmlp", "owner": "megayak"},
                    "bank": {"kind": "dataset", "ref": "alice/oof-bank", "owner": "alice"},
                    "mate": {"kind": "teammate", "ref": "dan", "owner": "dan"},
                    "fork": {"kind": "notebook", "ref": "bob/fork-me", "owner": "bob"}}
    with pytest.raises(SystemExit, match="KIND"):
        cli.main(["ledger", "add", "fork2", "lb-only", "--from", "bob/fork-me"])  # add has no --source to default to


# ----------------------------------------------------------------------------- paths: the inputs the project mounts
def test_a_kaggle_input_path_names_its_dataset_or_competition(led):
    stack = _stack(led, "stack", ["/kaggle/input/datasets/alice/oof-bank/oof_gb.npy",
                                  {"name": "orig", "path": "/kaggle/input/competitions/demo/train.csv"}])
    leaves = _leaves(led, stack)
    assert (leaves["/kaggle/input/datasets/alice/oof-bank/oof_gb.npy"]["kind"],
            leaves["/kaggle/input/datasets/alice/oof-bank/oof_gb.npy"]["owner"]) == ("dataset", "alice")
    assert (leaves["orig"]["kind"], leaves["orig"]["ref"]) == ("competition", "demo")


def test_a_mounted_input_resolves_through_the_projects_kernel_metadata(led):
    """Any competition type: OOF columns from a dataset, a notebook's output, a model's weights. Kaggle mounts each
    under /kaggle/input/<name>; the local copy sits in data/ext/<name>."""
    k = led.root / "kernels" / "final"
    k.mkdir(parents=True)
    (k / "kernel-metadata.json").write_text(json.dumps({
        "id": "me/final", "dataset_sources": ["alice/oof-bank"], "kernel_sources": ["bob/compact-lm"],
        "model_sources": ["carol/gemma/PyTorch/2b/1"], "competition_sources": ["demo"]}))
    stack = _stack(led, "stack", [
        "/kaggle/input/oof-bank/oof_gb.npy",
        {"name": "lm7", "path": "data/ext/compact-lm/lm7_oof.npy"},
        {"name": "gemma", "path": "/kaggle/input/gemma/pytorch/2b/1/model.safetensors"},
    ])
    leaves = _leaves(led, stack)
    assert (leaves["/kaggle/input/oof-bank/oof_gb.npy"]["kind"],
            leaves["/kaggle/input/oof-bank/oof_gb.npy"]["ref"]) == ("dataset", "alice/oof-bank")
    assert (leaves["lm7"]["kind"], leaves["lm7"]["owner"]) == ("notebook", "bob")
    assert (leaves["gemma"]["kind"], leaves["gemma"]["owner"]) == ("model", "carol")


def test_datasets_pull_remembers_where_it_put_a_dataset(led, monkeypatch):
    from kgkit import datasets as DS

    monkeypatch.setattr(DS, "pull", lambda ds, dest, **kw: {"mode": "whole", "dest": str(dest), "files": None,
                                                            "failed": []})
    cli.main(["datasets", "pull", "dariush/golem-oof-library", "data/ext/golem"])
    stack = _stack(led, "stack", [{"name": "golem_a", "path": "data/ext/golem/oofs/oof_a.npy"}])
    leaf = _leaves(led, stack)["golem_a"]
    assert (leaf["kind"], leaf["ref"], leaf["owner"]) == ("dataset", "dariush/golem-oof-library", "dariush")


def test_kernels_inputs_download_remembers_each_input_it_fetched(led, monkeypatch):
    from kgkit import datasets as DS
    from kgkit import kernels as K

    def fake_pull(ds, dest, **kw):
        (dest / "oof.npy").write_bytes(b"x")
        return {"mode": "whole", "dest": str(dest), "files": None, "failed": []}

    def fake_kaggle(args, timeout=None):
        (Path(args[args.index("-p") + 1]) / "out.npy").write_bytes(b"x")
        return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(DS, "pull", fake_pull)
    monkeypatch.setattr(K, "_kaggle", fake_kaggle)
    items = [{"kind": "dataset", "ref": "alice/oof-bank", "local": "data/ext/oof-bank"},
             {"kind": "notebook", "ref": "bob/compact-lm", "local": "data/ext/compact-lm"},
             {"kind": "dataset", "ref": "eve/failed", "local": "data/ext/failed", "present": True}]
    (led.root / "ref").mkdir()
    K.download_inputs(items, led.root, led.root / "ref", 10 ** 9)
    reg = {e["local"]: e["ref"] for e in P.registry(led.root) if e.get("local")}
    assert reg == {"data/ext/oof-bank": "alice/oof-bank", "data/ext/compact-lm": "bob/compact-lm"}


def test_provenance_is_standard_library_only(plugin_root):
    """bias reads member entries the same way, and hooks import bias: no numpy, no pandas."""
    import ast
    import sys

    tree = ast.parse((plugin_root / "kgkit" / "provenance.py").read_text(encoding="utf-8"))
    mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level == 0}
    assert mods <= set(sys.stdlib_module_names) | {"__future__"}, mods
