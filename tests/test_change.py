"""What a run changed (`change` on its ledger record): the summary of the one change it tests and its kind.

The kind decides how closely the edge is audited (kgkit.dag.LEAK_PRONE: a change to features, preprocessing, data,
post-processing or inference is where leaks come from) and is checked against what the diff touched. A run states
it with `--change "<what>" --change-kind <kind>` (templates, `ledger add`), KG_CHANGE / KG_CHANGE_KIND, or after
the fact with `kgkit ledger change`.
"""

import pytest

from kgkit import cli
from kgkit import dag as D
from kgkit.experiment import Ledger


@pytest.fixture
def ws(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("KG_CHANGE", raising=False)
    monkeypatch.delenv("KG_CHANGE_KIND", raising=False)
    cli.main(["init", "demo", "--metric", "auc", "--target", "target", "--id-col", "id"])
    return tmp_path


def test_the_kinds_and_which_are_leak_prone():
    assert set(D.LEAK_PRONE) == {"features", "preprocessing", "data", "postproc", "inference"}
    assert set(D.LEAK_PRONE) < set(D.KINDS)
    assert {"model", "training", "hparams", "seed", "speed", "blend"} <= set(D.KINDS)


def test_log_records_the_change_and_its_kind(ws):
    led = Ledger(ws)
    r = led.log("te", 0.81, change={"summary": "OOF target encoding of city", "kind": "features"})
    assert r["change"] == {"summary": "OOF target encoding of city", "kind": "features"}
    r = led.log("lr", 0.80, change="lower learning rate")
    assert r["change"] == {"summary": "lower learning rate", "kind": None}
    assert "change" not in led.log("plain", 0.80)


def test_log_refuses_a_kind_it_does_not_know(ws):
    with pytest.raises(ValueError, match="kind"):
        Ledger(ws).log("x", 0.8, change={"summary": "s", "kind": "magic"})
    assert Ledger(ws).records() == []


def test_log_reads_the_change_from_the_environment(ws, monkeypatch):
    monkeypatch.setenv("KG_CHANGE", "count encoding")
    monkeypatch.setenv("KG_CHANGE_KIND", "features")
    assert Ledger(ws).log("ce", 0.8)["change"] == {"summary": "count encoding", "kind": "features"}
    # an explicit change wins over the environment
    assert Ledger(ws).log("lr", 0.8, change={"summary": "lr", "kind": "hparams"})["change"]["kind"] == "hparams"


def test_ledger_add_takes_the_change(ws):
    cli.main(["ledger", "add", "te", "0.81", "--change", "OOF target encoding", "--change-kind", "features"])
    assert Ledger(ws).get("0001")["change"] == {"summary": "OOF target encoding", "kind": "features"}


def test_ledger_change_sets_it_after_the_fact(ws, capsys):
    cli.main(["ledger", "add", "te", "0.81"])
    cli.main(["ledger", "change", "0001", "OOF", "target", "encoding", "--change-kind", "features"])
    assert Ledger(ws).get("0001")["change"] == {"summary": "OOF target encoding", "kind": "features"}
    # the kind alone keeps the summary
    cli.main(["ledger", "change", "0001", "--change-kind", "preprocessing"])
    assert Ledger(ws).get("0001")["change"] == {"summary": "OOF target encoding", "kind": "preprocessing"}
    assert "0001_te: preprocessing - OOF target encoding" in capsys.readouterr().out


def test_ledger_change_refuses_an_unknown_kind(ws):
    cli.main(["ledger", "add", "te", "0.81"])
    with pytest.raises(SystemExit):
        cli.main(["ledger", "change", "0001", "--change-kind", "magic"])


def test_the_change_flags_are_bookkeeping_not_part_of_the_change():
    a = D.cmd_key("python src/train.py --lr 3e-4 --change 'lower lr' --change-kind hparams --name a")
    b = D.cmd_key("python src/train.py --change-kind hparams --change 'lr down' --lr 3e-4 --name b")
    assert a == b == "python src/train.py --lr 3e-4"


def test_the_gbdt_template_records_the_change(tmp_path, plugin_root):
    from test_templates import _make_ws, _run

    ws = _make_ws(tmp_path, plugin_root, "binary")
    _run(["src/train_gbdt.py", "--model", "hgb", "--name", "more", "--params", '{"max_iter": 30}',
          "--change", "more iterations", "--change-kind", "hparams"], ws, plugin_root)
    assert Ledger(ws).records()[-1]["change"] == {"summary": "more iterations", "kind": "hparams"}


@pytest.mark.parametrize("template", ["train_gbdt.py", "train_image.py", "train_transformer.py"])
def test_every_template_takes_the_change_flags(plugin_root, template):
    text = (plugin_root / "templates" / template).read_text(encoding="utf-8")
    assert '"--change"' in text and '"--change-kind"' in text
    assert text.count("**_change(") == 1  # passed to the one Ledger().log call
