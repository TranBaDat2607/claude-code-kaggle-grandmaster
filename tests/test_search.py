"""kgkit search: one capped search over what the workspace tracks, and the similar-records check when adding."""

import json

import pytest

from kgkit import backlog as B
from kgkit import cli
from kgkit import findings as F
from kgkit import search as SE
from kgkit import state as S


def _ws(root):
    S.CompetitionState(slug="demo", metric="auc", deadline="2099-01-01").save(root)
    recs = [
        {"id": "0001_lgbm", "name": "lgbm", "cv": 0.80, "decision": "baseline", "decision_note": "first baseline"},
        {"id": "0002_pseudo", "name": "pseudo", "cv": 0.79, "decision": "discard",
         "decision_note": "Pseudo labels on test hurt every fold. The teacher was overconfident.",
         "notes": "pseudo labelling round 1"},
        {"id": "0003_te", "name": "te", "cv": 0.81, "decision": "keep", "headline": "Target encoding of city x month",
         "decision_note": "kept"},
    ]
    (root / ".kaggle-gm" / "ledger.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    bl = B.Backlog(root)
    bl.add("Pseudo labels from the blend on test rows", evidence="0002 discard", status="dropped")
    bl.add("Two-epoch warm-up of the reader", evidence="curves still rising at epoch 1")
    F.add(root, "Is the test split by time?", lens="test-split")
    F.add(root, "Patients repeat across rows", kind="finding", status="confirmed", answer="yes, 3.4 rows each")
    return root


def test_words_keep_ids_and_drop_stop_words_and_plurals():
    assert SE.words("The pseudo labels of 0140 and q38r on 2 GPUs") == ["pseudo", "label", "0140", "q38r", "2", "gpus"]


def test_search_ranks_every_kind_and_shows_one_line_each(tmp_path):
    _ws(tmp_path)
    hits = SE.search(tmp_path, "pseudo labels")
    assert {(d["kind"], d["id"]) for d in hits[:2]} == {("exp", "0002_pseudo"), ("idea", "1")}
    exp = next(d for d in hits if d["kind"] == "exp")
    assert exp["line"] == "exp 0002_pseudo [discard; CV 0.79000] Pseudo labels on test hurt every fold."
    assert SE.search(tmp_path, "city month")[0]["line"].endswith("Target encoding of city x month")
    assert [d["kind"] for d in SE.search(tmp_path, "patients repeat")] == ["finding"]
    assert "=> yes, 3.4 rows each" in SE.search(tmp_path, "patients")[0]["line"]
    assert SE.search(tmp_path, "nothing here at all") == []


def test_closed_and_kind_filters(tmp_path):
    _ws(tmp_path)
    assert {d["kind"] for d in SE.search(tmp_path, "pseudo", closed=True)} == {"exp", "idea"}
    assert all(d["closed"] for d in SE.search(tmp_path, "pseudo", closed=True))
    assert [d["kind"] for d in SE.search(tmp_path, "pseudo", kinds=["idea"])] == ["idea"]


def test_similar_needs_most_of_the_words(tmp_path):
    _ws(tmp_path)
    found = SE.similar(tmp_path, "pseudo labels on the test rows", kinds=("idea", "exp"))
    assert found and found[0]["kind"] in ("idea", "exp")
    assert SE.similar(tmp_path, "pseudo stacking with a new transformer backbone") == []
    lines = SE.similar_lines(tmp_path, "pseudo labels on the test rows", kinds=("idea",))
    assert lines[0].startswith("similar records already there") and "idea #1" in lines[1]


def test_cli_search_and_add_print_similar_records(tmp_path, monkeypatch, capsys):
    _ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    cli.main(["search", "pseudo", "labels"])
    out = capsys.readouterr().out
    assert "exp 0002_pseudo" in out and "idea #1" in out
    cli.main(["search", "pseudo", "--kind", "idea", "-n", "1"])
    assert capsys.readouterr().out.strip().startswith("idea #1")
    cli.main(["search", "pseudo", "labels", "--closed", "-n", "1"])
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 2 and out[1].startswith("... ") and "more: `kgkit search pseudo labels --closed -n " in out[1]
    cli.main(["search", "zzz"])
    assert "nothing matches" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["search", "x", "--kind", "nope"])
    cli.main(["backlog", "add", "Pseudo", "labels", "from", "test", "rows", "again"])
    out = capsys.readouterr().out
    assert "similar records already there" in out and "idea #1 [dropped]" in out and "idea #3" not in out
    cli.main(["findings", "add", "Is", "the", "split", "by", "time", "of", "test?"])
    out = capsys.readouterr().out
    assert "similar records already there" in out and "finding #1" in out
    cli.main(["findings", "add", "Does", "the", "image", "size", "differ?"])
    assert "similar" not in capsys.readouterr().out


def test_search_output_is_capped(tmp_path, monkeypatch, capsys):
    _ws(tmp_path)
    for k in range(200):
        F.add(tmp_path, f"Question {k} about the time split and its folds " * 2)
    monkeypatch.chdir(tmp_path)
    cli.main(["search", "time", "split"])
    out = capsys.readouterr().out.splitlines()
    assert sum(len(x) + 1 for x in out[:-1]) <= SE.SEARCH_BYTES and "more" in out[-1]
