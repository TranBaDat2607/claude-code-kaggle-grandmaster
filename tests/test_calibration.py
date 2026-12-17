"""Calibration across competitions (#165): after the deadline, did the keeps below 2 paired SE hold on private? The
answer is kept per competition in ~/.kaggle-gm/calibration.jsonl, and the next competition's floor for the
member/final bar comes from the user's own record, not from a constant."""

import datetime as dt
import json

import pytest

from kgkit import calibration as CA
from kgkit import cli
from kgkit import compare as C
from kgkit import evalset as E
from kgkit import resolution as R
from kgkit import state as S
from kgkit.experiment import Ledger


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setenv("USERPROFILE", str(h))
    return h


def _ended(root):
    S.CompetitionState(slug="pg", metric="auc", deadline=(dt.date.today() - dt.timedelta(days=2)).isoformat()
                       ).save(root)
    return Ledger(root)


def _step(led, name, parent, cv, pub, prv, strength, decision="keep", model="lgbm"):
    rec = led.log(name, cv, parent=parent, model=model)
    led.update(rec["id"], lb_public=pub, lb_private=prv)
    led.decide(rec["id"], decision, parent=parent)
    E.log_comparison(led.root, {"new": rec["id"], "base": parent, "eval": led.eval_key(), "question": "paired",
                                "gain": 1e-5, "se": 1e-5, "decision": "KEEP", "strength": strength})
    return rec["id"]


def _ledger(root):
    led = _ended(root)
    b = led.log("base", 0.900, model="lgbm")
    led.update(b["id"], lb_public=0.900, lb_private=0.900)
    led.decide(b["id"], "baseline")
    s1 = _step(led, "small_held", b["id"], 0.901, 0.901, 0.9012, 1.1)
    s2 = _step(led, "small_lost", s1, 0.902, 0.9015, 0.9008, 0.8, model="stack")
    s3 = _step(led, "big_held", s2, 0.905, 0.904, 0.904, 3.5)
    _step(led, "turned_down", s3, 0.9045, 0.904, 0.905, -0.5, decision="discard")
    s5 = _step(led, "tie", s3, 0.906, 0.905, 0.904, 1.5)  # private equal: no evidence either way
    return led, s5


def test_the_record_says_how_sub_se_keeps_held_on_private(tmp_path, home):
    led, _ = _ledger(tmp_path)
    rec = CA.compute(led, S.load(tmp_path))
    assert rec["slug"] == "pg"
    assert rec["sub_se"] == {"n": 2, "held": 1} and rec["above_se"] == {"n": 1, "held": 1}
    assert rec["families"]["lgbm"]["sub_se"] == {"n": 1, "held": 1}
    assert rec["families"]["stack"]["sub_se"] == {"n": 1, "held": 0}
    lines = CA.report(rec)
    assert any("below 2 SE: 1 of 2 held on private" in line for line in lines)


def test_save_replaces_the_competitions_line_and_notes_it_in_lessons(tmp_path, home, monkeypatch, capsys):
    _ledger(tmp_path)
    monkeypatch.chdir(tmp_path)
    cli.main(["ledger", "calibration"])
    assert not (home / ".kaggle-gm" / "calibration.jsonl").exists()  # printed only
    cli.main(["ledger", "calibration", "--save"])
    cli.main(["ledger", "calibration", "--save"])
    lines = (home / ".kaggle-gm" / "calibration.jsonl").read_text().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["slug"] == "pg"
    lessons = (home / ".kaggle-gm" / "lessons.md").read_text()
    assert lessons.count("calibration:") == 1 and "## pg" in lessons
    assert "1 of 2" in lessons


def test_a_lessons_heading_calibration_adds_carries_the_task(tmp_path, home):
    led, _ = _ledger(tmp_path)
    CA.save(CA.compute(led, S.load(tmp_path)), task="tabular")
    assert "## pg [tabular]\n" in (home / ".kaggle-gm" / "lessons.md").read_text()


def test_before_the_private_board_there_is_nothing_to_calibrate(tmp_path, home, monkeypatch):
    led = _ended(tmp_path)
    led.decide(led.log("base", 0.9)["id"], "baseline")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="sync-lb"):
        cli.main(["ledger", "calibration"])


def _record(home, rows):
    p = home / ".kaggle-gm" / "calibration.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps({"slug": f"c{i}", "sub_se": {"n": n, "held": k}}) + "\n"
                         for i, (k, n) in enumerate(rows)))


def test_the_floor_follows_the_users_record(home):
    assert R.calibration_floor() == pytest.approx(0.6)  # no record: the default
    _record(home, [(3, 4)])
    assert R.calibration_floor() == pytest.approx(0.6)  # too few keeps to say
    _record(home, [(5, 5), (4, 5)])  # 9 of 10 held
    assert R.calibration_floor() == pytest.approx(0.55)
    _record(home, [(1, 5), (1, 5)])  # 2 of 10 held
    assert 0.9 < R.calibration_floor() <= 0.977
    assert C.p_star(15, R.calibration_floor()) > C.p_star(15, 0.6)
    (home / ".kaggle-gm" / "calibration.jsonl").write_text("{broken\n")
    assert R.calibration_floor() == pytest.approx(0.6)  # never fails a decision


def test_the_lessons_note_goes_under_the_competitions_own_heading(tmp_path, home):
    led, _ = _ledger(tmp_path)
    lessons = home / ".kaggle-gm" / "lessons.md"
    lessons.parent.mkdir(parents=True)
    lessons.write_text("## pg\n- freeze folds on day one\n\n## other\n- something else\n")
    CA.save(CA.compute(led, S.load(tmp_path)))
    text = lessons.read_text()
    pg, other = text.split("## other")
    assert "- calibration:" in pg and "- calibration:" not in other and "- freeze folds on day one" in pg
