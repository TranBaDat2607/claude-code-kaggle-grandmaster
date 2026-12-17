"""#70: after the deadline. The last-days warning when no finals are confirmed, private scores from Kaggle's list
(`kgkit ledger sync-lb`), the outcome of `kgkit final` (finals, standing, medal zone), and which signal predicted
the private leaderboard (`kgkit ledger predictiveness`)."""

import datetime as dt
import json
import os
import subprocess
import sys
import textwrap
import uuid
from types import SimpleNamespace as N

import pytest

from kgkit import cli, cli_ledger
from kgkit import finals as FN
from kgkit import gpu as G
from kgkit import predictiveness as P
from kgkit import state as S
from kgkit.experiment import Ledger


def _utc_in(days):
    return (dt.datetime.now(dt.timezone.utc).date() + dt.timedelta(days=days)).isoformat()


def _session_context(plugin_root, cwd):
    r = subprocess.run([sys.executable, str(plugin_root / "hooks" / "session_start.py")], capture_output=True,
                       input=json.dumps({"hook_event_name": "SessionStart", "cwd": str(cwd)}), text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"]


# ----------------------------------------------------------------------------- the last days
def test_the_last_days_warn_whenever_no_selection_is_confirmed(tmp_path, monkeypatch, capsys, plugin_root):
    """The issue's miss: nothing selected, no fitted file, five submissions tied at the cut, and no warning."""
    S.CompetitionState(slug="demo", metric="auc", deadline=_utc_in(1)).save(tmp_path)
    led = Ledger(tmp_path)
    for i, lb in enumerate([0.950, 0.951, 0.958, 0.958, 0.958, 0.958, 0.958]):
        led.attach_lb(led.log(f"a{i}", 0.930 + i / 1000)["id"], lb)
    monkeypatch.chdir(tmp_path)
    cli.main(["status"])
    out = capsys.readouterr().out
    warning = next(l for l in out.splitlines() if l.startswith("WARNING: no finals confirmed on Kaggle (1 day left)."))
    assert "With nothing selected, Kaggle takes the 2 best public scores: 0003_a2 0.95800, 0004_a3 0.95800" in warning
    assert "; 5 tie at the cut and Kaggle picks among them." in warning
    assert f"by {_utc_in(1)} 23:59 UTC: https://www.kaggle.com/competitions/demo/submissions" in warning
    assert "then run `kgkit final`" in warning and "Honest candidates: " in warning
    assert warning in _session_context(plugin_root, tmp_path).splitlines()

    st = S.load(tmp_path)  # confirmed on Kaggle: a note, no warning
    st.final_picks, st.final_picks_confirmed = ["0003_a2", "0001_a0"], "2026-10-21 10:00 UTC"
    st.save(tmp_path)
    assert FN.lines(tmp_path, S.load(tmp_path), led.records())[0].startswith("finals selected on Kaggle (checked ")
    st.final_picks, st.final_picks_confirmed, st.deadline = [], "", _utc_in(S.FINAL_DAYS + 1)
    st.save(tmp_path)  # before the last days, nothing without a fitted file
    assert FN.lines(tmp_path, S.load(tmp_path), led.records()) == []
    st.deadline = _utc_in(0)
    st.save(tmp_path)  # the deadline's own day still warns, with nothing on record but the ledger
    assert FN.lines(tmp_path, S.load(tmp_path), led.records())[0].startswith(
        "WARNING: no finals confirmed on Kaggle (0 days left).")


# ----------------------------------------------------------------------------- helpers after the deadline
def test_submission_rows_carry_the_private_score_and_the_team():
    from kgkit import kaggle_submissions as KS

    r = KS.row(N(ref=7, date=dt.datetime(2026, 10, 22, 13, 47), description="0026_a26-oai | x", file_name="s.csv",
                 public_score="0.957", private_score="0.941", status=N(name="COMPLETE"), team_name="solo"))
    assert (r["public_score"], r["private_score"], r["team_name"], r["date"]) == (0.957, 0.941, "solo",
                                                                                  "2026-10-22T13:47:00")
    assert r["digits"] == 3
    r = KS.row(N(ref=8, date=None, description=None, file_name=None, public_score="", private_score=None, status=None))
    assert r["public_score"] is None and r["private_score"] is None and r["team_name"] == "" and r["digits"] is None
    assert KS.row(N(public_score="0.930", private_score=None))["digits"] == 3  # a float would say 0.93


def test_medal_cutoffs_follow_kaggles_progression_table():
    assert FN.medal_cutoffs(6299) == {"gold": 22, "silver": 314, "bronze": 629}  # the issue's competition
    assert FN.medal_cutoffs(1000) == {"gold": 12, "silver": 50, "bronze": 100}
    assert FN.medal_cutoffs(999) == {"gold": 11, "silver": 50, "bronze": 100}
    assert FN.medal_cutoffs(500) == {"gold": 11, "silver": 50, "bronze": 100}
    assert FN.medal_cutoffs(150) == {"gold": 10, "silver": 30, "bronze": 60}
    assert FN.medal_cutoffs(50) == {"gold": 5, "silver": 10, "bronze": 20}


def test_best_of_n_spans_the_ways_a_tie_at_the_cut_can_be_broken():
    tied = [(0.958, 0.942), (0.958, 0.943), (0.958, 0.941), (0.950, 0.990)]
    assert FN.best_of_n(tied, 1, True) == (0.941, 0.943)
    assert FN.best_of_n(tied, 2, True) == (0.942, 0.943)
    assert FN.best_of_n(tied, 9, True) == (0.990, 0.990)  # more picks than files: all of them
    assert FN.best_of_n([(0.20, 0.30), (0.20, 0.25), (0.10, 0.40)], 2, False) == (0.30, 0.25)  # lower is better
    assert FN.best_of_n([(0.9, None)], 1, True) is None


def test_a_score_typed_with_more_digits_is_the_same_score():
    assert FN.same_score(0.9586, 0.959) and FN.same_score(0.96185, 0.96185)
    assert not FN.same_score(0.9586, 0.957) and not FN.same_score(None, 0.9) and not FN.same_score(0.9, None)
    assert FN.same_score(0.925, 0.93) and not FN.same_score(0.925, 0.93, 3)  # Kaggle showed 0.930: three decimals


def test_spearman_has_an_interval_and_knows_when_to_say_nothing():
    r = P.spearman([1, 2, 3, 4, 5, 6], [10, 20, 30, 40, 50, 60])
    assert r["rho"] == pytest.approx(1.0) and r["hi"] == pytest.approx(1.0) and r["lo"] is not None
    assert P.spearman([1, 2], [1, 2])["rho"] is None  # too few points
    assert P.spearman([1, 1, 1, 1, 1], [1, 2, 3, 4, 5])["rho"] is None  # a constant signal ranks nothing
    small = P.spearman([1, 2, 3, 4], [4, 3, 2, 1])
    assert small["rho"] == pytest.approx(-1.0) and small["lo"] is None  # no interval under MIN_CI points


# ----------------------------------------------------------------------------- a fake Kaggle after the deadline
SUBS = [  # ref, date, file, description, public, private
    (1, "2026-10-01T10:00:00", "0001_base.csv", "0001_base | first", "0.910", "0.900"),
    (2, "2026-10-02T10:00:00", "sub.csv", "0002 m2 lgbm", "0.930", "0.915"),  # linked by its leading number
    (3, "2026-10-03T10:00:00", "0003_m3.csv", "m3 again", "0.940", "0.925"),  # linked by its file name
    (4, "2026-10-04T10:00:00", "submission.csv", "0004_a16 | public recipe", "0.958", "0.942"),
    (5, "2026-10-05T10:00:00", "submission.csv", "0005_a17 | + s6fall", "0.958", "0.943"),
    (6, "2026-10-06T10:00:00", "submission.csv", "0006_a20 | + S6T", "0.958", "0.943"),
    (7, "2026-10-07T10:00:00", "submission.csv", "blend v3 by hand", "0.950", "0.935"),  # names no record
    (8, "2026-10-08T10:00:00", "submission.csv", "0003_m3 rerun", "0.941", "0.926"),  # 0003's newer submission
    (9, "2026-10-09T10:00:00", "tilt.csv", "0007 [public-LB fitted] tilt", "0.957", "0.930"),
]

FAKE_KAGGLE = textwrap.dedent("""\
    import datetime, json, os
    from types import SimpleNamespace as N
    DATA = json.load(open(os.environ['FAKE_KAGGLE']))
    class Client:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        @property
        def competitions(self): return N(competition_api_client=self)
        def list_submissions(self, r):
            assert r.competition_name == 'demo'
            rows = [N(ref=ref, date=datetime.datetime.fromisoformat(d), description=desc, file_name=f,
                      public_score=pub, private_score=priv if DATA['private'] else None, status=N(name='COMPLETE'),
                      team_name=DATA['team']) for ref, d, f, desc, pub, priv in DATA['subs']]
            if r.group == 2:
                return N(submissions=[x for x in rows if x.ref in DATA['selected']], next_page_token='')
            return N(submissions=rows, next_page_token='')
        def get_leaderboard(self, r):
            if DATA['lb_fail']: raise RuntimeError('leaderboard unavailable')
            board = DATA['public_board'] if r.override_public else DATA['board']
            page = int(r.page_token or 0)
            rows = board[page * r.page_size:(page + 1) * r.page_size]
            token = str(page + 1) if (page + 1) * r.page_size < len(board) else ''
            return N(submissions=[N(team_name=t, score=s) for t, s in rows], next_page_token=token)
    class KaggleApi:
        def authenticate(self): pass
        def build_kaggle_client(self): return Client()
    """)


def _board(teams, rank, team_score, winning="0.960"):
    """`teams` rows, best first: ours at `rank`; the others fall evenly from the winning score."""
    rows = [[f"team {i}", f"{float(winning) - (i - 1) * 0.017 / 119:.3f}"] for i in range(1, teams + 1)]
    rows[rank - 1] = ["my team", team_score]
    return rows


@pytest.fixture
def fake_kaggle(tmp_path_factory, monkeypatch):
    root = tmp_path_factory.mktemp("sdk")
    files = {
        "kaggle/__init__.py": "",
        "kaggle/api/__init__.py": "",
        "kaggle/api/kaggle_api_extended.py": FAKE_KAGGLE,
        "kagglesdk/__init__.py": "",
        "kagglesdk/competitions/__init__.py": "",
        "kagglesdk/competitions/types/__init__.py": "",
        "kagglesdk/competitions/types/competition_api_service.py": (
            "class ApiListSubmissionsRequest:\n    page_token = ''\n"
            "class ApiGetLeaderboardRequest:\n    page_token = ''\n    override_public = False\n"),
        "kagglesdk/competitions/types/competition_enums.py": (
            "class SubmissionGroup:\n    SUBMISSION_GROUP_ALL = 0\n    SUBMISSION_GROUP_SUCCESSFUL = 1\n"
            "    SUBMISSION_GROUP_SELECTED = 2\nclass SubmissionSortBy:\n    SUBMISSION_SORT_BY_DATE = 0\n"),
    }
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    monkeypatch.setenv("PYTHONPATH", str(root))
    monkeypatch.setattr(G, "kaggle_python", lambda: sys.executable)

    def configure(selected=(), private=True, team_score="0.943", lb_fail=False, rank=120):
        data = {"team": "my team", "subs": SUBS, "selected": list(selected), "private": private, "lb_fail": lb_fail,
                "board": _board(1500, rank, team_score), "public_board": _board(1500, 150, "0.958", "0.970")}
        (root / "data.json").write_text(json.dumps(data))
        monkeypatch.setenv("FAKE_KAGGLE", str(root / "data.json"))
    return configure


def _ended_ws(root, days=-2, **state):
    """Six records with their own CV, a public-LB-fitted file, two public scores typed by hand: 0002's disagrees
    with Kaggle's, 0004's has more digits than Kaggle shows."""
    S.CompetitionState(slug="demo", metric="auc", deadline=_utc_in(days), **state).save(root)
    led = Ledger(root)
    for name, cv in [("base", 0.90), ("m2", 0.92), ("m3", 0.93), ("a16", 0.940), ("a17", 0.941), ("a20", 0.939)]:
        led.log(name, cv)
    led.log("tilt", None, tags=["public-lb-fitted"])
    led.attach_lb("0002_m2", 0.925)
    led.attach_lb("0004_a16", 0.9581)
    return led


def _scored(desc: str, score: float, ago: dt.timedelta) -> dict:
    when = (dt.datetime.now(dt.timezone.utc) - ago).replace(tzinfo=None)  # the SDK's dates: naive UTC
    return {"date": when.isoformat(), "description": desc, "file": "a.csv", "public_score": score,
            "private_score": None, "digits": 4, "status": "COMPLETE"}


def _reads(monkeypatch, *reads):
    import time

    it = iter(reads)
    monkeypatch.setattr(FN, "live", lambda slug, **k: next(it))
    sleeps = []  # a clock that only sleeping moves
    monkeypatch.setattr(time, "sleep", sleeps.append)
    monkeypatch.setattr(time, "monotonic", lambda: float(sum(sleeps)))
    return sleeps


def test_sync_lb_wait_reads_kaggle_in_process_until_the_record_is_scored(tmp_path, monkeypatch, capsys):
    """#189: one background command instead of a model turn per poll. An older scored submission of the same record
    (a resubmit) does not end the wait; a failed read is retried."""
    _ended_ws(tmp_path, days=5)
    monkeypatch.chdir(tmp_path)
    old = _scored("0005_a17 first try", 0.9500, dt.timedelta(days=3))
    new = _scored("0005_a17 resubmit", 0.9612, dt.timedelta(minutes=1))
    sleeps = _reads(monkeypatch, ({"scored": [old], "selected": []}, None), (None, "timed out"),
                    ({"scored": [new, old], "selected": []}, None))
    cli.main(["ledger", "sync-lb", "--wait", "0005"])
    out = capsys.readouterr().out
    assert "0005_a17: Kaggle scored its submission." in out and sleeps == [cli_ledger.SYNC_WAIT_POLL_S] * 2
    assert Ledger(tmp_path).get("0005")["lb_public"] == 0.9612 and S.kaggle_list(tmp_path).exists()


def test_sync_lb_wait_gives_up_and_writes_nothing(tmp_path, monkeypatch, capsys):
    _ended_ws(tmp_path, days=5)
    monkeypatch.chdir(tmp_path)
    reads = [({"scored": [], "selected": []}, None)] * 3
    sleeps = _reads(monkeypatch, *reads)
    with pytest.raises(SystemExit, match=r"0005_a17: no scored submission names it after 2 min; nothing written.*"
                                         r"kaggle competitions submissions demo"):
        cli.main(["ledger", "sync-lb", "--wait", "0005", "--max-min", "2"])
    assert sleeps == [60, 60] and not S.kaggle_list(tmp_path).exists()  # read at 0, 60 and 120 s
    _reads(monkeypatch, *[(None, "not authenticated")] * 3)  # Kaggle itself fails: said at once, not at the timeout
    with pytest.raises(SystemExit, match=r"could not ask Kaggle for the submission list \(not authenticated\)"):
        cli.main(["ledger", "sync-lb", "--wait", "0005", "--max-min", "60"])
    with pytest.raises(SystemExit, match="--wait: "):
        cli.main(["ledger", "sync-lb", "--wait", "nope"])


def test_final_after_the_deadline_reports_the_outcome_when_nothing_was_selected(tmp_path, monkeypatch, capsys,
                                                                              fake_kaggle):
    _ended_ws(tmp_path)
    fake_kaggle()
    monkeypatch.chdir(tmp_path)
    data, err = FN.live("demo", leaderboard=True)
    assert err is None and data["leaderboard"]["team"] == "my team"
    assert data["leaderboard"]["shown"]["ranks"] == [120] and len(data["leaderboard"]["shown"]["scores"]) == 1500
    assert data["leaderboard"]["public"]["ranks"] == [150] and len(data["leaderboard"]["public"]["scores"]) == 200
    cli.main(["final"])
    out = capsys.readouterr().out
    assert f"The competition has ended ({_utc_in(-2)}). Kaggle lists 9 scored submission(s) for demo; 0 selected" in out
    assert ("Private leaderboard: rank 120 of 1,500 teams (top 8.0%), team score 0.94300, winning score 0.96000; "
            "public leaderboard rank 150 (0.95800).") in out
    assert "Medal zone by Kaggle's progression table, computed here: bronze (gold to rank 13 (0.95800), " in out
    assert "silver to rank 75 (0.94900), bronze to rank 150 (0.93900))" in out
    assert "  Tie: 7 teams share the team's shown score 0.94300 (ranks 117-123); no medal cut-off falls inside it." in out
    assert ("Competition ended; no finals were selected, so Kaggle auto-selected from the 2 best public score(s): 3 "
            "tie at the cut, and Kaggle's API can't tell which of the tied ones it took (public / private):") in out
    assert "If it stays so" not in out
    rows = [l for l in out.splitlines() if l.startswith("  0.95800 / ")]
    assert [l.split()[3] for l in rows] == ["0004_a16", "0005_a17", "0006_a20"]
    assert ("The team's private score 0.94300 matches 0005_a17, 0006_a20: Kaggle's picks included at least one of "
            "them.") in out
    assert "Best private score of any submission: 0.94300 (0005_a17, 0006_a20). The finals reached it." in out
    assert "Selecting finals (only the website" not in out and "Deadline:" not in out  # no steps after the deadline
    assert "next: `kgkit ledger sync-lb`" in out
    assert S.load(tmp_path).final_picks == []


def test_final_after_the_deadline_with_finals_selected(tmp_path, monkeypatch, capsys, fake_kaggle):
    _ended_ws(tmp_path)
    fake_kaggle(selected=[4, 7], team_score="0.942")
    monkeypatch.chdir(tmp_path)
    cli.main(["final"])
    out = capsys.readouterr().out
    assert "Selected as finals (2 of 2), public / private:" in out
    assert "Kaggle scores a team by the best private score among its finals: 0.94200." in out
    assert ("Best private score of any submission: 0.94300 (0005_a17, 0006_a20). The finals scored 0.94200, 0.00100 "
            "short of it.") in out
    assert "recorded final_picks = 0004_a16, sub:7 (confirmed on Kaggle)" in out


def test_final_after_the_deadline_before_private_scores_and_without_the_leaderboard(tmp_path, monkeypatch, capsys,
                                                                                    fake_kaggle):
    _ended_ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    fake_kaggle(private=False)
    cli.main(["final"])
    out = capsys.readouterr().out
    assert "No private scores yet: Kaggle shows them once the private leaderboard is final" in out
    assert "Medal zone" not in out and "Selecting finals" not in out
    # #71: the pool Kaggle took the finals from, not "if it stays so" or steps to select before the deadline
    assert ("Competition ended; no finals were selected, so Kaggle auto-selected from the 2 best public score(s): 3 "
            "tie at the cut, and Kaggle's API can't tell which of the tied ones it took:") in out
    assert [l.split()[1] for l in out.splitlines() if l.startswith("  0.95800  ")] == ["0004_a16", "0005_a17",
                                                                                      "0006_a20"]
    assert "If it stays so" not in out and "before " + _utc_in(-2) not in out

    fake_kaggle(lb_fail=True)
    cli.main(["final"])
    out = capsys.readouterr().out
    assert "Leaderboard not read (RuntimeError: leaderboard unavailable)." in out
    assert "Depending on how Kaggle broke the tie, the team scored 0.94300 privately" in out  # any 2 of 3 hold a 0.943

    monkeypatch.setattr(FN, "live", lambda slug, **kw: (None, "not authenticated"))
    cli.main(["final"])
    out = capsys.readouterr().out
    assert "The deadline has passed, but Kaggle could not be asked for the outcome (not authenticated)." in out
    assert "Selecting finals" not in out


# ----------------------------------------------------------------------------- ledger sync-lb and predictiveness
def test_sync_lb_attaches_every_score_kaggle_lists(tmp_path, monkeypatch, capsys, fake_kaggle):
    _ended_ws(tmp_path)
    fake_kaggle()
    monkeypatch.chdir(tmp_path)
    cli.main(["ledger", "sync-lb", "--dry-run"])
    out = capsys.readouterr().out
    assert "Kaggle lists 9 scored submission(s) for demo, 9 with a private score." in out
    assert "8 of them name 7 ledger record(s); would update 7:" in out and "dry run: nothing written" in out
    assert Ledger(tmp_path).get("0005")["lb_private"] is None and not S.kaggle_list(tmp_path).exists()

    cli.main(["ledger", "sync-lb"])
    out = capsys.readouterr().out
    recs = {r["id"]: r for r in Ledger(tmp_path).records()}
    assert (recs["0005_a17"]["lb_public"], recs["0005_a17"]["lb_private"]) == (0.958, 0.943)
    assert recs["0002_m2"]["lb_public"] == 0.93 and "public 0.930 (was 0.925), private 0.915" in out
    assert (recs["0004_a16"]["lb_public"], recs["0004_a16"]["lb_private"]) == (0.9581, 0.942)
    assert "0004_a16: kept lb_public 0.9581; Kaggle shows 0.958, the same score to the digits it gives" in out
    assert recs["0003_m3"]["lb_private"] == 0.926 and "0003_m3: 2 scored submissions name it" in out
    assert recs["0007_tilt"]["lb_private"] == 0.93  # fitted files keep their scores; predictiveness leaves them out
    assert "1 scored submission(s) name no ledger record:" in out and "blend v3 by hand" in out
    assert out.count("CV-LB correlation") == 1 and "next: kgkit ledger predictiveness" in out
    saved = json.loads(S.kaggle_list(tmp_path).read_text(encoding="utf-8"))
    assert len(saved["scored"]) == 9 and saved["selected"] == [] and saved["competition"] == "demo"

    cli.main(["ledger", "sync-lb"])  # a second run changes nothing
    assert "8 of them name 7 ledger record(s); updated 0." in capsys.readouterr().out


def test_predictiveness_ranks_the_signals_and_the_ways_of_picking(tmp_path, monkeypatch, capsys, fake_kaggle):
    _ended_ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="run `kgkit ledger sync-lb` first"):
        cli.main(["ledger", "predictiveness"])
    fake_kaggle()
    cli.main(["ledger", "sync-lb"])
    capsys.readouterr()
    cli.main(["ledger", "predictiveness", "--top", "3"])
    out = capsys.readouterr().out
    lines = {l.split("  ")[1].strip(): l for l in out.splitlines() if l.startswith("  ") and "  " in l[2:]}
    assert lines["every scored submission"].split()[3] == "8"  # nine scored, less the fitted file
    assert "records with their own validation score" in out and "top 3 of those by public score" in out
    assert "top 3 of those by validation score" in out
    assert "note: 1 public-LB-fitted submission(s) left out" in out
    assert "note: private scores tie: 5 distinct values among 6, as Kaggle rounds them" in out
    assert "best CV:" in out and "your finals:" in out and "none selected on Kaggle" in out
    assert "; Kaggle's rule when nothing is selected" in out
    assert " ".join(lines["best possible:"].split()) == "best possible: private 0.94300 (0005_a17, 0006_a20)"
    assert " ".join(lines["best CV:"].split()) == "best CV: private 0.94300"  # 0005 and 0004 (0.942), 0005 has 0.943
    assert "Public minus private (positive: private was worse): mean +0.01" in out and "over 8 submissions." in out

    pub = P.spearman([0.910, 0.930, 0.940, 0.958, 0.958, 0.958, 0.950, 0.941],
                     [0.900, 0.915, 0.925, 0.942, 0.943, 0.943, 0.935, 0.926])
    assert pub["rho"] > 0.9 and f"{pub['rho']:+.2f}" in lines["every scored submission"]


def test_predictiveness_shows_what_fitting_cost_and_the_rank_of_each_pick(tmp_path, monkeypatch, capsys, fake_kaggle):
    """#87: the fitted files left out of the correlations get a row of their own, and each way of picking gets the
    private rank it would have given, on the private board `kgkit final` cached."""
    _ended_ws(tmp_path)
    fake_kaggle()
    monkeypatch.chdir(tmp_path)
    cli.main(["ledger", "sync-lb"])
    capsys.readouterr()
    cli.main(["ledger", "predictiveness", "--top", "3"])
    out = capsys.readouterr().out
    assert "no private leaderboard cached, so no rank if picked: `kgkit final`" in out
    cli.main(["final"])
    out = capsys.readouterr().out
    board = FN.load_board(tmp_path, "demo")
    assert board["private"] and len(board["scores"]) == 1500 and board["ranks"] == [120] and board["by"] == "final"
    assert "  Private scores within 10 units (0.001) of the team's, teams per score:" in out
    assert "    0.943      7 team(s)  ranks 117-123  <- the team" in out
    assert "    0.949      7 team(s)  ranks 75-81  silver cut-off (rank 75)" in out
    cli.main(["ledger", "predictiveness", "--top", "3"])
    out = capsys.readouterr().out
    lines = {l.split(":")[0].strip(): " ".join(l.split()) for l in out.splitlines() if l.startswith("  ")}
    assert lines["best CV"] == "best CV: private 0.94300; rank 117-123 (tie) if picked"
    assert lines["best public, fitted included"].endswith("if picked; Kaggle's rule when nothing is selected")
    assert lines["best possible"] == "best possible: private 0.94300; rank 117-123 (tie) if picked (0005_a17, 0006_a20)"
    fitted = next(l for l in out.splitlines() if l.startswith("Public-LB-fitted submissions (1, left out above)"))
    assert "public minus private +0.02700" in fitted and "0007_tilt (public 0.95700), scored private 0.93000" in fitted
    assert "rank 207-214 (tie) had it been a final" in fitted and "no private leaderboard cached" not in out


def test_predictiveness_reports_public_tuned_submissions_apart(tmp_path, monkeypatch, capsys, fake_kaggle):
    """#86: where public stopped predicting private is visible when the public-tuned files have rows of their own."""
    led = _ended_ws(tmp_path)
    for i in ("0004", "0005", "0006"):
        led.tag(i, "public-tuned")
    fake_kaggle()
    monkeypatch.chdir(tmp_path)
    cli.main(["ledger", "sync-lb"])
    capsys.readouterr()
    cli.main(["ledger", "predictiveness", "--top", "3"])
    out = capsys.readouterr().out
    rows = {l.split("  ")[2].strip(): l.split() for l in out.splitlines() if l.startswith("    of those")}
    assert rows["of those, public-tuned"][3] == "3" and rows["of those, not public-tuned"][4] == "5"


def _finals_row(capsys):
    cli.main(["ledger", "predictiveness", "--top", "3"])
    out = capsys.readouterr().out
    return out, " ".join(next(l for l in out.splitlines() if l.strip().startswith("your finals:")).split())


def _saved_read_at(ws, at):
    """Kaggle's list as `sync-lb` saved it, read at ``at`` instead."""
    p = S.kaggle_list(ws)
    p.write_text(json.dumps({**json.loads(p.read_text(encoding="utf-8")), "read_at": at}), encoding="utf-8")


def test_predictiveness_says_when_and_by_what_the_finals_were_read(tmp_path, monkeypatch, capsys, fake_kaggle):
    """#162 in the post-mortem table: the finals row says which read of Kaggle's selection it scores, and when."""
    _ended_ws(tmp_path)
    fake_kaggle(selected=[4, 7])
    monkeypatch.chdir(tmp_path)
    cli.main(["ledger", "sync-lb"])
    capsys.readouterr()
    read = dt.datetime.strptime(json.loads(S.kaggle_list(tmp_path).read_text())["read_at"], "%Y-%m-%dT%H:%M:%SZ")
    _, row = _finals_row(capsys)
    assert row == (f"your finals: private 0.94200 (2 selected: 0004_a16, blend v3 by hand (ref 7); read "
                   f"{read:%Y-%m-%d %H:%M} UTC by `kgkit ledger sync-lb`)")


def test_predictiveness_scores_the_latest_read_of_the_finals(tmp_path, monkeypatch, capsys, fake_kaggle):
    """#162's repro: Kaggle's list was saved before the selection changed, and `kgkit final` read the new pair later.
    The table scored the older pair; it scores the latest read and names the older one."""
    day = _utc_in(-2)
    _ended_ws(tmp_path, final_picks=["0005_a17", "0004_a16"], final_picks_confirmed=f"{day} 07:02 UTC")
    fake_kaggle(selected=[4, 7])
    monkeypatch.chdir(tmp_path)
    cli.main(["ledger", "sync-lb"])
    _saved_read_at(tmp_path, f"{day}T05:10:00Z")
    capsys.readouterr()
    out, row = _finals_row(capsys)
    assert row == f"your finals: private 0.94300 (2 selected: 0005_a17, 0004_a16; read {day} 07:02 UTC by `kgkit final`)"
    assert (f"note: an earlier read of the selection ({day} 05:10 UTC by `kgkit ledger sync-lb`) listed 0004_a16, "
            "blend v3 by hand (ref 7): the later one is scored") in out


def test_predictiveness_calls_the_finals_stale_after_a_later_submission(tmp_path, monkeypatch, capsys, fake_kaggle):
    """A submission made after the latest read and before the deadline may have been selected: no private score is
    claimed for a pair that may not be the finals. A late submission (after the deadline) cannot be a final."""
    day = _utc_in(-2)
    _ended_ws(tmp_path)
    fake_kaggle(selected=[4, 7])
    monkeypatch.chdir(tmp_path)
    cli.main(["ledger", "sync-lb"])
    _saved_read_at(tmp_path, f"{day}T05:10:00Z")
    log = S.submissions_log(tmp_path)
    log.write_text(json.dumps({"time_utc": f"{_utc_in(-1)}T01:00:00Z", "competition": "demo", "file": "late.csv",
                               "status": "complete"}) + "\n")
    capsys.readouterr()
    assert "private 0.94200 (2 selected" in _finals_row(capsys)[1]
    with log.open("a") as f:
        f.write(json.dumps({"time_utc": f"{day}T08:00:00Z", "competition": "demo", "file": "b.csv",
                            "status": "complete"}) + "\n")
    assert _finals_row(capsys)[1] == (
        f"your finals: stale: the latest read of the selection ({day} 05:10 UTC by `kgkit ledger sync-lb`) predates "
        f"a submission at {day} 08:00 UTC: `kgkit ledger sync-lb` reads it again")


def test_predictiveness_never_scores_intended_picks_as_finals(tmp_path, monkeypatch, capsys, fake_kaggle):
    """Picks recorded with `kgkit config final_picks=` and never read back from Kaggle are an intention."""
    _ended_ws(tmp_path, final_picks=["0001_base", "0002_m2"])
    fake_kaggle()
    monkeypatch.chdir(tmp_path)
    cli.main(["ledger", "sync-lb"])
    capsys.readouterr()
    row = _finals_row(capsys)[1]
    assert row.startswith("your finals: none selected on Kaggle (read ") and "0001_base" not in row


def _lineage_ws(root):
    """`_ended_ws` with the decisions taken on it: base -> m2 -> m3 -> a16, then a17 kept and a20 discarded against
    a16, and one run compared with a17 that was never submitted."""
    led = _ended_ws(root)
    for rid, parent, decision in [("0002", "0001", "keep"), ("0003", "0002", "keep"), ("0004", "0003", "keep"),
                                  ("0005", "0004", "keep"), ("0006", "0004", "discard")]:
        led.decide(rid, decision, parent=parent)
    led.log("never_sent", 0.95, parent="0005_a17")
    return led


def test_predictiveness_measures_the_comparisons_the_decisions_were_taken_on(tmp_path, monkeypatch, capsys,
                                                                            fake_kaggle):
    """Each keep or discard compared a run with its parent. The level correlations say whether a signal ranked the
    runs; this says whether a CV gain over the parent came with a private gain, and what the decisions on those
    gains were worth, by the audit verdict of the run."""
    from kgkit import dag as D

    _lineage_ws(tmp_path)
    D.append_audit(tmp_path, "0005", "CLEAN", "full", by="validation-auditor")
    D.append_audit(tmp_path, "0006", "SUSPICIOUS", "full", by="validation-auditor")
    fake_kaggle()
    monkeypatch.chdir(tmp_path)
    cli.main(["ledger", "sync-lb"])
    capsys.readouterr()
    cli.main(["ledger", "predictiveness", "--top", "3"])
    out = capsys.readouterr().out
    assert ("Which comparisons predicted the private leaderboard: each run against the run it was compared with, "
            "over the 5 of 6 comparisons with both runs scored privately (a gain is positive when better):") in out
    rows = {l.split()[0] + " " + l.split()[1]: " ".join(l.split()) for l in out.splitlines()
            if l.startswith("  CV gain") or l.startswith("  public gain")}
    assert rows["CV gain"].startswith("CV gain 5 4 of 5 (80%) [")
    assert rows["public gain"].startswith("public gain 5 3 of 5 (60%) [")
    assert "  kept on the CV: private improved in 4 of 4" in out
    assert ("  discarded on the CV: private improved in 1 of 1 (changes turned down that would have helped "
            "privately)") in out
    assert ("  by the run's audit verdict, CV and private gain in the same direction: CLEAN 1 of 1; SUSPICIOUS 0 of 1; "
            "not audited 3 of 3") in out
    assert out.index("Which comparisons") < out.index("Picking 2 final(s)")


def test_predictiveness_has_no_comparison_table_without_decisions(tmp_path, monkeypatch, capsys, fake_kaggle):
    _ended_ws(tmp_path)
    fake_kaggle()
    monkeypatch.chdir(tmp_path)
    cli.main(["ledger", "sync-lb"])
    capsys.readouterr()
    cli.main(["ledger", "predictiveness"])
    assert "Which comparisons" not in capsys.readouterr().out


def _rec(rid, cv, pub, prv, parent=None, **kw):
    return {"id": rid, "cv": cv, "lb_public": pub, "lb_private": prv, "parent": parent, **kw}


def test_comparison_points_skip_what_is_not_a_comparison_of_scores():
    """A screen, a fitted file, a control or seed re-run, and a run on other folds are no CV comparison; a run with
    no private score counts toward the total only. Gains are signed so that positive is better (lower-is-better
    metrics too)."""
    from kgkit import dag as D

    recs = [_rec("0001_a", 0.50, 0.50, 0.50, folds_hash="f1"),
            _rec("0002_b", 0.40, 0.45, 0.48, "0001_a", folds_hash="f1", decision="keep"),
            _rec("0003_c", 0.45, None, None, "0001_a", folds_hash="f1"),
            _rec("0004_screen", 0.30, 0.4, 0.4, "0001_a", fidelity={"rows": 0.1}),
            _rec("0005_fit", 0.30, 0.4, 0.4, "0001_a", tags=["public-lb-fitted"]),
            _rec("0006_ctrl", 0.50, 0.5, 0.5, "0001_a", control_of="0001_a"),
            _rec("0007_other", 0.30, 0.4, 0.4, "0001_a", folds_hash="f2")]
    pts, total = P.comparison_points(recs, D.Graph(recs, []), holdout=False, greater=False)
    assert total == 2
    assert [p["child"] for p in pts] == ["0002_b"]
    assert pts[0]["cv"] == pytest.approx(0.10) and pts[0]["public"] == pytest.approx(0.05)
    assert pts[0]["private"] == pytest.approx(0.02) and pts[0]["decision"] == "keep" and pts[0]["verdict"] is None


def test_comparison_lines_leave_private_ties_out_of_the_shares():
    pts = [{"cv": 0.01, "public": 0.01, "private": 0.0, "decision": "keep", "verdict": None},
           {"cv": 0.01, "public": -0.01, "private": 0.02, "decision": "keep", "verdict": None}]
    out = "\n".join(P.comparison_lines(pts, 2, "CV"))
    assert " ".join(next(l for l in out.splitlines() if l.startswith("  CV gain")).split()).startswith(
        "CV gain 1 1 of 1 (100%) [")
    assert "  kept on the CV: private improved in 1 of 2 (1 no change)" in out
    assert ("  note: 1 comparison(s) with no private change (Kaggle rounds private scores) left out of the shares"
            in out)
    assert "neighbouring" not in out and "audit verdict" not in out
    assert P.comparison_lines([], 0, "CV") == []
    assert P.comparison_lines([], 4, "CV") == [
        "", "Comparisons: none of the 4 comparisons has both runs scored privately (only a submitted run has a private "
            "score)."]


def test_a_family_is_the_model_else_the_kind_of_change():
    from kgkit import lineage as L

    assert L.family({"model": "avg_blend", "change": {"kind": "blend"}}) == "avg_blend"
    assert L.family({"model": "", "change": {"kind": "features", "summary": "lags"}}) == "features"
    assert L.family({"change": "free text"}) is None and L.family({}) is None


def _hedges_and_stacks():
    """#163's s6e11 post-mortem, as comparison points: six 50/50 hedges with a leaky public stack gained 4-11e-5 in
    CV and on public and lost 42-49e-5 on private; the plain stacks' gains held."""
    hedges = [{"cv": c * 1e-5, "public": p * 1e-5, "private": -q * 1e-5, "decision": "keep", "verdict": None,
               "family": "avg_blend"} for c, p, q in [(4, 5, 42), (6, 7, 45), (7, 6, 44), (9, 10, 47), (10, 9, 49),
                                                      (11, 11, 46)]]
    stacks = [{"cv": c * 1e-5, "public": c * 1e-5, "private": c * 1e-5, "decision": "keep", "verdict": None,
               "family": "stack"} for c in (4, 5, 4, 5, 6, 4, 5, 7, 4, 5, 6)]
    return hedges, stacks


def test_comparison_lines_break_the_comparisons_down_by_family():
    """#163: the hedges' CV gains never held on private; over all comparisons that is one share among many, by
    family it is the finding."""
    hedges, stacks = _hedges_and_stacks()
    out = P.comparison_lines(hedges + stacks, 17, "CV")
    rows = {l.split()[0]: " ".join(l.split()) for l in out if l.startswith("    ")}
    assert ("  by family (the run's model, else its kind of change): the range of each gain over the parent, and how "
            "many improved privately") in out
    assert rows["avg_blend"] == ("avg_blend 6 CV +0.00004..+0.00011 public +0.00005..+0.00011 private "
                                 "-0.00049..-0.00042 private improved 0 of 6 <- the CV gains never held on private")
    assert rows["stack"] == ("stack 11 CV +0.00004..+0.00007 public +0.00004..+0.00007 private +0.00004..+0.00007 "
                             "private improved 11 of 11")
    assert not any("by family" in l for l in P.comparison_lines(stacks, 11, "CV"))  # one family: the totals say it


def test_family_lines_name_the_family_that_sinks_the_correlation():
    """#163: CV -> private was +0.25 over 19 records; the 11 plain stacks alone gave 0.99. Leaving the hedges out
    moves the correlation outside the interval over every record, and the table says so."""
    stacks = [{"name": f"s{i}", "cv": 0.950 + i * 5e-5, "public": 0.95 + i * 5e-5, "private": 0.940 + i * 5e-5,
               "family": "stack"} for i in range(11)]
    hedges = [{"name": f"h{i}", "cv": 0.9506 + i * 2e-5, "public": 0.9506, "private": 0.9396 - i * 1e-5,
               "family": "avg_blend"} for i in range(6)]
    out = P.family_lines(stacks + hedges, "CV")
    assert out[0] == ("  by family, CV -> private over the records with their own validation score (each family, "
                      "then every other record without it):")
    rows = {l[4:30].strip(): " ".join(l.split()) for l in out[1:]}
    assert rows["stack"].startswith("stack 11 +1.00")
    assert rows["avg_blend"].startswith("avg_blend 6 -1.00")
    assert rows["without avg_blend"].startswith("without avg_blend 11 +1.00 [")
    assert rows["without avg_blend"].endswith("<- outside the interval over every record: this family moves it")
    allrho = P.spearman([p["cv"] for p in stacks + hedges], [p["private"] for p in stacks + hedges])
    assert allrho["hi"] < 1.0
    assert P.family_lines(stacks, "CV") == []  # one family: the table above says it


def test_predictiveness_shows_the_families_of_the_comparisons(tmp_path, monkeypatch, capsys, fake_kaggle):
    led = _lineage_ws(tmp_path)
    for rid in ("0002", "0003", "0004", "0005"):
        led.update(rid, model="stack")
    led.update("0006", change={"summary": "hedge with a public stack", "kind": "blend"})
    fake_kaggle()
    monkeypatch.chdir(tmp_path)
    cli.main(["ledger", "sync-lb"])
    capsys.readouterr()
    cli.main(["ledger", "predictiveness", "--top", "3"])
    out = capsys.readouterr().out
    rows = {l.split()[0]: " ".join(l.split()) for l in out.splitlines() if l.startswith("    ")}
    assert rows["stack"].startswith("stack 4 CV +0.00100..+0.02000") and rows["stack"].endswith("improved 4 of 4")
    assert rows["blend"].startswith("blend 1 CV -0.00100")
    level = out[out.index("by family, CV -> private"):out.index("Which comparisons")]
    assert "    without blend " in level and "    without stack " not in level  # 2 records left: no correlation


def test_predictiveness_figures_or_why_not(tmp_path, monkeypatch, capsys, fake_kaggle):
    _ended_ws(tmp_path, validation="holdout+lb")
    fake_kaggle()
    monkeypatch.chdir(tmp_path)
    cli.main(["ledger", "sync-lb"])
    capsys.readouterr()
    monkeypatch.setitem(sys.modules, "matplotlib", None)  # as if it were not installed
    cli.main(["ledger", "predictiveness", "--plot", "figs"])
    out = capsys.readouterr().out
    assert "holdout -> private" in out and "best holdout:" in out
    assert "figures not written: matplotlib is not installed (pip install matplotlib)" in out


def test_predictiveness_writes_the_figures(tmp_path, monkeypatch, capsys, fake_kaggle):
    pytest.importorskip("matplotlib")
    _ended_ws(tmp_path)
    fake_kaggle()
    monkeypatch.chdir(tmp_path)
    cli.main(["ledger", "sync-lb"])
    cli.main(["ledger", "predictiveness", "--plot", "figs"])
    assert "wrote " in capsys.readouterr().out
    assert {p.name for p in (tmp_path / "figs").iterdir()} == {"public_vs_private.png", "private_over_time.png",
                                                               "cv_vs_private.png"}  # no decisions: no comparisons


def test_predictiveness_plots_the_comparisons(tmp_path, monkeypatch, capsys, fake_kaggle):
    """The comparisons table as a figure: each run's CV gain over its parent against its private gain, kept and
    discarded runs marked apart."""
    pytest.importorskip("matplotlib")
    _lineage_ws(tmp_path)
    fake_kaggle()
    monkeypatch.chdir(tmp_path)
    cli.main(["ledger", "sync-lb"])
    cli.main(["ledger", "predictiveness", "--plot", "figs"])
    assert "cv_gain_vs_private_gain.png" in capsys.readouterr().out
    assert (tmp_path / "figs" / "cv_gain_vs_private_gain.png").stat().st_size > 0


# ----------------------------------------------------------------------------- #71: the brief and the router after the deadline
def _hook_context(plugin_root, script, payload, home):
    env = {**os.environ, "HOME": str(home), "USERPROFILE": str(home)}
    r = subprocess.run([sys.executable, str(plugin_root / "hooks" / script)], capture_output=True, env=env,
                       input=json.dumps(payload), text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"] if r.stdout.strip() else None


def _brief(plugin_root, ws, home):
    return _hook_context(plugin_root, "session_start.py", {"hook_event_name": "SessionStart", "cwd": str(ws)}, home)


def _ask(plugin_root, ws, home, prompt, session=None):
    return _hook_context(plugin_root, "prompt_router.py", {
        "hook_event_name": "UserPromptSubmit", "prompt": prompt, "cwd": str(ws),
        "session_id": session or uuid.uuid4().hex}, home)


def test_deadline_line_after_the_deadline_says_how_long_ago():
    st = S.CompetitionState(slug="demo", deadline=_utc_in(-11))
    assert S.deadline_line(st).startswith(f"deadline {_utc_in(-11)} (ended 11 days ago; phase: ENDED")
    st.deadline = _utc_in(-1)
    assert "(ended 1 day ago; phase: ENDED" in S.deadline_line(st)
    st.deadline = _utc_in(0)
    assert "(0 days left; phase: FINAL DAYS" in S.deadline_line(st)


def test_the_brief_after_the_deadline_is_a_short_ended_checklist(tmp_path, monkeypatch, capsys, plugin_root,
                                                               fake_kaggle):
    """The issue: eleven days after the deadline the brief still nagged about folds, today's submissions, the GPU
    quota and inference budgets. After the deadline it says what is left to do instead."""
    ws, home = tmp_path / "ws", tmp_path / "home"
    ws.mkdir(), home.mkdir()
    _ended_ws(ws, days=-11, code_competition=True, runtime_limit_hours=9, internet_allowed=False)
    from kgkit.backlog import Backlog

    Backlog(ws).add("try a bigger backbone")
    (ws / ".kaggle-gm" / "gpu_quota.json").write_text(json.dumps(
        {"used_h": 10, "remaining_h": 20, "total_h": 30, "refresh_at": "2099-01-03T00:00:00Z",
         "fetched_at": "2026-01-01T00:00:00Z"}))
    ctx = _brief(plugin_root, ws, home)
    assert f"deadline {_utc_in(-11)} (ended 11 days ago; phase: ENDED" in ctx and "-11 days left" not in ctx
    for nag in ("folds.csv", "Submissions logged today", "Kaggle GPU quota", "budget inference early",
                "Backlog top", "No accepted baseline", "validate before submitting"):
        assert nag not in ctx, nag
    assert "Ledger: 7 experiments; best CV 0.94100 (0005_a17)" in ctx
    lines = ctx.splitlines()
    head = lines.index("After the competition (the CV, submission and GPU checks are off):")
    assert lines[head + 1:head + 6] == [
        "  - Final standing: not read yet: `kgkit final` reads it once the private leaderboard is out.",
        "  - Finals: not checked since the deadline: `kgkit final` says what was selected, or what Kaggle "
        "auto-selected.",
        "  - Post-mortem: reports/postmortem.md not written yet: run /kg-postmortem.",
        "  - Repo: not audited for competition data: `kgkit audit-repo` before anything goes public "
        "(/kg-showcase runs it).",
        "  - Lessons: none for demo in ~/.kaggle-gm/lessons.md yet (/kg-postmortem appends them).",
    ]

    # `kgkit final` caches the standing and what Kaggle selected; the rest comes from files the steps write
    fake_kaggle()
    monkeypatch.chdir(ws)
    cli.main(["final"])
    capsys.readouterr()
    (ws / "reports").mkdir()
    (ws / "reports" / "postmortem.md").write_text("# Post-mortem\n")
    (ws / ".kaggle-gm" / "local").mkdir(exist_ok=True)
    (ws / ".kaggle-gm" / "local" / "audit.json").write_text(json.dumps(  # kgkit.audit.cache_path
        {"at": "2026-11-01T10:00:00Z", "public": True, "leaks": [], "checks": [], "unignored": []}))
    (home / ".kaggle-gm").mkdir()
    (home / ".kaggle-gm" / "lessons.md").write_text("## demo (2026)\n- freeze folds on day one\n")
    ctx = _brief(plugin_root, ws, home)
    lines = ctx.splitlines()
    head = lines.index("After the competition (the CV, submission and GPU checks are off):")
    today = dt.datetime.now(dt.timezone.utc).date().isoformat()
    read = _read_at(ws)
    assert lines[head + 1:head + 6] == [
        f"  - Final standing: private rank 120 of 1,500 teams (top 8.0%), score 0.94300, bronze zone by Kaggle's "
        f"table (computed), 7 teams tied on that score at ranks 117-123 (`kgkit final` of {today}).",
        f"  - Finals: none were selected (read {read} by `kgkit final`), so Kaggle auto-selected from 0004_a16, "
        "0005_a17, 0006_a20 (tied at the cut: the API can't tell which it took).",
        "  - Post-mortem: reports/postmortem.md written.",
        "  - Repo: the repo is PUBLIC; audit of 2026-11-01 found no competition data.",
        "  - Lessons: appended to ~/.kaggle-gm/lessons.md.",
    ]

    fake_kaggle(selected=[4, 5])  # with finals selected: which ones
    cli.main(["final"])
    capsys.readouterr()
    assert (f"  - Finals: 2 of 2 selected on Kaggle (read {_read_at(ws)} by `kgkit final`): 0004_a16, 0005_a17."
            in _brief(plugin_root, ws, home).splitlines())


def _read_at(ws):
    """When ``standing.json`` was read, as the brief prints it."""
    at = json.loads((ws / ".kaggle-gm" / "standing.json").read_text())["at"]
    return dt.datetime.strptime(at, "%Y-%m-%dT%H:%M:%SZ").strftime("%Y-%m-%d %H:%M UTC")


def _cached_standing(ws, selected, at="2026-11-30T05:10:00Z", by="standing", auto=()):
    """A ``standing.json`` as ``kgkit standing`` writes it before the private leaderboard is out."""
    (ws / ".kaggle-gm" / "standing.json").write_text(json.dumps(
        {"slug": "demo", "at": at, "n": 2, "selected": list(selected), "auto": list(auto), "tied": False,
         "private": False, "board_read": True, "rank": 40, "teams": 1500, "complete": True, "score": 0.958,
         "medal": None, "cutoffs": None, "tie": None, "by": by}))


def _finals_line(ws):
    return next(l for l in FN.ended_lines(ws, S.load(ws)) if l.startswith("  - Finals:"))


def test_the_ended_brief_says_when_and_by_what_the_finals_were_read(tmp_path):
    """#162: the brief listed the finals as "selected on Kaggle" with no date, so a pair read before the last change
    looked current. It names the command that read them and when."""
    S.CompetitionState(slug="demo", metric="auc", deadline="2026-11-30").save(tmp_path)
    _cached_standing(tmp_path, ["0153_hedge", "0152_stack"])
    assert _finals_line(tmp_path) == ("  - Finals: 2 of 2 selected on Kaggle (read 2026-11-30 05:10 UTC by "
                                      "`kgkit standing`): 0153_hedge, 0152_stack.")
    st = S.load(tmp_path)  # the same pair confirmed later: still current
    st.final_picks, st.final_picks_confirmed = ["0152_stack", "0153_hedge"], "2026-11-30 07:02 UTC"
    st.save(tmp_path)
    assert "selected on Kaggle (read 2026-11-30 05:10 UTC by `kgkit standing`)" in _finals_line(tmp_path)


def test_the_ended_brief_calls_finals_stale_after_a_later_selection_change(tmp_path, plugin_root):
    """#162's repro: `kgkit standing` cached 0153 + 0152 at 05:10, the user changed the selection to 0217 + 0152 and
    `kgkit final` confirmed it at 07:02, then the deadline passed. The brief said 0153 + 0152 "selected on Kaggle"."""
    ws, home = tmp_path / "ws", tmp_path / "home"
    ws.mkdir(), home.mkdir()
    S.CompetitionState(slug="demo", metric="auc", deadline="2026-11-30", final_picks=["0217_blend", "0152_stack"],
                       final_picks_confirmed="2026-11-30 07:02 UTC").save(ws)
    _cached_standing(ws, ["0153_hedge", "0152_stack"])
    line = ("  - Finals: stale: the cached standing (read 2026-11-30 05:10 UTC by `kgkit standing`) predates "
            "Kaggle's selection as `kgkit final` read it at 2026-11-30 07:02 UTC: run `kgkit final` for "
            "the finals Kaggle has.")
    assert _finals_line(ws) == line
    assert line in _brief(plugin_root, ws, home).splitlines()
    _cached_standing(ws, [], auto=["0153_hedge", "0152_stack"])  # an auto-selected pool is just as stale
    assert _finals_line(ws) == line


def test_the_ended_brief_calls_finals_stale_after_a_later_submission(tmp_path):
    """A submission after the standing was read may have been selected, or changed what Kaggle auto-selects. One
    made after the deadline (a late submission) cannot be a final."""
    S.CompetitionState(slug="demo", metric="auc", deadline="2026-11-30").save(tmp_path)
    _cached_standing(tmp_path, ["0153_hedge", "0152_stack"])
    log = S.submissions_log(tmp_path)
    late = {"time_utc": "2026-12-01T01:00:00Z", "competition": "demo", "file": "late.csv", "status": "complete"}
    failed = {"time_utc": "2026-11-30T09:00:00Z", "competition": "demo", "file": "x.csv", "status": "failed"}
    log.write_text(json.dumps(late) + "\n" + json.dumps(failed) + "\n")
    assert "selected on Kaggle (read 2026-11-30 05:10 UTC" in _finals_line(tmp_path)
    sub = {"time_utc": "2026-11-30T08:00:00Z", "competition": "demo", "file": "b.csv", "status": "complete"}
    with log.open("a") as f:
        f.write(json.dumps(sub) + "\n")
    assert _finals_line(tmp_path) == (
        "  - Finals: stale: the cached standing (read 2026-11-30 05:10 UTC by `kgkit standing`) predates a "
        "submission at 2026-11-30 08:00 UTC: run `kgkit final` for the finals Kaggle has.")


def _saved_list(ws, read_at, selected):
    """Kaggle's list as `kgkit ledger sync-lb` saves it, with ``selected`` as the descriptions of the finals."""
    rows = [{"ref": i + 1, "description": d, "file": "submission.csv", "public_score": "0.958",
             "private_score": "0.943"} for i, d in enumerate(selected)]
    S.kaggle_list(ws).write_text(json.dumps({"competition": "demo", "read_at": read_at, "selected": rows,
                                             "scored": rows}), encoding="utf-8")


def test_the_ended_brief_calls_finals_stale_after_a_later_sync_lb_read(tmp_path):
    """`kgkit ledger sync-lb` reads Kaggle's selection too: a later read of other finals makes the cached standing
    stale, as a later `kgkit final` does. A later read of the same finals does not."""
    S.CompetitionState(slug="demo", metric="auc", deadline="2026-11-30").save(tmp_path)
    _cached_standing(tmp_path, ["0153_hedge", "0152_stack"])
    _saved_list(tmp_path, "2026-11-30T07:30:00Z", ["0152_stack | lm5", "0153_hedge | widelm"])
    assert "selected on Kaggle (read 2026-11-30 05:10 UTC by `kgkit standing`)" in _finals_line(tmp_path)
    _saved_list(tmp_path, "2026-11-30T07:30:00Z", ["0217_blend | final", "0152_stack | lm5"])
    assert _finals_line(tmp_path) == (
        "  - Finals: stale: the cached standing (read 2026-11-30 05:10 UTC by `kgkit standing`) predates Kaggle's "
        "selection as `kgkit ledger sync-lb` read it at 2026-11-30 07:30 UTC: run `kgkit final` for the "
        "finals Kaggle has.")


def test_the_ended_brief_reads_the_finals_from_sync_lb_without_a_standing(tmp_path):
    """No standing cached: the latest of `kgkit final`'s confirmation and `sync-lb`'s list says what was selected."""
    S.CompetitionState(slug="demo", metric="auc", deadline="2026-11-30", final_picks=["0153_hedge", "0152_stack"],
                       final_picks_confirmed="2026-11-29 10:00 UTC").save(tmp_path)
    _saved_list(tmp_path, "2026-12-01T02:00:00Z", ["0217_blend | final", "0152_stack | lm5"])
    assert _finals_line(tmp_path) == ("  - Finals: 0217_blend, 0152_stack selected on Kaggle (read 2026-12-01 02:00 "
                                      "UTC by `kgkit ledger sync-lb`): `kgkit final` reports how they did.")
    _saved_list(tmp_path, "2026-12-01T02:00:00Z", [])
    assert _finals_line(tmp_path) == ("  - Finals: none were selected (read 2026-12-01 02:00 UTC by `kgkit ledger "
                                      "sync-lb`): `kgkit final` says what Kaggle auto-selected.")
    _saved_list(tmp_path, "2026-11-28T02:00:00Z", ["0217_blend | final"])  # older than the confirmation
    assert "0153_hedge, 0152_stack selected on Kaggle (read 2026-11-29 10:00 UTC by `kgkit final`)" in _finals_line(
        tmp_path)


def test_the_ended_brief_never_shows_a_recommendation_as_kaggles_selection(tmp_path):
    """`kgkit final pick` recommends a set (final_pick.json) and `kgkit config final_picks=` records an intention:
    neither is what Kaggle has selected, so the brief never lists them as such."""
    S.CompetitionState(slug="demo", metric="auc", deadline="2026-11-30", final_picks=["0153_hedge", "0152_stack"]).save(
        tmp_path)
    (tmp_path / ".kaggle-gm" / FN.PICK_FILE).write_text(json.dumps(
        {"slug": "demo", "ids": ["0153_hedge", "0152_stack"], "when": "2026-11-25"}))
    line = _finals_line(tmp_path)
    assert "selected on Kaggle" not in line and "0153_hedge" not in line
    st = S.load(tmp_path)  # confirmed by `kgkit final`, no standing cached: says when that read was
    st.final_picks, st.final_picks_confirmed = ["0217_blend", "0152_stack"], "2026-11-30 07:02 UTC"
    st.save(tmp_path)
    assert _finals_line(tmp_path) == ("  - Finals: 0217_blend, 0152_stack selected on Kaggle (read 2026-11-30 07:02 "
                                      "UTC by `kgkit final`): `kgkit final` reports how they did.")


def test_a_tie_across_a_medal_cut_off_is_named(tmp_path, monkeypatch, capsys, plugin_root, fake_kaggle):
    """#72: 287 teams tied at 0.943, and the 5% line fell inside the tie: silver or bronze took 32 paged calls of
    `kaggle competitions leaderboard --show` to find out. `kgkit standing` reads the private leaderboard in one go and
    says how many teams share the team's score and which medal cut-off falls inside the tie; `kgkit final` says the
    same, and the brief repeats it."""
    ws, home = tmp_path / "ws", tmp_path / "home"
    ws.mkdir(), home.mkdir()
    _ended_ws(ws)
    fake_kaggle(rank=78, team_score="0.949")  # ranks 75-81 show 0.949; silver ends at rank 75 of 1,500
    monkeypatch.chdir(ws)
    cli.main(["standing"])
    out = capsys.readouterr().out
    assert ("Private leaderboard: rank 78 of 1,500 teams (top 5.2%), team score 0.94900, winning score 0.96000; "
            "public leaderboard rank 150 (0.95800).") in out
    assert ("Medal zone by Kaggle's progression table, computed here: bronze (gold to rank 13 (0.95800), silver to "
            "rank 75 (0.94900), bronze to rank 150 (0.93900))") in out
    assert ("  Tie: 7 teams share the team's shown score 0.94900 (ranks 75-81), and the silver cut-off (rank 75) falls "
            "inside it: the team, at rank 78, is 3 places short of it. Kaggle's order within the tie decides; the API "
            "shows scores rounded, so that order cannot be checked here.") in out
    assert "cached in .kaggle-gm/standing.json" in out
    cached = json.loads((ws / ".kaggle-gm" / "standing.json").read_text())
    assert cached["tie"] == [75, 81] and cached["medal"] == "bronze"
    assert cached["cutoffs"] == {"gold": [13, 0.958], "silver": [75, 0.949], "bronze": [150, 0.939]}
    today = dt.datetime.now(dt.timezone.utc).date().isoformat()
    assert (f"  - Final standing: private rank 78 of 1,500 teams (top 5.2%), score 0.94900, bronze zone by Kaggle's "
            f"table (computed), 7 teams tied on that score at ranks 75-81, across the silver cut-off at rank 75 "
            f"(`kgkit standing` of {today}).") in _brief(plugin_root, ws, home).splitlines()

    fake_kaggle(rank=147, team_score="0.939")  # ranks 145-151 show 0.939; bronze ends at 150, inside by Kaggle's order
    cli.main(["final"])
    out = capsys.readouterr().out
    assert ("  Tie: 7 teams share the team's shown score 0.93900 (ranks 145-151), and the bronze cut-off (rank 150) "
            "falls inside it: the team, at rank 147, is inside it with 3 places to spare.") in out
    fake_kaggle(rank=75, team_score="0.949")
    cli.main(["standing"])
    assert "the team, at rank 75, is inside it with no place to spare." in capsys.readouterr().out


def test_standing_before_the_deadline_and_outside_a_workspace(tmp_path, monkeypatch, capsys, fake_kaggle):
    """Before the private leaderboard: the shown (public) rank and the tie, no medal zone. With --competition and no
    workspace: printed, nothing written."""
    ws = tmp_path / "ws"
    ws.mkdir()
    _ended_ws(ws, days=5)
    fake_kaggle(private=False)
    monkeypatch.chdir(ws)
    cli.main(["standing"])
    out = capsys.readouterr().out
    assert "Leaderboard (public until the private one is out): rank 120 of 1,500 teams (top 8.0%)" in out
    assert "  Tie: 7 teams share the team's shown score 0.94300 (ranks 117-123)." in out
    assert "Medal zone" not in out and "cut-off" not in out

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    fake_kaggle()
    cli.main(["standing", "--competition", "demo"])
    out = capsys.readouterr().out
    assert "Private leaderboard: rank 120 of 1,500 teams" in out and "cached" not in out
    assert list(elsewhere.iterdir()) == []

    monkeypatch.setattr(FN, "live", lambda slug, **kw: (None, "not authenticated"))
    with pytest.raises(SystemExit, match="could not read the leaderboard of demo: not authenticated"):
        cli.main(["standing", "--competition", "demo"])


def test_tie_block_is_the_run_of_equal_scores_around_a_rank():
    scores = [0.96, 0.95, 0.95, 0.95, 0.94, None, None]
    assert FN.tie_block(scores, 1) == (1, 1)
    assert FN.tie_block(scores, 3) == (2, 4)
    assert FN.tie_block(scores, 4) == (2, 4)
    assert FN.tie_block(scores, 6) == (6, 6)  # unscored rows tie with nothing


def test_the_standing_before_the_private_leaderboard_is_out(tmp_path, monkeypatch, capsys, plugin_root, fake_kaggle):
    ws, home = tmp_path / "ws", tmp_path / "home"
    ws.mkdir(), home.mkdir()
    _ended_ws(ws, days=-1)
    fake_kaggle(private=False)
    monkeypatch.chdir(ws)
    cli.main(["final"])
    capsys.readouterr()
    today = dt.datetime.now(dt.timezone.utc).date().isoformat()
    assert (f"  - Final standing: the private leaderboard was not out at the last check ({today}): run "
            "`kgkit final` again.") in _brief(plugin_root, ws, home).splitlines()


def test_the_router_after_the_deadline_falls_back_to_the_postmortem(tmp_path, plugin_root):
    """The issue: a question about updating the README loaded grandmaster-playbook eleven days after the deadline."""
    ws, home = tmp_path / "ws", tmp_path / "home"
    ws.mkdir(), home.mkdir()
    S.CompetitionState(slug="demo", metric="auc", deadline=_utc_in(-11)).save(ws)
    ctx = _ask(plugin_root, ws, home, "what now?")
    assert "kaggle-grandmaster:kg-postmortem" in ctx and "grandmaster-playbook" not in ctx
    ctx = _ask(plugin_root, ws, home, "update README.md with what we did")
    assert "suggest the user run `/kg-showcase`" in ctx and "grandmaster-playbook" not in ctx
    ctx = _ask(plugin_root, ws, home, "is a +0.002 gain real or noise?")  # a playbook question is still one
    assert "kaggle-grandmaster:grandmaster-playbook" in ctx

    S.CompetitionState(slug="demo", metric="auc", deadline=_utc_in(30)).save(ws)  # mid-competition: unchanged
    assert "kaggle-grandmaster:grandmaster-playbook" in _ask(plugin_root, ws, home, "what now?")


def test_the_last_day_reminds_how_many_finals_are_selected(tmp_path, plugin_root):
    """The issue: /kg-final wrote a recommendation the day before, and nothing reminded the user on the last day
    that no final was ticked. On the deadline's day every session gets one reminder, whatever the prompt."""
    ws, home = tmp_path / "ws", tmp_path / "home"
    ws.mkdir(), home.mkdir()
    st = S.CompetitionState(slug="demo", metric="auc", deadline=_utc_in(0), final_picks=["0003_a", "0004_b"])
    st.save(ws)
    sid = uuid.uuid4().hex
    ctx = _ask(plugin_root, ws, home, "make the plots prettier", session=sid)
    line = next(l for l in ctx.splitlines() if "Last day" in l)
    assert line.startswith(f"[kaggle-grandmaster] Last day (deadline {_utc_in(0)} 23:59 UTC): 0 of 2 finals selected "
                           "on Kaggle (`kgkit final`).")
    assert "Intended picks (NOT confirmed on Kaggle): 0003_a, 0004_b." in line
    assert "https://www.kaggle.com/competitions/demo/submissions" in line
    again = _ask(plugin_root, ws, home, "and the colours too", session=sid)  # once per session
    assert again is None or "Last day" not in again
    assert _ask(plugin_root, ws, home, "/kaggle-grandmaster:kg-status") is None  # slash commands stay untouched

    st.final_picks, st.final_picks_confirmed = ["0003_a"], "2026-11-06 09:00 UTC"
    st.save(ws)
    assert "1 of 2 finals selected on Kaggle (checked 2026-11-06 09:00 UTC" in _ask(plugin_root, ws, home, "hi")
    st.final_picks = ["0003_a", "0004_b"]
    st.save(ws)  # all confirmed: no reminder
    ctx = _ask(plugin_root, ws, home, "hi")
    assert ctx is None or "Last day" not in ctx
    st.final_picks, st.final_picks_confirmed, st.deadline = [], "", _utc_in(1)
    st.save(ws)  # the day before: the SessionStart warning covers it, the prompt line is for the last day
    ctx = _ask(plugin_root, ws, home, "hi")
    assert ctx is None or "Last day" not in ctx
