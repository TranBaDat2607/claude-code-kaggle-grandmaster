"""Challenges (``kgkit challenge``): an idea that asks for real compute, or claims a leak, is challenged by the
data-detective before it runs. Code sets the tier; the dossier starts blind (the claim, not the evidence it was
proposed on); the verdict GO / PROBE / DROP with a kill criterion and a revised probability is recorded on the
backlog idea, and calibration says whether challenged probabilities beat the proposer's."""

import pytest

from kgkit import challenge as CH
from kgkit import cli
from kgkit import findings as F
from kgkit import state as S
from kgkit.backlog import Backlog


def _ws(root):
    S.CompetitionState(slug="demo", metric="auc", target="target", id_col="id", deadline="2099-01-01").save(root)
    return root


@pytest.mark.parametrize("item, tier", [
    (dict(idea="tune lr", gain=2, prob=0.4, cost=1, gpu_hours=0, source="domain"), 0),
    (dict(idea="bigger backbone", gain=3, prob=0.4, cost=1, gpu_hours=6, source="domain"), 1),
    (dict(idea="new loss", gain=4, prob=0.3, cost=1, gpu_hours=0, source="brainstorm"), 1),
    (dict(idea="rewrite the pipeline", gain=2, prob=0.5, cost=6, gpu_hours=0, source="domain"), 1),
    (dict(idea="the trick from the forum", gain=3, prob=0.5, cost=1, gpu_hours=0, source="forum"), 1),
    (dict(idea="the trick from the forum", gain=2, prob=0.5, cost=1, gpu_hours=0, source="forum"), 0),
    (dict(idea="external data source", gain=5, prob=0.2, cost=1, gpu_hours=0, source="prior-art"), 2),
    (dict(idea="exploit the id leak", gain=3, prob=0.5, cost=1, gpu_hours=0, source="eda"), 2),
    (dict(idea="magic feature from a notebook", gain=2, prob=0.5, cost=1, gpu_hours=0, source="notebook"), 2),
    (dict(idea="5-fold retrain at 1024px", gain=3, prob=0.5, cost=1, gpu_hours=40, source="domain"), 2),
])
def test_tier_is_set_by_cost_claim_and_source(item, tier):
    t, reasons = CH.tier(item, gpu_budget=30)
    assert t == tier, reasons
    assert bool(reasons) == bool(tier)


def test_dossier_is_blind_and_ends_with_the_lines_to_give(tmp_path):
    _ws(tmp_path)
    bl = Backlog(tmp_path)
    i = bl.add("target encoding of store id by month", gain=4, prob=0.5, cost=2,
               evidence="SECRET-EVIDENCE error slice: stores with < 50 rows", source="error-analysis",
               first_experiment="python src/train.py --te store,month")
    F.add(tmp_path, "Does the store id repeat across train and test?", lens="assumption")
    text = CH.dossier(tmp_path, i["id"])
    assert "target encoding of store id by month" in text
    assert "SECRET-EVIDENCE" not in text and "--te store,month" not in text  # phase 1 sees the claim only
    assert "store id repeat" in text  # the detective's own findings are not the proposer's evidence
    assert "tier 1" in text and "kgkit challenge evidence 1" in text
    assert text.rstrip().endswith("```")
    tail = text.rstrip().splitlines()[-6:]
    assert tail[1] == "CHALLENGED: #1" and tail[2].startswith("VERDICT: GO | PROBE | DROP")
    assert tail[3].startswith("PROB:") and tail[4].startswith("KILL:")
    assert CH.pending(tmp_path) == [1]  # requested, no verdict yet


def test_evidence_shows_what_the_idea_rests_on_and_similar_closed_ideas(tmp_path):
    _ws(tmp_path)
    bl = Backlog(tmp_path)
    bl.add("target encoding of city", gain=3, prob=0.5, cost=1, status="dropped",
           result="discard: -0.0004, folds 1/5")
    i = bl.add("target encoding of city by month", gain=4, prob=0.5, cost=2, evidence="slice: rare cities",
               source="error-analysis", first_experiment="python src/train.py --te city,month")
    text = CH.evidence(tmp_path, i["id"])
    assert "slice: rare cities" in text and "--te city,month" in text and "error-analysis" in text
    assert "#1 target encoding of city" in text and "discard: -0.0004" in text


def test_record_updates_the_idea_and_drop_closes_it(tmp_path):
    _ws(tmp_path)
    bl = Backlog(tmp_path)
    a = bl.add("bigger backbone", gain=3, prob=0.6, cost=1, gpu_hours=6)
    b = bl.add("use feature f9", gain=4, prob=0.5, cost=1)
    CH.dossier(tmp_path, a["id"])
    CH.record(tmp_path, a["id"], "PROBE", prob=0.3, kill="1-fold screen s30: gain <= 0 -> drop", by="data-detective")
    item = bl.get(a["id"])
    assert item["challenge"] == "PROBE" and item["prob"] == 0.3 and item["prob_before"] == 0.6
    assert item["kill"].startswith("1-fold screen") and item["status"] == "todo"
    assert CH.pending(tmp_path) == []
    CH.record(tmp_path, b["id"], "DROP", prob=0.0, kill="f9 is absent from test.csv", by="data-detective")
    item = bl.get(b["id"])
    assert item["status"] == "dropped" and "f9 is absent from test.csv" in item["result"]
    # a second challenge keeps the proposer's probability as prob_before
    CH.record(tmp_path, a["id"], "GO", prob=0.5, kill="-")
    assert bl.get(a["id"])["prob_before"] == 0.6
    with pytest.raises(ValueError, match="verdict"):
        CH.record(tmp_path, a["id"], "MAYBE")
    with pytest.raises(ValueError, match="prob"):
        CH.record(tmp_path, a["id"], "GO", prob=1.5)
    with pytest.raises(ValueError, match="#9"):
        CH.record(tmp_path, 9, "GO")


def test_owes_until_challenged_and_again_after_the_idea_changes(tmp_path):
    _ws(tmp_path)
    bl = Backlog(tmp_path)
    cheap = bl.add("tune lr", gain=2, prob=0.4, cost=1)
    big = bl.add("bigger backbone", gain=3, prob=0.6, cost=1, gpu_hours=6)
    assert not CH.owes(tmp_path, bl.get(cheap["id"]))
    assert CH.owes(tmp_path, bl.get(big["id"]))
    CH.record(tmp_path, big["id"], "GO", prob=0.6, kill="-")
    assert not CH.owes(tmp_path, bl.get(big["id"]))
    bl.set(big["id"], idea="bigger backbone and 2x epochs")
    assert CH.owes(tmp_path, bl.get(big["id"]))  # a changed idea is a new claim


def test_backlog_set_running_warns_when_a_challenge_is_owed(tmp_path, monkeypatch, capsys):
    _ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    cli.main(["backlog", "add", "bigger", "backbone", "--gain", "3", "--prob", "0.6", "--gpu-hours", "6"])
    cli.main(["backlog", "add", "tune", "lr", "--gain", "2"])
    capsys.readouterr()
    cli.main(["backlog", "set", "1", "--status", "running"])
    out = capsys.readouterr().out
    assert "challenge" in out and "tier 1" in out and "kgkit challenge dossier 1 --out work/challenge/1.md" in out
    cli.main(["backlog", "set", "2", "--status", "running"])
    assert "challenge" not in capsys.readouterr().out


def test_cli_tier_dossier_evidence_record_status(tmp_path, monkeypatch, capsys):
    _ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    Backlog(tmp_path).add("bigger backbone", gain=3, prob=0.6, cost=1, gpu_hours=6, evidence="EV-1")
    Backlog(tmp_path).add("tune lr", gain=2, prob=0.4, cost=1)
    cli.main(["challenge", "tier"])
    out = capsys.readouterr().out
    assert "#1" in out and "tier 1" in out and "owed" in out and "#2" in out and "tier 0" in out
    cli.main(["challenge", "dossier", "1", "--out", "work/challenge/1.md"])
    assert (tmp_path / "work" / "challenge" / "1.md").is_file()
    cli.main(["challenge", "evidence", "1"])
    assert "EV-1" in capsys.readouterr().out
    cli.main(["challenge", "status"])
    assert "waiting for a verdict: #1" in capsys.readouterr().out
    cli.main(["challenge", "record", "1", "PROBE", "--prob", "0.3", "--kill", "screen gain <= 0"])
    cli.main(["challenge", "status"])
    out = capsys.readouterr().out
    assert "waiting" not in out and "PROBE" in out
    with pytest.raises(SystemExit, match="verdict"):
        cli.main(["challenge", "record", "1", "MAYBE"])


def test_calibration_compares_the_challenged_probability_with_the_proposers(tmp_path):
    _ws(tmp_path)
    bl = Backlog(tmp_path)
    # proposer said 0.8 everywhere; the challenger lowered the ones that failed
    plan = [("keep", 0.8, 0.8), ("keep", 0.8, 0.7), ("discard", 0.8, 0.2), ("discard", 0.8, 0.3),
            ("discard", 0.8, 0.2)]
    for k, (outcome, before, after) in enumerate(plan):
        i = bl.add(f"idea {k}", gain=3, prob=before, cost=1, gpu_hours=4)
        CH.record(tmp_path, i["id"], "PROBE", prob=after, kill="-")
        bl.set(i["id"], status="done", result=f"{outcome}: +0.001")
    assert CH.calibration(tmp_path / "nowhere") is None
    c = CH.calibration(tmp_path)
    assert c["n"] == 5
    assert c["brier_before"] == pytest.approx((0.04 * 2 + 0.64 * 3) / 5)
    assert c["brier_after"] == pytest.approx((0.04 + 0.09 + 0.04 + 0.09 + 0.04) / 5)
    assert c["brier_after"] < c["brier_before"]


def test_calibration_needs_five_decided_ideas(tmp_path):
    _ws(tmp_path)
    bl = Backlog(tmp_path)
    i = bl.add("idea", gain=3, prob=0.5, cost=1, gpu_hours=4)
    CH.record(tmp_path, i["id"], "GO", prob=0.6, kill="-")
    bl.set(i["id"], status="done", result="keep: +0.002")
    assert CH.calibration(tmp_path) is None


def test_gpu_push_with_backlog_warns_before_pushing(tmp_path, monkeypatch, capsys):
    _ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    Backlog(tmp_path).add("bigger backbone", gain=3, prob=0.6, cost=1, gpu_hours=6)
    with pytest.raises(BaseException):
        cli.main(["gpu", "push", "build/nowhere", "--backlog", "1", "--hours", "2"])
    assert "kgkit challenge dossier 1" in capsys.readouterr().out


def test_challenge_calls_are_pre_approved_but_not_record():
    from kgkit import permissions as PM

    rules = PM.rules()
    for sub in ("tier", "dossier", "evidence", "status", "calibration"):
        assert f"Bash(kgkit challenge {sub} *)" in rules
    assert not any("challenge record" in r or r == "Bash(kgkit challenge *)" for r in rules)


def test_audit_dossier_lists_the_findings_on_validation_and_audit(ws):
    """validation-auditor reads the detective's findings as leads."""
    from kgkit import edgecheck as EC
    from test_edgecheck import _rid

    F.add(ws, "cat repeats across folds with shared labels", kind="finding", status="confirmed",
          implication=["validation"], evidence="signal 0.41")
    F.add(ws, "an idea note", implication=["ideas"])
    text = EC.dossier(ws, _rid(ws, "oof_te"))
    assert "## Findings" in text and "cat repeats across folds" in text and "an idea note" not in text
    assert text.rstrip().endswith("```")  # the lines to give still end it


from test_edgecheck import preds, ws  # noqa: E402,F401  (the git workspace with ledger runs)


def test_top_ideas_say_which_owe_a_challenge_in_status_and_the_brief(tmp_path, monkeypatch, capsys, plugin_root):
    """An idea is often picked from the top of the backlog without `backlog set --status running` (the call that
    warns): the top ideas in `kgkit status` and the session brief say which owe a challenge, and how to start it."""
    import json
    import os
    import subprocess
    import sys

    _ws(tmp_path)
    bl = Backlog(tmp_path)
    big = bl.add("Add feature f9", gain=4, prob=0.6, cost=1)  # tier 1: gain >= 4
    bl.add("tune lr", gain=2, prob=0.4, cost=0.5)
    done = bl.add("bigger backbone", gain=3, prob=0.9, cost=1, gpu_hours=6)
    CH.record(tmp_path, done["id"], "PROBE", prob=0.4, kill="1-fold screen: gain <= 0 -> drop")
    monkeypatch.chdir(tmp_path)
    cli.main(["status", "--offline"])
    out = capsys.readouterr().out
    top = next(line for line in out.splitlines() if line.startswith("top of the backlog"))
    assert f"#{big['id']} Add feature f9 [owes a challenge]" in top
    assert "tune lr [" not in top and "[PROBE" in top
    assert f"kgkit challenge dossier {big['id']} --out work/challenge/{big['id']}.md" in out

    r = subprocess.run([sys.executable, str(plugin_root / "hooks" / "session_start.py")],
                       input=json.dumps({"hook_event_name": "SessionStart", "cwd": str(tmp_path)}),
                       capture_output=True, text=True, timeout=60, env=dict(os.environ))
    ctx = json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"]
    assert "Add feature f9 [owes a challenge]" in ctx and f"kgkit challenge dossier {big['id']}" in ctx
