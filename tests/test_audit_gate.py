"""The audit gate: a run that the edge checks route to an audit (tier 1 or 2) is not kept until the audit is recorded.

KEEP, baseline and --member make a run something later runs are built on, so they wait for the audit; discard and
inconclusive never do. A LEAKING verdict on the run or on anything it is built on leaves only discard.
`--unaudited "<why>"` records the decision without the audit, with the reason written into the record (and
/kg-final still finds it missing). The edge checks run when a run is logged, so the tier is known before the
decision; an edge they put at tier 0 counts as covered.
"""

import subprocess

import pytest
from test_edgecheck import _git, _rid, preds, ws  # noqa: F401  (fixtures)

from kgkit import cli
from kgkit import dag as D
from kgkit import edgecheck as EC
from kgkit import experiment as X
from kgkit.experiment import Ledger


def _audit(ws, rid, verdict, scope="edge", **kw):
    return D.append_audit(ws, rid, verdict, scope, by="validation-auditor", **kw)


def _refused(argv, capsys) -> str:
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    return str(e.value.code) + capsys.readouterr().out


def test_keep_waits_for_the_audit_the_checks_ask_for(ws, capsys):
    rid = _rid(ws, "leak_col")
    msg = _refused(["exp", "finish", rid, "keep", "big gain"], capsys)
    assert "edge audit" in msg and "validation-auditor" in msg
    assert f"kgkit audit dossier {rid}" in msg and "--unaudited" in msg
    assert Ledger(ws).get(rid).get("decision") is None
    # the facts it decided on are logged
    assert any(e["by"] == "edge-checks" for e in D.load(ws).audits(rid))


def test_discard_and_inconclusive_never_wait(ws):
    cli.main(["exp", "finish", _rid(ws, "leak_col"), "discard", "too good"])
    cli.main(["exp", "finish", _rid(ws, "leak_te"), "inconclusive", "second seed"])
    assert Ledger(ws).get(_rid(ws, "leak_col"))["decision"] == "discard"
    assert Ledger(ws).get(_rid(ws, "leak_te"))["decision"] == "inconclusive"


def test_a_tier_0_run_is_kept_without_an_audit(ws):
    rid = _rid(ws, "hparams")
    cli.main(["exp", "finish", rid, "keep", "neutral but simpler"])
    assert Ledger(ws).get(rid)["decision"] == "keep"


def test_a_clean_audit_lets_it_be_kept(ws):
    rid = _rid(ws, "new_feature")
    _audit(ws, rid, "CLEAN")
    cli.main(["exp", "finish", rid, "keep", "x6 helps"])
    assert Ledger(ws).get(rid)["decision"] == "keep"


def test_a_full_audit_stands_for_the_edge(ws):
    rid = _rid(ws, "new_feature")
    _audit(ws, rid, "CLEAN", scope="full")
    cli.main(["exp", "finish", rid, "keep", "x6 helps"])
    assert Ledger(ws).get(rid)["decision"] == "keep"


def test_a_suspicious_audit_passes_with_a_warning(ws, capsys):
    rid = _rid(ws, "oof_te")
    _audit(ws, rid, "SUSPICIOUS", findings=["[RISK] smoothing chosen on the OOF"])
    cli.main(["exp", "finish", rid, "keep", "kept, smoothing fixed in advance"])
    out = capsys.readouterr().out
    assert "SUSPICIOUS" in out and "smoothing chosen on the OOF" in out
    assert Ledger(ws).get(rid)["decision"] == "keep"


def test_leaking_leaves_only_discard(ws, capsys):
    rid = _rid(ws, "leak_col")
    _audit(ws, rid, "LEAKING", findings=["[LEAK] y_proxy is the target plus noise"])
    msg = _refused(["exp", "finish", rid, "keep", "x"], capsys)
    assert "LEAKING" in msg and "discard" in msg
    # not even with a reason
    msg = _refused(["exp", "finish", rid, "keep", "x", "--unaudited", "deadline"], capsys)
    assert "LEAKING" in msg
    cli.main(["exp", "finish", rid, "discard", "leak"])
    assert Ledger(ws).get(rid)["decision"] == "discard"


def test_a_run_built_on_a_leaking_record_cannot_be_kept(ws, capsys):
    leak = _rid(ws, "leak_col")
    _audit(ws, leak, "LEAKING")
    child = Ledger(ws).log("on_leak", 0.9, parent=leak, cmd=f"python src/train.py --name on_leak --C 0.1 "
                                                             f"--feature y_proxy --parent {leak}")["id"]
    msg = _refused(["ledger", "decide", child, "keep", "x"], capsys)
    assert leak in msg and "LEAKING" in msg


def test_unaudited_records_the_decision_and_the_reason(ws, capsys):
    rid = _rid(ws, "new_feature")
    cli.main(["exp", "finish", rid, "keep", "x6", "--unaudited", "auditor unavailable offline"])
    r = Ledger(ws).get(rid)
    assert r["decision"] == "keep" and r["unaudited"] == "auditor unavailable offline"
    assert "WITHOUT" in capsys.readouterr().out
    # /kg-final still finds it missing
    assert (rid, "0001_base", "edge") in D.load(ws).coverage(rid).missing
    with pytest.raises(SystemExit):
        cli.main(["exp", "finish", _rid(ws, "oof_te"), "keep", "x", "--unaudited", "  "])


def test_ledger_decide_and_member_are_gated_too(ws, capsys):
    rid = _rid(ws, "leak_te")
    _refused(["ledger", "decide", rid, "keep", "x"], capsys)
    _refused(["exp", "finish", rid, "keep", "diversity", "--member"], capsys)
    # one refusal stops the whole list, so nothing is half decided
    _refused(["ledger", "decide", f"{_rid(ws, 'hparams')},{rid}", "keep", "x"], capsys)
    assert Ledger(ws).get(_rid(ws, "hparams")).get("decision") is None
    cli.main(["ledger", "decide", "2..7", "discard", "sweep lost"])
    assert {Ledger(ws).get(i)["decision"] for i in ("0002", "0007")} == {"discard"}


def test_a_new_root_needs_a_full_audit_to_become_the_baseline(ws, capsys):
    root = Ledger(ws).log("other_root", 0.7, cmd="python src/train.py --name other_root --model linear")["id"]
    msg = _refused(["exp", "finish", root, "baseline", "linear line"], capsys)
    assert "full audit" in msg
    _audit(ws, root, "CLEAN", scope="full")
    cli.main(["exp", "finish", root, "baseline", "linear line"])
    assert Ledger(ws).get(root)["decision"] == "baseline"


def test_outside_git_the_gate_only_warns(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    cli.main(["init", "demo", "--metric", "auc", "--target", "y", "--id-col", "id"])
    led = Ledger(tmp_path)
    led.log("base", 0.7, decision="baseline")
    rid = led.log("te", 0.9, parent="0001_base", change={"summary": "te", "kind": "features"})["id"]
    cli.main(["ledger", "decide", rid, "keep", "x"])
    assert Ledger(tmp_path).get(rid)["decision"] == "keep"
    assert "not a git repository" in capsys.readouterr().out


def test_an_edge_the_checks_put_at_tier_0_counts_as_covered(ws):
    rid = _rid(ws, "hparams")
    assert (rid, "0001_base", "edge") in D.load(ws).coverage(rid).missing
    EC.record(ws, EC.check(ws, rid))
    assert D.load(ws).coverage(rid).missing == [("0001_base", None, "full")]
    # a tier-1 edge is not covered by its facts
    leak = _rid(ws, "leak_col")
    EC.record(ws, EC.check(ws, leak))
    assert (leak, "0001_base", "edge") in D.load(ws).coverage(leak).missing


def test_logging_a_run_prints_its_audit_tier(ws, capsys):
    rec = Ledger(ws).get(_rid(ws, "leak_col"))
    X.report_comparison(rec, root=ws)
    out = capsys.readouterr().out
    assert "audit: tier 1" in out and f"kgkit audit dossier {rec['id']}" in out
    assert any(e["by"] == "edge-checks" for e in D.load(ws).audits(rec["id"]))
    X.report_comparison(Ledger(ws).get(_rid(ws, "hparams")), root=ws)
    assert "audit: tier 0" in capsys.readouterr().out


def test_audit_status_says_what_each_final_candidate_still_needs(ws, capsys):
    keep, leak = _rid(ws, "hparams"), _rid(ws, "new_feature")
    _audit(ws, "0001_base", "CLEAN", scope="full")
    cli.main(["audit", "status", keep, leak])
    out = capsys.readouterr().out
    assert f"{keep}: covered" in out  # its edge is tier 0 (checked now), the root is audited
    assert f"{leak}: missing" in out and f"kgkit audit dossier {leak}" in out
    _audit(ws, leak, "CLEAN")
    cli.main(["audit", "status", leak])
    assert f"{leak}: covered" in capsys.readouterr().out
