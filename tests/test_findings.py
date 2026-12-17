"""The findings ledger (``kgkit findings``): what data-detective asked and found, read by kg-ideas, the challenges and
the auditor. Append-only events in ``.kaggle-gm/findings.jsonl``, folded on read."""

import json
import os
import subprocess
import sys
import textwrap

import pytest

from kgkit import cli
from kgkit import findings as F
from kgkit import state as S


def _ws(root):
    S.CompetitionState(slug="demo", metric="auc", deadline="2099-01-01").save(root)
    return root


def test_add_and_update_fold_into_items(tmp_path):
    _ws(tmp_path)
    q = F.add(tmp_path, "Is the row order sorted by target?", lens="scan", implication=["validation"])
    f = F.add(tmp_path, "id predicts the target", kind="finding", lens="scan", evidence="AUC of id vs target 0.91",
              script="src/eda/order.py", implication=["validation", "audit"], by="data-detective")
    assert (q["id"], f["id"]) == (1, 2)
    assert q["status"] == "open" and q["kind"] == "question" and f["implication"] == ["validation", "audit"]
    F.update(tmp_path, 1, status="refuted", evidence="spearman(row, target) 0.01")
    F.update(tmp_path, 2, status="confirmed")
    items = {i["id"]: i for i in F.items(tmp_path)}
    assert items[1]["status"] == "refuted" and items[1]["evidence"] == "spearman(row, target) 0.01"
    assert items[1]["text"] == "Is the row order sorted by target?"  # the update keeps what it does not name
    assert items[2]["status"] == "confirmed" and items[2]["script"] == "src/eda/order.py"
    assert [i["id"] for i in F.items(tmp_path, status="confirmed")] == [2]
    assert [i["id"] for i in F.items(tmp_path, kind="question")] == [1]
    # one line per event: the file is the history
    assert len(F.path(tmp_path).read_text(encoding="utf-8").splitlines()) == 4


def test_bad_values_are_refused(tmp_path):
    _ws(tmp_path)
    with pytest.raises(ValueError, match="kind"):
        F.add(tmp_path, "x", kind="hunch")
    with pytest.raises(ValueError, match="status"):
        F.add(tmp_path, "x", status="maybe")
    with pytest.raises(ValueError, match="implication"):
        F.add(tmp_path, "x", implication=["submission"])
    with pytest.raises(ValueError, match="lens"):
        F.add(tmp_path, "x", lens="vibes")
    # #177: a lead from the signal layer of `kgkit eda` (how the target depends on the features)
    assert F.add(tmp_path, "Why is the target non-monotonic in age?", lens="signal")["lens"] == "signal"
    with pytest.raises(ValueError, match="text"):
        F.add(tmp_path, "  ")
    F.add(tmp_path, "x")
    with pytest.raises(KeyError):
        F.update(tmp_path, 7, status="confirmed")
    with pytest.raises(ValueError, match="status"):
        F.update(tmp_path, 1, status="maybe")


def test_evidence_holds_aggregates_not_data_rows(tmp_path):
    """The file is committed with .kaggle-gm/: rows of competition data must never land in it."""
    _ws(tmp_path)
    with pytest.raises(ValueError, match="aggregates"):
        F.add(tmp_path, "dupes", evidence="x" * (F.EVIDENCE_MAX + 1))
    rows = "\n".join(f"{i},0.{i},{i % 2}" for i in range(20))
    with pytest.raises(ValueError, match="aggregates"):
        F.add(tmp_path, "dupes", evidence=rows)
    F.add(tmp_path, "dupes", evidence="412 train rows repeat in test (3.1%); 40 with conflicting labels")
    with pytest.raises(ValueError, match="aggregates"):
        F.update(tmp_path, 1, evidence=rows)


def test_corrupt_lines_are_skipped(tmp_path):
    _ws(tmp_path)
    F.add(tmp_path, "first")
    with F.path(tmp_path).open("a", encoding="utf-8") as f:
        f.write("{not json\n[1, 2]\n\n")
    F.add(tmp_path, "second")
    assert [(i["id"], i["text"]) for i in F.items(tmp_path)] == [(1, "first"), (2, "second")]
    assert F.items(tmp_path / "nowhere") == []


def test_search_and_related(tmp_path):
    _ws(tmp_path)
    F.add(tmp_path, "Test rows were sampled after 2021-06", kind="finding", lens="test-split")
    F.add(tmp_path, "Does the store id repeat across train and test?", lens="assumption")
    F.add(tmp_path, "Missingness of income predicts the target", kind="finding", lens="scan")
    assert [i["id"] for i in F.search(tmp_path, "store|income")] == [2, 3]
    assert [i["id"] for i in F.search(tmp_path, "[unclosed")] == []  # a bad pattern is a literal, not a crash
    rel = F.related(tmp_path, "target encoding of store id by month")
    assert rel and rel[0]["id"] == 2


def test_parallel_writers_keep_every_item_with_unique_ids(tmp_path, plugin_root):
    _ws(tmp_path)
    procs = [subprocess.Popen([sys.executable, "-c", textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(plugin_root)!r})
        from kgkit import findings as F
        F.add(".", "question {i}")
    """)], cwd=tmp_path) for i in range(6)]
    assert all(p.wait(timeout=60) == 0 for p in procs)
    items = F.items(tmp_path)
    assert sorted(i["text"] for i in items) == [f"question {i}" for i in range(6)]
    assert sorted(i["id"] for i in items) == list(range(1, 7))


def test_brief_line_and_render(tmp_path):
    _ws(tmp_path)
    assert F.brief_line(tmp_path) == ""
    F.add(tmp_path, "Is the test split by time?", lens="test-split")
    F.add(tmp_path, "Patients repeat across rows", kind="finding", status="confirmed", implication=["validation"],
          evidence="1,204 patients, 3.4 rows each")
    F.add(tmp_path, "Row order leaks", kind="finding", status="refuted")
    line = F.brief_line(tmp_path)
    assert "1 open" in line and "1 confirmed" in line and "1 on validation" in line and "kgkit findings list" in line
    out = F.render(tmp_path)
    text = out.read_text(encoding="utf-8")
    assert out == tmp_path / "reports" / "findings.md"
    assert "## Open" in text and "## Confirmed" in text and "## Refuted" in text and "1,204 patients" in text


def test_cli_round_trip_and_status_line(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    cli.main(["init", "demo", "--metric", "auc", "--target", "target", "--id-col", "id"])
    capsys.readouterr()
    cli.main(["findings", "add", "Are", "there", "train/test", "duplicates?", "--lens", "scan",
              "--implication", "validation,audit"])
    assert "#1" in capsys.readouterr().out
    cli.main(["findings", "set", "1", "--status", "confirmed", "--evidence", "412 rows in both (3.1%)",
              "--script", "src/eda/dupes.py", "--kind", "finding"])
    cli.main(["findings", "list"])
    out = capsys.readouterr().out
    assert "#1" in out and "confirmed" in out and "412 rows" in out and "validation" in out
    cli.main(["findings", "list", "--status", "open"])
    assert "#1" not in capsys.readouterr().out
    cli.main(["findings", "render"])
    assert (tmp_path / "reports" / "findings.md").is_file()
    capsys.readouterr()
    cli.main(["status", "--offline"])
    assert "Findings:" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["findings", "add", "x", "--evidence", "y" * (F.EVIDENCE_MAX + 5)])


def test_recon_leads_are_open_questions_by_their_recorder(tmp_path, monkeypatch, capsys):
    """#177: recon's leads about the data reach the data-detective as open questions it can list apart."""
    monkeypatch.chdir(tmp_path)
    cli.main(["init", "demo", "--metric", "auc", "--target", "target", "--id-col", "id"])
    cli.main(["findings", "add", "Do the generator equations of forum thread 764069 hold in train?", "--lens",
              "process", "--implication", "ideas", "--by", "competition-analyst", "--evidence", "thread 764069"])
    cli.main(["findings", "add", "Is the row order sorted by target?", "--lens", "scan", "--by", "data-detective"])
    capsys.readouterr()
    cli.main(["findings", "list", "--by", "competition-analyst"])
    out = capsys.readouterr().out
    assert "#1" in out and "#2" not in out and "by competition-analyst" in out
    cli.main(["findings", "list"])
    out = capsys.readouterr().out
    assert "by data-detective" not in out  # the detective's own items stay as they were


def test_session_brief_shows_findings(plugin_root, tmp_path):
    _ws(tmp_path)
    F.add(tmp_path, "Is the test split by time?", lens="test-split")
    r = subprocess.run([sys.executable, str(plugin_root / "hooks" / "session_start.py")],
                       input=json.dumps({"hook_event_name": "SessionStart", "cwd": str(tmp_path)}),
                       capture_output=True, text=True, timeout=60, env=dict(os.environ))
    assert r.returncode == 0, r.stderr
    ctx = json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"]
    assert "Findings: 1 open" in ctx


def test_findings_calls_are_pre_approved():
    from kgkit import permissions as PM

    assert "Bash(kgkit findings *)" in PM.rules()


def test_folds_name_the_open_questions_on_validation(tmp_path, monkeypatch, capsys, binary_df):
    """#177: the folds are frozen on what the data-detective's validation pass found; a question on validation still
    open when they are drawn (recon's, or one the detective could not settle) is named, not silently passed over."""
    monkeypatch.chdir(tmp_path)
    cli.main(["init", "demo", "--metric", "auc", "--target", "target", "--id-col", "id"])
    binary_df.to_csv(tmp_path / "data" / "train.csv", index=False)
    F.add(tmp_path, "Do rows of one patient repeat across train and test?", lens="test-split",
          implication=["validation"], by="competition-analyst")
    F.add(tmp_path, "Why is the target non-monotonic in x1?", lens="signal", implication=["ideas"])
    settled = F.add(tmp_path, "Is the row order sorted by target?", lens="scan", implication=["validation"])
    F.update(tmp_path, settled["id"], status="refuted", evidence="AUC(id) 0.50")
    capsys.readouterr()
    cli.main(["folds", "data/train.csv", "--target", "target", "--id-col", "id", "--out", "data/folds.csv"])
    out = capsys.readouterr().out
    assert (tmp_path / "data" / "folds.csv").is_file()
    assert "1 open question on validation" in out and "#1" in out
    assert "#2" not in out and "#3" not in out


def test_answer_is_one_short_sentence_shown_after_the_question(tmp_path):
    _ws(tmp_path)
    F.add(tmp_path, "Is the test split by time?", lens="test-split")
    i = F.update(tmp_path, 1, status="confirmed", kind="finding", answer="yes:  every test date\nis later",
                 evidence="min test date 2021-06-02 > max train date 2021-05-31")
    assert i["answer"] == "yes: every test date is later"
    assert F.short(i).endswith("=> yes: every test date is later") and "2021-06-02" not in F.short(i)
    assert "=> yes" in F.line(i) and "2021-06-02" in F.line(i)  # the full line keeps the evidence
    with pytest.raises(ValueError, match="one sentence"):
        F.update(tmp_path, 1, answer="x" * (F.ANSWER_MAX + 1))


def test_default_list_is_what_asks_for_action(tmp_path):
    """Open questions (oldest first), then confirmed findings no idea uses (newest first); the rest is named in one
    line with the command that lists it."""
    _ws(tmp_path)
    F.add(tmp_path, "used finding", kind="finding", status="confirmed", idea=4)
    F.add(tmp_path, "old unused finding", kind="finding", status="confirmed")
    F.add(tmp_path, "first question")
    F.add(tmp_path, "refuted one", kind="finding", status="refuted")
    F.add(tmp_path, "new unused finding", kind="finding", status="confirmed")
    F.add(tmp_path, "second question")
    out = F.list_lines(tmp_path)
    assert [ln.split()[0] for ln in out[:-1]] == ["#3", "#6", "#5", "#2"]
    assert "1 confirmed with an idea" in out[-1] and "1 refuted" in out[-1] and "--status" in out[-1]
    assert [ln.split()[0] for ln in F.list_lines(tmp_path, status="all")] == ["#3", "#6", "#1", "#2", "#5", "#4"]
    assert [ln.split()[0] for ln in F.list_lines(tmp_path, all_=True)] == ["#3", "#6", "#1", "#2", "#5", "#4"]
    assert [ln.split()[0] for ln in F.list_lines(tmp_path, status="confirmed")] == ["#1", "#2", "#5"]


def test_list_output_stays_under_its_budget_however_many_items(tmp_path):
    from kgkit import textcap as TC

    _ws(tmp_path)
    ev = "AUC 0.61 vs 0.58 on 5 folds, " * 15
    for k in range(300):
        F.add(tmp_path, f"Question {k} about a slice of the data and how it behaves " * 3, evidence=ev[:590])
    out = F.list_lines(tmp_path)
    assert TC.size(out[:-1]) <= TC.LIST_BYTES and out[-1].startswith("... ") and "more" in out[-1]
    assert all(len(ln) < 300 for ln in out)
    assert len(F.list_lines(tmp_path, n=5)) == 6 and "-n 300" in F.list_lines(tmp_path, n=5)[-1]
    assert ev[300:400] in "\n".join(F.list_lines(tmp_path, n=1, full=True))


def test_show_prints_items_in_full(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    cli.main(["init", "demo", "--metric", "auc", "--target", "target", "--id-col", "id"])
    long_ev = "fold deltas " + ", ".join(f"+0.00{k}" for k in range(60))
    cli.main(["findings", "add", "Does", "the", "order", "leak?", "--evidence", long_ev, "--script", "src/eda/o.py"])
    cli.main(["findings", "set", "1", "--answer", "no leak", "--status", "refuted"])
    capsys.readouterr()
    cli.main(["findings", "show", "1"])
    out = capsys.readouterr().out
    assert long_ev in out and "src/eda/o.py" in out and "=> no leak" in out and "recorded" in out
    with pytest.raises(SystemExit):
        cli.main(["findings", "show", "9"])
