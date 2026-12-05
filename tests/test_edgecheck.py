"""Edge checks (kgkit.edgecheck): what a run changed against its parent, read from the ledger, the code and the
predictions, without a model. They cost seconds and run on every edge; they never judge a run clean or leaking
(only validation-auditor's verdict does). They decide how closely an edge must be audited:

tier 0  nothing to audit (a benign kind of change, no check high)
tier 1  an audit of the edge by validation-auditor, from the dossier (a leak-prone change kept, or any check high)
tier 2  a full audit (a root, or a record with no exact code to diff)

The synthetic runs below are calibrated in the module's docstring: a column derived from the target in train but not
in test moves the OOF predictions far more than the test ones and shifts the OOF/test distributions apart; a target
encoding fitted on every training row does neither (it is applied to the test set too), so only its gain routes it
to the auditor, who has to read the code.
"""

import json
import subprocess

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from kgkit import cli
from kgkit import dag as D
from kgkit import edgecheck as EC
from kgkit.experiment import Ledger

N, M, K = 3000, 2000, 5


def _git(root, *args):
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True)


def _synthetic(seed=0):
    """Train/test features, labels, folds, and the extra columns each child run adds."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(N + M, 5))
    x6 = rng.normal(size=N + M)
    cat = rng.integers(0, 400, N + M)
    logit = X @ np.array([1.0, -1, 0.5, 0, 0]) + 0.8 * x6 + rng.normal(0, 0.8, 400)[cat]
    y = (rng.random(N + M) < 1 / (1 + np.exp(-logit))).astype(int)
    yt, ct = y[:N], cat[:N]
    folds = np.zeros(N, int)
    for k, (_, v) in enumerate(StratifiedKFold(K, shuffle=True, random_state=0).split(X[:N], yt)):
        folds[v] = k
    te_oof = np.zeros(N)  # out-of-fold target encoding: legitimate
    for k in range(K):
        t = folds != k
        s, c = np.bincount(ct[t], yt[t], 400), np.bincount(ct[t], minlength=400)
        te_oof[folds == k] = ((s + 10 * yt[t].mean()) / (c + 10))[ct[folds == k]]
    s, c = np.bincount(ct, yt, 400), np.bincount(ct, minlength=400)
    te_full = (s + 10 * yt.mean()) / (c + 10)
    leak_te = s / np.maximum(c, 1)  # fitted on every training row, the row's own label included: a leak
    leak_col = yt + rng.normal(0, 0.7, N)  # derived from the target in train; test has no target
    cols = {
        "base": (X[:N], X[N:]),
        "hparams": (X[:N], X[N:]),
        "new_feature": (np.c_[X[:N], x6[:N]], np.c_[X[N:], x6[N:]]),
        "oof_te": (np.c_[X[:N], te_oof], np.c_[X[N:], te_full[cat[N:]]]),
        "leak_te": (np.c_[X[:N], leak_te[ct]], np.c_[X[N:], leak_te[cat[N:]]]),
        "leak_col": (np.c_[X[:N], leak_col], np.c_[X[N:], np.full(M, leak_col.mean())]),
    }
    return cols, yt, folds


def _fit(Ftr, Fte, y, folds, C=1.0):
    oof, test = np.zeros(N), np.zeros(M)
    for k in range(K):
        t, v = folds != k, folds == k
        m = LogisticRegression(C=C, max_iter=500).fit(Ftr[t], y[t])
        oof[v] = m.predict_proba(Ftr[v])[:, 1]
        test += m.predict_proba(Fte)[:, 1] / K
    scores = [roc_auc_score(y[folds == k], oof[folds == k]) for k in range(K)]
    return oof, test, scores


RUNS = {  # name: (columns, C, the command it ran, its declared change)
    "hparams": ("hparams", 0.01, "--C 0.01", ("stronger regularisation", "hparams")),
    "new_feature": ("new_feature", 1.0, "--feature x6", ("add x6", "features")),
    "oof_te": ("oof_te", 1.0, "--target-encode cat", ("OOF target encoding of cat", "features")),
    "leak_te": ("leak_te", 1.0, "--target-encode-all cat", ("target encoding of cat", "features")),
    "leak_col": ("leak_col", 1.0, "--feature y_proxy", ("a proxy column", "features")),
    "mislabeled": ("oof_te", 1.0, "--target-encode cat --C 0.5", ("tuning", "hparams")),
}


@pytest.fixture(scope="module")
def preds():
    cols, y, folds = _synthetic()
    out = {"base": _fit(*cols["base"], y, folds)}
    for name, (col, C, _, _) in RUNS.items():
        out[name] = _fit(*cols[col], y, folds, C=C)
    return out


@pytest.fixture
def ws(tmp_path, monkeypatch, preds):
    """A git workspace: 0001_base logged from a clean commit, then one child per RUNS entry from the same code
    (each change is a flag of src/train.py, as /kg-experiment asks)."""
    monkeypatch.chdir(tmp_path)
    cli.main(["init", "demo", "--metric", "auc", "--target", "y", "--id-col", "id"])
    (tmp_path / "src").mkdir(exist_ok=True)
    (tmp_path / "src" / "train.py").write_text("import sys\nprint('train')\n", encoding="utf-8")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    _git(tmp_path, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "base")
    led = Ledger(tmp_path)
    oof, test, scores = preds["base"]
    led.log("base", float(np.mean(scores)), fold_scores=scores, oof=oof, test_pred=test, decision="baseline",
            cmd="python src/train.py --name base")
    for name, (_, _, flags, (summary, kind)) in RUNS.items():
        oof, test, scores = preds[name]
        led.log(name, float(np.mean(scores)), fold_scores=scores, oof=oof, test_pred=test, parent="0001_base",
                cmd=f"python src/train.py --name {name} {flags} --parent 0001_base",
                change={"summary": summary, "kind": kind})
    return tmp_path


def _rid(ws, name):
    return Ledger(ws).get(name)["id"]


def _levels(res) -> dict:
    return {c["check"]: c["level"] for c in res["checks"]}


# ----------------------------------------------------------------------------------------------- the numbers


def test_a_benign_change_raises_nothing_and_needs_no_audit(ws):
    res = EC.check(ws, _rid(ws, "hparams"))
    assert res["risk"] == "none" and res["tier"] == 0, res["checks"]
    assert res["kinds"] == {"declared": "hparams", "inferred": ["hparams"]}


def test_a_column_derived_from_the_target_moves_oof_but_not_test(ws):
    res = EC.check(ws, _rid(ws, "leak_col"))
    oof_vs_test = next(c for c in res["checks"] if c["check"] == "oof-vs-test")
    assert oof_vs_test["level"] == "high" and "OOF" in oof_vs_test["detail"]
    assert res["risk"] == "high" and res["tier"] == 1


def test_a_legitimate_feature_moves_oof_and_test_together(ws):
    for name in ("new_feature", "oof_te"):
        assert _levels(EC.check(ws, _rid(ws, name))).get("oof-vs-test", "none") == "none", name


def test_a_target_encoding_fitted_on_every_row_is_routed_by_its_gain_alone(ws):
    """Nothing in the predictions shows this leak (the test set gets the same encoding): only the size of the gain
    sends it to validation-auditor, who has to read the code."""
    res = EC.check(ws, _rid(ws, "leak_te"))
    lv = _levels(res)
    assert lv["gain-size"] == "high" and lv.get("oof-vs-test", "none") == "none"
    assert res["tier"] == 1


def test_a_leak_prone_change_is_audited_at_any_gain_unless_discarded(ws):
    rid = _rid(ws, "oof_te")
    res = EC.check(ws, rid)
    assert res["risk"] != "high" and res["tier"] == 1 and any("features" in r for r in res["reasons"])
    Ledger(ws).decide(rid, "discard")
    assert EC.check(ws, rid)["tier"] == 0


def test_a_change_declared_benign_that_touches_leak_prone_options_is_high(ws):
    res = EC.check(ws, _rid(ws, "mislabeled"))
    one = next(c for c in res["checks"] if c["check"] == "one-change")
    assert one["level"] == "high" and "features" in one["detail"] and "hparams" in one["detail"]
    assert res["tier"] == 1


def test_gain_size_reads_the_metric_direction(ws):
    """A lower-is-better metric: a lower score is the gain."""
    led = Ledger(ws)
    led.log("lo_base", 0.50, fold_scores=[0.50, 0.51, 0.49, 0.50, 0.50], metric="rmse",
            cmd="python src/train.py --name lo_base")
    lo = led.records()[-1]["id"]
    led.log("lo_child", 0.40, fold_scores=[0.40, 0.41, 0.39, 0.40, 0.40], metric="rmse", parent=lo,
            cmd="python src/train.py --name lo_child --lr 0.1", change={"summary": "lr", "kind": "hparams"})
    cli.main(["config", "metric=rmse"])
    res = EC.check(ws, led.records()[-1]["id"])
    assert res["gain"] == pytest.approx(0.10) and _levels(res)["gain-size"] == "high"


# ----------------------------------------------------------------------------------------------- evaluation


def test_runs_scored_on_other_folds_are_not_comparable(ws):
    led = Ledger(ws)
    rid = _rid(ws, "hparams")
    led.update("0001_base", folds_hash="frozen-split")
    led.update(rid, folds_hash="frozen-split")
    assert next(c for c in EC.check(ws, rid)["checks"] if c["check"] == "same-evaluation")["level"] == "none"
    led.update(rid, folds_hash="other-split")
    one = next(c for c in EC.check(ws, rid)["checks"] if c["check"] == "same-evaluation")
    assert one["level"] == "high" and "folds" in one["detail"]


# ----------------------------------------------------------------------------------------------- the code


def test_the_diff_names_the_files_and_the_kinds_they_touch(ws, preds):
    """A run whose code changed: the diff against its parent's code is read, and its kind inferred from the files."""
    (ws / "src" / "features.py").write_text(
        "def add(df, y):\n    df['te'] = df.groupby('cat')['y'].transform('mean')\n    return df\n", encoding="utf-8")
    oof, test, scores = preds["leak_te"]
    led = Ledger(ws)
    led.log("feat_file", float(np.mean(scores)), fold_scores=scores, oof=oof, test_pred=test, parent="0001_base",
            cmd="python src/train.py --name feat_file", change={"summary": "group means", "kind": "features"})
    rec = led.records()[-1]
    assert rec.get("git_snapshot")  # a dirty tree: the code is a snapshot
    res = EC.check(ws, rec["id"])
    assert res["files"] == ["src/features.py"] and "features" in res["kinds"]["inferred"]
    text = EC.dossier(ws, rec["id"])
    assert "src/features.py" in text and "groupby('cat')['y']" in text
    assert "src/features.py:2" in text  # the leak-prone line, located
    assert "AUDITED: " + rec["id"] + " against 0001_base" in text and "VERDICT:" in text


def test_a_record_with_no_exact_code_needs_a_full_audit(ws):
    led = Ledger(ws)
    rid = _rid(ws, "hparams")
    led.update(rid, git_dirty=True, git_snapshot=None)
    res = EC.check(ws, rid)
    assert res["tier"] == 2 and any("no exact code" in r for r in res["reasons"])


def test_the_root_needs_a_full_audit(ws):
    res = EC.check(ws, "0001_base")
    assert res["tier"] == 2 and res["against"] is None


# ----------------------------------------------------------------------------------------------- siblings


def test_a_change_like_one_audited_leaking_is_high(ws):
    D.append_audit(ws, "0001", verdict="CLEAN", scope="full")
    D.append_audit(ws, _rid(ws, "leak_te"), verdict="LEAKING", scope="edge", findings=["fit on all rows"])
    led = Ledger(ws)
    led.log("leak_te_again", 0.8, fold_scores=[0.8] * 5, parent="0001_base",
            cmd="python src/train.py --name leak_te_again --target-encode-all city --parent 0001_base",
            change={"summary": "target encoding of city", "kind": "features"})
    res = EC.check(ws, led.records()[-1]["id"])
    leak = next(c for c in res["checks"] if c["check"] == "sibling-leak")
    assert leak["level"] == "high" and _rid(ws, "leak_te") in leak["detail"] and "--target-encode-all" in leak["detail"]


def test_a_run_built_on_a_leaking_record_is_high(ws):
    D.append_audit(ws, "0001", verdict="CLEAN", scope="full")
    D.append_audit(ws, _rid(ws, "leak_col"), verdict="LEAKING", scope="edge")
    led = Ledger(ws)
    led.log("child_of_leak", 0.9, fold_scores=[0.9] * 5, parent=_rid(ws, "leak_col"),
            cmd="python src/train.py --name child_of_leak --feature y_proxy --C 0.5",
            change={"summary": "C", "kind": "hparams"})
    res = EC.check(ws, led.records()[-1]["id"])
    leak = next(c for c in res["checks"] if c["check"] == "sibling-leak")
    assert leak["level"] == "high" and "built on" in leak["detail"]


def test_a_gain_far_above_its_siblings_is_flagged(ws):
    res = EC.check(ws, _rid(ws, "leak_col"))
    out = next(c for c in res["checks"] if c["check"] == "sibling-outlier")
    assert out["level"] in ("low", "high") and "siblings" in out["detail"]


# ----------------------------------------------------------------------------------------------- the log


def test_check_appends_its_facts_without_a_verdict(ws):
    rid = _rid(ws, "leak_col")
    res = EC.record(ws, EC.check(ws, rid))
    line = json.loads((ws / ".kaggle-gm" / "audits.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert line["id"] == rid and line["verdict"] is None and line["by"] == "edge-checks"
    assert line["risk"] == "high" and line["tier"] == 1 and line["checks"] == res["checks"]
    assert not D.load(ws).coverage(rid).covered  # facts are no audit


def test_kgkit_audit_check_status_and_dossier(ws, capsys):
    rid = _rid(ws, "leak_col")
    cli.main(["audit", "check", rid])
    out = capsys.readouterr().out
    assert "oof-vs-test" in out and "high" in out and "tier 1" in out
    cli.main(["audit", "status", rid])
    out = capsys.readouterr().out
    assert "edge audit" in out and "validation-auditor" in out and "0001_base" in out
    cli.main(["audit", "dossier", rid])
    out = capsys.readouterr().out
    assert out.startswith("# Audit dossier") and "## Checks" in out and "## Siblings" in out


def test_kgkit_audit_status_lists_what_each_record_still_needs(ws, capsys):
    for name in ("hparams", "leak_col"):
        cli.main(["audit", "check", _rid(ws, name)])
    capsys.readouterr()
    cli.main(["audit", "status"])
    out = capsys.readouterr().out.splitlines()
    leak = next(line for line in out if _rid(ws, "leak_col") in line)
    hp = next(line for line in out if _rid(ws, "hparams") in line)
    base = next(line for line in out if "0001_base" in line)
    assert "tier 1" in leak and "high" in leak
    assert "tier 0" in hp and "tier 2" in base
    assert any("not checked" in line for line in out if _rid(ws, "oof_te") in line)


def _public_stack(ws, preds, n_public=2):
    """A stack of 0001_base and public OOF columns no ledger record holds (#180)."""
    oof, test, scores = preds["base"]
    weights = {"0001_base": 0.5, **{f"public-bank/m{i}": 0.5 / n_public for i in range(n_public)}}
    return Ledger(ws).log("stack", float(np.mean(scores)), fold_scores=scores, oof=oof, test_pred=test, model="lr",
                          track="ensemble", params={"weights": weights}, tags=["stack"])["id"]


def test_status_names_external_members_once_and_never_a_dossier_for_them(ws, preds, capsys):
    """A member with no ledger record cannot be audited on its own (no record, no code, no dossier): status says the
    blend audit judges it, in one line, and the stack is covered once its own audits are (#180)."""
    sid = _public_stack(ws, preds, n_public=204)
    capsys.readouterr()
    cli.main(["audit", "status", sid])
    out = capsys.readouterr().out
    assert f"{sid}: missing 2 audits" in out
    assert f"audit of the blend step of {sid}" in out and "full audit of 0001_base" in out
    assert out.count("kgkit audit dossier") == 2
    ext = [line for line in out.splitlines() if "public-" in line]  # one line for all of them
    assert len(ext) == 1 and "204 members with no ledger record" in ext[0] and "(204)" in ext[0]
    assert f"judged in the blend audit of {sid}" in ext[0]
    D.append_audit(ws, sid, verdict="CLEAN", scope="blend", why="repro")
    D.append_audit(ws, "0001_base", verdict="CLEAN", scope="full", why="repro")
    cli.main(["audit", "status", sid])
    out = capsys.readouterr().out
    assert out.startswith(f"{sid}: covered") and "kgkit audit dossier" not in out
    assert "204 members with no ledger record" in out


def test_a_blend_dossier_lists_its_external_members_for_the_auditor_to_judge(ws, preds):
    """The blend audit is the only audit an external member gets, so its dossier lists them, with what their entries
    say (source, fold split against the stack's, early stopping), and asks the auditor to judge them (#180)."""
    oof, test, scores = preds["base"]
    led = Ledger(ws)
    folds = np.arange(N) % K
    split = led._folds_hash(folds)
    members = ["0001_base",
               {"name": "bank_a", "dataset": "alice/oof-bank", "folds_hash": split, "oof_selection": "inner"},
               {"name": "bank_b", "kernel": "bob/stack-nb", "folds_hash": "other", "oof_selection": "scored-fold"},
               "public/c.csv", {"path": "/kaggle/input/datasets/carol/oof-c/c.csv"}]
    sid = led.log("stack", float(np.mean(scores)), fold_scores=scores, oof=oof, test_pred=test, folds=folds,
                  model="lr", track="ensemble", params={"members": members}, tags=["stack"])["id"]
    text = EC.dossier(ws, sid)
    section = text.split("## Members with no ledger record (4)", 1)[1].split("\n## ", 1)[0]
    rows = {line.split(" | ")[0].strip("| "): line for line in section.splitlines() if line.startswith("| ")}
    path = "/kaggle/input/datasets/carol/oof-c/c.csv"
    assert set(rows) == {"member", "bank_a", "bank_b", "public/c.csv", path}  # 0001_base has its own audits
    assert "dataset alice/oof-bank" in rows["bank_a"] and "the stack's" in rows["bank_a"]
    assert "inner" in rows["bank_a"]
    assert "notebook bob/stack-nb" in rows["bank_b"] and "another split" in rows["bank_b"]
    assert "scored-fold" in rows["bank_b"]
    assert rows["public/c.csv"].count("not stated") == 3  # source, fold split, early stopping
    assert "dataset carol/oof-c" in rows[path]
    focus = text.split("Focus:", 1)[1].split("End the report", 1)[0]
    assert "4 members with no ledger record" in focus
    for what in ("fold split", "stacks or blends", "early stopping", "line up"):
        assert what in focus, what


def test_kgkit_audit_record_needs_a_reason(ws, capsys):
    rid = _rid(ws, "hparams")
    with pytest.raises(SystemExit):
        cli.main(["audit", "record", rid, "--verdict", "CLEAN", "--scope", "edge"])
    cli.main(["audit", "record", rid, "--verdict", "CLEAN", "--scope", "edge", "--why", "read the diff by hand"])
    e = D.load(ws).verdict(rid, "0001_base", "edge")
    assert e["by"] == "manual" and e["why"] == "read the diff by hand"


# ----------------------------------------------------------------------------------------------- the pieces


@pytest.mark.parametrize("names, kinds", [
    (["--lr", "--max-depth"], ["hparams"]),
    (["--target-encode"], ["features"]),
    (["--tta"], ["inference"]),
    (["--threshold"], ["postproc"]),
    (["--pseudo-labels"], ["data"]),
    (["--loss", "--epochs"], ["training"]),
    (["--backbone"], ["model"]),
    (["--seeds"], ["seed"]),
    (["--amp"], ["speed"]),
    (["--folds", "--device", "--smoke"], []),  # how it runs, not what it changes
    (["src/features.py"], ["features"]),
    (["src/train.py"], []),  # the pipeline itself: its kind is in what changed inside it
])
def test_infer_kinds_from_names(names, kinds):
    assert EC.infer_kinds(names) == kinds


def test_leak_lines_locate_the_added_lines_worth_reading_first():
    diff = (
        "diff --git a/src/f.py b/src/f.py\n--- a/src/f.py\n+++ b/src/f.py\n@@ -10,2 +10,4 @@ def f(df):\n"
        "     x = 1\n+    df['m'] = df.groupby('cat')['target'].transform('mean')\n"
        "+    scaler = StandardScaler().fit(df)\n+    print('hello')\n"
    )
    hits = EC.leak_lines(diff, target="target")
    assert [(h["file"], h["line"]) for h in hits] == [("src/f.py", 11), ("src/f.py", 12)]
    assert "target" in hits[0]["why"] and "fit" in hits[1]["why"]


def test_ks_distance():
    a = np.linspace(0, 1, 1000)
    assert EC.ks(a, a) == pytest.approx(0.0) and EC.ks(a, a + 2) == pytest.approx(1.0)
