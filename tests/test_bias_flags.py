"""Bias gates before size (#165): a member or final whose CV is inflated by construction (members on another split,
early stopping on the scored fold, components fitted to the public board, a teacher fitted on the stack's OOF, stack
weights fitted on the OOF they report) is blocked whatever its gain; a noise threshold never catches these."""

import datetime as dt

import numpy as np
import pytest

from kgkit import bias as B
from kgkit import cli
from kgkit import state as S
from kgkit.experiment import Ledger


@pytest.fixture
def led(tmp_path):
    S.CompetitionState(slug="demo", metric="auc", deadline=(dt.date.today() + dt.timedelta(days=20)).isoformat()
                       ).save(tmp_path)
    return Ledger(tmp_path)


def _blend(led, members, **params):
    return led.log("blend", 0.9, model="blend", params={"members": [m["id"] for m in members], "oof": "nested",
                                                        **params})


def _codes(led, rec):
    return sorted((f["code"], f["member"]) for f in B.flags(led.get(rec["id"]), led.records()))


def test_a_clean_blend_has_no_flags(led):
    a, b = led.log("a", 0.8), led.log("b", 0.81)
    assert B.flags(led.get(_blend(led, [a, b])["id"]), led.records()) == []
    assert B.flags(led.get(a["id"]), led.records()) == []


def test_each_bias_is_flagged_on_the_member_that_carries_it(led):
    a = led.log("a", 0.8)
    other = led.update(led.log("other", 0.8)["id"], folds_hash="ffff")
    es = led.log("es", 0.8, oof_selection="scored-fold")
    es_param = led.log("es2", 0.8, params={"early_stopping_on": "scored-fold"})
    fitted = led.log("fitted", 0.8, tags=["public-lb-fitted"])
    tuned = led.log("tuned", 0.8, tags=["public-tuned"])
    teacher = led.log("teacher", 0.8, tags=["oof-teacher"])
    blend = led.update(_blend(led, [a, other, es, es_param, fitted, tuned, teacher])["id"], folds_hash="aaaa")
    assert _codes(led, blend) == sorted([
        ("other-split", other["id"]), ("scored-fold-stop", es["id"]), ("scored-fold-stop", es_param["id"]),
        ("public-fit", fitted["id"]), ("public-fit", tuned["id"]), ("oof-teacher", teacher["id"])])
    assert all(f["why"] for f in B.flags(led.get(blend["id"]), led.records()))


def test_stack_weights_fitted_in_sample_flag_the_blend_itself(led):
    a, b = led.log("a", 0.8), led.log("b", 0.81)
    blend = _blend(led, [a, b], oof="in-sample")
    assert _codes(led, blend) == [("in-sample-stack", blend["id"])]


def test_flags_follow_a_stack_of_blends_down_to_its_leaves(led):
    a, es = led.log("a", 0.8), led.log("es", 0.8, oof_selection="scored-fold")
    inner = _blend(led, [a, es])
    outer = _blend(led, [inner, led.log("c", 0.8)])
    assert _codes(led, outer) == [("scored-fold-stop", es["id"])]


def test_a_flagged_blend_or_member_cannot_be_kept_without_a_reason(led):
    a, es = led.log("a", 0.8), led.log("es", 0.8, oof_selection="scored-fold")
    led.decide(a["id"], "baseline")
    blend = _blend(led, [a, es])
    with pytest.raises(ValueError, match=r"(?s)scored-fold-stop.*--accept-bias"):
        led.decide(blend["id"], "keep")
    with pytest.raises(ValueError, match="scored-fold-stop"):
        led.decide(es["id"], "keep", member=True)
    led.decide(blend["id"], "discard")  # discarding is always allowed
    r = led.decide(blend["id"], "keep", accept_bias="the scored fold is only used for the stop, checked by hand")
    assert r["decision"] == "keep" and r["bias_accepted"] == ["scored-fold-stop " + es["id"]]
    assert "checked by hand" in r["decision_note"]


def test_a_member_entry_is_flagged_like_a_member_record(led):
    """#172 with #165 step 3: a stack script that lists a public column as an entry, with no ledger record, records
    its split and its stop rule beside it, and the column is gated like a record would be."""
    a = led.log("a", 0.8)
    stack = led.update(_blend(led, [a])["id"], params={"oof": "nested", "members": [
        a["id"],
        {"name": "bank_gb", "dataset": "alice/oof-bank", "folds_hash": "ffff"},
        {"name": "alex_tabm", "dataset": "alex/oofs", "oof_selection": "scored-fold"},
        {"name": "probe", "path": "/kaggle/input/x/p.npy", "tags": ["public-lb-fitted"]},
        {"name": "clean", "dataset": "alice/oof-bank", "folds_hash": "aaaa"}]}, folds_hash="aaaa")
    assert _codes(led, stack) == sorted([("other-split", "bank_gb"), ("scored-fold-stop", "alex_tabm"),
                                         ("public-fit", "probe")])
    assert B.gated(led.get(stack["id"]))


def test_a_single_run_is_a_direction_and_is_not_gated(led):
    """Early stopping on the scored fold in a plain run is compared like for like (`selection_note`): the gate is
    for members and finals, where a flagged component inflates what the stack reports."""
    led.decide(led.log("a", 0.8)["id"], "baseline")
    es = led.log("es", 0.81, oof_selection="scored-fold")
    assert led.decide(es["id"], "keep")["decision"] == "keep"


# ----------------------------------------------------------------------------- the verdict, end to end
@pytest.fixture
def ws(tmp_path, monkeypatch, binary_df):
    monkeypatch.chdir(tmp_path)
    cli.main(["init", "demo", "--metric", "auc", "--target", "target", "--id-col", "id"])
    binary_df.to_csv(tmp_path / "data" / "train.csv", index=False)
    cli.main(["folds", "data/train.csv", "--target", "target", "--id-col", "id", "--out", "data/folds.csv"])
    return tmp_path


SPEC = ["--truth", "data/train.csv:target", "--folds", "data/folds.csv:fold"]


def _import(ws, binary_df, name, noise, seed, *extra):
    rng = np.random.default_rng(seed)
    signal = 1.5 * binary_df["x1"] - binary_df["x2"]
    np.save(ws / f"{name}.npy", signal + rng.normal(0, noise, len(signal)))
    np.save(ws / f"{name}_test.npy", rng.random(50))
    cli.main(["ledger", "import", name, f"{name}.npy", "--test", f"{name}_test.npy", *SPEC, *extra])
    return Ledger(ws).records()[-1]


def test_a_blend_over_a_flagged_member_is_blocked_whatever_its_gain(ws, binary_df, capsys):
    _import(ws, binary_df, "weak", 3.0, 1)
    cli.main(["ledger", "decide", "0001", "baseline"])
    _import(ws, binary_df, "strong", 0.3, 2, "--tag", "oof-teacher")
    assert Ledger(ws).get("0002")["tags"] == ["external", "oof-teacher"]  # import takes --tag
    capsys.readouterr()
    cli.main(["blend", "--exp", "0001", "0002", *SPEC, "--name", "b1"])
    out = capsys.readouterr().out
    assert "BLOCKED" in out and "oof-teacher" in out and "0002_strong" in out and "--accept-bias" in out
    with pytest.raises(SystemExit, match="--accept-bias"):  # the first blend: the ensemble's baseline
        cli.main(["exp", "finish", "0003", "baseline"])
    cli.main(["exp", "finish", "0003", "baseline", "--accept-bias", "the teacher saw only its own folds"])
    rec = Ledger(ws).get("0003")
    assert rec["decision"] == "baseline" and rec["bias_accepted"] == ["oof-teacher 0002_strong"]
    _import(ws, binary_df, "mid", 1.0, 3)
    capsys.readouterr()
    cli.main(["blend", "--exp", "0001", "0002", "0004", *SPEC, "--name", "b2"])
    out = capsys.readouterr().out  # compared with the accepted blend: the verdict itself is BLOCKED
    assert "0005_b2 vs 0003_b1: BLOCKED" in out and "but bias comes first" in out
    assert "kgkit exp finish 0005_b2 keep --accept-bias" in out


def test_bias_is_standard_library_only(plugin_root):
    """Decisions and the session brief read it: no numpy, no pandas."""
    import ast
    import sys

    tree = ast.parse((plugin_root / "kgkit" / "bias.py").read_text(encoding="utf-8"))
    mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level == 0}
    assert mods <= set(sys.stdlib_module_names) | {"__future__"}, mods
