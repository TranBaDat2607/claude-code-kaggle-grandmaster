"""Training curves of code that writes no trace: the fallback log parser, and the HF / Lightning / Keras adapters."""

import json
import math
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from kgkit import curve_adapters as A
from kgkit import curves as C

HF_LOG = "\n".join([
    "{'loss': 0.6931, 'grad_norm': 2.1, 'learning_rate': 2e-05, 'epoch': 0.5}",
    "{'eval_loss': 0.61, 'eval_auc': 0.81, 'eval_runtime': 3.2, 'eval_samples_per_second': 100.0, 'epoch': 1.0}",
    "{'loss': 0.55, 'learning_rate': 1.5e-05, 'epoch': 1.5}",
    "{'eval_loss': 0.55, 'eval_auc': 0.85, 'epoch': 2.0}",
    "{'eval_loss': 0.54, 'eval_auc': 0.86, 'epoch': 3.0}",
    "{'train_runtime': 100.0, 'train_loss': 0.5, 'epoch': 3.0}",
])
KERAS_LOG = """Epoch 1/5
100/100 [==============================] - 3s 25ms/step - loss: 0.6500 - auc: 0.7000 - val_loss: 0.6000 - val_auc: 0.7500
Epoch 2/5
100/100 [==============================] - 3s 25ms/step - loss: 0.5500 - auc: 0.7800 - val_loss: 0.5500 - val_auc: 0.8000
Epoch 3/5
100/100 ━━━━ 3s 25ms/step - loss: 0.4500 - auc: 0.8500 - val_loss: 0.5600 - val_auc: 0.8100"""
LIGHTNING_LOG = "\r".join(
    f"Epoch {e}: 100%|##########| 50/50 [00:05<00:00, 9.5it/s, v_num=0, train_loss={0.62 - 0.1 * e:.2f}, "
    f"val_loss={0.58 - 0.01 * e:.2f}, val_auc={0.77 + 0.02 * e:.2f}]" for e in range(3))
FOLD_LOG = """===== Fold 0 =====
epoch 1 loss 0.61 val auc 0.81
epoch 2 loss 0.51 val auc 0.84
epoch 3 loss 0.45 val auc 0.86
===== Fold 1 =====
Epoch 1/3 | train_loss=0.62 | val_auc=0.80 | lr=1e-4
Epoch 2/3 | train_loss=0.52 | val_auc=0.83 | lr=5e-5
Epoch 3/3 | train_loss=nan | val_auc=0.85 | lr=0"""


def _val(tr, key):
    return [(p["x"], p["val"][key]) for p in tr["points"] if not p.get("live") and key in (p.get("val") or {})]


# ----------------------------------------------------------------------------- the fallback parser
def test_hf_trainer_log():
    (tr,) = C.parse_log(HF_LOG)
    assert tr["meta"]["source"] == "parsed" and tr["meta"]["metric"] == {"name": "auc", "greater_is_better": True}
    assert _val(tr, "auc") == [(1.0, 0.81), (2.0, 0.85), (3.0, 0.86)]
    live = [p for p in tr["points"] if p.get("live")]
    assert live[0]["train"] == {"loss": 0.6931} and live[0]["opt"] == {"lr": 2e-05}
    assert all("runtime" not in k for p in tr["points"] for k in (p.get("val") or {}))


def test_hf_trainer_log_with_numbers_as_text():
    (tr,) = C.parse_log("{'loss': '0.7769', 'grad_norm': '0.77', 'learning_rate': '3.021e-05', 'epoch': '1.25'}\n"
                        "{'eval_loss': '0.762', 'eval_acc': '0.4219', 'eval_runtime': '0.0037', 'epoch': '2'}")
    assert _val(tr, "acc") == [(2.0, 0.4219)] and tr["points"][0]["opt"] == {"lr": 3.021e-05}


def test_keras_log():
    (tr,) = C.parse_log(KERAS_LOG)
    assert tr["meta"]["total"] == 5
    assert _val(tr, "auc") == [(1.0, 0.75), (2.0, 0.8), (3.0, 0.81)]
    assert tr["points"][0]["train"] == {"loss": 0.65, "auc": 0.7}


def test_lightning_progress_bar_counts_epochs_from_zero():
    (tr,) = C.parse_log(LIGHTNING_LOG)
    assert [x for x, _ in _val(tr, "auc")] == [1.0, 2.0, 3.0]
    assert tr["points"][0]["train"] == {"loss": 0.62}


def test_folds_from_marks_and_from_epochs_that_start_again():
    a, b = C.parse_log(FOLD_LOG)
    assert (a["meta"]["fold"], b["meta"]["fold"]) == (0, 1) and b["meta"]["total"] == 3
    assert _val(a, "auc")[-1] == (3.0, 0.86) and b["points"][0]["opt"] == {"lr": 1e-4}
    assert b["points"][-1]["health"] == {"nan_steps": 1}
    assert "nan" in C.diagnose([a, b])["health"][0]
    x, y = C.parse_log("epoch 1 score 0.8\nepoch 2 score 0.82\nepoch 1 score 0.79\nepoch 2 score 0.83")
    assert (x["meta"]["fold"], y["meta"]["fold"]) == (0, 1)


def test_lower_is_better_names_and_untrusted_names():
    (tr,) = C.parse_log("epoch 1 val_rmse=1.2\nepoch 2 val_rmse=1.1\nepoch 3 val_rmse=1.05")
    assert tr["meta"]["metric"] == {"name": "rmse", "greater_is_better": False}
    # a key that does not look like a name is dropped: the log may be someone else's text
    (tr,) = C.parse_log("epoch 1 val_auc=0.8 val_<script>=1\nepoch 2 val_auc=0.81")
    assert all(set(p.get("val", {})) <= {"auc"} for p in tr["points"])


def test_kgcurve_lines_win_and_a_log_without_curves():
    own = '[kgcurve] {"f":0,"x":1,"u":"epoch","of":2,"m":"auc","hi":1,"val":{"auc":0.7}}\nepoch 1 val auc 0.9'
    (tr,) = C.parse_log(own)
    assert tr["meta"]["source"] == "log" and _val(tr, "auc") == [(1.0, 0.7)]
    assert C.parse_log("CV AUC: 0.91234\nfold 0 score 0.9050\n") == []
    assert C.parse_log("") == []


def test_digest_of_a_parsed_log_says_where_it_came_from():
    text = C.digest(C.parse_log(KERAS_LOG), title="k")
    assert "parsed from a log" in text.splitlines()[0] and text.isascii()


def test_notebook_outputs_are_read(tmp_path):
    nb = {"cells": [{"cell_type": "code", "source": "fit()", "outputs": [{"text": KERAS_LOG.splitlines(True)}]}]}
    p = tmp_path / "nb.ipynb"
    p.write_text(json.dumps(nb), encoding="utf-8")
    assert len(C.parse_log(C.log_text(p))) == 1
    assert C.log_text(tmp_path / "missing.log") == ""


# ----------------------------------------------------------------------------- where parsed curves go
def _kgkit(args, cwd, plugin_root):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(plugin_root), os.environ.get("PYTHONPATH", "")]))
    return subprocess.run([sys.executable, "-m", "kgkit", *args], cwd=cwd, env=env, capture_output=True, text=True,
                          timeout=120)


def test_ledger_add_and_kgkit_curves_take_a_log(tmp_path, plugin_root):
    from kgkit.experiment import Ledger

    (tmp_path / "train.log").write_text(FOLD_LOG, encoding="utf-8")
    r = _kgkit(["ledger", "add", "adopted", "0.85", "--curves", "train.log"], tmp_path, plugin_root)
    assert r.returncode == 0, r.stderr
    rec = Ledger(tmp_path).records()[-1]
    assert rec["curves"]["source"] == "parsed" and rec["curves"]["folds"] == 2
    assert len(Ledger(tmp_path).load_curves(rec["id"])) == 2
    r = _kgkit(["curves", "train.log"], tmp_path, plugin_root)
    assert r.stdout.startswith("curves train.log |") and "parsed from a log" in r.stdout


def test_a_pulled_notebook_review_shows_its_parsed_curves_wrapped(tmp_path):
    from kgkit import kernels as K

    d = tmp_path / "ref" / "nb"
    d.mkdir(parents=True)
    nb = {"cells": [{"cell_type": "code", "source": "model.fit(x, y)", "outputs": [{"text": KERAS_LOG.splitlines(True)}]}]}
    (d / "nb.ipynb").write_text(json.dumps(nb), encoding="utf-8")
    K.analyse_dir(d, "a/nb", "comp")
    review = (d / "REVIEW.md").read_text(encoding="utf-8")
    assert "**Training curves** (parsed from the notebook's saved output" in review
    assert "<untrusted" in review.split("**Training curves**", 1)[1] and "parsed from a log" in review
    assert len(C.find(d)) == 1


# ----------------------------------------------------------------------------- framework adapters (logic)
def test_hf_adapter_logic(tmp_path, capsys):
    hf = A.HFCurves(tmp_path, fold=2)
    args = SimpleNamespace(metric_for_best_model="eval_auc", greater_is_better=True, max_steps=-1, num_train_epochs=3,
                           load_best_model_at_end=True)
    state = SimpleNamespace(is_world_process_zero=True, global_step=0, epoch=0.0, best_model_checkpoint=None,
                            log_history=[])
    hf.begin(args, state)
    for step, logs in ((10, {"loss": 0.69, "learning_rate": 2e-5, "epoch": 0.5}),
                       (20, {"eval_loss": 0.6, "eval_auc": 0.8, "eval_runtime": 1.0, "epoch": 1.0}),
                       (30, {"loss": 0.5, "learning_rate": 1e-5, "epoch": 1.5}),
                       (40, {"eval_loss": 0.55, "eval_auc": 0.84, "epoch": 2.0})):
        state.global_step = step
        hf.log(state, logs)
    state.best_model_checkpoint = "out/checkpoint-40"
    state.log_history = [{"step": 40, "epoch": 2.0, "eval_auc": 0.84}]
    hf.end(state)
    (tr,) = C.find(tmp_path)
    assert tr["meta"]["metric"] == {"name": "auc", "greater_is_better": True} and tr["meta"]["select"] == "best"
    assert _val(tr, "auc") == [(1.0, 0.8), (2.0, 0.84)] and tr["points"][-1]["opt"] == {"lr": 1e-5}
    assert tr["points"][-1]["train"]["loss"] == 0.5 and "runtime" not in tr["points"][0]["val"]
    assert [e for e in tr["events"] if e["event"] == "kept"][0]["x"] == 2.0 and tr["status"] == "done"
    assert "[kgcurve]" in capsys.readouterr().out


def test_lightning_adapter_logic(tmp_path):
    lt = A.LightningCurves(tmp_path, fold=0, metric="auc")
    trainer = SimpleNamespace(max_epochs=2, is_global_zero=True, sanity_checking=True, current_epoch=0,
                              callback_metrics={"val_auc": 0.5}, global_step=0, num_training_batches=4,
                              optimizers=[SimpleNamespace(param_groups=[{"lr": 1e-3}])])
    lt.begin(trainer)
    lt.validation_end(trainer)  # the sanity check is no evaluation
    trainer.sanity_checking = False
    for e in range(2):
        for _ in range(4):
            lt.batch({"loss": 0.7 - 0.1 * e})
        trainer.current_epoch, trainer.global_step = e, 4 * (e + 1)
        trainer.callback_metrics = {"val_auc": 0.8 + 0.05 * e, "val/loss": 0.5, "train_loss": 9.9}
        lt.validation_end(trainer)
    lt.end()
    (tr,) = C.find(tmp_path)
    assert _val(tr, "auc") == [(1.0, 0.8), (2.0, 0.85)] and tr["points"][0]["val"]["loss"] == 0.5
    assert tr["points"][1]["train"]["loss"] == pytest.approx(0.6) and tr["points"][0]["opt"] == {"lr": 1e-3}


def test_keras_adapter_logic(tmp_path):
    kc = A.KerasCurves(tmp_path, fold=1, metric="auc")
    kc.begin({"epochs": 3})
    for e in range(2):
        for _ in range(3):
            kc.batch({"loss": 0.6 - 0.1 * e})
        kc.epoch_end(e, {"loss": 0.6, "auc": 0.7 + e / 10, "val_loss": 0.5, "val_auc": 0.75 + e / 10}, lr=1e-3)
    kc.batch({"loss": float("nan")})
    kc.epoch_end(2, {"val_auc": float("nan")})
    kc.end()
    (tr,) = C.find(tmp_path)
    assert tr["meta"]["total"] == 3 and _val(tr, "auc") == [(1.0, 0.75), (2.0, 0.85)]
    assert tr["points"][0]["train"] == {"loss": 0.6, "auc": 0.7}
    assert "nan" in C.diagnose([tr])["health"][0]


def test_adapters_import_their_framework_only_when_called(plugin_root):
    import ast

    tree = ast.parse((plugin_root / "kgkit" / "curve_adapters.py").read_text(encoding="utf-8"))
    top = set()
    for node in tree.body:  # module level only: the frameworks are imported inside the functions
        if isinstance(node, ast.Import):
            top |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            top.add(node.module.split(".")[0])
    assert top <= set(sys.stdlib_module_names) | {"__future__"}, top


def test_hf_callback_is_a_trainer_callback(tmp_path):
    transformers = pytest.importorskip("transformers")
    cb = A.hf_callback(tmp_path, fold=0, metric="auc")
    assert isinstance(cb, transformers.TrainerCallback)
    args = SimpleNamespace(metric_for_best_model=None, greater_is_better=None, max_steps=8, num_train_epochs=1,
                           load_best_model_at_end=False)
    state = SimpleNamespace(is_world_process_zero=True, global_step=4, epoch=0.5, best_model_checkpoint=None,
                            log_history=[])
    cb.on_train_begin(args, state, None)
    cb.on_log(args, state, None, logs={"eval_auc": 0.7, "epoch": 0.5})
    cb.on_train_end(args, state, None)
    (tr,) = C.find(tmp_path)
    assert tr["meta"]["unit"] == "step" and tr["meta"]["total"] == 8 and _val(tr, "auc") == [(4.0, 0.7)]
    assert math.isclose(tr["points"][0]["val"]["auc"], 0.7)
