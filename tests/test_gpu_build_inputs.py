"""Regression tests from UAT reports (#44, #45, #46): A remote run's inputs, a vendored kgkit building kernels, the
fold-split fingerprint."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from kgkit import gpu as G
from kgkit import state as S
from kgkit import evalset as EV
from kgkit.experiment import Ledger
from uat_support import _runner_module, _split_files
from uat_support import ws  # noqa: F401  (pytest fixtures)


# ----------------------------------------------------------------------------- #44 inputs of a remote run
SHOW_INPUTS = ("import os, sys\n"
               "sys.stdout.reconfigure(encoding='utf-8')\n"  # the runner's own log must be ASCII, not this one's
               "for d, _, files in sorted(os.walk('data', followlinks=True)):\n"
               "    for f in sorted(files):\n"
               "        p = os.path.join(d, f)\n"
               "        print('SEE', p.replace(os.sep, '/'), open(p).read().strip().replace(chr(10), '|'))\n")


def _inputs_ws(tmp_path):
    root = tmp_path / "ws"
    (root / "src").mkdir(parents=True)
    S.CompetitionState(slug="demo-comp", metric="auc").save(root)
    (root / "data").mkdir()
    (root / "data" / "folds.csv").write_text("id,fold\n0,0\n1,1\n")
    (root / "src" / "show.py").write_text(SHOW_INPUTS)
    return root


def _run_inputs(root, base, mounted, **build):
    """Build a CPU kernel whose command prints every file under data/, mount ``mounted`` ({path under
    /kaggle/input: text}) and run it: (stdout, {file under data/: text}, kg_run.json)."""
    kdir = G.build_kernel(root, "show", f'"{sys.executable}" src/show.py', hours=1, user="me", accelerator="none",
                          **build)
    return _run_built(kdir, base, mounted)


def _run_built(kdir, base, mounted):
    for rel, text in mounted.items():
        (base / "input" / rel).parent.mkdir(parents=True, exist_ok=True)
        (base / "input" / rel).write_text(text)
    meta = json.loads((kdir / "kernel-metadata.json").read_text())
    env = dict(os.environ, KAGGLE_INPUT=str(base / "input"), KAGGLE_WORKING=str(base / "working"),
               KG_RUN_DIR=str(base / "run"), KG_FAKE_GPUS="0")
    env.pop("PYTHONPATH", None)
    r = subprocess.run([sys.executable, str(kdir / meta["code_file"])], env=env, capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    seen = dict(l[len("[train] SEE "):].split(" ", 1) for l in r.stdout.splitlines() if l.startswith("[train] SEE "))
    return r.stdout, seen, json.loads((base / "working" / "kg_run.json").read_text())


OOF_LIBRARIES = {
    "competitions/demo-comp/train.csv": "competition train",
    "datasets/megayak/s6e10-oof/oof_predictions.parquet": "megayak oof",
    "datasets/megayak/s6e10-oof/test_predictions.parquet": "megayak test",
    "datasets/mitudru/s6e10-oof/oof_predictions.parquet": "mitudru oof",  # another owner, the same slug
    "datasets/mitudru/s6e10-oof/test_predictions.parquet": "mitudru test",
    "datasets/thisray/s6e10-stack/oof_predictions.parquet": "thisray oof",
    "datasets/thisray/s6e10-stack/folds.csv": "thisray's split",
    "s6e10-stack/oof_members.csv": "kernel output of kagankoral",  # the layout of older Kaggle images
}


def test_flat_inputs_warn_about_every_name_two_inputs_share(tmp_path, capsys):
    root = _inputs_ws(tmp_path)
    mounted = {**OOF_LIBRARIES, "datasets/megayak/s6e10-oof/notes-\u0111.txt": "megayak notes",
               "datasets/mitudru/s6e10-oof/notes-\u0111.txt": "mitudru notes"}  # not in cp1252 (Windows consoles)
    out, seen, rep = _run_inputs(root, tmp_path / "k", mounted, resume_from=["me/old-train"],
                                 datasets=["megayak/s6e10-oof", "mitudru/s6e10-oof", "thisray/s6e10-stack",
                                           "me/not-attached"], kernels=["kagankoral/s6e10-stack"])
    note = capsys.readouterr().out  # said at build time
    assert "5 inputs are linked side by side into data/ (megayak/s6e10-oof, mitudru/s6e10-oof, thisray/s6e10-stack, " \
           "me/not-attached and 1 more): a name two of them share is linked from the first only" in note
    # the first input keeps a name; every other input that has it is named, with what holds it
    assert seen["data/oof_predictions.parquet"] == "megayak oof" and seen["data/train.csv"] == "competition train"
    for line in ["data/oof_predictions.parquet from mitudru/s6e10-oof skipped: already linked from megayak/s6e10-oof",
                 "data/test_predictions.parquet from mitudru/s6e10-oof skipped: already linked from megayak/s6e10-oof",
                 "data/oof_predictions.parquet from thisray/s6e10-stack skipped: already linked from megayak/s6e10-oof",
                 "data/folds.csv from thisray/s6e10-stack skipped: already in the code bundle",
                 "data/notes-?.txt from mitudru/s6e10-oof skipped: already linked from megayak/s6e10-oof"]:
        assert "WARNING: " + line in out
    assert seen["data/folds.csv"] == "id,fold|0,0|1,1"  # the frozen split, not the library's
    # a slug two owners share is read from each owner's folder, not twice from the first one found
    rows = {r["source"]: r for r in rep["inputs"]}
    assert rows["mitudru/s6e10-oof"]["path"].replace("\\", "/").endswith("datasets/mitudru/s6e10-oof")
    assert rows["mitudru/s6e10-oof"]["linked"] == 0 and len(rows["mitudru/s6e10-oof"]["skipped"]) == 3
    assert seen["data/oof_members.csv"] == "kernel output of kagankoral"
    assert rows["kagankoral/s6e10-stack"]["kind"] == "kernel"
    # inputs that are not there are said, the resume source too (its folds would be trained again)
    assert "WARNING: input me/not-attached not found under" in out and "Kaggle could not attach" in out
    assert "WARNING: resume source me/old-train not found under" in out
    assert "5 input entries were not linked" in out.splitlines()[-2]  # repeated at the end of the log
    assert out.isascii() and seen["data/notes-?.txt"] == "megayak notes"
    res = G.collect(root, "me/show-train", from_dir=tmp_path / "k" / "working")
    assert "inputs the run did not have: me/not-attached (not found under " in res["summary"]
    assert "me/old-train (resume source not found under " in res["summary"]
    assert ("5 input entries were not linked, as the name was already taken: data/notes-\u0111.txt "
            "from mitudru/s6e10-oof (already linked from megayak/s6e10-oof); data/oof_predictions.parquet "
            "from mitudru/s6e10-oof (already linked from megayak/s6e10-oof);") in res["summary"]
    assert "`gpu build --input-layout nested`" in res["summary"]


def test_nested_inputs_keep_every_source_in_its_own_folder(tmp_path):
    root = _inputs_ws(tmp_path)
    mounted = {**OOF_LIBRARIES, "datasets/dariushafshar/s6e10-golem-oof-library/oof.npy": "golem",
               "datasets/me/prep/train_512.csv": "preprocessed"}
    out, seen, rep = _run_inputs(root, tmp_path / "k", mounted, input_layout="nested",
                                 datasets=["megayak/s6e10-oof", "mitudru/s6e10-oof=data/ext/mitudru-s6e10-oof",
                                           "thisray/s6e10-stack",
                                           "dariushafshar/s6e10-golem-oof-library=data/ext/golem", "me/prep=data"],
                                 kernels=["kagankoral/s6e10-stack"])
    meta = json.loads((root / ".kaggle-gm" / "build" / "show-train" / "kernel-metadata.json").read_text())
    assert meta["dataset_sources"] == ["megayak/s6e10-oof", "mitudru/s6e10-oof", "thisray/s6e10-stack",
                                       "dariushafshar/s6e10-golem-oof-library", "me/prep"]  # Kaggle gets refs only
    assert meta["kernel_sources"] == ["kagankoral/s6e10-stack"]
    assert "WARNING" not in out and rep["input_layout"] == "nested"
    assert seen == {
        "data/folds.csv": "id,fold|0,0|1,1", "data/train.csv": "competition train",
        "data/train_512.csv": "preprocessed",  # =data: this one beside the competition data
        "data/ext/s6e10-oof/oof_predictions.parquet": "megayak oof",
        "data/ext/s6e10-oof/test_predictions.parquet": "megayak test",
        "data/ext/mitudru-s6e10-oof/oof_predictions.parquet": "mitudru oof",
        "data/ext/mitudru-s6e10-oof/test_predictions.parquet": "mitudru test",
        "data/ext/s6e10-stack/oof_predictions.parquet": "thisray oof",
        "data/ext/s6e10-stack/folds.csv": "thisray's split",
        "data/ext/kout-s6e10-stack/oof_members.csv": "kernel output of kagankoral",
        "data/ext/golem/oof.npy": "golem"}
    assert G.diagnose(rep) == []


def test_an_input_is_not_linked_into_a_folder_another_input_holds(tmp_path):
    root = _inputs_ws(tmp_path)
    mounted = {"competitions/demo-comp/train.csv": "competition train", "datasets/me/prep/ext/notes.txt": "notes",
               "datasets/megayak/s6e10-oof/oof_predictions.parquet": "megayak oof"}
    out, seen, rep = _run_inputs(root, tmp_path / "k", mounted, input_layout="nested",
                                 datasets=["me/prep=data", "megayak/s6e10-oof"])
    assert "WARNING: input megayak/s6e10-oof not linked: data/ext is already linked from me/prep" in out
    assert seen["data/ext/notes.txt"] == "notes" and not (tmp_path / "k" / "input" / "datasets" / "me" / "prep" / "ext"
                                                           / "s6e10-oof").exists()  # nothing written into an input
    assert "megayak/s6e10-oof (data/ext is already linked from me/prep)" in G.diagnose(rep)[0]




def test_each_input_is_found_in_the_folder_of_its_owner_and_kind(tmp_path, plugin_root):
    inp = tmp_path / "input"
    for d in ["competitions/demo/train/lib", "datasets/a/demo", "datasets/a/lib", "datasets/b/lib", "datasets/abc/abc",
              "notebooks/a/lib", "old-style"]:
        (inp / d).mkdir(parents=True)
    R = _runner_module(plugin_root, inp)
    refs = {"demo": "competition", "a/demo": "dataset", "a/lib": "dataset", "b/lib": "dataset", "abc/abc": "dataset",
            "a/lib ": "kernel", "x/old-style": "dataset", "x/missing": "dataset"}
    found = R.scan_inputs([r.strip() for r in refs])
    got = {f"{r.strip()} {k}": R.find_source(found, r.strip(), k) for r, k in refs.items()}
    rel = {k: v.relative_to(inp).as_posix() if v else None for k, v in got.items()}
    assert rel == {"demo competition": "competitions/demo", "a/demo dataset": "datasets/a/demo",
                   "a/lib dataset": "datasets/a/lib", "b/lib dataset": "datasets/b/lib",
                   "abc/abc dataset": "datasets/abc/abc",  # an owner folder named like the slug is walked into
                   "a/lib kernel": "notebooks/a/lib", "x/old-style dataset": "old-style", "x/missing dataset": None}
    assert all("train" not in str(p) for p, _ in found["lib"])  # the walk stays out of an input's own folders


def test_build_places_each_input_and_refuses_folders_outside_data(ws, monkeypatch, capsys):
    from kgkit import cli

    srcs = G.input_sources(["a/lib", "b/lib=data\\ext\\b-lib", "c/x=data"], ["a/lib", "d/run"], "nested")
    assert [(s["ref"], s["kind"], s["dest"]) for s in srcs] == [
        ("a/lib", "dataset", "data/ext/lib"), ("b/lib", "dataset", "data/ext/b-lib"), ("c/x", "dataset", "data"),
        ("a/lib", "kernel", "data/ext/kout-lib"), ("d/run", "kernel", "data/ext/kout-run")]
    assert [s["dest"] for s in G.input_sources(["a/lib", "a/lib"], [], "flat")] == ["data"]
    with pytest.raises(SystemExit, match=r"a/lib and b/lib would share the folder data/ext/lib/: give b/lib its own, "
                                         r"e\.g\. --dataset b/lib=data/ext/lib-b"):
        G.input_sources(["a/lib", "b/lib"], [], "nested")
    with pytest.raises(SystemExit, match="would share the folder data/ext/lib/"):  # also with a folder given to one
        G.input_sources(["a/lib=data/ext/lib", "b/lib"], [], "nested")
    G.input_sources(["a/lib=data/ext", "b/lib=data/ext"], [], "nested")  # given on purpose: one folder for both
    for bad in ["a/lib=../lib", "a/lib=/abs/lib", "a/lib=src/lib", "a/lib=artifacts/lib", "a/lib=", "a/lib=data/../x"]:
        with pytest.raises(SystemExit, match="the folder must be data or one under it"):
            G.input_sources([bad], [], "flat")
    with pytest.raises(SystemExit, match="expected <owner>/<slug>"):
        G.input_sources(["lib"], [], "flat")
    with pytest.raises(SystemExit, match="--input-layout tree"):
        G.input_sources([], [], "tree")
    monkeypatch.chdir(ws)
    cli.main(["gpu", "build", "--name", "stk", "--cmd", "python src/stack.py", "--hours", "1", "--user", "me",
              "--include", "--accelerator", "none", "--input-layout", "nested", "--dataset", "a/lib", "b/x=data",
              "--kernel", "a/lib"])
    text = capsys.readouterr().out
    assert "inputs: data/ <- demo, b/x; data/ext/lib/ <- a/lib; data/ext/kout-lib/ <- a/lib" in text
    assert "side by side" not in text
    tm = json.loads((ws / ".kaggle-gm" / "build" / "stk-train" / "kg-train.json").read_text())
    assert tm["input_layout"] == "nested" and tm["inputs"][0] == {"ref": "demo", "kind": "competition", "dest": "data"}


# ----------------------------------------------------------------------------- #45 vendored kgkit
def _kgkit(cwd, home, *args, **env_extra):
    """``python -m kgkit`` as a session's Bash command runs it with ``PYTHONPATH=<home>``: the plugin, or a folder
    `kgkit vendor` copied kgkit into."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "KGKIT_HOME")}
    return subprocess.run([sys.executable, "-m", "kgkit", *args], cwd=cwd, env={**env, "PYTHONPATH": str(home),
                          **env_extra}, capture_output=True, text=True, timeout=300)


def test_a_vendored_kgkit_builds_a_kernel_with_its_own_runner(tmp_path, plugin_root):
    root = _inputs_ws(tmp_path)
    r = _kgkit(root, plugin_root, "vendor", "src")
    assert r.returncode == 0 and "copied kgkit " in r.stdout, r.stdout + r.stderr
    with (root / "src" / "kgkit" / "kaggle_gpu_runner.py").open("a") as f:
        f.write("# the vendored copy's runner\n")
    r = _kgkit(root, root / "src", "gpu", "build", "--name", "show", "--cmd", f'"{sys.executable}" src/show.py',
               "--hours", "1", "--user", "me", "--accelerator", "none")
    assert r.returncode == 0, r.stdout + r.stderr
    kdir = root / ".kaggle-gm" / "build" / "show-train"
    assert "# the vendored copy's runner" in (kdir / "show_train.py").read_text(encoding="utf-8")
    out, seen, rep = _run_built(kdir, tmp_path / "k", {"competitions/demo-comp/train.csv": "competition train"})
    assert seen == {"data/folds.csv": "id,fold|0,0|1,1", "data/train.csv": "competition train"}
    assert rep["inputs"][0]["source"] == "demo-comp" and rep["inputs"][0]["linked"] == 1


def test_vendor_never_removes_the_kgkit_it_runs_from(tmp_path, plugin_root):
    _kgkit(tmp_path, plugin_root, "vendor", "src")
    r = _kgkit(tmp_path, tmp_path / "src", "vendor", "src")
    assert r.returncode == 1 and "is the kgkit running this command" in r.stderr
    assert "kgkit vendor src" in r.stderr and (tmp_path / "src" / "kgkit" / "gpu.py").is_file()
    r = _kgkit(tmp_path, tmp_path / "src", "vendor", "lib")  # a copy of the copy: nothing is removed
    assert r.returncode == 0 and (tmp_path / "lib" / "kgkit" / "kaggle_gpu_runner.py").is_file()


def test_init_from_a_vendored_kgkit_takes_the_template_from_the_plugin_or_says_why_not(tmp_path, plugin_root):
    _kgkit(tmp_path, plugin_root, "vendor", "lib")
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    r = _kgkit(a, tmp_path / "lib", "init", "demo", "--metric", "auc")
    assert r.returncode == 0 and "CLAUDE.md not written" in r.stdout and not (a / "CLAUDE.md").exists()
    r = _kgkit(b, tmp_path / "lib", "init", "demo", "--metric", "auc", KGKIT_HOME=str(plugin_root))
    assert r.returncode == 0 and "not written" not in r.stdout
    assert "# Kaggle competition: demo" in (b / "CLAUDE.md").read_text(encoding="utf-8")


# ----------------------------------------------------------------------------- #46 fold-split fingerprint


def _old_hash(data: bytes, suffix: bytes = b"") -> str:
    """The fingerprint kgkit 1.7.1 took: sha1 of the file's bytes (then '|' and the columns of an eval spec)."""
    import hashlib

    return hashlib.sha1(data + suffix).hexdigest()[:12]




def test_folds_hash_is_of_the_split_not_of_the_file_bytes(tmp_path):
    folds = np.arange(70_000) % 4  # more rows than one batch of the reader
    (tmp_path / "data").mkdir()
    f = tmp_path / "data" / "folds.csv"
    want = Ledger(tmp_path)._folds_hash(folds)  # what Ledger.log(folds=...) records for the array
    for what, data in _split_files(folds).items():
        f.write_bytes(data)
        assert EV.folds_file_hash(tmp_path) == want, what
        assert EV.fold_ids(data) == [0, 1, 2, 3], what
    moved = folds.copy()
    moved[0] = 1
    f.write_bytes(_split_files(moved)["pandas on Linux"])
    assert EV.folds_file_hash(tmp_path) != want  # one row in another fold: another split
    f.write_bytes(_split_files(folds[::-1])["no id column"])
    assert EV.folds_file_hash(tmp_path) != want  # without ids, the row order is the assignment
    f.write_bytes(b"id,split\r\n0,a\r\n")  # not a split kgkit can read: still one fingerprint for both line endings
    other = EV.folds_file_hash(tmp_path)
    f.write_bytes(b"id,split\n0,a\n")
    assert EV.folds_file_hash(tmp_path) == other and other != want
    with pytest.raises(ValueError, match="no 'fold' column"):
        EV.fold_ids(b"id,split\n0,a\n")
    with pytest.raises(ValueError, match="fold 'x' is not an integer"):
        EV.fold_ids(b"id,fold\n0,1\n1,x\n")


def test_records_from_older_kgkit_stay_on_their_split_after_a_move_to_linux(ws, monkeypatch, capsys):
    """The issue: records logged on Windows carry sha1 of the CRLF bytes of data/folds.csv; on Linux the same split
    was regenerated with LF."""
    from kgkit import cli

    monkeypatch.chdir(ws)
    rng = np.random.default_rng(0)
    folds = np.arange(60) % 5
    y = (rng.random(60) < 0.5).astype(int)
    (ws / "data").mkdir()
    pd.DataFrame({"id": np.arange(60), "target": y}).to_csv(ws / "data" / "train.csv", index=False)
    linux, windows = _split_files(folds)["pandas on Linux"], _split_files(folds)["pandas on Windows"]
    (ws / "data" / "folds.csv").write_bytes(linux)
    led = Ledger(ws)
    win = led.log("win", 0.7, fold_scores=[0.7] * 5, oof=rng.random(60), decision="keep")
    gone = led.log("gone", 0.7, fold_scores=[0.7] * 5, oof=rng.random(60))
    lp = ws / ".kaggle-gm" / "ledger.jsonl"
    old = {win["id"]: _old_hash(windows), gone["id"]: _old_hash(b"id,fold\r\n0,1\r\n")}  # a split no longer on disk
    lp.write_text("".join(json.dumps({**r, "folds_hash": old[r["id"]]}) + "\n" for r in map(json.loads, lp.read_text(
        encoding="utf-8").splitlines())), encoding="utf-8")
    EV.log_comparison(ws, {"new": win["id"], "base": "0000", "eval": _old_hash(windows), "question": "paired",
                           "gain": 0.01, "se": 0.004, "decision": "keep", "method": "bootstrap"})

    new = Ledger(ws).log("linux", 0.71, fold_scores=[0.71] * 5, oof=rng.random(60))
    led = Ledger(ws)
    assert new["folds_hash"] == EV.folds_file_hash(ws) == led.get(win["id"])["folds_hash"]
    assert led.get(gone["id"])["folds_hash"] == old[gone["id"]]  # another split stays another split
    assert led.decisions_on_evalset() == 1
    assert EV.recent_noise(ws, led.eval_key())["se"] == 0.004
    cli.main(["ledger", "compare", new["id"], win["id"], "--truth", "data/train.csv:target", "--boot", "50"])
    assert "different fold splits" not in capsys.readouterr().out
    cli.main(["ledger", "compare", new["id"], gone["id"], "--truth", "data/train.csv:target", "--boot", "50"])
    assert "different fold splits" in capsys.readouterr().out
    cli.main(["ledger", "decide", new["id"], "discard", "no gain"])  # a rewrite of the ledger stores the upgrade
    on_disk = {r["id"]: r["folds_hash"] for r in map(json.loads, lp.read_text(encoding="utf-8").splitlines())}
    assert on_disk[win["id"]] == new["folds_hash"] and on_disk[gone["id"]] == old[gone["id"]]


def test_eval_hash_is_of_the_labels_not_of_the_file_bytes(tmp_path):
    st = S.CompetitionState(slug="x", validation="holdout+lb", eval_truth="h.csv:y,z")
    rows = [(f"s{i}", i % 2, i % 3) for i in range(30)]
    lf = "id,y,z\n" + "".join(f"{i},{y},{z}\n" for i, y, z in rows)

    def key(text: str) -> str:
        (tmp_path / "h.csv").write_bytes(text.encode())
        return EV.current_key(tmp_path, st)

    want = key(lf)
    assert key(lf.replace("\n", "\r\n")) == want
    assert key('"id","y","z"\n' + "".join(f'"{i}","{y}","{z}"\n' for i, y, z in rows)) == want
    assert key("z,note,y,id\n" + "".join(f"{z},x,{y},{i}\n" for i, y, z in rows)) == want
    assert key("id,y,z\n" + "".join(f"{i},{y}.0,{z}\n" for i, y, z in rows)) == want
    assert key(lf.replace("s0,0,0", "s0,1,0")) != want  # one label changed
    assert key("id,y,z\n" + "".join(f"{i},{z},{y}\n" for i, y, z in rows)) != want  # y and z swapped
    key(lf)
    old = _old_hash(lf.replace("\n", "\r\n").encode(), b"|y,z")  # 1.7.1, holdout file written on Windows
    assert EV.upgrades(tmp_path, [old, "zz"], st) == {old: want}
    (tmp_path / "h.parquet").write_bytes(b"PAR1 binary")  # no line endings: still the bytes
    assert EV.spec_hash(tmp_path, "h.parquet:y") == _old_hash(b"PAR1 binary", b"|y")


def test_gpu_build_reads_the_folds_of_any_csv_writer(tmp_path):
    root = _inputs_ws(tmp_path)
    folds = np.arange(12) % 3
    (root / "data" / "folds.csv").write_bytes(_split_files(folds)["quoted"])
    kdir = G.build_kernel(root, "q", "python src/train.py --folds {fold}", hours=1, user="me", accelerator="none")
    assert json.loads((kdir / "kg-train.json").read_text())["folds"] == [0, 1, 2]
    (root / "data" / "folds.csv").write_bytes(b"id,split\n0,a\n")
    with pytest.raises(SystemExit, match="data/folds.csv: no 'fold' column"):
        G.build_kernel(root, "q", "python src/train.py --folds {fold}", hours=1, user="me", accelerator="none")
