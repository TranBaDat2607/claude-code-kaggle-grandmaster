"""`kgkit profile`: a table of attributes for data that is not a table, and the commands that read it
(kgkit/unitprofile.py)."""

import gzip
import struct
import wave

import numpy as np
import pandas as pd
import pytest

from kgkit import cli
from kgkit import metrics as M
from kgkit import textcap as TC
from kgkit import unitprofile as UP
from kgkit.experiment import Ledger

WORDS = np.array([f"w{i}{'aeiou'[i % 5] * (i % 7)}" for i in range(3000)])


def _texts(rng, n, lo=20, hi=80):
    return [" ".join(rng.choice(WORDS, rng.integers(lo, hi))) for _ in range(n)]


def _ws(tmp_path, monkeypatch, train=None, metric="auc", target="target", id_col="id", task="nlp"):
    monkeypatch.chdir(tmp_path)
    cli.main(["init", "demo", "--metric", metric, "--target", target, "--id-col", id_col, "--task", task])
    if train is not None:
        train.to_csv(tmp_path / "data" / "train.csv", index=False)
    return tmp_path


def _profile(capsys, *args) -> str:
    capsys.readouterr()
    cli.main(["profile", *map(str, args)])
    out = capsys.readouterr().out
    out.encode("ascii")
    assert TC.size(out.splitlines()) <= TC.LIST_BYTES + 200
    return out


def _name(ws, split="train") -> str:
    """The table's path as the output writes it: CSV where no parquet library is installed (CI)."""
    p = ws / "artifacts" / "profile" / f"{split}.parquet"
    return f"artifacts/profile/{split}" + (".parquet" if p.is_file() else ".csv")


def _table(ws, split="train") -> pd.DataFrame:
    p = ws / _name(ws, split)
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


# ------------------------------------------------------------------------------------------- texts
def test_texts_get_attributes_copies_and_drift(tmp_path, monkeypatch, capsys):
    rng = np.random.default_rng(0)
    texts = _texts(rng, 300)
    texts[200] = texts[10].replace("w1", "W1") + " one more word"  # an edited copy
    texts[201:210] = ["yes"] * 9  # short answers repeat without being copies
    df = pd.DataFrame({"id": np.arange(300) + 5, "text": texts, "target": rng.integers(0, 2, 300)})
    ws = _ws(tmp_path, monkeypatch, df)
    test = pd.DataFrame({"id": np.arange(150) + 900, "text": [texts[0], *_texts(rng, 149, 90, 140)]})
    test.to_csv("data/test.csv", index=False)
    out = _profile(capsys, "data/train.csv:text", "--test", "data/test.csv:text")
    t = _table(ws)
    assert t["id"].tolist() == df["id"].tolist() and t["target"].tolist() == df["target"].tolist()
    assert t["n_chars"].tolist() == df["text"].str.len().tolist()
    assert t["near_dup"][200] == t["near_dup"][10] and t["copies"][10] == 2
    assert t["copies"][201] == 1 and t["near_dup"].nunique() == 299
    assert "2 train texts (0.7%) are near copies of another" in out
    assert "1 test texts copy a train one" in out and str(_table(ws, "test")["near_dup"][0]) == str(t["near_dup"][0])
    assert next(ln for ln in out.splitlines() if ln.startswith("n_words")).count("DIFFERS") == 1
    assert "target" not in out.split("attribute")[1].split("copies:")[0]  # the label is no attribute


def test_a_sample_test_set_is_no_evidence_of_no_drift(tmp_path, monkeypatch, capsys):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"id": range(200), "text": _texts(rng, 200), "target": 0})
    _ws(tmp_path, monkeypatch, df)
    df[["id", "text"]].head(3).to_csv("data/test.csv", index=False)
    out = _profile(capsys, "data/train.csv", "--test", "data/test.csv")  # the text column is found
    assert "cannot check train/test drift: 3 test texts" in out and "DIFFERS" not in out and "kgkit adv" not in out
    assert "no attribute differs" not in out
    assert "no --test given" in _profile(capsys, "data/train.csv:text")


def test_the_same_split_twice_shows_no_drift():
    rng = np.random.default_rng(0)
    real = sum(UP.drift(pd.Series(rng.gamma(2, 1, 800)), pd.Series(rng.gamma(2, 1, 300)))[1] for _ in range(500))
    named = sum(UP.drift(pd.Series(rng.choice(list("abc"), 800)), pd.Series(rng.choice(list("abc"), 300)))[1]
                for _ in range(500))
    assert real <= 3 and named <= 3
    assert UP.drift(pd.Series(["jpg"] * 200), pd.Series(["png"] * 200)) == (1.0, True)


def test_unrelated_texts_are_not_copies():
    rng = np.random.default_rng(1)
    sig = [UP._minhash(t) for t in _texts(rng, 3000)]
    assert len(set(UP.text_copies(sig).tolist())) == 3000


# ------------------------------------------------------------------------------------------- files
def _images(folder, rng, n, size=(160, 120)):
    Image = pytest.importorskip("PIL.Image")
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for i in range(n):
        im = Image.fromarray(rng.integers(0, 255, (9, 9, 3), dtype=np.uint8)).resize(size, Image.Resampling.BICUBIC)
        im.save(folder / f"{i:04d}.png")
        out.append(im)
    return Image, out


def test_images_copies_flat_and_broken_files(tmp_path, monkeypatch, capsys):
    rng = np.random.default_rng(0)
    folder = tmp_path / "data" / "train_images"
    Image, ims = _images(folder, rng, 60)
    ims[3].resize((100, 75)).convert("RGB").save(folder / "0060.jpg", quality=70)  # smaller and recompressed
    for i in (61, 62):
        Image.new("RGB", (160, 120)).save(folder / f"{i:04d}.png")
    (folder / "0063.png").write_bytes(b"not an image")
    Image.fromarray((rng.random((40, 40)) * 60000).astype(np.uint16)).save(folder / "0064.png")
    ids = rng.permutation(65)  # integers, where the files are zero-padded
    ws = _ws(tmp_path, monkeypatch, pd.DataFrame({"id": ids, "target": ids % 10}), "accuracy", task="cv")
    out = _profile(capsys, "data/train_images")
    t = _table(ws).set_index("id")
    assert t.index.tolist() == ids.tolist() and (t["target"] == t.index % 10).all()
    assert t.loc[0, ["width", "height", "channels"]].tolist() == [160, 120, 3]
    assert t.loc[60, "near_dup"] == t.loc[3, "near_dup"] and t.loc[61, "copies"] == t.loc[62, "copies"] == 1
    assert t["unreadable"].sum() == 1 and "1 of 65 could not be read" in out and "0063.png" in out
    assert 60 < t.loc[64, "brightness"] < 190  # 16 bits: scaled, not clipped to white


def test_a_missing_library_costs_its_columns_not_the_run(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "data" / "train_images"
    folder.mkdir(parents=True)
    for i in range(30):
        (folder / f"{i}.png").write_bytes(bytes([i % 29]) * 100)
    ws = _ws(tmp_path, monkeypatch, pd.DataFrame({"id": range(30), "target": 0}), task="cv")

    def lib(name, pip):
        raise UP.Missing(pip)

    monkeypatch.setattr(UP, "_lib", lib)
    out = _profile(capsys, "data/train_images")
    assert "30 image(s): only name and size were read, pillow is not installed (`pip install pillow`)" in out
    t = _table(ws)
    assert "width" not in t and (t["bytes"] == 100).all()
    assert t["near_dup"][29] == t["near_dup"][0] and t["copies"].max() == 2  # identical bytes are still found


def test_sounds_are_read_with_the_standard_library(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "data" / "clips"
    folder.mkdir(parents=True)
    tone = (np.sin(np.arange(16000) / 5) * 12000).astype("<i2")
    for name, x in (("a", tone), ("b", np.concatenate([tone, np.zeros(16000, "<i2")]))):
        with wave.open(str(folder / f"{name}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(x.tobytes())
    ws = _ws(tmp_path, monkeypatch, pd.DataFrame({"id": ["a.wav", "b.wav"], "target": [0, 1]}), task="audio")
    _profile(capsys, "data/clips")
    t = _table(ws)
    assert t["id"].tolist() == ["a.wav", "b.wav"] and t["seconds"].tolist() == [1.0, 2.0]
    assert t["silence"][0] == 0 and t["silence"][1] == pytest.approx(0.5, abs=0.02)
    assert t["sample_rate"].tolist() == [16000, 16000]


def _nifti(path, dims, pix):
    h = bytearray(352)
    h[0:4] = struct.pack("<i", 348)
    h[40:56] = struct.pack("<8h", len(dims), *dims, *[1] * (7 - len(dims)))
    h[76:108] = struct.pack("<8f", 1, *pix, *[0] * (7 - len(pix)))
    with gzip.open(path, "wb") as f:
        f.write(bytes(h))


def test_volumes_arrays_and_tables_are_read_from_their_header_or_once(tmp_path):
    _nifti(tmp_path / "v.nii.gz", (128, 100, 40), (0.5, 0.5, 3.0))
    (tmp_path / "m.mha").write_bytes(b"ObjectType = Image\nDimSize = 10 20 30\nElementSpacing = 1 1 2.5\n"
                                     b"ElementDataFile = LOCAL\n\x00\xff\x00")
    x = np.ones((12, 50), dtype=np.float32)
    x[:, :5] = np.nan
    np.save(tmp_path / "a.npy", x)
    pd.DataFrame({"v": [1.0, None, 3.0]}).to_csv(tmp_path / "s.csv", index=False)
    (tmp_path / "z.bin").write_bytes(b"123")
    names = ["v.nii.gz", "m.mha", "a.npy", "s.csv", "z.bin"]
    df, notes, sig = UP.profile_files({n: [tmp_path / n] for n in names})
    df.index = names
    assert df.loc["v.nii.gz", ["dim_x", "dim_z", "spacing_z"]].tolist() == [128, 40, 3.0]
    assert df.loc["m.mha", ["dim_y", "spacing_z"]].tolist() == [20, 2.5]
    assert df.loc["a.npy", "missing"] == pytest.approx(0.1) and df.loc["a.npy", "dim_1"] == 50
    assert df.loc["s.csv", "n_rows"] == 3 and df.loc["z.bin", "bytes"] == 3
    assert not notes and sig[0] == "file"


def test_a_folder_is_the_unit_when_the_table_names_folders(tmp_path, monkeypatch, capsys):
    """A DICOM series, the frames of a video: one row per folder, however deep its files."""
    ids = [f"study_{i}" for i in range(12)]
    for i, s in enumerate(ids):
        d = tmp_path / "data" / "scans" / s / "axial"
        d.mkdir(parents=True)
        for k in range(i + 2):
            np.save(d / f"{k:03d}.npy", np.zeros((8, 8 + i)))
    ws = _ws(tmp_path, monkeypatch, pd.DataFrame({"id": ids, "target": 0}), task="cv")
    out = _profile(capsys, "data/scans")
    t = _table(ws)
    assert "12 folders in train" in out and t["id"].tolist() == ids
    assert t["n_files"].tolist() == list(range(2, 14)) and t["dim_1"].tolist() == list(range(8, 20))
    _profile(capsys, "data/scans", "--unit", "file")
    assert len(_table(ws)) == sum(range(2, 14))


def test_files_of_a_sealed_vault_or_without_a_label_are_left_out(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "data" / "docs"
    folder.mkdir(parents=True)
    for i in range(50):
        (folder / f"d{i}.txt").write_text(f"document {i}", encoding="utf-8")
    ws = _ws(tmp_path, monkeypatch, pd.DataFrame({"id": [f"d{i}" for i in range(40)] + ["gone"], "target": 1}))
    out = _profile(capsys, "data/docs")
    assert "10 texts have no row in the table: left out" in out and "1 rows of the table have no text" in out
    t = _table(ws)
    assert len(t) == 41 and np.isnan(t["n_chars"][40]) and t["near_dup"][40] == "row gone"


def test_ten_classes_are_not_ten_file_names():
    names = [f"{i}.png" for i in range(1000)]
    df = pd.DataFrame({"key": [f"img-{i}" for i in range(1000)], "label": np.arange(1000) % 10})
    assert UP.match_rows(names, df, "key") is None
    boxes = pd.DataFrame({"box": range(3000), "file": [f"train/{i // 3}.png" for i in range(3000)]})
    rows, col = UP.match_rows(names, boxes, "id")
    assert col == "file" and rows[7] == 21


def test_several_rows_per_image_give_one_row_each(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "data" / "docs"
    folder.mkdir(parents=True)
    for i in range(60):
        (folder / f"d{i}.txt").write_text("x" * (i + 1), encoding="utf-8")
    ws = _ws(tmp_path, monkeypatch, pd.DataFrame({"id": [f"d{i // 2}" for i in range(120)], "target": 1}))
    out = _profile(capsys, "data/docs")
    t = _table(ws)
    assert "several rows per text" in out and len(t) == 60 and "target" not in t
    assert t.set_index("id").loc["d7", "n_chars"] == 8


# ------------------------------------------------------------------------------------------- rows, instances, limits
def test_sessions_and_series_are_groups_of_rows(tmp_path, monkeypatch, capsys):
    ev = pd.DataFrame({"session": np.repeat(["a", "b", "c"], [3, 5, 2]), "item": [1, 1, 2, 1, 2, 3, 4, 5, 9, 9],
                       "ts": [0, 10, 40, 0, 1, 2, 3, 4, 100, 700], "price": np.arange(10.0)})
    ws = _ws(tmp_path, monkeypatch, None, task="recsys")
    ev.to_csv("data/events.csv", index=False)
    _profile(capsys, "data/events.csv", "--group", "session")
    t = _table(ws).set_index("id")
    assert t["n_rows"].to_dict() == {"a": 3, "b": 5, "c": 2} and t["distinct item"].to_dict() == {"a": 2, "b": 5, "c": 1}
    assert t["time_span"].to_dict() == {"a": 40, "b": 4, "c": 600} and t.loc["a", "longest_gap"] == 30


def test_your_own_attributes_for_any_other_format(tmp_path, monkeypatch, capsys):
    ws = _ws(tmp_path, monkeypatch, None, task="optimization")
    (ws / "data" / "inst").mkdir()
    for i in range(4):
        (ws / "data" / "inst" / f"p{i}.sat2").write_text("p cnf %d 9" % (10 * i), encoding="utf-8")
    (ws / "src").mkdir(exist_ok=True)
    (ws / "src" / "attrs.py").write_text("def describe(path):\n    v = int(path.read_text().split()[2])\n"
                                         "    return {'variables': v, 'density': 9 / v}\n", encoding="utf-8")
    out = _profile(capsys, "data/inst", "--fn", "src/attrs.py:describe")
    t = _table(ws)
    assert t["variables"][1:].tolist() == [10, 20, 30] and "ZeroDivisionError" in out and t["unreadable"].sum() == 1
    with pytest.raises(SystemExit, match="has no function nope"):
        cli.main(["profile", "data/inst", "--fn", "src/attrs.py:nope"])
    with pytest.raises(SystemExit, match="module:function"):
        cli.main(["profile", "data/inst", "--fn", "describe"])


def test_a_sample_says_its_share_and_keeps_the_rows(tmp_path, monkeypatch, capsys):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"id": range(200), "text": _texts(rng, 200), "target": 0})
    ws = _ws(tmp_path, monkeypatch, df)
    out = _profile(capsys, "data/train.csv:text", "--max-units", 50)
    t = _table(ws)
    assert "train: a random 25% was read (50 of 200" in out
    assert t["id"].tolist() == df["id"].tolist() and t["n_chars"].notna().sum() == 50


@pytest.mark.parametrize("args,why", [(["data/nowhere"], "no such file or folder"), (["data/train.csv:nope"], "no column nope"),
                                      (["data/train.csv"], "name the text column"), (["data/empty"], "holds no file")])
def test_what_cannot_be_read_is_said(tmp_path, monkeypatch, args, why):
    ws = _ws(tmp_path, monkeypatch, pd.DataFrame({"id": [1, 2], "x": [0.5, 0.1], "target": 0}))
    (ws / "data" / "empty").mkdir()
    with pytest.raises(SystemExit, match=why):
        cli.main(["profile", *args])


def test_without_a_parquet_library_it_writes_csv(tmp_path, monkeypatch, capsys):
    df = pd.DataFrame({"id": range(60), "text": _texts(np.random.default_rng(0), 60), "target": 0})
    ws = _ws(tmp_path, monkeypatch, df)
    _profile(capsys, "data/train.csv:text")

    def no_engine(self, *a, **k):
        raise ImportError("no pyarrow")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", no_engine)
    assert "artifacts/profile/train.csv" in _profile(capsys, "data/train.csv:text")
    assert UP.table_path(ws).suffix == ".csv" and not (ws / "artifacts/profile/train.parquet").exists()


# ------------------------------------------------------------------------------------------- the commands that read it
def _failing_on_short_texts(tmp_path, monkeypatch, n=2500):
    rng = np.random.default_rng(0)
    texts = _texts(rng, n, 5, 120)
    size = np.array([len(t) for t in texts])
    y = rng.integers(0, 2, n)
    p = np.clip(0.5 + 0.35 * (2 * y - 1) + rng.normal(0, 0.2, n), 0.01, 0.99)
    short = size < np.quantile(size, 0.2)
    p[short] = np.where(rng.random(short.sum()) < 0.4, 1 - p[short], p[short])
    ws = _ws(tmp_path, monkeypatch, pd.DataFrame({"id": np.arange(n) + 7, "text": texts, "target": y}))
    pd.DataFrame({"id": np.arange(n) + 7, "fold": np.arange(n) % 5}).to_csv("data/folds.csv", index=False)
    Ledger(ws).log("m", M.score("auc", y, p), oof=p)
    return ws


def test_errors_groups_by_the_profile_by_itself(tmp_path, monkeypatch, capsys):
    _failing_on_short_texts(tmp_path, monkeypatch)
    cli.main(["errors", "0001"])
    assert "\n1. " not in capsys.readouterr().out  # free text is no group
    _profile(capsys, "data/train.csv:text")
    cli.main(["errors", "0001"])
    out = capsys.readouterr().out
    first = out.split("\n1. ")[1].splitlines()[0]
    assert first.startswith(("`n_chars`", "`n_words`", "`compress`")) and "`target`" not in out


def test_a_profile_of_other_units_is_no_error(tmp_path, monkeypatch, capsys):
    ws = _failing_on_short_texts(tmp_path, monkeypatch, 600)
    UP._write(pd.DataFrame({"id": ["a", "b"], "n_chars": [1, 2]}), ws / UP.OUT / "train")
    cli.main(["errors", "0001"])
    assert "n_chars" not in capsys.readouterr().out


def _with_copies(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    texts = _texts(rng, 250)
    texts += [t + " again" for t in texts[:50]]
    df = pd.DataFrame({"id": np.arange(300) * 3, "text": texts, "target": rng.integers(0, 2, 300)})
    ws = _ws(tmp_path, monkeypatch, df)
    df.assign(text=_texts(rng, 300))[["id", "text"]].to_csv("data/test.csv", index=False)
    return ws, df


FOLDS = ["folds", "data/train.csv", "--group", "near_dup", "--target", "target", "--id-col", "id", "--out", "data/folds.csv"]


def test_the_commands_that_read_the_training_file_take_the_table(tmp_path, monkeypatch, capsys):
    ws, df = _with_copies(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match="kgkit profile <the raw data>` finds the near copies first"):
        cli.main(FOLDS)
    out = _profile(capsys, "data/train.csv:text", "--test", "data/test.csv:text")
    assert "kgkit folds data/train.csv --group near_dup --id-col id --out data/folds.csv" in out
    cli.main(FOLDS)
    f = pd.read_csv(ws / "data" / "folds.csv")
    assert f["id"].tolist() == df["id"].tolist() and (f["fold"][:50].to_numpy() == f["fold"][250:].to_numpy()).all()
    cli.main(["recheck", "--seed", "7"])
    r = pd.read_csv(ws / "data" / "folds_recheck_s7.csv")["fold"].to_numpy()
    assert (r[:50] == r[250:]).all() and (r != f["fold"].to_numpy()).any()
    cli.main(["screen", "new", "s", "--frac", "0.3"])
    cli.main(["scan", "all", _name(ws)])
    capsys.readouterr()
    cli.main(["adv", _name(ws), _name(ws, "test"), "--drop", "id,target,near_dup"])
    assert "adversarial AUC" in capsys.readouterr().out


def test_a_vault_keeps_copies_together_and_takes_its_labels_out_of_the_table(tmp_path, monkeypatch, capsys):
    ws, df = _with_copies(tmp_path, monkeypatch)
    _profile(capsys, "data/train.csv:text")
    with pytest.raises(SystemExit, match="name the training file"):
        cli.main(["folds", _name(ws), *FOLDS[2:], "--vault", "0.2"])
    cli.main(FOLDS)
    cli.main(["vault", "seal", "--frac", "0.2"])  # the recipe's group is a column of the profile table
    left = pd.read_csv(ws / "data" / "train.csv")
    sealed = set(df["id"]) - set(left["id"])
    assert sealed and list(left.columns) == ["id", "text", "target"]
    assert list(pd.read_csv(ws / "data" / "vault.csv").columns) == ["id", "text"]
    assert not any((i in sealed) != (i + 750 in sealed) for i in range(0, 150, 3))  # a copy never crosses the seal
    assert _table(ws)["id"].tolist() == left["id"].tolist()  # no sealed label stays in the workspace
    cli.main(FOLDS)  # re-drawn on the visible rows: the vault stays sealed
    f = pd.read_csv(ws / "data" / "folds.csv").set_index("id")["fold"]
    assert set(f.index[f == -2]) == sealed
    assert "have no row in the table" not in _profile(capsys, "data/train.csv:text")


def test_a_table_made_before_the_data_changed_is_refused(tmp_path, monkeypatch, capsys):
    ws, df = _with_copies(tmp_path, monkeypatch)
    _profile(capsys, "data/train.csv:text")
    df.assign(id=df["id"] + 1).to_csv("data/train.csv", index=False)
    with pytest.raises(SystemExit, match="run `kgkit profile` again"):
        cli.main(FOLDS)
