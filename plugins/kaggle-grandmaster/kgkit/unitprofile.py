"""`kgkit profile`: one row of cheap attributes per raw unit (a text, an image, a clip, a volume, a series, a session,
a problem instance), so the tools that read a table also work where the data is not one.

    kgkit profile data/train_images --test data/test_images    # files, or one folder per unit (DICOM series, frames)
    kgkit profile data/train.csv:text --test data/test.csv:text
    kgkit profile data/events.csv --group session_id           # rows of one unit: a session, a series, a query
    kgkit profile data/instances --fn src/attrs.py:describe    # anything else: your function, path (or row) -> dict

It writes ``artifacts/profile/{train,test}.parquet`` (never committed). When ``data/train.csv`` names the units, the
train table has its rows, in its order, with the id and the target, so every command that takes the training file takes
it: `kgkit scan all`, `eda`, `adv` (train/test drift). `kgkit folds data/train.csv --group near_dup` and `kgkit errors` join it by themselves.

What it reads: a file's header, or the file once. An image is also compared with the others by a perceptual hash and
a text by its overlapping pieces: ``near_dup`` names the group of copies a unit belongs to (over train and test
together), the group a leak-free split needs. A library that is missing (Pillow, soundfile, pydicom, cv2) costs its
columns, said in the output, never the run.
"""

from __future__ import annotations

import gzip
import importlib
import importlib.util
import math
import os
import re
import struct
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import textcap as TC

MAX_UNITS = 200_000  # files (or folders, or rows) read; more are sampled, and the share is printed
MIN_TEST = 100  # test units under which a train/test difference cannot be told from chance
OUT = Path("artifacts") / "profile"
NEAR, COPIES = "near_dup", "copies"
IMAGE = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"}
AUDIO = {".wav", ".flac", ".ogg", ".mp3", ".aiff", ".aif", ".m4a", ".opus"}
VIDEO = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
TEXT = {".txt", ".md", ".json", ".jsonl", ".xml", ".html", ".htm", ".py", ".java", ".c", ".cpp", ".js", ".tex", ".rtf",
        ".yaml", ".yml", ".mps", ".lp", ".cnf", ".tsp"}
TABLE = {".csv", ".tsv", ".parquet", ".feather"}
AUDIO_SECONDS = 120  # the part of a clip its level and silence are read from
TEXT_BYTES = 20_000  # the part of a text its copies are looked for with
MAX_PIXELS = 60_000_000  # a larger image (a whole slide) gives its size only
MIN_COPY_BYTES = 40  # shorter texts ("yes") repeat without being copies


class Missing(Exception):
    """A library this kind of file needs is not installed (its name)."""


def _lib(name: str, pip: str):
    try:
        return importlib.import_module(name)
    except ImportError:
        raise Missing(pip) from None


# ------------------------------------------------------------------------------------------------ one unit
def text_row(s) -> dict:
    """Length, layout and make-up of one text; ``compress`` is its size once compressed: low for repetition."""
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return {"n_chars": 0, "n_words": 0, "n_lines": 0}
    s = str(s)
    n, raw = len(s), s.encode("utf-8", "replace")
    out = {"n_chars": n, "n_words": len(s.split()), "n_lines": s.count("\n") + 1}
    if n:
        a = np.frombuffer(raw, dtype=np.uint8)
        out |= {"non_ascii": float((a >= 0xC0).sum() / n), "digits": float(((a >= 48) & (a <= 57)).sum() / n),
                "upper": float(((a >= 65) & (a <= 90)).sum() / n),
                "punct": float((((a >= 33) & (a <= 47)) | ((a >= 58) & (a <= 64)) | ((a >= 91) & (a <= 96))
                                | ((a >= 123) & (a <= 126))).sum() / n),
                "compress": len(zlib.compress(raw[:200_000])) / min(len(raw), 200_000)}
    return out


def image_row(path: Path) -> dict:
    Image = _lib("PIL.Image", "pillow")
    Image.MAX_IMAGE_PIXELS = None  # the competition's own files; the largest are not decoded below
    with Image.open(path) as im:
        out = {"width": im.width, "height": im.height, "aspect": im.width / max(im.height, 1),
               "channels": len(im.getbands())}
        if im.width * im.height > MAX_PIXELS:
            return out
        if im.mode[0] in "IF":  # 16-bit and float images keep their range
            a = np.asarray(im, dtype=float)
            r, c = (np.linspace(0, n, k + 1).astype(int)[:-1] for n, k in zip(a.shape, (16, 17)))
            g = np.add.reduceat(np.add.reduceat(a, r, 0), c, 1) if min(a.shape) >= 17 else np.zeros((16, 17))
            g = g / np.maximum(np.outer(np.diff([*r, a.shape[0]]), np.diff([*c, a.shape[1]])), 1)
            g = g * 255 / max(a.max(), 1e-9)
        else:
            im.draft("L", (128, 128))  # a JPEG decodes straight to about this size
            g = np.asarray(im.convert("L").resize((17, 16), Image.Resampling.BOX), dtype=float)
    out |= {"brightness": float(g.mean()), "contrast": float(g.std())}
    if g.std() > 2:  # a flat image looks like every other flat image
        out["_hash"] = np.packbits(g[:, :-1] > g[:, 1:] + 1).tobytes()
    return out


def _levels(x: np.ndarray) -> dict:
    x = x.reshape(len(x), -1).mean(1) if x.ndim > 1 else x
    if not len(x):
        return {}
    frame = max(len(x) // 400, 1)
    rms = np.sqrt((x[: len(x) // frame * frame].reshape(-1, frame) ** 2).mean(1))
    return {"rms": float(np.sqrt((x ** 2).mean())), "peak": float(np.abs(x).max()),
            "silence": float((rms < 0.05 * max(rms.max(), 1e-9)).mean())}


def audio_row(path: Path) -> dict:
    if path.suffix.lower() == ".wav":
        import wave

        try:
            with wave.open(str(path)) as w:
                rate, width, ch, n = w.getframerate(), w.getsampwidth(), w.getnchannels(), w.getnframes()
                raw = w.readframes(min(n, AUDIO_SECONDS * rate))
            out = {"seconds": n / max(rate, 1), "sample_rate": rate, "channels": ch}
            if width in (1, 2, 4):
                x = np.frombuffer(raw, dtype={1: np.uint8, 2: "<i2", 4: "<i4"}[width]).astype(float)
                x = (x - 128) / 128 if width == 1 else x / float(2 ** (8 * width - 1))
                out |= _levels(x[: len(x) // ch * ch].reshape(-1, ch))
            return out
        except wave.Error:  # float or compressed WAV: soundfile reads it
            pass
    sf = _lib("soundfile", "soundfile")
    with sf.SoundFile(str(path)) as f:
        out = {"seconds": len(f) / max(f.samplerate, 1), "sample_rate": f.samplerate, "channels": f.channels}
        return out | _levels(f.read(AUDIO_SECONDS * f.samplerate, always_2d=True))


def video_row(path: Path) -> dict:
    cv2 = _lib("cv2", "opencv-python-headless")
    v = cv2.VideoCapture(str(path))
    try:
        if not v.isOpened():
            raise ValueError("cannot be opened")
        n, fps = int(v.get(cv2.CAP_PROP_FRAME_COUNT)), float(v.get(cv2.CAP_PROP_FPS))
        return {"frames": n, "fps": fps, "seconds": n / fps if fps > 0 else float("nan"),
                "width": int(v.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(v.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    finally:
        v.release()


def _volume(dims, spacing) -> dict:
    out = {f"dim_{a}": int(d) for a, d in zip("xyzt", dims)}
    return out | {f"spacing_{a}": float(s) for a, s in zip("xyz", spacing)}


def nifti_row(path: Path) -> dict:
    with (gzip.open if path.name.endswith(".gz") else open)(path, "rb") as f:
        h = f.read(352)
    end = "<" if struct.unpack("<i", h[:4])[0] in (348, 540) else ">"
    if struct.unpack(end + "i", h[:4])[0] != 348:
        raise ValueError("not a NIfTI-1 header")
    dim, pix = struct.unpack(end + "8h", h[40:56]), struct.unpack(end + "8f", h[76:108])
    return _volume(dim[1:1 + min(dim[0], 4)], pix[1:4])


def metaimage_row(path: Path) -> dict:
    with open(path, "rb") as f:
        head = f.read(4096).split(b"ElementDataFile")[0].decode("latin-1")
    kv = {k.strip(): v.split() for k, _, v in (ln.partition("=") for ln in head.splitlines()) if v}
    return _volume([int(v) for v in kv["DimSize"]], [float(v) for v in kv.get("ElementSpacing", [])])


def dicom_row(path: Path) -> dict:
    d = _lib("pydicom", "pydicom").dcmread(str(path), stop_before_pixels=True)
    sp = [float(v) for v in getattr(d, "PixelSpacing", None) or ()]
    out = {"height": getattr(d, "Rows", None), "width": getattr(d, "Columns", None),
           "spacing_x": sp[0] if sp else None, "slice_thickness": getattr(d, "SliceThickness", None)}
    out = {k: float(v) for k, v in out.items() if v not in (None, "")}
    for tag, name in (("Modality", "modality"), ("Manufacturer", "manufacturer"), ("BodyPartExamined", "body_part"),
                      ("PhotometricInterpretation", "photometric"), ("SeriesDescription", "series")):
        if getattr(d, tag, None):
            out[name] = str(getattr(d, tag))
    return out


def array_row(path: Path) -> dict:
    a = np.load(path, mmap_mode="r", allow_pickle=False)
    if isinstance(a, np.lib.npyio.NpzFile):
        with a:
            return {"arrays": len(a.files)}
    out = {"n_values": int(a.size)} | {f"dim_{i}": int(d) for i, d in enumerate(a.shape[:4])}
    if a.size and a.dtype.kind in "biuf":
        flat = a.reshape(-1)
        x = np.asarray(flat[:: max(a.size // 200_000, 1)], dtype=float)
        ok = x[np.isfinite(x)]
        out["missing"] = float(1 - len(ok) / len(x))
        if len(ok):
            out |= {"mean": float(ok.mean()), "std": float(ok.std()), "min": float(ok.min()), "max": float(ok.max())}
    return out


def table_row(path: Path) -> dict:
    from .cli_common import _read

    df = pd.read_csv(path, sep="\t") if path.suffix.lower() == ".tsv" else _read(str(path))
    num = df.select_dtypes("number")
    out = {"n_rows": len(df), "n_cols": df.shape[1], "missing": float(df.isna().to_numpy().mean()) if df.size else 0.0}
    for c in num.columns[:8]:
        out |= {f"std {c}": float(num[c].std()), f"mean {c}": float(num[c].mean())}
    return out


def _reader(path: Path):
    """``(kind, function)`` of a file by its name; ``(None, None)`` when only its size and name can be read."""
    name, ext = path.name.lower(), path.suffix.lower()
    if name.endswith((".nii", ".nii.gz")):
        return "volume", nifti_row
    for exts, kind, fn in ((IMAGE, "image", image_row), (AUDIO, "audio", audio_row), (VIDEO, "video", video_row),
                           ({".mha", ".mhd"}, "volume", metaimage_row), ({".dcm", ".dicom"}, "DICOM file", dicom_row),
                           ({".npy", ".npz"}, "array", array_row), (TABLE, "table", table_row),
                           (TEXT, "text", lambda p: text_row(p.read_text(encoding="utf-8", errors="replace")))):
        if ext in exts:
            return kind, fn
    return None, None


# ------------------------------------------------------------------------------------------------ copies
def _link(bands: list[np.ndarray], same, n: int, lags: int = 8) -> np.ndarray:
    """The group of each of ``n`` units: those that share one of the ``bands`` (keys; a negative one matches nothing)
    with a unit near them in that band's order and pass ``same(i, j)``, and whatever they are linked to in turn."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    left, right = [], []
    for key in bands:
        order = np.argsort(key, kind="stable")
        order = order[key[order] >= 0]
        k = key[order]
        for lag in range(1, lags + 1):
            at = np.flatnonzero(k[lag:] == k[:-lag])
            if not len(at):
                break
            i, j = order[at], order[at + lag]
            ok = same(i, j)
            left.append(i[ok])
            right.append(j[ok])
    i, j = (np.concatenate(x) if x else np.zeros(0, int) for x in (left, right))
    return connected_components(coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)), directed=False)[1]


def image_copies(hashes: list[bytes | None], bits: int = 10) -> np.ndarray:
    """Groups of images whose 256-bit gradient hashes differ in at most ``bits`` bits: resized or
    recompressed copies, not crops."""
    ok = np.array([h is not None for h in hashes])
    h = np.stack([np.frombuffer(x or bytes(32), dtype=np.uint8) for x in hashes])
    words = np.ascontiguousarray(h).view(np.uint32).astype(np.int64)
    ones = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    return _link([np.where(ok, w, -1) for w in words.T], lambda i, j: ones[h[i] ^ h[j]].sum(1) <= bits, len(h))


_MIX = np.random.default_rng(7).integers(1, 2 ** 63, (2, 64), dtype=np.uint64) | np.uint64(1)


def _minhash(s) -> np.ndarray | None:
    raw = " ".join(str(s).lower().split()).encode("utf-8", "replace")[:TEXT_BYTES]
    if s is None or len(raw) < MIN_COPY_BYTES:
        return None
    w = np.lib.stride_tricks.sliding_window_view(np.frombuffer(raw, dtype=np.uint8), 8)
    h = np.unique(np.ascontiguousarray(w).view("<u8").ravel())
    with np.errstate(over="ignore"):
        h = h * np.uint64(0x9E3779B97F4A7C15)
        h ^= h >> np.uint64(31)
        return ((h[:, None] * _MIX[0] + _MIX[1]) >> np.uint64(33)).min(0).astype(np.int64)


def text_copies(sig: list[np.ndarray | None], share: float = 0.75) -> np.ndarray:
    """Groups of texts that share at least about ``share`` of their 8-byte pieces (by their :func:`_minhash`)."""
    ok = np.array([s is not None for s in sig])
    m = np.stack([s if s is not None else np.zeros(64, dtype=np.int64) for s in sig])
    bands = []
    for b in range(16):
        key = np.zeros(len(m), dtype=np.int64)
        for c in range(4):
            key = (key * 1_000_003 + m[:, 4 * b + c]) & 0x7FFFFFFFFFFFFFF
        bands.append(np.where(ok, key, -1))
    return _link(bands, lambda i, j: (m[i] == m[j]).mean(1) >= share, len(m))


def file_copies(files: list[Path]) -> np.ndarray:
    """Groups of byte-identical files: only those that share their size are read."""
    import hashlib

    sizes = np.array([f.stat().st_size for f in files])
    key = np.full(len(files), -1, dtype=np.int64)
    _, inv, count = np.unique(sizes, return_inverse=True, return_counts=True)
    for i in np.flatnonzero((count[inv.ravel()] > 1) & (sizes > 0)):
        try:
            h = hashlib.sha256()
            with open(files[i], "rb") as f:
                while block := f.read(1 << 20):
                    h.update(block)
            key[i] = int.from_bytes(h.digest()[:7], "big")
        except OSError:
            continue
    return _link([key], lambda i, j: np.ones(len(i), bool), len(files), lags=1)


# ------------------------------------------------------------------------------------------------ all units
def _load_fn(spec: str | None):
    """The user's ``module:function`` or ``file.py:function``."""
    if not spec:
        return None
    mod, _, name = spec.rpartition(":")
    if not mod or not name:
        raise SystemExit(f"--fn takes module:function or file.py:function, not {spec!r}")
    if mod.endswith(".py"):
        s = importlib.util.spec_from_file_location("kg_profile_fn", mod)
        if s is None or not Path(mod).is_file():
            raise SystemExit(f"--fn: no file {mod}")
        m = importlib.util.module_from_spec(s)
        s.loader.exec_module(m)
    else:
        sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / "src")]
        m = importlib.import_module(mod)
    if not callable(getattr(m, name, None)):
        raise SystemExit(f"--fn: {mod} has no function {name}")
    return getattr(m, name)


def walk(root: Path) -> list[Path]:
    out = []
    for d, dirs, names in os.walk(root):
        dirs[:] = sorted(x for x in dirs if not x.startswith("."))
        out += [Path(d) / n for n in sorted(names) if not n.startswith(".") and n != "Thumbs.db"]
    return out


def _bare(name: str) -> str:
    """A name without its extension (``a.nii.gz`` -> ``a``); a dot inside a plain id stays."""
    low = name.lower()
    if low.endswith(".gz"):
        name, low = name[:-3], low[:-3]
    ext = Path(name).suffix
    known = IMAGE | AUDIO | VIDEO | TEXT | TABLE | {".npy", ".npz", ".dcm", ".dicom", ".nii", ".mha", ".mhd"}
    return name[: -len(ext)] if ext.lower() in known else name


def match_rows(names: list[str], df: pd.DataFrame, id_col: str | None) -> tuple[np.ndarray, str] | None:
    """``(row of df for each unit, or -1; the column that names them)``: a unit's relative path or its last part,
    without extension, against an id or a path column (``7`` finds ``007.png``). None when no column names half of the
    units or of the rows."""
    best, found = (0.0, 0.0), None
    keys = {"path": [_bare(n) for n in names], "name": [_bare(n.rsplit("/", 1)[-1]) for n in names]}
    if keys["name"] and all(k.isdigit() for k in keys["name"]):
        keys["number"] = [str(int(k)) for k in keys["name"]]
    head = df.iloc[:200]
    cols = [c for c in df.columns if c == id_col or pd.api.types.is_integer_dtype(df[c]) or (
        not pd.api.types.is_numeric_dtype(df[c]) and head[c].astype(str).str.len().median() <= 200)]
    for c in sorted(cols, key=lambda c: c != id_col):
        v = df[c].astype(str).str.replace("\\", "/", regex=False)
        for how, ks in keys.items():
            vals = v.map(_bare) if how == "path" else v.map(lambda x: _bare(x.rsplit("/", 1)[-1]))
            pos = pd.Series(np.arange(len(vals)), index=vals.to_numpy())
            pos = pos[~pos.index.duplicated()]
            at = pos.reindex(ks).to_numpy(dtype=float)
            hit = np.where(np.isnan(at), -1, at).astype(int)
            units = (hit >= 0).mean() if len(hit) else 0.0
            values = len(np.unique(hit[hit >= 0])) / max(len(pos), 1)
            if c != id_col and len(pos) <= 50:  # ten classes match any ten numbered files
                values = 0.0
            share = (round(max(units, values), 3), round(min(units, values), 3))  # a tie: the id column, then the first
            if share > best:
                best, found = share, (hit, str(c))
    return found if best[0] >= 0.5 else None


def _folders(files: list[Path], root: Path, df, id_col) -> dict[str, list[Path]]:
    """Files by the folder that is their unit: at the depth whose names the training file uses, else the deepest."""
    rel = [f.relative_to(root).parts[:-1] for f in files]
    depths = range(1, max((len(r) for r in rel), default=0) + 1)
    pick = None
    for d in depths:
        names = sorted({"/".join(r[:d]) for r in rel if len(r) >= d})
        if df is not None and names and match_rows(names, df, id_col) is not None:
            pick = d
            break
    out: dict[str, list[Path]] = {}
    for f, r in zip(files, rel):
        if r and (pick is None or len(r) >= pick):
            out.setdefault("/".join(r if pick is None else r[:pick]), []).append(f)
    return out


def _sample(items: list, limit: int) -> tuple[list, float]:
    if len(items) <= limit:
        return items, 1.0
    keep = np.sort(np.random.default_rng(0).permutation(len(items))[:limit])
    return [items[i] for i in keep], limit / len(items)


def profile_files(units: dict[str, list[Path]], fn=None) -> tuple[pd.DataFrame, list[str], tuple | None]:
    """One row per unit (a file, or a folder read through its middle file), what could not be read, and what copies
    are looked for with: ``(kind, one signature per unit)``."""
    names = list(units)
    missing: dict[str, dict[str, int]] = {}
    bad: list[str] = []
    kinds: dict[str, int] = {}

    def one(name: str) -> dict:
        files = units[name]
        mid = files[len(files) // 2]
        sizes = [f.stat().st_size for f in files]
        row = {"bytes": sum(sizes), "format": mid.suffix.lower() or "none"}
        if len(files) > 1 or mid.name != name.rsplit("/", 1)[-1]:
            row["n_files"] = len(files)
        if "/" in name:
            row["folder"] = name.rsplit("/", 1)[0]
        kind, read = _reader(mid)
        row["_kind"] = kind or "file"
        for f, arg in ((read, mid), (fn, mid if len(files) == 1 else mid.parent)):
            if f is None:
                continue
            try:
                row |= dict(f(arg))
            except Missing as e:
                row["_missing"] = str(e)
            except Exception as e:
                row["_bad"] = f"{name} ({type(e).__name__}: {TC.cut(str(e), 60)})"
        return row

    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        rows = list(pool.map(one, names))
    for r in rows:
        kind = r.pop("_kind")
        kinds[kind] = kinds.get(kind, 0) + 1
        lib = r.pop("_missing", None)
        if lib:
            missing.setdefault(lib, {})[kind] = missing.get(lib, {}).get(kind, 0) + 1
        if "_bad" in r:
            bad.append(r.pop("_bad"))
            r["unreadable"] = 1
    hashes = [r.pop("_hash", None) for r in rows]
    df = pd.DataFrame(rows, index=range(len(rows)))
    if "unreadable" in df:
        df["unreadable"] = df["unreadable"].fillna(0).astype(int)
    single = all(len(v) == 1 for v in units.values())
    sig = ("image", hashes) if any(h is not None for h in hashes) else ("file", [v[0] for v in units.values()]) if single \
        else None
    notes = [f"{sum(k.values())} {'/'.join(k)}(s): only name and size were read, {lib} is not installed "
             f"(`pip install {lib}`)" for lib, k in missing.items()]
    if bad:
        notes.append(f"{len(bad)} of {len(names)} could not be read (column `unreadable`): " + "; ".join(bad[:3])
                     + (f"; and {len(bad) - 3} more" if len(bad) > 3 else ""))
    df.attrs["kinds"] = kinds
    return df, notes, sig


def profile_texts(df: pd.DataFrame, cols: list[str], fn=None) -> tuple[pd.DataFrame, tuple]:
    out = pd.DataFrame(index=range(len(df)))
    for c in cols:
        part = pd.DataFrame([text_row(v) for v in df[c].tolist()])
        out = pd.concat([out, part if len(cols) == 1 else part.add_prefix(f"{c} ")], axis=1)
    if fn is not None:
        out = pd.concat([out, pd.DataFrame([dict(fn(r)) for r in df.to_dict("records")])], axis=1)
    whole = df[cols].astype(str).agg("\n".join, axis=1) if len(cols) > 1 else df[cols[0]]
    return out, ("text", [_minhash(t) for t in whole.tolist()])


def _time_like(s: pd.Series, name: str) -> pd.Series | None:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.astype("int64") / 1e9
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float) if re.search(r"time|date|^ts$|stamp", str(name), re.I) else None
    if re.search(r"time|date|^ts$|stamp", str(name), re.I):
        t = pd.to_datetime(s, errors="coerce")
        if t.notna().mean() > 0.9:
            return (t - pd.Timestamp(0, tz=getattr(t.dt, "tz", None))).dt.total_seconds()
    return None


def profile_groups(df: pd.DataFrame, by: str, skip: tuple = ()) -> pd.DataFrame:
    """One row per value of ``by``: how many rows, how much is missing, over what time, how varied (first 12 columns)."""
    g = df.groupby(by, sort=False)
    rest = [c for c in df.columns if c != by and c not in skip]
    out = {"n_rows": g.size()}
    if rest and df[rest].isna().any().any():
        out["missing"] = df[rest].isna().mean(axis=1).groupby(df[by], sort=False).mean()
    done = 0
    for c in rest:
        if done >= 12:
            break
        t = _time_like(df[c], c)
        if t is not None and "time_span" not in out:
            tg = t.groupby(df[by], sort=False)
            out["time_span"] = tg.max() - tg.min()
            step = tg.diff().groupby(df[by], sort=False)
            out["median_step"], out["longest_gap"] = step.median(), step.max()
        elif pd.api.types.is_float_dtype(df[c]):
            out[f"mean {c}"], out[f"std {c}"] = g[c].mean(), g[c].std()
        else:
            out[f"distinct {c}"] = g[c].nunique()
        done += 1
    return pd.DataFrame(out).rename_axis(by).reset_index()


# ------------------------------------------------------------------------------------------------ the command
class Side:
    """The units of one split: their ids, attributes, and the rows of its table they belong to."""

    def __init__(self, ids, attrs: pd.DataFrame, notes=(), share: float = 1.0, what: str = "unit", total: int = 0,
                 sig: tuple | None = None):
        self.ids, self.attrs, self.notes, self.share, self.what = np.asarray(ids), attrs, list(notes), share, what
        self.total, self.sig = total or len(self.ids), sig


def _plural(what: str) -> str:
    return {"query": "queries"}.get(what, f"{what}s")


def read_side(spec: str, table: pd.DataFrame | None, id_col: str | None, group: str | None = None, fn=None,
              unit: str | None = None, limit: int = MAX_UNITS) -> Side:
    """The units of ``spec``: a folder of files, ``FILE:COL[,COL]`` of texts, or FILE with ``--group``."""
    from . import evalset as E
    from .cli_common import _read

    p = Path(spec)
    if p.is_dir():
        files = walk(p)
        if not files:
            raise SystemExit(f"{spec} holds no file")
        flat = {f.relative_to(p).as_posix(): [f] for f in files}
        folders = _folders(files, p, table, id_col) if unit != "file" else {}
        by_folder = unit == "folder" or (unit is None and table is not None and folders and match_rows(
            list(flat), table, id_col) is None and match_rows(list(folders), table, id_col) is not None)
        if by_folder and not folders:
            raise SystemExit(f"--unit folder: {spec} has no subfolder")
        units = folders if by_folder else flat
        names, share = _sample(list(units), limit)
        attrs, notes, sig = profile_files({n: units[n] for n in names}, fn)
        kinds = attrs.attrs.pop("kinds", {})
        what = max(kinds, key=kinds.get) if len(kinds) == 1 else "file"
        return Side(names, attrs, notes, share, "folder" if by_folder else what, len(units), sig)
    cols: list[str] = []
    if not p.is_file():
        try:
            spec, cols = E.split_spec(spec)
        except ValueError:
            raise SystemExit(f"{spec}: no such file or folder") from None
        if not Path(spec).is_file():
            raise SystemExit(f"{spec}: no such file or folder")
    df = _read(spec)
    unknown = [c for c in (*cols, *([group] if group else [])) if c not in df.columns]
    if unknown:
        raise SystemExit(f"{spec} has no column {', '.join(unknown)}; it has: {', '.join(map(str, df.columns))}")
    if group:
        keys, share = _sample(df[group].drop_duplicates().tolist(), limit)
        t = profile_groups(df if share == 1 else df[df[group].isin(set(keys))], group)
        return Side(t[group].astype(str), t.drop(columns=[group]), (), share, group, df[group].nunique())
    if not cols:
        text = [c for c in df.columns if c != id_col and not pd.api.types.is_numeric_dtype(df[c])
                and df[c].dropna().astype(str).str.len().median() >= 30]
        if not text and fn is None:
            raise SystemExit(f"{spec}: name the text column ({spec}:COL), or the column that groups its rows into units "
                             "(--group COL): a session, a series, a query")
        cols = text
    rows, share = _sample(list(range(len(df))), limit)
    df = df.iloc[rows].reset_index(drop=True)
    ids = df[id_col].astype(str) if id_col in df.columns else pd.Series(rows).astype(str)
    attrs, sig = profile_texts(df, cols, fn) if cols else (pd.DataFrame([dict(fn(r)) for r in df.to_dict("records")]), None)
    return Side(ids, attrs, (), share, "text" if cols else "row", len(rows) if share == 1 else round(len(rows) / share), sig)


def mark_copies(train: Side, test: Side | None) -> None:
    """``near_dup`` (the first unit of the group each belongs to) and ``copies`` (its size), over both splits: a test
    unit that copies a train unit is in its group."""
    sides = [s for s in (train, test) if s is not None and s.sig is not None and s.sig[0] == (train.sig or (None,))[0]]
    if not sides:
        return
    kind, sig = sides[0].sig[0], [x for s in sides for x in s.sig[1]]
    group = {"image": image_copies, "text": text_copies, "file": file_copies}[kind](sig)
    names = np.array([str(i) if s is train else f"test {i}" for s in sides for i in s.ids], dtype=object)
    first = pd.Series(np.arange(len(group))).groupby(group).transform("min").to_numpy()
    size = np.bincount(group)[group]
    at = 0
    for s in sides:
        n = len(s.ids)
        s.attrs[NEAR], s.attrs[COPIES] = names[first[at:at + n]], size[at:at + n]
        at += n


def align(side: Side, table: pd.DataFrame | None, id_col: str | None, target: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """The table to write: the split's own rows in their order, with id and target, when its file names the units
    (units it does not name are left out: they have no label, or a sealed vault holds them); else the units as read."""
    attrs = side.attrs.reset_index(drop=True)
    hit = match_rows([str(i) for i in side.ids], table, id_col) if table is not None and len(side.ids) else None
    if hit is None:
        return pd.concat([pd.DataFrame({id_col or "id": side.ids}), attrs], axis=1), []
    rows, col = hit
    notes = []
    if table[col].duplicated().any():  # several rows of the file per unit (one box or one event each)
        base = table.iloc[np.unique(rows[rows >= 0])][[col]].reset_index(drop=True)
        pos = pd.Series(np.arange(len(rows))[rows >= 0], index=rows[rows >= 0])
        at = pos[~pos.index.duplicated()].reindex(np.unique(rows[rows >= 0])).to_numpy()
        notes.append(f"the table has several rows per {side.what}: one row each here, without the target")
        return pd.concat([base, attrs.iloc[at].reset_index(drop=True)], axis=1), notes
    key = id_col if id_col in table.columns else col
    at = np.full(len(table), -1)
    at[rows[rows >= 0]] = np.flatnonzero(rows >= 0)
    out = attrs.reindex(np.where(at >= 0, at, len(attrs) + 1)).reset_index(drop=True)
    if NEAR in out:  # a row with no unit is its own group
        out[NEAR] = out[NEAR].where(at >= 0, "row " + table[key].astype(str).reset_index(drop=True))
    keep = [key, *(t for t in target if t in table.columns and t != key)]
    left, blank = int((rows < 0).sum()), int((at < 0).sum())
    if left:
        notes.append(f"{left} {_plural(side.what)} have no row in the table: left out")
    if blank and side.share == 1:
        notes.append(f"{blank} rows of the table have no {side.what}")
    return pd.concat([table[keep].reset_index(drop=True), out], axis=1), notes


def drift(a: pd.Series, b: pd.Series) -> tuple[float, bool]:
    """``(distance, real)`` between a column in train and in test: the largest gap between the two cumulative curves
    (numbers) or the total variation (values), and whether chance gives one as large less than one time in 1,000."""
    a, b = a.dropna(), b.dropna()
    n, m = len(a), len(b)
    if not n or not m:
        return float("nan"), False
    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
        x, y = np.sort(a.to_numpy(dtype=float)), np.sort(b.to_numpy(dtype=float))
        grid = np.concatenate([x, y])
        d = float(np.abs(np.searchsorted(x, grid, "right") / n - np.searchsorted(y, grid, "right") / m).max())
        return d, d > 1.95 * math.sqrt((n + m) / (n * m))
    from scipy.stats import chi2_contingency

    both = pd.concat([a.astype(str), b.astype(str)]).value_counts().index[:50]
    ca, cb = (s.astype(str).value_counts().reindex(both).fillna(0).to_numpy() for s in (a, b))
    d = float(np.abs(ca / n - cb / m).sum() / 2)
    return d, len(both) > 1 and bool(chi2_contingency(np.stack([ca, cb]))[1] < 1e-3)


def _num(v) -> str:
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.3g}"


def _spread(s: pd.Series) -> str:
    s = s.dropna()
    if not len(s):
        return "-"
    if pd.api.types.is_numeric_dtype(s):
        lo, mid, hi = np.percentile(s.to_numpy(dtype=float), [5, 50, 95])
        return f"{_num(mid)} [{_num(lo)}, {_num(hi)}]" if lo != hi else _num(mid)
    top = s.astype(str).value_counts()
    return f"{TC.cut(top.index[0], 18)} {top.iloc[0] / len(s):.0%}" + (f", {len(top)} values" if len(top) > 1 else "")


def report(train: pd.DataFrame, test: pd.DataFrame | None, sides: tuple[Side, Side | None], notes: list[str],
           paths: list[str], skip: set[str]) -> str:
    a, b = sides
    lines = [f"profile: {a.total} {_plural(a.what)} in train" + (f", {b.total} in test" if b is not None else "")]
    for s, name in ((a, "train"), (b, "test")):
        if s is not None and s.share < 1:
            lines.append(f"{name}: a random {s.share:.0%} was read ({len(s.ids)} of {s.total}; --max-units)")
    cols = [c for c in train.columns if c not in skip and c != NEAR]
    few = b is not None and len(b.ids) < MIN_TEST
    moved = {}
    if test is not None and not few:
        moved = {c: drift(train[c], test[c]) for c in cols if c in test.columns}
    lines.append(f"{'attribute':<18} {'train: median [5%, 95%]':<34}" + (f" {'test':<34} train/test" if b is not None else ""))
    order = sorted(cols, key=lambda c: -(moved[c][0] if moved.get(c, (0, False))[1] else 0))
    for c in order:
        row = f"{TC.cut(c, 18):<18} {_spread(train[c]):<34}"
        if test is not None:
            row += f" {_spread(test[c]) if c in test.columns else '-':<34}"
            if c in moved and moved[c][1]:
                row += f" DIFFERS ({moved[c][0]:.0%} apart)"
        lines.append(row.rstrip())
    if few:
        lines.append(f"cannot check train/test drift: {len(b.ids)} test {_plural(a.what)} (a code competition shows a sample "
                     "of its hidden test set). Nothing here says that they look alike")
    elif b is None:
        lines.append("no --test given: train/test drift was not checked")
    elif not any(m[1] for m in moved.values()):
        lines.append("no attribute differs between train and test beyond chance (these are cheap attributes: content can "
                     "still differ)")
    if NEAR in train:
        size = train[NEAR].value_counts()
        n = int(size[size > 1].sum())
        shared = int(test[NEAR].isin(set(train[NEAR])).sum()) if test is not None and NEAR in test else 0
        if n:
            lines.append(f"copies: {n} train {_plural(a.what)} ({n / len(train):.1%}) are near copies of another, in "
                         f"{int((size > 1).sum())} groups (largest {int(size.iloc[0])}; column `{NEAR}`)")
            if size.iloc[0] > max(20, 0.05 * len(train)):
                lines.append("  look at the largest group before splitting on it: a shared template or background is not "
                             "a copy")
        else:
            lines.append(f"copies: no near copies among the train {_plural(a.what)}")
        if shared:
            lines.append(f"  {shared} test {_plural(a.what)} copy a train one: check whether their labels carry over")
    lines += notes
    drop = ",".join([str(train.columns[0]), *sorted(s for s in skip if s != train.columns[0]), *([NEAR] if NEAR in train else [])])
    lines.append(f"wrote {' and '.join(paths)}. Next: `kgkit errors <run>` groups by these by itself; "
                 + (f"`kgkit adv {paths[0]} {paths[1]} --drop {drop}`; " if test is not None and not few else "")
                 + f"`kgkit scan all {paths[0]}`" + (f"; copies in one fold: `kgkit folds data/train.csv --group {NEAR} "
                                                    f"--id-col {train.columns[0]} --out data/folds.csv ...`"
                                                    if NEAR in train and train[NEAR].duplicated().any() else ""))
    return "\n".join(TC.fit(lines, TC.LIST_BYTES))


def _write(df: pd.DataFrame, path: Path) -> Path:
    """Parquet, or CSV where no parquet library is installed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for old in (path.with_suffix(".parquet"), path.with_suffix(".csv")):
        old.unlink(missing_ok=True)
    try:
        df.to_parquet(path.with_suffix(".parquet"), index=False)
        return path.with_suffix(".parquet")
    except ImportError:
        df.to_csv(path.with_suffix(".csv"), index=False)
        return path.with_suffix(".csv")


def table_path(root) -> Path | None:
    """The train table a profile wrote in this workspace, if any."""
    for ext in (".parquet", ".csv"):
        p = Path(root) / OUT / f"train{ext}"
        if p.is_file():
            return p
    return None


def with_group(root, df: pd.DataFrame, group: str | None, id_col: str | None) -> pd.DataFrame:
    """``df`` with the column ``group``: its own, else the profile table's (``near_dup``), joined by id. Every reader
    of the split's recipe calls it, so `kgkit folds data/train.csv --group near_dup`, the vault it seals and a later
    `kgkit recheck` all keep copies together."""
    if not group or group in df.columns:
        return df
    p = table_path(root) if root is not None else None
    if p is None:
        raise SystemExit(f"no column {group} in the training file" + (
            ": `kgkit profile <the raw data>` finds the near copies first" if group == NEAR else ""))
    from .cli_common import _read

    t = _read(str(p))
    if group not in t.columns or not id_col or id_col not in df.columns:
        raise SystemExit(f"no column {group} in the training file" + (f" or in {p.name} of {OUT.as_posix()}" if group not in
                         t.columns else ": the profile table is joined by id, so pass --id-col"))
    key = pd.Series(t[group].to_numpy(), index=t.iloc[:, 0].astype(str))
    got = df[id_col].astype(str).map(key[~key.index.duplicated()])
    if got.isna().any():
        raise SystemExit(f"{int(got.isna().sum())} of {len(df)} training rows are not in {p.name} of {OUT.as_posix()}: run "
                         "`kgkit profile` again on the data as it is now")
    return df.assign(**{group: got.to_numpy()})


def forget(root, ids) -> None:
    """Take these rows out of the train table (a vault was sealed: their labels leave the workspace)."""
    from .cli_common import _read

    p = table_path(root)
    if p is None:
        return
    try:
        t = _read(str(p))
        _write(t[~t.iloc[:, 0].astype(str).isin({str(i) for i in ids})], p.with_suffix(""))
    except Exception:
        p.unlink(missing_ok=True)  # never keep a copy of the labels; `kgkit profile` makes the table again


def cli_profile(a) -> None:
    from . import state as S
    from .cli_common import _read

    root = S.find_root()
    st = S.load(root) if root is not None else None
    base = Path(root) if root is not None else Path.cwd()
    id_col = a.id_col or (st.id_col if st is not None else "") or "id"
    target = [t.strip() for t in ((a.target or (st.target if st is not None else "")) or "").split(",") if t.strip()]
    fn = _load_fn(a.unit_fn)

    def table(given, *defaults):
        for p in ([Path(given)] if given else [base / "data" / d for d in defaults]):
            if p.is_file():
                return _read(str(p))
        if given:
            raise SystemExit(f"{given}: no such file")
        return None

    rows, test_rows = table(a.table, "train.csv"), table(None, "test.csv", "sample_submission.csv") if a.test else None
    limit = a.max_units
    train = read_side(a.train, rows, id_col, a.group, fn, a.unit, limit)
    test = read_side(a.test, test_rows, id_col, a.group, fn, a.unit, limit) if a.test else None
    mark_copies(train, test)
    out = Path(a.out) if a.out else base / OUT
    df, notes = align(train, rows, id_col, target)
    notes = [*train.notes, *notes]
    paths = [_write(df, out / "train")]
    tdf = None
    if test is not None:
        tdf, more = align(test, test_rows, id_col, [])
        notes += [f"test: {n}" for n in (*test.notes, *more)]
        paths.append(_write(tdf, out / "test"))
    shown = [Path(os.path.relpath(p)).as_posix() if Path(p).resolve().is_relative_to(Path.cwd().resolve()) else str(p)
             for p in paths]
    print(report(df, tdf, (train, test), notes, shown, {str(df.columns[0]), *(t for t in target if t in df.columns)}))
