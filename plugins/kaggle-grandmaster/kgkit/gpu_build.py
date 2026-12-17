"""A remote training kernel built: the code bundle, the fold split packed and checked, inputs, the runner.

Split out of gpu.py, which re-exports every name here: code here reaches gpu.py's names as ``G.name``
when it runs, so a test's monkeypatch of ``gpu.name`` reaches it too."""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import itertools
import json
import os
import re
import zipfile
import zlib
from pathlib import Path, PurePosixPath

from . import evalset as E
from . import safety
from . import snapshot as SN
from . import state as S


# ----------------------------------------------------------------------------- build
def _add_tree(z: zipfile.ZipFile, src: Path, arc: str, base: Path | None = None, skip=frozenset()) -> int:
    """Add ``src`` under ``arc``, except the paths in ``skip`` (relative to ``src``). Credential-like files, and
    anything whose real path leaves ``base`` (through a link at any level, ``src`` included), never go in: the bundle
    is embedded in the kernel's code, which is uploaded to Kaggle."""
    base = (base or (src if src.is_dir() else src.parent)).resolve()
    if not safety.inside(src, base) or (src.is_file() and safety.looks_secret(src.name)):
        raise SystemExit(f"--include {src}: looks like a credential file or links outside the project; "
                         "it would be uploaded inside the kernel")
    if src.is_file():
        z.write(src, arc)
        return 1
    n, skipped = 0, []
    for p in sorted(src.rglob("*")):
        rel = p.relative_to(src)
        if any(part in G.BUNDLE_EXCLUDE_DIRS for part in rel.parts) or not p.is_file() or rel.as_posix() in skip:
            continue
        if p.suffix.lower() in G.BUNDLE_EXCLUDE_SUFFIXES:
            continue
        if safety.looks_secret(p.name) or not safety.inside(p, base):
            skipped.append(f"{arc}/{rel.as_posix()}")
            continue
        z.write(p, f"{arc}/{rel.as_posix()}")
        n += 1
    if skipped:
        print("left out of the kernel bundle (credential-like files or links outside the project): "
              + ", ".join(skipped[:10]) + (f" and {len(skipped) - 10} more" if len(skipped) > 10 else ""))
    return n


def _split_rows(data: bytes):
    """The rows of a split file's bytes, blank lines skipped (kgkit's fingerprint and pandas skip them too). UTF-8 is
    decoded strictly (UnicodeDecodeError), so no cell is changed on the way."""
    return filter(None, csv.reader(io.TextIOWrapper(io.BytesIO(data), encoding="utf-8-sig", newline="")))


def _batches(rows, size: int = 1 << 16):
    while True:
        batch = list(itertools.islice(rows, size))
        if not batch:
            return
        yield batch


def _cells(rows) -> bytes:
    """Rows as the split's digest takes them: cells joined by \\x1f, each row ended by \\x1e. The runner takes the same
    digest of the file it writes."""
    return "".join("\x1f".join(r) + "\x1e" for r in rows).encode("utf-8")


def _as_range(state, cells: tuple, n: int):
    """(start, step) while a column, of which ``cells`` are rows n, n+1, ..., is the integers start, start + step, ...
    written as Python writes them; False once it is not."""
    if state is None:
        try:
            a, b = int(cells[0]), int(cells[1])
        except (ValueError, IndexError):
            return False
        state = (a, b - a) if a != b else False
    if state is False:
        return False
    lo = state[0] + state[1] * n
    return state if cells == tuple(map(str, range(lo, lo + state[1] * len(cells), state[1]))) else False


def _as_codes(values: dict | None, codes: bytearray, cells: tuple) -> dict | None:
    """Add ``cells`` to a column's codes, one byte per row (``values``: cell -> code, in order of first appearance);
    None once the column has more than SPLIT_CODES_MAX distinct values."""
    if values is None:
        return None
    for v in dict.fromkeys(cells):
        values.setdefault(v, len(values))
    if len(values) > G.SPLIT_CODES_MAX:
        codes.clear()
        return None
    codes.extend(map(values.__getitem__, cells))
    return values


def _training_files(root: Path) -> list[str]:
    """CSV files under data/ that a split's columns can be read from in the session, where the competition data and
    the inputs are linked into data/ too: the file `kgkit folds` read (.kaggle-gm/folds_spec.json), then
    data/train.csv. Paths relative to the project root."""
    names = []
    try:
        names.append(str(json.loads((root / S.STATE_DIR / "folds_spec.json").read_text(encoding="utf-8"))["train"]))
    except (OSError, ValueError, KeyError, TypeError):
        pass
    out = []
    for name in [*names, "data/train.csv"]:
        p = Path(name)
        if p.is_absolute():
            try:
                p = p.relative_to(root.absolute())
            except ValueError:
                continue
        rel = PurePosixPath(os.path.normpath(p).replace("\\", "/"))
        if (rel.parts[:1] == ("data",) and ".." not in rel.parts and rel.suffix.lower() == ".csv"
                and rel.as_posix() not in (G.SPLIT_FILE, *out) and (root / rel).is_file()):
            out.append(rel.as_posix())
    return out


def _same_columns(path: Path, data: bytes, want: dict[int, str]) -> set[int]:
    """The split's columns ``want`` (index -> name) that the CSV at ``path`` has under the same name, cell for cell and
    row for row (blank lines skipped in both)."""
    try:
        with path.open(encoding="utf-8-sig", newline="") as f:
            theirs = filter(None, csv.reader(f))
            head = next(theirs, [])
            at = {j: head.index(name) for j, name in want.items() if name in head}
            if not at:
                return set()
            mine = _split_rows(data)
            next(mine)
            for a, b in itertools.zip_longest(mine, theirs):
                if a is None or b is None:
                    return set()
                at = {j: i for j, i in at.items() if i < len(b) and a[j] == b[i]}
                if not at:
                    return set()
    except (OSError, UnicodeDecodeError, csv.Error):
        return set()
    return set(at)


def pack_split(root: Path, data: bytes) -> tuple[dict, dict[str, bytes]] | None:
    """The fold split file's bytes as the runner writes data/folds.csv back from them: a manifest (header, rows, a
    digest of the cells, the form of each column) and the bundle members holding the columns. A column is an integer
    range (nothing to store), one byte per row (at most SPLIT_CODES_MAX distinct values: the folds), or its cells as
    text; a text column bigger than SPLIT_REF_KB is read in the session from a training file that has it, row for row
    (`_training_files`), and the runner checks it there. Every cell comes back as it was; the file is written with LF
    line endings and the quotes its cells need. None when the file is not such a table (not UTF-8, or rows of other
    widths): it then goes in as it is."""
    try:
        rows = _split_rows(data)
        header = next(rows)
        digest = hashlib.sha1(_cells([header]))
        ranges, values, codes, n = [None] * len(header), [{} for _ in header], [bytearray() for _ in header], 0
        for batch in _batches(rows):
            if any(len(r) != len(header) for r in batch):
                return None
            digest.update(_cells(batch))
            for j, cells in enumerate(zip(*batch)):
                ranges[j] = _as_range(ranges[j], cells, n)
                values[j] = _as_codes(values[j], codes[j], cells)
            n += len(batch)
    except (StopIteration, UnicodeDecodeError, csv.Error):
        return None
    text = {j: [] for j in range(len(header)) if not ranges[j] and values[j] is None}
    if text:
        rows = _split_rows(data)
        next(rows)
        for batch in _batches(rows):
            for j, parts in text.items():
                parts.append(json.dumps([r[j] for r in batch]))
        text = {j: "\n".join(parts).encode("ascii") for j, parts in text.items()}
    big = {j: header[j] for j, t in text.items() if len(zlib.compress(t, 6)) > G.SPLIT_REF_KB * 1024}
    refs = {}
    for rel in _training_files(root) if big else []:
        refs.update(dict.fromkeys(_same_columns(root / rel, data, {j: c for j, c in big.items() if j not in refs}), rel))
    members, columns = {}, []
    for j in range(len(header)):
        member = f"{G.SPLIT_ARC}/{j}"
        if ranges[j]:
            columns.append({"range": list(ranges[j])})
        elif values[j] is not None:
            members[member] = bytes(codes[j])
            columns.append({"codes": member, "values": list(values[j])})
        elif j in refs:
            columns.append({"ref": refs[j]})
        else:
            members[member] = text[j]
            columns.append({"text": member})
    return ({"file": G.SPLIT_FILE, "rows": n, "header": header, "columns": columns, "digest": digest.hexdigest()},
            members)


def split_summary(split: dict) -> str:
    """How a fold split reaches the session: '700000 rows; id: a range, fold: 5 values' (`pack_split`), or the
    dataset it is linked from (`--split-from`)."""
    if split.get("from"):
        return f"linked from the dataset {split['from']}"
    how = [f"{name}: " + ("a range" if "range" in c else f"{len(c['values'])} values" if "codes" in c
                          else f"read from {c['ref']}" if "ref" in c else "text")
           for name, c in zip(split["header"], split["columns"])]
    return f"{split['rows']} rows; " + ", ".join(how)


def build_bundle(root: Path, include: list[str], baseline_dir: Path | None = None,
                 extra: dict[str, bytes] | None = None) -> bytes:
    """Zip of the code a remote run needs, and ``extra`` members (the fold split, `pack_split`). Data never goes in
    here: attach it as a dataset/competition."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        _add_tree(z, G.KGKIT_DIR, "kgkit", skip=G.BUNDLE_KGKIT_LOCAL_ONLY)
        z.write(root / S.STATE_DIR / S.STATE_FILE, f"{S.STATE_DIR}/{S.STATE_FILE}")
        vault_meta = root / S.STATE_DIR / "vault.json"  # no labels: the remote records then carry the vault_hash
        if vault_meta.is_file():
            z.write(vault_meta, f"{S.STATE_DIR}/vault.json")
        for arc, blob in (extra or {}).items():
            z.writestr(arc, blob)
        for inc in include:
            p = (root / inc)
            if not p.exists():
                raise SystemExit(f"--include {inc}: not found under {root}")
            _add_tree(z, p, Path(inc).as_posix().strip("/"), base=root)
        if baseline_dir is not None:
            for c in sorted(baseline_dir.glob("curve_fold*.json")):
                z.write(c, f"_kg/baseline/{c.name}")
    return buf.getvalue()


def bundle_parts(payload: bytes) -> list[tuple[str, int]]:
    """(part, bytes it takes in the kernel script) of a code bundle, biggest first: each top-level folder or file, with
    the fold split and the baseline's learning curves as parts of their own."""
    parts: dict[str, int] = {}
    for i in zipfile.ZipFile(io.BytesIO(payload)).infolist():
        name = i.filename
        part = ("the fold split" if name.startswith(f"{G.SPLIT_ARC}/") or name == G.SPLIT_FILE
                else "the baseline's learning curves" if name.startswith("_kg/baseline/")
                else name.split("/")[0] + ("/" if "/" in name else ""))
        parts[part] = parts.get(part, 0) + i.compress_size
    return sorted(((p, b * 4 // 3) for p, b in parts.items()), key=lambda pb: -pb[1])


def _size(b: float) -> str:
    return f"{b / 1e6:.2f} MB" if b >= 1e6 else f"{b / 1e3:.0f} KB"


def _csv_header(path: Path) -> list[str]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as f:
            return next(filter(None, csv.reader(f)), [])
    except (OSError, UnicodeDecodeError, csv.Error):
        return []


def script_size_warning(root: Path, size: int, payload: bytes, split: dict | None) -> str:
    """'' for a kernel script Kaggle takes; else what takes the space and how to make room. ``split``: the config's
    (`pack_split`'s manifest, the dataset of --split-from, or None for data/folds.csv as it is)."""
    if size < G.SOURCE_MAX_BYTES:
        return ""
    parts = bundle_parts(payload)
    biggest = ", ".join(f"{p} {_size(b)}" for p, b in parts[:3] if b >= 1000)
    dataset = ("put data/folds.csv in a private dataset (`kaggle datasets create`) and build with --split-from "
               "<owner>/<slug>; the run links it from there, checked against yours")
    packed = split is not None and "columns" in split
    text = [name for name, c in zip(split["header"], split["columns"]) if "text" in c] if packed else []
    if not parts or parts[0][0] != "the fold split" or (split is not None and not packed):
        how = "Keep data out of --include and attach it as a dataset (--dataset)."
    elif split is None:
        how = (f"data/folds.csv goes in as it is (it is not UTF-8, or its rows differ in width): save it as a plain "
               f"UTF-8 CSV to have it packed, or {dataset}.")
    elif text:
        held = {}  # text column -> the first training file with a column of that name
        for rel in _training_files(root):
            for name in _csv_header(root / rel):
                if name in text:
                    held.setdefault(name, rel)
        order = "; ".join(f"{name!r} is not the column of {rel} row for row: written in {rel}'s row order with its "
                          "values, it would be read from there in the session instead" for name, rel in held.items())
        how = (f"Its column(s) {', '.join(map(repr, text))} go in as text" + (f" ({order})" if order else "")
               + f". Or {dataset}.")
    else:
        how = f"It is too big even packed: {dataset}."
    return (f"WARNING: the kernel script is {_size(size)}, and Kaggle refuses a kernel source of 1 MB or more with a "
            f"bare 400 Bad Request (`gpu push` stops before sending it). Its biggest parts: {biggest}. {how}")


def kernel_output_dir(kernel: str) -> str:
    """Where a kernel's output files go, relative to the project root: the folder ``gpu build --input-layout nested``
    mounts it in, and the one `collect` fills for a kernel that `gpu build` did not make."""
    return f"data/ext/kout-{kernel.split('/')[-1]}"


def input_sources(datasets: list[str], kernels: list[str], layout: str = "flat") -> list[dict]:
    """``--dataset`` / ``--kernel`` arguments as the runner's sources: {ref, kind, dest}, ``dest`` being the
    folder (relative to the project root, so the same locally) that the input's files appear in. An argument is
    ``owner/slug``, placed by ``layout``, or ``owner/slug=<folder>`` with the folder ``data`` or one under it."""
    if layout not in G.INPUT_LAYOUTS:
        raise SystemExit(f"--input-layout {layout}: one of {', '.join(G.INPUT_LAYOUTS)}")
    out = []
    for kind, args in (("dataset", datasets), ("kernel", kernels)):
        for arg in dict.fromkeys(args):
            ref, given, dest = (x.strip() for x in arg.partition("="))
            if not re.fullmatch(r"[^/\s=]+/[^/\s=]+", ref):
                raise SystemExit(f"--{kind} {arg}: expected <owner>/<slug>, or <owner>/<slug>=<folder under data/>")
            if given:
                p = PurePosixPath(dest.replace("\\", "/"))
                if p.is_absolute() or ".." in p.parts or p.parts[:1] != ("data",):
                    raise SystemExit(f"--{kind} {arg}: the folder must be data or one under it, relative to the "
                                     f"project root (e.g. {ref}=data/ext/{ref.split('/')[1]})")
                dest = p.as_posix()
            elif layout == "nested":
                dest = kernel_output_dir(ref) if kind == "kernel" else f"data/ext/{ref.split('/')[1]}"
            else:
                dest = "data"
            out.append({"ref": ref, "kind": kind, "dest": dest, "auto": not given})
    for i, s in enumerate(out):  # two inputs share a folder only when both were given it
        for o in out[i + 1:]:
            same_input = (o["kind"], o["ref"]) == (s["kind"], s["ref"])
            if o["dest"] == s["dest"] != "data" and not same_input and (s["auto"] or o["auto"]):
                m = o if o["auto"] else s
                raise SystemExit(f"{s['ref']} and {o['ref']} would share the folder {s['dest']}/: give {m['ref']} "
                                 f"its own, e.g. --{m['kind']} {m['ref']}={s['dest']}-{m['ref'].split('/')[0]}")
    for s in out:
        del s["auto"]
    return out


def _accepted_or_best(cands: list[dict], gib: bool) -> dict | None:
    """The accepted baseline (``evalset.accepted_baseline``, the rule of ``Ledger.baseline``), else the highest CV."""
    cands = [r for r in cands if not r.get("recheck")]  # re-drawn-split runs are not comparable references
    base = E.accepted_baseline(cands)
    if base is not None:
        return base
    return sorted(cands, key=lambda r: r["cv"], reverse=gib)[0] if cands else None


def _resolve_baseline(root: Path, ref: str) -> tuple[Path, dict | None]:
    """``ref``: 'baseline' (the accepted baseline; 'best' is an alias), a ledger id/name, or an
    artifacts/<name> directory with curve_fold*.json."""
    p = Path(ref)
    if (root / p).is_dir():
        return root / p, None
    recs = []
    lp = root / S.STATE_DIR / "ledger.jsonl"
    if lp.is_file():
        recs = [json.loads(l) for l in lp.read_text(encoding="utf-8").splitlines() if l.strip()]
    st = S.load(root)
    gib = st.greater_is_better if st else True
    if ref in ("best", "baseline"):
        cands = [r for r in recs if isinstance(r.get("cv"), (int, float)) and r.get("model") != "blend"
                 and (root / "artifacts" / r.get("name", "")).is_dir()]
        rec = _accepted_or_best(cands, gib)
    else:
        rec = next((r for r in reversed(recs) if r.get("id") == ref or r.get("name") == ref), None)
    if rec is None:
        raise SystemExit(f"--prune-against {ref}: no such ledger experiment with fold artefacts")
    d = root / "artifacts" / rec["name"]
    if not list(d.glob("curve_fold*.json")):
        raise SystemExit(f"--prune-against {ref}: {d} has no curve_fold*.json (re-run it once with the "
                         "current templates, which record learning curves)")
    return d, rec


def build_kernel(root: str | Path | None, name: str, cmd: str, hours: float, folds: list[int] | None = None,
                 accelerator: str = "NvidiaTeslaT4", user: str | None = None, datasets: list[str] = (),
                 kernels: list[str] = (), models: list[str] = (), resume_from: list[str] = (),
                 include: list[str] = ("src",), internet: bool = True, pip: list[str] = (),
                 wheel_sources: list[str] = (), assemble_cmd: str | None = None, post_cmds: list[str] = (),
                 prune_against: str | None = None, prune_margin: float | None = None,
                 prune_min_frac: float = 0.3, slug: str | None = None, out_dir: str | Path | None = None,
                 public: bool = False, extra_jobs: list[tuple[str, str]] = (), input_layout: str = "flat",
                 split_from: str | None = None) -> Path:
    """Write ``.kaggle-gm/build/<slug>/`` (kernel-metadata.json + generated runner script + kg-train.json): a build
    output, ignored by git (``state.STATE_IGNORES``), since the script embeds the code as base64. What the run is
    (command, jobs, inputs, the snapshot of the code) is in kg-train.json, the GPU-run log and the ledger records.

    ``extra_jobs`` ((name, cmd) pairs) share the session: e.g. two 1-fold screens of different ideas
    run side by side on the two T4s instead of leaving one GPU idle. ``datasets`` / ``kernels`` are linked
    into the run as :func:`input_sources` places them. data/folds.csv goes in the code bundle as :func:`pack_split`
    packs it, or, with ``split_from`` (a dataset holding a copy of it, for a split too big for a kernel script), is
    linked from that dataset; either way the runner checks it against yours before anything runs."""
    root = G._root(root)
    st = S.load(root)
    if st is None:
        raise SystemExit("not inside a competition workspace (no .kaggle-gm/competition.json)")
    try:  # before any work, not after the bundle is built
        runner = G.RUNNER.read_text(encoding="utf-8")
    except OSError as e:
        raise SystemExit(f"this kgkit ({G.KGKIT_DIR}) has no kernel runner ({e}): copy it again from the plugin's, "
                         "`kgkit vendor <dest>`")
    sources = input_sources(list(datasets), list(kernels), input_layout)
    if accelerator not in G.ACCELERATORS and accelerator != "none":
        problem = G.machine_shape_problem(accelerator)
        raise SystemExit(f"--accelerator: {problem}" if problem else
                         f"--accelerator {accelerator}: `gpu build` targets {', '.join(G.ACCELERATORS)} or none (a "
                         "kernel of your own can ask for other shapes: `gpu push <dir> --hours H`)")
    res = G.resource_of(accelerator)
    if not 0 < hours <= G.session_limit(res):
        raise SystemExit(f"--hours must be in (0, {G.session_limit(res):g}] (Kaggle {res} session limit)")
    user = user or G.kaggle_username()
    if not user:
        raise SystemExit("cannot determine your Kaggle username (KAGGLE_USERNAME, kaggle.json and "
                         "`kaggle config view` gave none): pass --user")
    fp = root / G.SPLIT_FILE
    all_folds, split_data = None, fp.read_bytes() if fp.is_file() else None
    if split_data is not None:
        try:
            all_folds = E.fold_ids(split_data)
        except ValueError as e:
            raise SystemExit(f"data/folds.csv: {e}")
    if split_from is not None and not re.fullmatch(r"[^/\s=]+/[^/\s=]+", split_from):
        raise SystemExit(f"--split-from {split_from}: expected <owner>/<slug> of a dataset holding data/folds.csv")
    if split_from is not None and split_data is None:
        raise SystemExit("--split-from: there is no data/folds.csv here to check the dataset's copy against")
    if folds is None:
        if "{fold}" in cmd and all_folds is None:
            raise SystemExit("--folds not given and data/folds.csv missing")
        folds = all_folds if "{fold}" in cmd else []
    screen = all_folds is not None and set(folds) < set(all_folds)  # a subset of folds cannot be assembled
    jobs = []
    for i, (jname, jcmd) in enumerate([(name, cmd), *extra_jobs]):
        if len(extra_jobs) and "{fold}" not in jcmd:
            raise SystemExit(f"job {jname}: with several jobs every command needs a {{fold}} placeholder")
        asm = assemble_cmd if i == 0 else None
        if asm is None and "{fold}" in jcmd and not screen:
            m = re.search(r"--folds\s+\{fold\}", jcmd)
            asm = jcmd[:m.start()] + "--assemble" + jcmd[m.end():] if m else None
        jobs.append({"name": jname, "cmd": jcmd, "assemble_cmd": asm, "folds": folds if "{fold}" in jcmd else []})
    if len({j["name"] for j in jobs}) != len(jobs):
        raise SystemExit("job names must be unique (they are the artifacts/<name>/ folders)")
    baseline_dir, prune = None, None
    if prune_against:
        baseline_dir, rec = _resolve_baseline(root, prune_against)
        if prune_margin is None:
            std = (rec or {}).get("cv_std")
            prune_margin = float(std) if std else None
        if prune_margin is None:
            raise SystemExit("--prune-margin required (baseline has no cv_std in the ledger)")
        prune = {"baseline": prune_against, "margin": prune_margin, "min_frac": prune_min_frac}

    kslug = G._slug(slug or f"{name}-train")
    if len(kslug) < 5:
        kslug = G._slug(f"{kslug}-train")
    resume_src = list(resume_from)
    built = G._iso(G._now())
    code = SN.git_info(root, f"build/{kslug}-{re.sub(r'[^0-9TZ]', '', built)}")  # the code the bundle is made of
    commit, dirty = code["git_commit"], code["git_dirty"]
    split, split_members = None, {}
    if split_from:
        split = {"file": G.SPLIT_FILE, "from": split_from, "bytes": len(split_data),
                 "sha1": hashlib.sha1(split_data).hexdigest()}
    elif split_data is not None:  # the frozen split must be identical remotely (folds_hash matches the local ledger)
        split, split_members = pack_split(root, split_data) or (None, {G.SPLIT_FILE: split_data})
    config = {
        "jobs": jobs, "post_cmds": list(post_cmds),
        "hours": hours, "accelerator": accelerator, "pip": list(pip), "wheel_sources": list(wheel_sources),
        "sources": [{"ref": st.slug, "kind": "competition", "dest": "data"}, *sources], "input_layout": input_layout,
        "resume_sources": resume_src, "prune": prune,
        "git_commit": commit, "git_dirty": dirty, "git_snapshot": code.get("git_snapshot"),
        "build_id": f"{kslug}@{built}",
        "allow_cpu": accelerator == "none", "resource": res, "tpu_chips": G.TPU_CHIPS.get(accelerator, 0),
        "gpus": G.expected_gpus(accelerator),
        "split": split,
    }
    payload = build_bundle(root, list(include), baseline_dir, split_members)
    script = runner.replace("__KG_CONFIG_B64__", base64.b64encode(json.dumps(config).encode()).decode(), 1)
    script = script.replace("__KG_PAYLOAD_B64__", base64.b64encode(payload).decode(), 1)
    size = len(script.encode("utf-8"))

    kdir = Path(out_dir) if out_dir else root / S.STATE_DIR / "build" / kslug
    S.ensure_state_ignores(root)
    kdir.mkdir(parents=True, exist_ok=True)
    code_file = f"{kslug.replace('-', '_')}.py"
    (kdir / code_file).write_text(script, encoding="utf-8")
    meta = {
        "id": f"{user}/{kslug}", "title": kslug.replace("-", " "), "code_file": code_file, "language": "python",
        "kernel_type": "script", "is_private": not public, "enable_gpu": res == "GPU",
        "enable_tpu": res == "TPU", "enable_internet": internet,
        "dataset_sources": [*dict.fromkeys([*(s["ref"] for s in sources if s["kind"] == "dataset"), *wheel_sources,
                                            *([split_from] if split_from else [])])],
        "competition_sources": [st.slug],
        "kernel_sources": [*dict.fromkeys([*(s["ref"] for s in sources if s["kind"] == "kernel"), *resume_src])],
        "model_sources": list(models),
    }
    if accelerator != "none":
        meta["machine_shape"] = accelerator
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    train_meta = {"kernel": meta["id"], "name": name, "jobs": [j["name"] for j in jobs], "hours": hours,
                  "accelerator": accelerator, "resource": res, "folds": folds, "cmd": cmd, "build_id": config["build_id"], "prune": prune,
                  "resume_from": resume_src, "bundle_kb": round(len(payload) / 1024, 1),
                  "script_kb": round(size / 1024, 1),
                  "split_kb": round(dict(bundle_parts(payload)).get("the fold split", 0) / 1024, 1),
                  "split": split_summary(split) if split else None if split_data is None else "in the bundle as it is",
                  "input_layout": input_layout, "inputs": config["sources"]}
    (kdir / "kg-train.json").write_text(json.dumps(train_meta, indent=2), encoding="utf-8")
    warning = script_size_warning(root, size, payload, split)
    if warning:
        print(warning)
    packed = split is not None and "columns" in split
    refs = [f"{n!r} from {c['ref']}" for n, c in zip(split["header"], split["columns"]) if "ref" in c] if packed else []
    if refs:
        print(f"note: the run reads data/folds.csv's column(s) {', '.join(refs)} in the session (too big to pack "
              "as text), and stops before training if they differ there from yours")
    flat = [s["ref"] for s in sources if s["dest"] == "data"]
    if len(flat) > 1:
        names = ", ".join(flat[:4]) + (f" and {len(flat) - 4} more" if len(flat) > 4 else "")
        print(f"note: {len(flat)} inputs are linked side by side into data/ ({names}): a name two of them share is "
              "linked from the first only (the run log lists each). --input-layout nested gives each its own folder "
              "(data/ext/<slug>/, kernel outputs data/ext/kout-<slug>/)")
    return kdir


from . import gpu as G  # noqa: E402  (imported last: gpu.py imports this module's names at its top)
