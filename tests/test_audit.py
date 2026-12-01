"""`kgkit audit-repo`: competition data in git (UAT #69: a subset of train.csv, report text and expert labels, sat in
a public repo for 2.5 months; the repo's .gitignore named the downloaded files only)."""

import csv
import json
import random
import shutil
import subprocess

import pytest

from kgkit import audit as AU
from kgkit import cli
from kgkit import state as S

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")

LABELS = ["ACL", "MCL", "Effusion"]
BOILER = "No acute osseous abnormality is identified on this examination today."
WORDS = ("meniscus ligament cartilage effusion marrow edema tear fluid signal joint lateral medial posterior anterior "
         "horn root tibial femoral patellar intact thickened partial").split()


def git(root, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "core.autocrlf=false",
                           "-c", "commit.gpgsign=false", *args], cwd=root, check=True, capture_output=True,
                          text=True).stdout


@pytest.fixture(autouse=True)
def _no_global_gitconfig(tmp_path_factory, monkeypatch):
    """The machine's own git identity (a real user.email) must not reach the report."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path_factory.mktemp("git") / "no-global-gitconfig"))


def commit(root, msg="change"):
    git(root, "add", "-A")
    git(root, "commit", "-qm", msg)


def _csv(path, header, rows, newline="\n"):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator=newline)
        w.writerow(header)
        w.writerows(rows)


def _report(rng, i):
    s = [f"Study {i} shows " + " ".join(rng.choice(WORDS) for _ in range(9)) + "." for _ in range(4)]
    return f"{s[0]} {s[1]}\n{BOILER} {s[2]} {s[3]}"


@pytest.fixture
def comp(tmp_path, monkeypatch):
    """A competition repo like the UAT one: its .gitignore names the downloaded files and nothing else."""
    root = tmp_path / "comp"
    root.mkdir()
    git(root, "init", "-q")
    S.CompetitionState(slug="knee", metric="auc", id_col="StudyInstanceUID", target=",".join(LABELS)).save(root)
    rng = random.Random(0)
    rows = []
    for i in range(60):  # the first 20 studies have expert labels, the rest only a report
        labels = [rng.choice("01") for _ in LABELS] if i < 20 else ["", "", ""]
        rows.append([f"1.2.826.0.1.{3680043 + i}.8.498.{10**12 + i * 7919}", _report(rng, i), *labels])
    data = root / "data"
    data.mkdir()
    _csv(data / "train.csv", ["StudyInstanceUID", "Report", *LABELS], rows)
    _csv(data / "test.csv", ["StudyInstanceUID", "Report"], [[f"9.9.{i}", _report(rng, 100 + i)] for i in range(10)])
    _csv(data / "sample_submission.csv", ["StudyInstanceUID", *LABELS], [[f"9.9.{i}", "0.5", "0.5", "0.5"]
                                                                          for i in range(10)])
    (root / ".gitignore").write_text("data/train.csv\ndata/test.csv\ndata/sample_submission.csv\n"
                                     ".kaggle-gm/audit.json\n")
    (root / "src").mkdir()
    (root / "src" / "train.py").write_text("print('train')\n")
    commit(root, "init")
    monkeypatch.chdir(root)
    return root, rows


def _gold(root, rows, path="data/gold.csv"):
    _csv(root / path, ["StudyInstanceUID", "Report", *LABELS], [r for r in rows if r[2]])


def _finding(res, path):
    return next(x for x in res["findings"] if x["path"] == path)


def test_a_derived_subset_deleted_later_is_still_a_leak(comp, capsys):
    root, rows = comp
    _gold(root, rows)
    commit(root, "gold")
    git(root, "rm", "-q", "data/gold.csv")
    commit(root, "remove gold")
    res = AU.run(root, online=False)
    leak = _finding(res, "data/gold.csv")
    assert leak["severity"] == "leak" and leak["where"] == ["history"] and not leak["in_head"]
    why = " ".join(leak["why"])
    assert "20 row(s) of data/train.csv" in why and "passage(s) of competition text" in why
    assert "label column(s) equal to the competition's" in why and "ACL, MCL, Effusion" in why
    assert res["leaks"] == ["data/gold.csv"] and res["unignored"] == []
    with pytest.raises(SystemExit) as e:
        cli.main(["audit-repo", "--offline"])
    assert e.value.code == 1
    out = capsys.readouterr().out
    assert "LEAK: competition data in git (1)" in out and "not in HEAD (deleted" in out
    assert "git filter-repo --invert-paths --path data/gold.csv" in out
    assert "compared with 3 competition file(s)" in out


def test_labels_made_from_the_data_are_a_judgment_call(comp):
    root, rows = comp
    rng = random.Random(1)
    _csv(root / "data" / "llm_labels.csv", ["StudyInstanceUID", *LABELS],
         [[r[0], *(f"{rng.random():.2f}" for _ in LABELS)] for r in rows])
    commit(root)
    res = AU.run(root, online=False)
    x = _finding(res, "data/llm_labels.csv")
    assert x["severity"] == "check" and x["in_head"] and res["leaks"] == []
    assert "keyed by the competition's IDs (StudyInstanceUID, 60 rows)" in x["why"][0]


def test_copies_in_other_shapes(comp):
    root, rows = comp
    (root / "backup").mkdir()
    shutil.copy(root / "data" / "sample_submission.csv", root / "backup" / "sub.csv")
    # five training rows saved again: labels as floats, CRLF line endings (git keeps them: autocrlf is off here)
    _csv(root / "backup" / "rows.csv", ["StudyInstanceUID", "Report", *LABELS],
         [[r[0], r[1], *(f"{float(v):.1f}" for v in r[2:])] for r in rows[:5]], newline="\r\n")
    (root / "notes.txt").write_bytes((rows[7][1] + "\n").replace("\n", "\r\n").encode())
    (root / "README.md").write_text(f"Most reports say: {BOILER}\nIDs look like {rows[0][0]}\n")
    commit(root)
    found = {x["path"]: x for x in AU.run(root, online=False)["findings"]}
    assert found["backup/sub.csv"]["why"][0] == "an exact copy of data/sample_submission.csv, a competition file"
    assert any("5 row(s) of data/train.csv" in w for w in found["backup/rows.csv"]["why"])
    assert found["notes.txt"]["severity"] == "leak"
    assert "README.md" not in found  # a template sentence and an ID are not competition text


def test_report_text_in_an_uncommitted_notebook(comp):
    root, rows = comp
    (root / "notebooks").mkdir()
    nb = {"cells": [{"cell_type": "code", "source": ["df.Report.head(2)"],
                     "outputs": [{"text": rows[30][1].splitlines(True) + rows[31][1].splitlines(True)}]}]}
    (root / "notebooks" / "eda.ipynb").write_text(json.dumps(nb, indent=1))
    res = AU.run(root, online=False)
    x = _finding(res, "notebooks/eda.ipynb")
    assert x["severity"] == "leak" and x["where"] == ["pending"]
    assert "Not committed yet" in "\n".join(AU.report(res))


def test_untracked_data_files_and_fix_gitignore(comp, capsys):
    root, _ = comp
    (root / "data" / "subset.csv").write_text("a,b\n1,2\n")
    assert AU.run(root, online=False)["unignored"] == ["data/subset.csv"]
    with pytest.raises(SystemExit) as e:
        cli.main(["audit-repo", "--offline", "--fix-gitignore"])
    out = capsys.readouterr().out
    assert e.value.code == 0 and "added to .gitignore: /data/" in out and "NOT IGNORED" not in out
    assert (root / ".gitignore").read_text().count("/data/") == 1
    assert AU.ensure_ignored(root, ["data"]) == []


def test_clean_repo(comp, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["audit-repo", "--offline"])
    out = capsys.readouterr().out
    assert e.value.code == 0 and "No competition data found in git." in out and "remote: none" in out


def test_without_the_competition_files_names_are_checked(comp, capsys):
    root, rows = comp
    _gold(root, rows)
    commit(root)
    for name in ("train.csv", "test.csv", "sample_submission.csv"):
        (root / "data" / name).unlink()
    res = AU.run(root, online=False)
    x = _finding(res, "data/gold.csv")
    assert x["severity"] == "check" and not res["tables"]
    assert "no competition table on this machine to compare its values with" in " ".join(x["why"])
    assert "only names and folders were checked" in "\n".join(AU.report(res))
    # the competition's file, kept outside the repo, can be named instead
    rows_file = root.parent / "train.csv"
    _csv(rows_file, ["StudyInstanceUID", "Report", *LABELS], rows)
    assert _finding(AU.run(root, [str(rows_file)], online=False), "data/gold.csv")["severity"] == "leak"


def test_a_public_remote_gets_every_cleanup_step(comp, monkeypatch, capsys):
    root, rows = comp
    _gold(root, rows)
    commit(root)
    git(root, "remote", "add", "origin", "https://someone:s3cret@github.com/me/knee.git")
    asked = []
    monkeypatch.setattr(AU, "visibility", lambda repo, timeout=20: asked.append(repo) or
                        {"visibility": "PUBLIC", "forks": 2, "via": "gh", "error": None})
    with pytest.raises(SystemExit):
        cli.main(["audit-repo"])
    out = capsys.readouterr().out
    assert asked == ["me/knee"] and "s3cret" not in out
    assert "github.com/me/knee is PUBLIC" in out and "2 fork(s)" in out and "in git since" in out
    for step in ("Make the repository private", "git rm --cached", "git filter-repo", "GitHub Support",
                 "notify Kaggle"):
        assert step in out
    res = AU.run(root, online=False)  # an offline run keeps what the last audit learnt
    assert res["public"] is True and "as of the audit of" in "\n".join(AU.report(res))
    cache = AU.cache_path(root).read_text()
    assert json.loads(cache)["leaks"] == ["data/gold.csv"] and "s3cret" not in cache and "Report" not in cache


def test_sampled_fingerprints_still_find_a_large_copy(comp, monkeypatch):
    root, rows = comp
    monkeypatch.setattr(AU, "CAPS", {"passages": 40, "rows": 10, "ids": 10, "pairs": 10})
    _csv(root / "all.csv", ["StudyInstanceUID", "Report", *LABELS], rows)
    commit(root)
    assert _finding(AU.run(root, online=False), "all.csv")["severity"] == "leak"


def test_integer_ids_0_to_n(tmp_path):
    """Playground style, IDs 0..N-1: an OOF file that carries the true labels is a leak; a small table with its own
    `id` column (run numbers) is not "keyed by the competition's IDs"."""
    root = tmp_path / "pg"
    root.mkdir()
    git(root, "init", "-q")
    S.CompetitionState(slug="pg", id_col="id", target="target").save(root)
    rng = random.Random(2)
    rows = [[str(i), f"{rng.random():.6f}", f"{rng.random():.6f}", str(rng.randint(0, 1))] for i in range(300)]
    (root / "data").mkdir()
    _csv(root / "data" / "train.csv", ["id", "f1", "f2", "target"], rows)
    (root / ".gitignore").write_text("data/train.csv\n")
    _csv(root / "oof.csv", ["id", "target", "pred"], [[r[0], r[3], f"{rng.random():.3f}"] for r in rows])
    _csv(root / "runs.csv", ["id", "model", "cv"], [[str(i), f"m{i}", f"0.{i:02d}"] for i in range(1, 21)])
    commit(root)
    found = {x["path"]: x for x in AU.run(root, online=False)["findings"]}
    assert found["oof.csv"]["severity"] == "leak" and "): target" in " ".join(found["oof.csv"]["why"])
    assert "runs.csv" not in found


def test_a_csv_rule_does_not_ignore_the_data_folder(tmp_path):
    git(tmp_path, "init", "-q")
    (tmp_path / ".gitignore").write_text("*.csv\n")  # data/x.parquet or data/x.json would still be committed
    assert AU.ensure_ignored(tmp_path, ["data"]) == ["/data/"]
    assert AU.ensure_ignored(tmp_path, ["data"]) == []


def test_brief_lines(comp):
    root, rows = comp
    assert AU.brief_lines(root) == []  # never audited, no GitHub remote
    git(root, "remote", "add", "origin", "git@github.com:me/knee.git")
    assert "not checked yet" in AU.brief_lines(root)[0] and "me/knee" in AU.brief_lines(root)[0]
    AU.run(root, online=False)
    assert AU.brief_lines(root) == []  # audited, clean
    _gold(root, rows)
    commit(root)
    (root / "data" / "new.csv").write_text("a,b\n1,2\n")
    AU.run(root, online=False)
    warning, unignored = AU.brief_lines(root)
    assert warning.startswith("WARNING: competition data in git") and "data/gold.csv" in warning
    assert "data/new.csv" in unignored and "--fix-gitignore" in unignored
    cache = AU.cache_path(root)
    cache.write_text(json.dumps({"at": "2020-01-01T00:00:00Z", "public": True, "leaks": [], "unignored": []}))
    assert "last competition-data audit was 2020-01-01" in AU.brief_lines(root)[0]
    cache.write_text("{not json")
    assert "not checked yet" in AU.brief_lines(root)[0]


def _track_state_dir(root):
    """The workspace as /kg-start leaves it: .kaggle-gm/ committed, with only its generated folders ignored."""
    (root / ".gitignore").write_text("data/train.csv\ndata/test.csv\ndata/sample_submission.csv\n")
    commit(root, "track .kaggle-gm")


def test_audit_leaves_a_committed_workspace_clean(comp):
    """UAT #164: the audit rewrote the tracked .kaggle-gm/audit.json, so the tree was dirty right after the final
    commit and the -final tag missed the record. The cache lives in the ignored .kaggle-gm/local/."""
    root, _ = comp
    _track_state_dir(root)
    AU.run(root, online=False)
    assert AU.cache_path(root) == root / ".kaggle-gm" / "local" / "audit.json" and AU.cache_path(root).is_file()
    assert git(root, "status", "--porcelain", "--untracked-files=all") == ""
    assert AU.load_cache(root)["head"] == git(root, "rev-parse", "HEAD").strip()


def test_cache_falls_back_to_the_old_path(comp):
    root, _ = comp
    old = AU.legacy_cache_path(root)
    assert old == root / ".kaggle-gm" / "audit.json"
    old.write_text(json.dumps({"at": "2020-01-01T00:00:00Z", "public": True, "leaks": ["x.csv"]}))
    assert AU.load_cache(root)["leaks"] == ["x.csv"]  # written by an older kgkit: still read
    AU.run(root, online=False)
    assert AU.load_cache(root)["leaks"] == []  # the new path wins
    assert json.loads(old.read_text())["leaks"] == ["x.csv"]  # and the old file is left alone (it may be tracked)


def test_tracked_old_cache_gets_a_hint(comp, capsys):
    root, _ = comp
    _track_state_dir(root)
    AU.legacy_cache_path(root).write_text("{}")
    commit(root, "an older kgkit's audit record")
    with pytest.raises(SystemExit):
        cli.main(["audit-repo", "--offline"])
    assert "`git rm --cached .kaggle-gm/audit.json`" in capsys.readouterr().out
    assert git(root, "status", "--porcelain", "--untracked-files=all") == ""


def test_init_adds_data_to_an_existing_gitignore(tmp_path, capsys):
    gi = tmp_path / ".gitignore"
    gi.write_text("data/train.csv")  # names the download only, no final newline
    cli.main(["init", "knee", "--dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert "pattern(s) to .gitignore (/data/," in out and "competition data" in out
    text = gi.read_text()
    assert text.splitlines()[0] == "data/train.csv" and "\n/data/\n" in text and "\n/work/\n" in text
    cli.main(["init", "knee", "--dir", str(tmp_path), "--force"])
    assert "added" not in capsys.readouterr().out and gi.read_text().count("/data/") == 1
    assert gi.read_text().count("/work/") == 1


def test_adopt_runs_the_audit(comp, capsys):
    root, _ = comp
    cli.main(["adopt", "knee", "--dir", str(root), "--no-submissions"])
    assert "Competition data in git: audit of" in capsys.readouterr().out
    cli.main(["adopt", "knee", "--dir", str(root), "--no-submissions", "--no-audit"])
    assert "audit of" not in capsys.readouterr().out


def test_not_a_git_repository(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as e:
        cli.main(["audit-repo"])
    assert e.value.code == 0 and "not a git repository" in capsys.readouterr().out


def test_visibility_asks_nobody_offline(monkeypatch):
    monkeypatch.setenv("KGKIT_OFFLINE", "1")
    monkeypatch.setattr(AU.shutil, "which", lambda *a: pytest.fail("gh was looked up"))
    assert AU.visibility("me/knee")["visibility"] == "UNKNOWN"


@pytest.mark.parametrize("url,repo", [
    ("https://github.com/me/knee.git", "me/knee"), ("git@github.com:me/knee.v2.git", "me/knee.v2"),
    ("ssh://git@github.com/me/knee", "me/knee"), ("https://u:tok@github.com/me/knee/", "me/knee"),
    ("https://gitlab.com/me/knee.git", None), ("C:/repos/knee", None)])
def test_github_repo(url, repo):
    assert AU.github_repo(url) == repo


def test_passages_compare_words_not_ids():
    assert AU.passages("1.2.826.0.1.3680043.8.498.10095687747295410396510538520594649149") == []
    s = "The anterior cruciate ligament is intact without any sign of a tear today. Short one."
    assert AU.passages(s) == ["the anterior cruciate ligament is intact without any sign of a tear today"]
    assert AU.passages(s.upper().replace(" ", "  ")) == AU.passages(json.dumps(s)[1:-1]) == AU.passages(s)
    assert AU.safe_url("https://u:tok@github.com/me/knee") == "https://github.com/me/knee"


def test_derived_files_in_data_are_not_the_reference(comp):
    """UAT #90: data/ held 39 GB of public OOF libraries and LB-fitting matrices beside 100 MB of competition files,
    and the audit read all of them for 39+ minutes. Only the competition's files are read; the rest is only looked
    for as exact copies."""
    root, rows = comp
    (root / ".gitignore").write_text("data/\n.kaggle-gm/audit.json\n")
    ext = root / "data" / "ext" / "lib"
    ext.mkdir(parents=True)
    oof = [[str(i), f"model{i % 7}", f"0.{i:04d}", "public notebook output"] for i in range(200)]
    _csv(ext / "oof_lgbm.csv", ["row", "model", "pred", "source"], oof)
    _csv(root / "mine.csv", ["row", "model", "pred", "source"], oof[:50])  # rows of a public file, not of the data
    (root / "copy_of_oof.csv").write_bytes((ext / "oof_lgbm.csv").read_bytes())
    commit(root)
    logged = []
    res = AU.run(root, online=False, log=logged.append)
    roles = {x["path"]: x["role"] for x in res["references"]}
    assert roles["data/train.csv"] == "competition" and roles["data/ext/lib/oof_lgbm.csv"] == "other"
    assert not any(x["path"] == "mine.csv" for x in res["findings"])
    copy = _finding(res, "copy_of_oof.csv")  # a copy of a public file, not of the competition's: a judgment call
    assert copy["why"][0].startswith("an exact copy of data/ext/lib/oof_lgbm.csv,") and copy["severity"] == "check"
    out = "\n".join(AU.report(res))
    assert "1 other file(s) in the data folders" in out and "data/ext/lib" in out and "--data <files>" in out
    assert "compared with 3 competition file(s)" in out
    assert any("indexing 3 competition file(s)" in x for x in logged)
    assert any("blob(s) of git history" in x for x in logged)


def test_files_beside_the_competition_files_or_in_its_zip_count(comp):
    """Nested layouts: data/raw/ beside train.csv, or a folder the download zip lists."""
    import zipfile

    root, rows = comp
    (root / ".gitignore").write_text("data/\n.kaggle-gm/audit.json\n")
    raw = root / "data" / "raw"
    raw.mkdir()
    shutil.move(root / "data" / "train.csv", raw / "train.csv")
    stores = [[f"store-{i}", f"city number {i}", f"cluster {i % 5}"] for i in range(40)]
    _csv(raw / "stores.csv", ["store", "city", "cluster"], stores)
    meta = root / "data" / "extra" / "meta"
    meta.mkdir(parents=True)
    _csv(meta / "studies.csv", ["site", "scanner", "field"], [[f"site number {i}", f"scanner model {i}", "3 tesla"] for i in range(40)])
    with zipfile.ZipFile(root / "data" / "knee.zip", "w") as z:
        z.writestr("extra/meta/studies.csv", "")
    _csv(root / "stores_copy.csv", ["store", "city", "cluster"], stores[:10])
    _csv(root / "studies_copy.csv", ["site", "scanner", "field"], [[f"site number {i}", f"scanner model {i}", "3 tesla"]
                                                                   for i in range(10)])
    commit(root)
    res = AU.run(root, online=False)
    roles = {x["path"]: x["role"] for x in res["references"]}
    assert roles["data/raw/stores.csv"] == roles["data/extra/meta/studies.csv"] == "competition"
    assert _finding(res, "stores_copy.csv")["severity"] == "leak"
    assert _finding(res, "studies_copy.csv")["severity"] == "leak"


def test_data_replaces_the_default_reference(comp):
    root, rows = comp
    _gold(root, rows)
    commit(root)
    only = root.parent / "train.csv"
    _csv(only, ["StudyInstanceUID", "Report", *LABELS], rows)
    res = AU.run(root, [str(only)], online=False)
    assert [x["path"] for x in res["references"]] == [only.resolve().as_posix()]
    assert _finding(res, "data/gold.csv")["severity"] == "leak"


def test_reading_the_reference_stops_at_its_time_budget(comp):
    root, rows = comp
    top = AU.toplevel(root)
    st = S.load(root)
    ref, notes = AU.reference(top, top, st, set(), deadline=0)  # already late: nothing is read
    assert not ref.tables and any("time budget: 3 of 3 competition file(s)" in n for n in notes)
    assert {f["path"] for f in ref.files} >= {"data/train.csv", "data/test.csv"}  # still exact-copy candidates
    (root / "train_copy.csv").write_bytes((root / "data" / "train.csv").read_bytes())
    size = (root / "train_copy.csv").stat().st_size
    assert ref.copy_of(size, AU.blob_id(root / "train_copy.csv"), "sha1") == "data/train.csv"


def test_own_code_collected_back_from_a_kernel_is_not_a_leak(comp):
    """#150: `gpu collect` downloads a kernel's /kaggle/working into data/ext/kout-<slug>/, and a kernel that saves the
    sources it runs leaves byte-identical copies of the repository's own scripts there. The repository had them
    first: not competition data, and no history rewrite."""
    root, rows = comp
    (root / ".gitignore").write_text("data/\n.kaggle-gm/audit.json\n")
    kout = root / "data" / "ext" / "kout-train-a" / "code" / "src"
    kout.mkdir(parents=True)
    shutil.copy(root / "src" / "train.py", kout / "train.py")
    (root / "data" / "ext" / "kout-train-a" / "meta.json").write_text('{"fold": 0, "auc": 0.91, "seed": 7}\n')
    (root / "studies").mkdir()
    shutil.copy(root / "data" / "ext" / "kout-train-a" / "meta.json", root / "studies" / "meta_0.json")
    commit(root)
    res = AU.run(root, online=False)
    for path in ("src/train.py", "studies/meta_0.json"):
        f = _finding(res, path)
        assert f["severity"] == "check", f
        assert any("data/ext/kout-train-a/" in w and "collected back from a kernel" in w for w in f["why"])
    out = "\n".join(AU.report(res))
    assert "LEAK" not in out and "filter-repo" not in out and "git rm --cached" not in out
    AU.save_cache(root, res)
    assert not any(l.startswith("WARNING") for l in AU.brief_lines(root))


def test_an_exact_copy_says_whether_it_copies_a_competition_file(comp):
    root, rows = comp
    (root / ".gitignore").write_text("data/\n.kaggle-gm/audit.json\n")
    ext = root / "data" / "ext" / "lib"
    ext.mkdir(parents=True)
    _csv(ext / "oof.csv", ["row", "pred"], [[str(i), f"0.{i:03d}"] for i in range(100)])
    (root / "oof_copy.csv").write_bytes((ext / "oof.csv").read_bytes())
    (root / "sub.csv").write_bytes((root / "data" / "sample_submission.csv").read_bytes())
    commit(root)
    res = AU.run(root, online=False)
    other, comp_copy = _finding(res, "oof_copy.csv"), _finding(res, "sub.csv")
    assert other["severity"] == "check" and "not one of the competition's files" in other["why"][0]
    assert comp_copy["severity"] == "leak"
    assert comp_copy["why"][0] == "an exact copy of data/sample_submission.csv, a competition file"


def test_private_details_and_commit_emails(tmp_path, monkeypatch, capsys):
    """A helper account named in a file deleted later is still in history; the authors' real addresses are listed
    masked, GitHub's noreply ones are not."""
    root = tmp_path / "repo"
    root.mkdir()
    reg = tmp_path / "kg_accounts.json"
    reg.write_text(json.dumps({"main": {"user": "mainacct"}, "acc2": {"user": "helperone", "token_file": "t2"}}))
    monkeypatch.setenv("KGKIT_ACCOUNTS_FILE", str(reg))
    git(root, "init", "-q")
    (root / "notes.md").write_text("ran on helperone\n")
    (root / "kernel-metadata.json").write_text('{"id": "helperone/k"}\n')
    git(root, "add", "-A")
    subprocess.run(["git", "-c", "user.name=a", "-c", "user.email=alice.smith@gmail.com", "-c", "commit.gpgsign=false",
                    "commit", "-qm", "one"], cwd=root, check=True)
    (root / "kernel-metadata.json").unlink()
    (root / "notes.md").write_text("ran on acc2\nmainacct submits\nhelperone again\n")
    git(root, "add", "-A")
    subprocess.run(["git", "-c", "user.name=a", "-c", "user.email=1+a@users.noreply.github.com", "-c",
                    "commit.gpgsign=false", "commit", "-qm", "two"], cwd=root, check=True)
    git(root, "config", "user.email", "alice.smith@gmail.com")
    res = AU.run(root, online=False, save=False)
    priv = {x["path"]: x for x in res["private"]}
    assert set(priv) == {"notes.md", "kernel-metadata.json"}
    assert priv["notes.md"]["in_head"] and priv["notes.md"]["what"] == [
        "your Kaggle account helperone (acc2 in the Kaggle pane) (line 3)"]
    assert not priv["kernel-metadata.json"]["in_head"] and not priv["kernel-metadata.json"]["in_tree"]
    assert res["emails"] == [{"email": "al...@gmail.com", "commits": 1}]
    assert res["user_email"] == "al...@gmail.com"
    assert res["leaks"] == []  # not competition data: the exit status stays 0
    text = "\n".join(AU.report(res))
    assert "PRIVATE: files that name you (2)" in text and "alice.smith" not in text
    assert "kgkit repo-guard local" in text and "users.noreply.github.com" in text and "git filter-repo" in text
