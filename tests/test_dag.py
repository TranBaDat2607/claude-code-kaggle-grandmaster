"""The experiment DAG (kgkit.dag): a read-only graph over the ledger, and the audit log on its nodes and edges.

Nodes are ledger records. A record points at the run it was compared with (`parent`), a blend at its members
(`params.members`), a control screen at the baseline it controls (`control_of`), a seed re-run at its original
(`replica_of`). An audit (`.kaggle-gm/audits.jsonl`) covers an edge (child given parent: the diff), a whole node
(`full`) or a blend step (`blend`), keyed by the code it read, so runs of the same code share it. A node is covered
when every audit on its way to the root is there and none says LEAKING; a LEAKING ancestor taints its descendants.
"""

import json

import pytest

from kgkit import cli
from kgkit import dag as D


def _rec(id_, parent=None, code=None, cv=0.80, decision=None, **extra):
    """A ledger record with the fields the DAG reads. ``code``: its snapshot sha (None: a dirty tree and no snapshot,
    so no exact code)."""
    r = {"id": id_, "name": id_.split("_", 1)[1], "cv": cv, "parent": parent, "decision": decision,
         "params": {}, "git_commit": "abc1234", "git_dirty": True}
    if code:
        r["git_snapshot"] = code
    r.update(extra)
    return r


def _write(root, recs):
    d = root / ".kaggle-gm"
    d.mkdir(parents=True, exist_ok=True)
    (d / "ledger.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")


@pytest.fixture
def tree(tmp_path):
    """0001 root (baseline); 0002 keep and 0003 discard, both children of 0001; 0004 child of 0002; 0005 the control
    screen of 0001; 0006 a seed re-run of 0002 (same code); 0007 a blend of 0002 and 0004 (by name and by id)."""
    recs = [
        _rec("0001_base", code="c1", decision="baseline"),
        _rec("0002_te", parent="0001_base", code="c2", cv=0.81, decision="keep"),
        _rec("0003_lr", parent="0001_base", code="c3", cv=0.79, decision="discard"),
        _rec("0004_lag", parent="0002_te", code="c4", cv=0.82, decision="keep"),
        _rec("0005_control", parent="0001_base", code="c1", control_of="0001_base", fidelity={"screen": "s30"}),
        _rec("0006_te_seed2", parent="0001_base", code="c2", replica_of="0002_te"),
        _rec("0007_blend", code="c4", cv=0.83, params={"method": "hill", "members": ["te", "0004_lag"]}),
    ]
    _write(tmp_path, recs)
    return tmp_path


# ----------------------------------------------------------------------------------------------- the graph


def test_parent_children_and_path_follow_the_parent_edges(tree):
    g = D.load(tree)
    assert g.parent("0004_lag") == "0002_te" and g.parent("0001_base") is None
    assert g.path("0004_lag") == ["0001_base", "0002_te", "0004_lag"]
    assert set(g.children("0001_base")) == {"0002_te", "0003_lr", "0005_control", "0006_te_seed2"}


def test_siblings_leave_out_controls_replicas_and_the_node_itself(tree):
    g = D.load(tree)
    assert g.siblings("0002_te") == ["0003_lr"]
    assert g.siblings("0003_lr") == ["0002_te"]
    assert g.siblings("0001_base") == []


def test_refs_resolve_like_the_ledger_id_then_name_then_number(tree):
    g = D.load(tree)
    assert g.resolve("0004_lag") == "0004_lag" and g.resolve("lag") == "0004_lag" and g.resolve("4") == "0004_lag"
    with pytest.raises(KeyError):
        g.resolve("nope")


def test_a_blend_points_at_its_members_and_each_edge_has_a_kind(tree):
    g = D.load(tree)
    assert g.members("0007_blend") == ["0002_te", "0004_lag"]
    edges = set(g.edges())
    assert ("0004_lag", "0002_te", "parent") in edges
    assert ("0007_blend", "0002_te", "member") in edges and ("0007_blend", "0004_lag", "member") in edges
    assert ("0005_control", "0001_base", "control") in edges
    assert ("0006_te_seed2", "0002_te", "replica") in edges


def test_an_empty_or_missing_ledger_is_an_empty_graph(tmp_path):
    g = D.load(tmp_path)
    assert g.ids() == [] and g.edges() == []


# ----------------------------------------------------------------------------------------------- the audit log


def test_append_audit_fills_in_the_code_it_read_and_the_parent(tree):
    e = D.append_audit(tree, "0002", verdict="CLEAN", scope="edge", findings=["OOF encoding"], by="test")
    assert e["id"] == "0002_te" and e["against"] == "0001_base"
    assert e["code"] == {"node": "c2", "against": "c1"} and e["cmd"] == {"node": None, "against": None} and e["at"]
    line = (tree / ".kaggle-gm" / "audits.jsonl").read_text(encoding="utf-8").splitlines()[-1]
    assert json.loads(line) == e


@pytest.mark.parametrize("kw, msg", [
    (dict(id_="0099", verdict="CLEAN", scope="full"), "not found"),
    (dict(id_="0002", verdict="FINE", scope="edge"), "verdict"),
    (dict(id_="0002", verdict="CLEAN", scope="diff"), "scope"),
    (dict(id_="0001", verdict="CLEAN", scope="edge"), "no parent"),
    (dict(id_="0003", verdict="CLEAN", scope="blend"), "not a blend"),
])
def test_append_audit_refuses_what_it_cannot_key(tree, kw, msg):
    id_ = kw.pop("id_")
    with pytest.raises(ValueError, match=msg):
        D.append_audit(tree, id_, **kw)
    assert not (tree / ".kaggle-gm" / "audits.jsonl").exists()


# ----------------------------------------------------------------------------------------------- coverage


def test_nothing_audited_leaves_the_root_and_every_edge_missing(tree):
    cov = D.load(tree).coverage("0004_lag")
    assert not cov.covered and cov.leaking == []
    assert cov.missing == [("0001_base", None, "full"), ("0002_te", "0001_base", "edge"),
                           ("0004_lag", "0002_te", "edge")]


def test_a_full_root_audit_and_each_edge_cover_the_path(tree):
    D.append_audit(tree, "0001", verdict="CLEAN", scope="full")
    D.append_audit(tree, "0002", verdict="CLEAN", scope="edge")
    g = D.load(tree)
    assert g.coverage("0002_te").covered
    assert g.coverage("0004_lag").missing == [("0004_lag", "0002_te", "edge")]
    D.append_audit(tree, "0004", verdict="SUSPICIOUS", scope="edge", findings=["lag of 1 may see the fold"])
    cov = D.load(tree).coverage("0004_lag")
    assert cov.covered and cov.suspicious == ["0004_lag"]


def test_a_full_audit_of_a_node_stands_for_its_edge(tree):
    D.append_audit(tree, "0001", verdict="CLEAN", scope="full")
    D.append_audit(tree, "0002", verdict="CLEAN", scope="full")
    assert D.load(tree).coverage("0002_te").covered


def test_a_leaking_ancestor_taints_its_descendants(tree):
    D.append_audit(tree, "0001", verdict="CLEAN", scope="full")
    D.append_audit(tree, "0002", verdict="LEAKING", scope="edge", findings=["target encoding fit on all rows"])
    D.append_audit(tree, "0004", verdict="CLEAN", scope="edge")
    g = D.load(tree)
    cov = g.coverage("0004_lag")
    assert not cov.covered and cov.leaking == ["0002_te"] and cov.missing == []
    assert g.tainted("0004_lag") == ["0002_te"] and g.tainted("0003_lr") == []


def test_the_latest_verdict_on_the_same_code_wins(tree):
    D.append_audit(tree, "0001", verdict="CLEAN", scope="full")
    D.append_audit(tree, "0002", verdict="LEAKING", scope="edge")
    D.append_audit(tree, "0002", verdict="CLEAN", scope="edge", why="re-audit: the encoding is out of fold")
    assert D.load(tree).coverage("0002_te").covered


def test_runs_of_the_same_code_share_an_edge_audit(tree):
    """The seed re-run 0006 has 0002's code and parent: 0002's audit covers it, nothing is audited twice."""
    D.append_audit(tree, "0001", verdict="CLEAN", scope="full")
    D.append_audit(tree, "0002", verdict="CLEAN", scope="edge")
    assert D.load(tree).coverage("0006_te_seed2").covered


def test_the_same_code_run_with_other_arguments_is_another_change(tmp_path):
    """Sweep variants share one script and differ in their flags: one variant's audit says nothing about another's.
    The run's own name, parent and notes are not part of the change."""
    py = "python src/train.py --parent 0001_base"
    _write(tmp_path, [_rec("0001_base", code="c1", cmd="python src/train.py --name base"),
                      _rec("0002_lr", parent="0001_base", code="c2", cmd=f"{py} --name lr --lr 3e-4"),
                      _rec("0003_te", parent="0001_base", code="c2", cmd=f"{py} --name te --target-encode"),
                      _rec("0004_lr_again", parent="0001_base", code="c2",
                           cmd="python src/train.py --lr 3e-4 --name lr_again --notes 'same' --parent 0001_base")])
    D.append_audit(tmp_path, "0001", verdict="CLEAN", scope="full")
    D.append_audit(tmp_path, "0002", verdict="CLEAN", scope="edge")
    g = D.load(tmp_path)
    assert g.coverage("0003_te").missing == [("0003_te", "0001_base", "edge")]
    assert g.coverage("0004_lr_again").covered


def test_an_audit_of_other_code_does_not_count(tree):
    """An audit keyed by code no record ran (written by hand, or for code since replaced) covers nothing."""
    D.append_audit(tree, "0001", verdict="CLEAN", scope="full")
    p = tree / ".kaggle-gm" / "audits.jsonl"
    stale = {"id": "0002_te", "against": "0001_base", "scope": "edge", "code": {"node": "old", "against": "c1"},
             "verdict": "CLEAN", "findings": [], "at": "2026-11-30T00:00:00"}
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(stale) + "\n")
    assert D.load(tree).coverage("0002_te").missing == [("0002_te", "0001_base", "edge")]


def test_a_node_without_exact_code_needs_a_full_audit(tmp_path):
    """Imported, adopted or teammate records (no snapshot, or a commit with a dirty tree) have no diff to read."""
    _write(tmp_path, [_rec("0001_base", code="c1"), _rec("0002_teammate", parent="0001_base", code=None)])
    D.append_audit(tmp_path, "0001", verdict="CLEAN", scope="full")
    assert D.load(tmp_path).coverage("0002_teammate").missing == [("0002_teammate", None, "full")]
    with pytest.raises(ValueError, match="no exact code"):
        D.append_audit(tmp_path, "0002", verdict="CLEAN", scope="edge")
    D.append_audit(tmp_path, "0002", verdict="CLEAN", scope="full")
    assert D.load(tmp_path).coverage("0002_teammate").covered


def test_a_clean_commit_is_exact_code(tmp_path):
    _write(tmp_path, [{"id": "0001_base", "name": "base", "cv": 0.8, "parent": None, "params": {},
                       "git_commit": "abc1234", "git_dirty": False}])
    D.append_audit(tmp_path, "0001", verdict="CLEAN", scope="full")
    assert D.load(tmp_path).coverage("0001_base").covered


def test_a_blend_needs_its_own_audit_and_every_member_covered(tree):
    D.append_audit(tree, "0001", verdict="CLEAN", scope="full")
    D.append_audit(tree, "0002", verdict="CLEAN", scope="edge")
    cov = D.load(tree).coverage("0007_blend")
    assert cov.missing == [("0007_blend", None, "blend"), ("0004_lag", "0002_te", "edge")]
    D.append_audit(tree, "0007", verdict="CLEAN", scope="blend")
    D.append_audit(tree, "0004", verdict="CLEAN", scope="edge")
    assert D.load(tree).coverage("0007_blend").covered


def test_a_blend_member_missing_from_the_ledger_is_judged_in_the_blend_audit(tmp_path):
    """A member no record holds (a public OOF file) has no code and no dossier of its own, so no audit can ever be
    recorded for it (#180): it is listed apart, with the blend that holds it, and the blend audit stands for it."""
    _write(tmp_path, [_rec("0001_base", code="c1"),
                      _rec("0002_blend", code="c1", params={"members": ["0001_base", "subs/public.csv"]})])
    cov = D.load(tmp_path).coverage("0002_blend")
    assert cov.external == [("subs/public.csv", "0002_blend")]
    assert cov.missing == [("0002_blend", None, "blend"), ("0001_base", None, "full")] and not cov.covered
    D.append_audit(tmp_path, "0002", verdict="CLEAN", scope="blend")
    D.append_audit(tmp_path, "0001", verdict="CLEAN", scope="full")
    cov = D.load(tmp_path).coverage("0002_blend")
    assert cov.covered and cov.external == [("subs/public.csv", "0002_blend")]


def test_external_members_of_a_nested_blend_name_the_blend_that_holds_them(tmp_path):
    """A stack of blends: each external member is judged in the audit of the blend that lists it."""
    _write(tmp_path, [
        _rec("0001_base", code="c1"),
        _rec("0002_bank", code="c1", params={"weights": {"bank/a": 0.5, "bank/b": 0.5}}),
        _rec("0003_stack", code="c1", params={"members": ["0001_base", "0002_bank", {"path": "x/c.csv"}]}),
    ])
    D.append_audit(tmp_path, "0001", verdict="CLEAN", scope="full")
    D.append_audit(tmp_path, "0003", verdict="CLEAN", scope="blend")
    cov = D.load(tmp_path).coverage("0003_stack")
    assert cov.missing == [("0002_bank", None, "blend")]
    assert cov.external == [("bank/a", "0002_bank"), ("bank/b", "0002_bank"), ("x/c.csv", "0003_stack")]
    D.append_audit(tmp_path, "0002", verdict="CLEAN", scope="blend")
    assert D.load(tmp_path).coverage("0003_stack").covered


def test_dag_is_standard_library_only(plugin_root):
    """The Stop and SubagentStop hooks read and write the audit log through it."""
    import ast
    import sys

    tree = ast.parse((plugin_root / "kgkit" / "dag.py").read_text(encoding="utf-8"))
    mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level == 0}
    assert mods <= set(sys.stdlib_module_names) | {"__future__"}, mods


# ----------------------------------------------------------------------------------------------- kgkit ledger dag


@pytest.fixture
def ws(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cli.main(["init", "demo", "--metric", "auc", "--target", "target", "--id-col", "id"])
    recs = [_rec("0001_base", code="c1", decision="baseline"),
            _rec("0002_te", parent="0001_base", code="c2", cv=0.81, decision="keep"),
            _rec("0003_lr", parent="0001_base", code="c3", cv=0.79, decision="discard")]
    _write(tmp_path, recs)
    return tmp_path


def test_ledger_dag_prints_the_tree_with_each_audit(ws, capsys):
    D.append_audit(ws, "0001", verdict="CLEAN", scope="full")
    D.append_audit(ws, "0002", verdict="LEAKING", scope="edge")
    cli.main(["ledger", "dag"])
    out = capsys.readouterr().out.splitlines()
    base = next(line for line in out if "0001_base" in line)
    te = next(line for line in out if "0002_te" in line)
    lr = next(line for line in out if "0003_lr" in line)
    assert "full CLEAN" in base and "edge LEAKING" in te and "not audited" in lr
    assert te.index("0002_te") > base.index("0001_base")  # indented under its parent


def test_ledger_dag_of_one_record_shows_its_path_and_siblings(ws, capsys):
    cli.main(["ledger", "dag", "0003"])
    out = capsys.readouterr().out
    assert "0001_base" in out and "0003_lr" in out and "0002_te" in out


def test_ledger_dag_mermaid_colours_nodes_by_audit(ws, capsys):
    D.append_audit(ws, "0001", verdict="CLEAN", scope="full")
    D.append_audit(ws, "0002", verdict="LEAKING", scope="edge")
    cli.main(["ledger", "dag", "--mermaid"])
    out = capsys.readouterr().out
    assert out.startswith("flowchart")
    assert "n0001_base --> n0002_te" in out and "n0001_base --> n0003_lr" in out
    assert "class n0002_te leaking" in out and "class n0001_base clean" in out and "class n0003_lr unaudited" in out
