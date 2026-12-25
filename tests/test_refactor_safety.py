"""Safety nets for moving code between files (splitting cli.py, gpu.py and other long modules).

A move that keeps behaviour must keep four things, and each test below checks one of them:

- the command line: every subcommand, option and default, and the handler it runs (`cli_surface.json`);
- the standard-library-only rule at import time, for every module the hooks or Kaggle load, followed through every
  import (a new file split out of gpu.py is checked without being listed);
- every name the code and the tests read from a kgkit module still exists there (a re-export layer that forgets one
  fails here, not in the one rarely run branch that uses it);
- every `monkeypatch.setattr(module, "name", ...)` still reaches the code that reads the name: once a function moves
  to another module and is re-exported, a patch on the old module no longer changes what the new module calls, and
  the test can keep passing against the real code.
"""
from __future__ import annotations

import argparse
import ast
import dis
import importlib
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PLUGIN = REPO / "plugins" / "kaggle-grandmaster"
KGKIT = PLUGIN / "kgkit"
HOOKS = PLUGIN / "hooks"
TESTS = REPO / "tests"
SURFACE = TESTS / "cli_surface.json"
UPDATE_ENV = "KGKIT_UPDATE_SURFACE"


# ============================================================================================== 1. the command line
def _plain(value):
    """A default as JSON that reads the same on every OS and Python."""
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if callable(value):
        return getattr(value, "__name__", type(value).__name__)
    return repr(value)


def _walk(parser: argparse.ArgumentParser, path: tuple[str, ...], out: dict) -> None:
    entry = {"options": [], "subcommands": []}
    if "fn" in parser._defaults:
        entry["fn"] = _plain(parser._defaults["fn"])
    for action in parser._actions:
        if isinstance(action, argparse._HelpAction):
            continue
        if isinstance(action, argparse._SubParsersAction):
            entry["subcommands"] = sorted(action.choices)
            entry["subcommand_dest"] = action.dest
            entry["subcommand_required"] = action.required
            for name, sub in action.choices.items():
                _walk(sub, (*path, name), out)
            continue
        opt = {
            "flags": list(action.option_strings) or [action.dest],
            "dest": action.dest,
            "kind": type(action).__name__.strip("_"),
            "nargs": action.nargs,
            "default": _plain(action.default),
            "const": _plain(action.const),
            "choices": _plain(list(action.choices)) if action.choices is not None else None,
            "type": _plain(action.type),
            # a positional's `required` follows from its nargs, and Python 3.12.10+ derives it differently for
            # nargs="*": the snapshot keeps nargs for positionals and `required` for options only
            "required": action.required if action.option_strings else None,
        }
        entry["options"].append({k: v for k, v in opt.items() if v is not None and v is not False or k == "dest"})
    out[" ".join(path) or "kgkit"] = entry


def _dump(surface: dict) -> str:
    """One line per option, so a review diff shows the option that changed and nothing around it."""
    lines = ["{"]
    for i, (cmd, entry) in enumerate(surface.items()):
        head = {k: v for k, v in entry.items() if k != "options"}
        lines.append(f" {json.dumps(cmd)}: {{")
        for k, v in head.items():
            lines.append(f"  {json.dumps(k)}: {json.dumps(v, sort_keys=True)},")
        opts = [f"   {json.dumps(o, sort_keys=True)}" for o in entry["options"]]
        lines.append('  "options": [' + ("\n" + ",\n".join(opts) + "\n  ]" if opts else "]"))
        lines.append(" }" + ("," if i < len(surface) - 1 else ""))
    lines.append("}")
    return "\n".join(lines) + "\n"


def _surface() -> dict:
    from kgkit import cli

    out: dict = {}
    _walk(cli.build_parser(), (), out)
    return dict(sorted(out.items()))


def _parsers():
    from kgkit import cli

    todo = [((), cli.build_parser())]
    while todo:
        path, p = todo.pop()
        yield path, p
        for action in p._actions:
            if isinstance(action, argparse._SubParsersAction):
                todo += [((*path, n), sub) for n, sub in action.choices.items()]


def _diff(old: dict, new: dict) -> list[str]:
    lines = [f"removed: kgkit {k}" for k in old.keys() - new.keys()]
    lines += [f"added:   kgkit {k}" for k in new.keys() - old.keys()]
    for k in sorted(old.keys() & new.keys()):
        a, b = old[k], new[k]
        if a == b:
            continue
        fa = {o["dest"]: o for o in a.get("options", [])}
        fb = {o["dest"]: o for o in b.get("options", [])}
        for d in sorted(fa.keys() - fb.keys()):
            lines.append(f"kgkit {k}: option {fa[d]['flags']} removed")
        for d in sorted(fb.keys() - fa.keys()):
            lines.append(f"kgkit {k}: option {fb[d]['flags']} added")
        for d in sorted(fa.keys() & fb.keys()):
            for field in fa[d]:
                if fa[d][field] != fb[d].get(field):
                    lines.append(f"kgkit {k}: {fa[d]['flags']} {field}: {fa[d][field]!r} -> {fb[d].get(field)!r}")
        for field in ("fn", "subcommands", "subcommand_dest", "subcommand_required"):
            if a.get(field) != b.get(field):
                lines.append(f"kgkit {k}: {field}: {a.get(field)!r} -> {b.get(field)!r}")
    return sorted(lines)


def test_the_command_line_matches_its_snapshot():
    """Every subcommand, option, default and handler of `kgkit`. Moving code keeps this file unchanged; a change
    that means to alter the command line regenerates it (KGKIT_UPDATE_SURFACE=1) and shows the diff in review."""
    new = _surface()
    if os.environ.get(UPDATE_ENV) == "1":
        SURFACE.write_text(_dump(new), encoding="utf-8", newline="\n")
        return
    assert SURFACE.exists(), f"no {SURFACE.name}: run `{UPDATE_ENV}=1 python -m pytest {Path(__file__).name}`"
    old = json.loads(SURFACE.read_text(encoding="utf-8"))
    changes = _diff(old, new)
    assert not changes, ("the command line changed:\n  " + "\n  ".join(changes) + f"\nIf that is meant, run "
                         f"`{UPDATE_ENV}=1 python -m pytest tests/{Path(__file__).name} -k snapshot` and commit "
                         f"tests/{SURFACE.name}.")


def test_every_subcommand_help_renders():
    """`kgkit <cmd> ... --help` formats for every parser (a stray % in a help text only fails when shown)."""
    failures = []
    for path, p in _parsers():
        try:
            p.format_help()
        except Exception as e:  # noqa: BLE001 - report every parser, not only the first
            failures.append(f"kgkit {' '.join(path)}: {e!r}")
    assert not failures, failures


# ==================================================================== 2. standard library only, through every import
# CLAUDE.md, Conventions: modules that must stay standard-library only, because the hooks import them or the runner
# executes inside Kaggle ...
STDLIB_ONLY = (
    "state", "gpu", "gpu_quota", "gpu_runs", "gpu_build", "gpu_push", "gpu_accounts", "gpu_wait", "gpu_collect",
    "gpu_plan", "budget", "backlog", "adopt", "safety", "evalset", "finals", "audit", "progress", "speedcheck",
    "bench", "snapshot", "dag", "layout", "repoguard", "filelock", "grind", "permissions", "journey", "monitor",
    "kaggle_monitor_cell", "localrun", "findings", "challenge", "bias", "levers", "resolution", "provenance", "pyrun", "curves",
    "textcap", "lessons", "search", "phasecard", "pins", "context", "notes", "index",
    "kaggle_gpu_runner",
)
# ... and modules that only need to import without third-party packages (they import them inside functions)
IMPORT_TIME_ONLY = ("vault", "kaggle_search", "kaggle_submissions", "kaggle_outputs", "kaggle_web", "kaggle_cli")


def _hook_modules() -> list[str]:
    return sorted(p.stem for p in HOOKS.glob("*.py"))


def test_the_listed_modules_are_the_ones_claude_md_names():
    """The lists above and CLAUDE.md say the same, so a module added to one is added to the other."""
    text = (REPO / "CLAUDE.md").read_text(encoding="utf-8")
    missing = [m for m in STDLIB_ONLY + IMPORT_TIME_ONLY if f"kgkit/{m}.py" not in text]
    assert not missing, f"name these in CLAUDE.md's standard-library rule: {missing}"


def test_stdlib_modules_and_hooks_import_with_no_site_packages():
    """Import every standard-library-only module and every hook in an interpreter with no site-packages (-S) and
    no PYTHONPATH (-I): any third-party import reached at import time, through any number of kgkit modules, fails."""
    mods = [f"kgkit.{m}" for m in STDLIB_ONLY + IMPORT_TIME_ONLY] + _hook_modules()
    code = (
        "import importlib, json, sys\n"
        f"sys.path[:0] = [{str(PLUGIN)!r}, {str(HOOKS)!r}]\n"
        "bad = {}\n"
        f"for m in {mods!r}:\n"
        "    try:\n"
        "        importlib.import_module(m)\n"
        "    except BaseException as e:\n"
        "        bad[m] = f'{type(e).__name__}: {e}'\n"
        "print(json.dumps(bad))\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    r = subprocess.run([sys.executable, "-S", "-I", "-c", code], capture_output=True, text=True, env=env,
                       stdin=subprocess.DEVNULL, timeout=120)
    assert r.returncode == 0, r.stderr
    bad = json.loads(r.stdout.strip().splitlines()[-1])
    assert not bad, f"imports a package outside the standard library at import time: {bad}"


def _top_level_kgkit_imports(path: Path) -> set[str]:
    """kgkit modules a file imports when it is imported (not those imported inside functions)."""
    out: set[str] = set()

    def visit(stmts):
        for n in stmts:
            if isinstance(n, ast.ImportFrom):
                base = n.module or ""
                if n.level == 1 or base.split(".")[0] == "kgkit":
                    base = base.removeprefix("kgkit").lstrip(".")
                    if base:
                        out.add(base.split(".")[0])
                    else:
                        out.update(a.name for a in n.names)
            elif isinstance(n, ast.Import):
                out.update(a.name.split(".")[1] for a in n.names if a.name.startswith("kgkit."))
            elif isinstance(n, (ast.If, ast.Try)):  # `try: from .x import y` still runs at import
                visit(n.body)
                visit(getattr(n, "orelse", []))
                for h in getattr(n, "handlers", []):
                    visit(h.body)
                visit(getattr(n, "finalbody", []))

    visit(ast.parse(path.read_text(encoding="utf-8")).body)
    return {m for m in out if (KGKIT / f"{m}.py").exists() or (KGKIT / m / "__init__.py").exists()}


def test_a_module_stdlib_code_imports_at_load_is_itself_listed():
    """A file split out of gpu.py (say gpu_quota.py) that gpu.py imports at load joins the list here and in
    CLAUDE.md, so its own imports, inside functions too, are held to the rule of the module it came from."""
    listed = set(STDLIB_ONLY) | set(IMPORT_TIME_ONLY)
    sources = [KGKIT / f"{m}.py" for m in STDLIB_ONLY] + sorted(HOOKS.glob("*.py"))
    unlisted = {}
    for src in sources:
        for m in sorted(_top_level_kgkit_imports(src) - listed):
            unlisted.setdefault(m, []).append(src.relative_to(PLUGIN).as_posix())
    assert not unlisted, (f"imported at load by standard-library-only code but not listed (add to STDLIB_ONLY or "
                          f"IMPORT_TIME_ONLY here, and to CLAUDE.md): {unlisted}")


@pytest.mark.parametrize("name", STDLIB_ONLY)
def test_stdlib_only_modules_import_nothing_else_anywhere(name):
    """Inside functions too: the hooks call them and the runner executes inside Kaggle."""
    tree = ast.parse((KGKIT / f"{name}.py").read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            mods.add(node.module.split(".")[0])
    allowed = set(sys.stdlib_module_names) | {"__future__", "kgkit"}
    assert mods <= allowed, mods - allowed


# =============================================================================== shared: which name means which module
def _py_files(*roots: Path) -> list[Path]:
    return sorted(p for r in roots for p in r.rglob("*.py") if "__pycache__" not in p.parts)


def _module_of(file: Path) -> str | None:
    """'kgkit.gpu' for plugins/.../kgkit/gpu.py, None outside the package."""
    try:
        rel = file.relative_to(PLUGIN)
    except ValueError:
        return None
    if rel.parts[0] != "kgkit":
        return None
    parts = list(rel.with_suffix("").parts)
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _is_kgkit_module(name: str) -> bool:
    rel = Path(*name.split("."))
    return (PLUGIN / rel).with_suffix(".py").exists() or (PLUGIN / rel / "__init__.py").exists()


def _absolute(node: ast.ImportFrom, here: str | None) -> str | None:
    """The module an ImportFrom reads from, made absolute ('kgkit.gpu'); None when it is not kgkit's."""
    if node.level == 0:
        mod = node.module or ""
        return mod if mod.split(".")[0] == "kgkit" else None
    if here is None:
        return None
    pkg = here.split(".")
    if not (PLUGIN.joinpath(*pkg) / "__init__.py").exists():  # a module, not a package: `.` is its package
        pkg = pkg[:-1]
    base = pkg[: len(pkg) - (node.level - 1)]
    return ".".join(base + ([node.module] if node.module else []))


class _Scopes(ast.NodeVisitor):
    """Walks a file with the import aliases in force in each function (module-level ones plus its own), and calls
    ``on_attr(module, attr, node, top)`` for each read of ``alias.attr`` and ``on_from(module, name, node, top)``
    for each ``from kgkit... import name``; ``top`` is the enclosing top-level function (or None)."""

    def __init__(self, here: str | None, on_attr=None, on_from=None, on_call=None):
        self.here, self.on_attr, self.on_from, self.on_call = here, on_attr, on_from, on_call
        self.env: dict[str, str] = {}
        self.top: str | None = None

    def _imports(self, body_nodes) -> dict[str, str]:
        env = {}
        for n in body_nodes:
            if isinstance(n, ast.Import):
                for a in n.names:
                    if a.name.split(".")[0] == "kgkit" and _is_kgkit_module(a.name):
                        if a.asname:
                            env[a.asname] = a.name
            elif isinstance(n, ast.ImportFrom):
                src = _absolute(n, self.here)
                if src is None:
                    continue
                for a in n.names:
                    full = f"{src}.{a.name}"
                    if _is_kgkit_module(full):
                        env[a.asname or a.name] = full
                    elif self.on_from and _is_kgkit_module(src):
                        self.on_from(src, a.name, n, self.top)
        return env

    @staticmethod
    def _own(node):
        """Nodes of this scope, not of the functions and classes nested in it."""
        todo = list(ast.iter_child_nodes(node))
        while todo:
            n = todo.pop()
            yield n
            if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                todo.extend(ast.iter_child_nodes(n))

    def run(self, tree: ast.Module):
        self._scope(tree, {})

    def _scope(self, node, outer: dict[str, str]):
        own = list(self._own(node))
        env = {**outer, **self._imports(own)}
        for n in own:
            if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Load) and isinstance(n.value, ast.Name):
                mod = env.get(n.value.id)
                if mod and self.on_attr:
                    self.on_attr(mod, n.attr, n, self.top)
            elif isinstance(n, ast.Call) and self.on_call:
                self.on_call(n, env, self.top)
        for n in own:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                was = self.top
                if self.top is None and not isinstance(n, ast.Lambda):
                    self.top = n.name
                self._scope(n, env)
                self.top = was


def _load(name: str):
    if name.endswith("__main__"):  # importing it runs the command line
        return None
    try:
        return importlib.import_module(name)
    except Exception:  # noqa: BLE001 - an optional dependency missing here: its names are not checked
        return None


# ======================================================================= 3. every name read from a kgkit module exists
def test_every_name_read_from_a_kgkit_module_exists():
    """`G.local_gpus`, `cli._final_pick`, `from .gpu import run_kaggle`: in kgkit, the hooks, the templates and the
    tests. Splitting a module behind a re-export layer must keep every one of these names on it."""
    missing: dict[str, set[str]] = {}

    def check(mod, attr, node, top, file):
        m = _load(mod)
        if m is not None and not hasattr(m, attr) and not _is_kgkit_module(f"{mod}.{attr}"):
            missing.setdefault(f"{mod}.{attr}", set()).add(f"{file.relative_to(REPO).as_posix()}:{node.lineno}")

    for f in _py_files(KGKIT, HOOKS, PLUGIN / "templates", TESTS):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        _Scopes(_module_of(f),
                on_attr=lambda mod, attr, node, top, f=f: check(mod, attr, node, top, f),
                on_from=lambda mod, attr, node, top, f=f: check(mod, attr, node, top, f)).run(tree)
    assert not missing, "\n".join(f"{k}: read at {', '.join(sorted(v))}" for k, v in sorted(missing.items()))


# ================================================================ 4. every monkeypatch reaches the code that reads it
def _code_objects(code: types.CodeType):
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            yield c
            yield from _code_objects(c)


_GLOBAL_READS = {"LOAD_GLOBAL", "LOAD_NAME"}


def _global_reads(path: Path) -> set[str]:
    """Names a module's functions (and class bodies) read from its globals when they run: what a patch of
    ``module.name`` changes. The module body itself is left out: it ran at import, before any patch."""
    code = compile(path.read_text(encoding="utf-8"), str(path), "exec")
    return {ins.argval for c in _code_objects(code) for ins in dis.get_instructions(c) if ins.opname in _GLOBAL_READS}


def _bindings():
    """For each kgkit module, the names its functions read as globals; the import links between names
    (``from .gpu import run_kaggle as rk`` in cli links (kgkit.cli, rk) and (kgkit.gpu, run_kaggle): the same object
    under two names, and a patch of one does not change the other); and the names each module imported."""
    reads: dict[str, set[str]] = {}
    links: dict[tuple[str, str], set[tuple[str, str]]] = {}
    imported: set[tuple[str, str]] = set()
    for f in _py_files(KGKIT):
        here = _module_of(f)
        reads[here] = _global_reads(f)
        for n in ast.parse(f.read_text(encoding="utf-8")).body:
            if not isinstance(n, ast.ImportFrom):
                continue
            src = _absolute(n, here)
            if src is None or not _is_kgkit_module(src):
                continue
            for a in n.names:
                if a.name == "*" or _is_kgkit_module(f"{src}.{a.name}"):
                    continue
                x, y = (here, a.asname or a.name), (src, a.name)
                links.setdefault(x, set()).add(y)
                links.setdefault(y, set()).add(x)
                imported.add(x)
    return reads, links, imported


def _patches() -> list[tuple[str, str, str, str, int]]:
    """(test file, enclosing top-level function, module, name, line) for every monkeypatch.setattr of a kgkit
    module's attribute: ``monkeypatch.setattr(G, "x", ...)`` and ``monkeypatch.setattr("kgkit.gpu.x", ...)``."""
    found = []
    for f in _py_files(TESTS):
        rel = f.relative_to(REPO).as_posix()

        def on_call(n, env, top, rel=rel):
            fn = n.func
            if not (isinstance(fn, ast.Attribute) and fn.attr == "setattr" and n.args):
                return
            first = n.args[0]
            if isinstance(first, ast.Name) and first.id in env and len(n.args) >= 2 \
                    and isinstance(n.args[1], ast.Constant) and isinstance(n.args[1].value, str):
                found.append((rel, top or "<module>", env[first.id], n.args[1].value, n.lineno))
            elif isinstance(first, ast.Constant) and isinstance(first.value, str) and first.value.startswith("kgkit."):
                mod, _, name = first.value.rpartition(".")
                if _is_kgkit_module(mod):
                    found.append((rel, top or "<module>", mod, name, n.lineno))

        _Scopes(None, on_call=on_call).run(ast.parse(f.read_text(encoding="utf-8")))
    return found


def test_the_patch_finder_sees_the_suites_patches():
    """The finder below is only a net if it finds the patches: the suite has over a hundred on gpu alone."""
    on_gpu = [p for p in _patches() if p[2] == "kgkit.gpu"]
    assert len(on_gpu) > 50, len(on_gpu)


def test_every_monkeypatch_on_a_re_export_reaches_the_code_that_calls_it():
    """`monkeypatch.setattr(G, "local_gpus", fake)` changes only the name `local_gpus` in kgkit.gpu. If the function
    moved to kgkit.gpu_machine and gpu.py only re-exports it, gpu_machine's own callers still call the real one and
    the test silently stops testing what it says. So a patch of a name the module imported and does not call itself
    must also patch every module that holds the same object and calls it (or patch those instead).

    Patching a name where it is called (`monkeypatch.setattr(datasets, "run_kaggle", ...)` when datasets imported
    it and calls it) is the usual way and passes; so does patching the module that defines the name."""
    reads, links, imported = _bindings()
    patches = _patches()
    patched_by: dict[tuple[str, str], set[tuple[str, str]]] = {}
    for rel, top, mod, name, _ in patches:
        patched_by.setdefault((rel, top), set()).add((mod, name))
    misses = set()
    for rel, top, mod, name, line in patches:
        if (mod, name) not in imported or name in reads.get(mod, set()):
            continue  # defined there, or called there: the patch reaches the callers it is about
        seen, todo = set(), [(mod, name)]
        while todo:
            node = todo.pop()
            if node not in seen:
                seen.add(node)
                todo.extend(links.get(node, ()))
        same_test = patched_by[(rel, top)]
        for other_mod, other_name in sorted(seen - same_test):
            if other_name in reads.get(other_mod, set()):
                misses.add(f"{rel}:{line} patches {mod}.{name}, but {other_mod} calls its own `{other_name}` "
                           f"(the same object, imported): patch {other_mod}.{other_name} too, or instead")
    assert not misses, "\n".join(sorted(misses))
