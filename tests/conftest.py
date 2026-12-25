import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PLUGIN_ROOT = Path(__file__).resolve().parents[1] / "plugins" / "kaggle-grandmaster"
sys.path.insert(0, str(PLUGIN_ROOT))
os.environ.setdefault("KGKIT_OFFLINE", "1")  # no test asks Kaggle (kgkit status / adopt sync)
# never the developer's own Kaggle pane registry (~/.kaggle/kg_accounts.json): a test that needs one writes its own
os.environ["KGKIT_ACCOUNTS_FILE"] = str(Path(__file__).resolve().parent / "no-such-dir" / "kg_accounts.json")
# nor the developer's own Kaggle login: the active username decides whose runs count against the quota, so a test
# that needs one sets KAGGLE_USERNAME (or a kaggle.json under its own KAGGLE_CONFIG_DIR)
os.environ.pop("KAGGLE_USERNAME", None)
os.environ["KAGGLE_CONFIG_DIR"] = str(Path(__file__).resolve().parent / "no-such-dir" / "kaggle-config")


@pytest.fixture
def plugin_root() -> Path:
    return PLUGIN_ROOT


@pytest.fixture
def binary_df():
    rng = np.random.default_rng(0)
    n = 2000
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    cat = rng.choice(list("abcde"), size=n)
    logit = 1.5 * x1 - x2 + (cat == "a") * 1.0
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.DataFrame({
        "id": np.arange(n),
        "x1": x1,
        "x2": x2,
        "cat": cat,
        "grp": rng.integers(0, 300, size=n),
        "target": y,
    })


@pytest.fixture(autouse=True)
def _vault_home(tmp_path_factory, monkeypatch):
    """Sealed vault labels (kgkit.vault) go to a temp folder, never the developer's ~/.kaggle-gm/vault."""
    monkeypatch.setenv("KG_VAULT_HOME", str(tmp_path_factory.mktemp("vault-home")))



# ---------------------------------------------------------------------------- shards (CI runs the suite over N jobs)
DURATIONS = Path(__file__).resolve().parent / "durations.json"  # seconds of the slow tests; the rest count as FAST
FAST = 0.05
SLOW = 0.5  # --save-durations keeps the tests at least this slow


def pytest_addoption(parser):
    parser.addoption("--shard", default=None, metavar="I/N",
                     help="run the I-th of N shards (1-based): the N shards together run every test exactly once, "
                          "and tests/durations.json balances their time")
    # not --store-durations: pytest-split has that one, and pytest starts with only one of the two
    parser.addoption("--save-durations", action="store_true",
                     help="write the times of this run's slow tests into tests/durations.json (run the whole suite)")


def _durations() -> dict:
    try:
        return json.loads(DURATIONS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    spec = config.getoption("--shard")
    if not spec:
        return
    i, n = (int(x) for x in spec.split("/"))
    if not 1 <= i <= n:
        raise pytest.UsageError(f"--shard {spec}: I must be between 1 and N")
    # Longest first, each to the shard with the least time so far: the same split on every machine (and every xdist
    # worker) for the same files. A test missing from durations.json counts as fast, so a stale file only unbalances.
    known = _durations()
    order = sorted(range(len(items)), key=lambda k: (-known.get(items[k].nodeid, FAST), k))
    load, shard = [0.0] * n, [0] * len(items)
    for k in order:
        j = min(range(n), key=lambda s: (load[s], s))
        shard[k] = j
        load[j] += known.get(items[k].nodeid, FAST)
    keep = [it for k, it in enumerate(items) if shard[k] == i - 1]
    drop = [it for k, it in enumerate(items) if shard[k] != i - 1]
    if drop:
        config.hook.pytest_deselected(items=drop)
        items[:] = keep


_times: dict = {}


def pytest_runtest_logreport(report):
    _times[report.nodeid] = _times.get(report.nodeid, 0.0) + report.duration  # setup + call + teardown


def pytest_sessionfinish(session):
    if not session.config.getoption("--save-durations") or hasattr(session.config, "workerinput"):
        return  # under xdist the controller has every worker's reports
    slow = {k: round(v, 1) for k, v in _times.items() if v >= SLOW}
    DURATIONS.write_text(json.dumps(dict(sorted(slow.items())), indent=0) + "\n", encoding="utf-8")
