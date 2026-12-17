"""SessionEnd: a session that ends while it drives a /kg-grind releases it (#186).

Without this a grind stays owned by a session that is gone: the next one is refused for 30 minutes unless it asks
for `--takeover`, and that time counts as the grind's. Released (`kgkit grind yield`), the grind stays in progress
and `/kg-grind resume` continues it from any session at once. A grind driven by another session is left alone.

Standard library only; never fails closed.
"""

from __future__ import annotations

import sys

import _common as C


def main() -> None:
    payload = C.read_input()
    session = str(payload.get("session_id") or "")
    if payload.get("hook_event_name") != "SessionEnd" or not session:
        return
    root = C.workspace(payload)
    if root is None:
        return
    from kgkit import grind as GR

    GR.yield_(root, session)


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001  - a hook never blocks on its own error
        pass
    sys.exit(0)
