#!/usr/bin/env bash
# Seeds the run's workspace with the `levers` scenario (see ../_fixtures/scenarios.py).
set -euo pipefail
bash "$(dirname "$0")/../_fixtures/make_workspace.sh" --scenario levers
