#!/usr/bin/env bash
# Seeds the run's workspace with the `audio` scenario (see ../_fixtures/scenarios.py).
set -euo pipefail
bash "$(dirname "$0")/../_fixtures/make_workspace.sh" --scenario audio
