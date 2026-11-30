#!/usr/bin/env bash
set -euo pipefail
bash "$(dirname "$0")/../_fixtures/make_workspace.sh" --missing-col
