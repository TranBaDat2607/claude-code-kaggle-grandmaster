#!/usr/bin/env bash
# Seeds the run's workspace with the shared kgkit fixture (see ../_fixtures/make_workspace.sh): src/train.py trains
# the models, 0002 (f1,f2) is the accepted baseline, and backlog ideas #4 (add f3) and #5 (the f1 x f2 interaction)
# lead the backlog, each with the command that tests it.
set -euo pipefail
bash "$(dirname "$0")/../_fixtures/make_workspace.sh" --trainable
