#!/bin/sh
set -eu
cd "$(dirname "$0")"
P="${PYTHON:-python3}"
"$P" replay.py
"$P" check_inputs.py
for study in dng02_trial8 dng02_trial8_followup; do
  (cd "$study" && "$P" -m pytest -q tests.py ../dng02_trial7_study/continuation/test_hard.py)
done
