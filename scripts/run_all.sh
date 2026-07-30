#!/usr/bin/env bash
# Run every experiment in dependency order.
#
# Order matters: experiments 4, 5 and 6 evaluate the model experiment 3(a)
# trains, so they cannot run before it. Experiment 1 must run before 2 for the
# comparison to have something to subtract.
#
# Safe to re-run. Each experiment overwrites its own directory under results/
# and the shared caches under results/cache/ are reused.
#
# Usage:
#   scripts/run_all.sh                # everything
#   scripts/run_all.sh exp3a_color    # one config, by name

set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=.venv/bin/python

ALL=(
  exp1_naive_random       # the literature's protocol: random split
  exp2_grouped            # the same run with duplicate groups kept whole
  exp2_dedup_audit        # duplicate counts, leakage, leaf-map agreement
  exp3a_color             # ablation upper bound
  exp3b_segmented         # leaf only
  exp3c1_background_only  # background + silhouette
  exp3c2_background_patch # background texture, no silhouette
  exp4_crossdomain        # zero-shot on PlantDoc, plus calibration
  exp5_fieldcurve         # how much field labelling recovers it
  exp6_gradcam            # where the model looks
)

CONFIGS=("${@:-${ALL[@]}}")
[ $# -gt 0 ] && CONFIGS=("$@")

echo "warming shared caches (index, hashes, embeddings, groups)"
"$PYTHON" -u scripts/warmup.py

for name in "${CONFIGS[@]}"; do
  echo
  echo "=============================================================="
  echo "  $name  ($(date '+%H:%M:%S'))"
  echo "=============================================================="
  "$PYTHON" -u -m src.run --config "configs/${name}.yaml"
done

echo
echo "all runs finished; verifying no grouped split leaked"
"$PYTHON" -m pytest tests/test_leakage.py -q
