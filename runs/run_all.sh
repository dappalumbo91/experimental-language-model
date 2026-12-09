#!/bin/bash
# Tiny end-to-end CPU runs: same data, tokenizer, budget (1.5M processed tokens incl. practice replay), schedule.
# Usage: runs/run_all.sh [path/to/elmd_train]   (run from anywhere; needs data/TinyStories-valid.txt, see scripts/)
cd "$(dirname "$0")/.."
BIN=${1:-./build/elmd_train}
OUT=runs/e2e_1p5M
mkdir -p $OUT
for m in core core_learner transformer gru; do
  echo "== $m start $(date '+%F %T %Z')"
  $BIN --model $m --budget 1500000 --evals 10 --out $OUT --threads 8 2> $OUT/$m.log
  echo "== $m end $(date '+%F %T %Z') exit $?"
done
