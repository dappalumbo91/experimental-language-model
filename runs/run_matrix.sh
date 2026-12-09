#!/usr/bin/env bash
# Long-range matrix: 7 models x N seeds, each trained on the same mix of data sources and given the same evals.
#   usage: runs/run_matrix.sh SEEDS [OUT_DIR] [PARALLEL] [BUDGET]
#     SEEDS     comma list, e.g. 1  or  1,2,3,4,5        (a seed changes init, data order and the recall episodes)
#     OUT_DIR   default runs/bigrun   (results go to OUT_DIR/seed<N>/*.jsonl, logs to OUT_DIR/seed<N>/logs/)
#     PARALLEL  runs at once, 1 OpenMP thread each (default 4)
#     BUDGET    processed tokens per run (default 1500000)
#   env: MODELS="old,hyb_k4_new,..." runs a subset (names below); BIN=path/to/elmd_train; MIX="stories=..,recall=..,books=.."
#        EXTRA="..." extra flags appended to every run (e.g. EXTRA="--evals 4" for a quick check)
# All numbers (mix shares, distances, budget, gate settings) are starting guesses, not tuned values.
set -u
cd "$(dirname "$0")/.."
SEEDS=${1:?usage: runs/run_matrix.sh SEEDS [OUT_DIR] [PARALLEL] [BUDGET]}
OUT=${2:-runs/bigrun}
PAR=${3:-4}
BUDGET=${4:-1500000}
BIN=${BIN:-./build/elmd_train}
MIX=${MIX:-stories=0.7,recall=0.2,books=0.1}
EXTRA=${EXTRA:-}
declare -A CFG=(
  [old]="--model core_learner --gate old"
  [hyb_k4_new]="--model core_learner --gate hybrid --K 4 --M 4 --write_cost 0.01 --signal 1"
  [hyb_k2_new]="--model core_learner --gate hybrid --K 2 --M 4 --write_cost 0.01 --signal 1"
  [hyb_k4_old]="--model core_learner --gate hybrid --K 4 --M 4 --write_cost 0.01 --signal 0"
  [learned_new]="--model core_learner --gate learned --write_cost 0.01 --signal 1"
  [transformer]="--model transformer"
  [gru]="--model gru"
)
ORDER=(old hyb_k4_new hyb_k2_new hyb_k4_old learned_new transformer gru)
MODELS=${MODELS:-$(IFS=,; echo "${ORDER[*]}")}
COMMON="--budget $BUDGET --evals 10 --threads 1 --ext_evals 2 --mix $MIX --books_dir data/pg19 --data data/TinyStories-valid.txt"
[ -x "$BIN" ] || { echo "missing $BIN (build first)" >&2; exit 1; }
[ -f data/TinyStories-valid.txt ] && [ -d data/pg19 ] || { echo "run scripts/get_data.sh first" >&2; exit 1; }
JOBS=$(mktemp)
for seed in ${SEEDS//,/ }; do
  mkdir -p "$OUT/seed$seed/logs"
  for m in ${MODELS//,/ }; do
    [ -n "${CFG[$m]:-}" ] || { echo "unknown model name $m" >&2; exit 1; }
    echo "$m|$seed|${CFG[$m]}" >> "$JOBS"
  done
done
echo "start $(date '+%F %T %Z'); $(wc -l < "$JOBS") runs, $PAR at a time, budget $BUDGET, mix $MIX"
export BIN OUT COMMON EXTRA
run_one() {
  IFS='|' read -r m seed cfg <<< "$1"
  s=$(date +%s)
  "$BIN" $cfg $COMMON $EXTRA --seed "$seed" --out "$OUT/seed$seed" 2> "$OUT/seed$seed/logs/$m.log"
  echo "done $m seed $seed exit $? wall $(( $(date +%s) - s ))s $(date '+%T %Z')"
}
export -f run_one
xargs -a "$JOBS" -P "$PAR" -I{} bash -c 'run_one "$1"' _ {}
rm -f "$JOBS"
echo "end $(date '+%F %T %Z')"
