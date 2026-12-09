#!/bin/bash
# Gate v2 comparison: learned-gate training signal, v1 (in-chunk straight-through) vs v2 (delayed out-of-window credit).
# core + learner (ClosedLoop), 1.5M processed tokens, seed 1, same settings as gate_v1 / e2e_1p5M.
# 8 runs, 4 at a time (each batch holds both signals), 1 OpenMP thread each. Box is shared; tok/s is comparable
# only within this folder.   Usage: runs/gate_v2/run_gate_v2.sh [path/to/elmd_train]
cd "$(dirname "$0")/../.."
BIN=${1:-./build/elmd_train}
OUT=runs/gate_v2
COMMON="--model core_learner --budget 1500000 --evals 10 --threads 1 --seed 1 --out $OUT"
cat > $OUT/jobs.txt <<JOBS
--gate learned --write_cost 0.01 --signal 0
--gate learned --write_cost 0.01 --signal 1
--gate hybrid --K 4 --M 4 --write_cost 0.01 --signal 0
--gate hybrid --K 4 --M 4 --write_cost 0.01 --signal 1
--gate hybrid --K 2 --M 4 --write_cost 0.01 --signal 0
--gate hybrid --K 2 --M 4 --write_cost 0.01 --signal 1
--gate hybrid --K 8 --M 4 --write_cost 0.01 --signal 0
--gate hybrid --K 8 --M 4 --write_cost 0.01 --signal 1
JOBS
echo "start $(date '+%F %T %Z') load: $(cut -d' ' -f1-3 /proc/loadavg)"
cat $OUT/jobs.txt | xargs -P 4 -I{} bash -c 'n=$(echo "{}" | tr -d " -" ); s=$(date +%s); '"$BIN $COMMON"' {} 2> '"$OUT"'/log_$n.txt; echo "done {} exit $? wall $(( $(date +%s) - s ))s $(date "+%T %Z")"'
echo "end $(date '+%F %T %Z')"
