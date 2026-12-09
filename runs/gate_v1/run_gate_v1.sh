#!/bin/bash
# Anchor gate v1 comparison: core + learner (ClosedLoop), 1.5M processed tokens, seed 1, same settings as e2e_1p5M.
# 10 runs, 5 at a time, 1 OpenMP thread each (the box is shared; tok/s is comparable only within this folder).
# Usage: runs/gate_v1/run_gate_v1.sh [path/to/elmd_train]
cd "$(dirname "$0")/../.."
BIN=${1:-./build/elmd_train}
OUT=runs/gate_v1
COMMON="--model core_learner --budget 1500000 --evals 10 --threads 1 --seed 1 --out $OUT"
cat > $OUT/jobs.txt <<JOBS
--gate old
--gate learned --write_cost 0.01
--gate budget --K 4
--gate surprise --M 4
--gate hybrid --K 4 --M 4 --write_cost 0.01
--gate hybrid --K 2 --M 4 --write_cost 0.01
--gate hybrid --K 8 --M 4 --write_cost 0.01
--gate hybrid --K 2 --M 4 --write_cost 0.05
--gate hybrid --K 4 --M 4 --write_cost 0.05
--gate hybrid --K 8 --M 4 --write_cost 0.05
JOBS
echo "start $(date '+%F %T %Z') load: $(cut -d' ' -f1-3 /proc/loadavg)"
cat $OUT/jobs.txt | xargs -P 5 -I{} bash -c 'n=$(echo "{}" | tr -d " -" ); s=$(date +%s); '"$BIN $COMMON"' {} 2> '"$OUT"'/log_$n.txt; echo "done {} exit $? wall $(( $(date +%s) - s ))s $(date "+%T %Z")"'
echo "end $(date '+%F %T %Z')"
