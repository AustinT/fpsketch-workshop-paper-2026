#!/usr/bin/env bash
# Runs every experiment, then makes every figure. Resumable: run_main.py skips
# jobs whose CSV exists (delete results/main/ to start over).
#
# Timing happens in run_main.py's phase 1 and in run_scaling.py: close other
# programs and keep the laptop plugged in while those run.
#
#   SEEDS=10 DS_SEEDS=3 JOBS=3 ./run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
SEEDS=${SEEDS:-10}          # accuracy seeds (protocol: 10)
DS_SEEDS=${DS_SEEDS:-3}     # downstream / retrieval seeds (protocol: 3)
OFFSET_SEEDS=${OFFSET_SEEDS:-100}
THEORY_SEEDS=${THEORY_SEEDS:-200}
JOBS=${JOBS:-3}             # parallel processes (each needs ~2-3 GB for the giant fp; 3 suits a 16 GB Mac)
mkdir -p logs
step() { echo "=== $* ($(date +%H:%M:%S))"; local name=$1; shift; { time uv run python "$@"; } 2>&1 | tee "logs/$name.log"; }

step dataset    run_dataset.py
step main       run_main.py all --seeds "$SEEDS" --jobs "$JOBS"
step scaling    run_scaling.py
step offset     run_offset.py --seeds "$OFFSET_SEEDS" --minhash-seeds $((OFFSET_SEEDS * 3 / 10)) --jobs "$JOBS"
step theory     run_theory.py --seeds "$THEORY_SEEDS" --jobs "$JOBS"
step retrieval  run_retrieval.py --seeds "$DS_SEEDS"
step downstream run_downstream.py --seeds "$DS_SEEDS" --jobs "$JOBS"
step sb_example run_sb_example.py
step figures    make_figures.py
step numbers    make_numbers.py
