#!/bin/bash
# Runs the Fortran reference ELMM on an example case for a fixed number of steps.
# Usage: run_reference.sh <elmm-binary> <case-dir> <run-dir> <steps> [omp-threads]
# With OMP threads = 1 the random initial conditions are reproducible by
# elmm-gpu --rng-threads 1 (the default).
set -e
BIN=$(realpath "$1"); CASE=$2; RUN=$3; STEPS=$4; THREADS=${5:-1}  # BIN runs from inside RUN
mkdir -p "$RUN/output"
cp "$CASE"/*.conf "$RUN"/
[ -d "$CASE/input" ] && cp -r "$CASE/input" "$RUN"/  # obstacle geometry etc.
# replace or add max_number_of_time_steps in time_stepping.conf
sed -i '/max_number_of_time_steps/d' "$RUN/time_stepping.conf"
sed -i "0,/time_stepping(/s//time_stepping(\n  max_number_of_time_steps = $STEPS,/" "$RUN/time_stepping.conf"
cd "$RUN"
OMP_NUM_THREADS=$THREADS "$BIN" > log.txt 2>&1
tail -3 log.txt
