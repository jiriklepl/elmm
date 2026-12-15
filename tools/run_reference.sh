#!/bin/bash
# Runs the Fortran reference ELMM on an example case for a fixed number of steps.
# Usage: run_reference.sh <elmm-binary> <case-dir> <run-dir> <steps> [omp-threads]
# The run directory must not exist or be empty. With OMP threads = 1 the random
# initial conditions are reproducible by elmm-gpu --rng-threads 1 (the default).
set -e
BIN=$(realpath "$1"); CASE=$2; RUN=$3; STEPS=$4; THREADS=${5:-1}  # BIN runs from inside RUN
# the case with max_number_of_time_steps set (refuses a used run directory)
python3 "$(dirname "$0")/make_case.py" "$CASE" "$RUN" --steps "$STEPS"
mkdir -p "$RUN/output"
cd "$RUN"
OMP_NUM_THREADS=$THREADS "$BIN" > log.txt 2>&1
tail -3 log.txt
