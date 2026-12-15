#!/usr/bin/env bash
# Builds the Fortran ELMM and elmm-gpu (cached between runs) and compares them
# on one case: same configuration, same random initial field, same step cap.
# Runs on the allocated worker, inside the Apptainer image or natively.
#
# Usage: job.sh --cache DIR --out DIR [--case NAME | --config DIR]
#               [--precision sp|dp] [--grid NXxNYxNZ] [--steps N] [--threads N]
#               [--repeats N] [--jobs N] [--fast-fp]
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cache="" out="" case_dir="$repo/cases/channel" precision=sp grid="" steps="" threads="$(nproc)"
repeats=1 jobs="$(nproc)" fast=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --cache) cache="$2"; shift 2 ;;
        --out) out="$2"; shift 2 ;;
        --case) [[ -d "$repo/cases/$2" ]] || { echo "no case '$2' in cases/ (or use --config DIR)" >&2; exit 2; }
                case_dir="$repo/cases/$2"; shift 2 ;;
        --config) case_dir="$2"; shift 2 ;;
        --precision) precision="$2"; shift 2 ;;
        --grid) grid="$2"; shift 2 ;;
        --steps) steps="$2"; shift 2 ;;
        --threads) threads="$2"; shift 2 ;;
        --repeats) repeats="$2"; shift 2 ;;
        --jobs) jobs="$2"; shift 2 ;;
        --fast-fp) fast=1; shift ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
[[ -n "$cache" && -n "$out" ]] || { echo "need --cache and --out" >&2; exit 2; }
[[ "$precision" == sp || "$precision" == dp ]] || { echo "precision must be sp or dp" >&2; exit 2; }
src="$cache/src"
for d in elmm PoisFFT poisson-solver VkFFT cxxopts cgal/CGAL-6.0.1; do
    [[ -d "$src/$d" ]] || { echo "missing $src/$d; run cluster/fetch-sources.sh $cache on a host with network" >&2; exit 2; }
done
for tool in "${FC:-gfortran}" "${CXX:-c++}" nvcc nvidia-smi cmake git flock python3; do
    command -v "$tool" > /dev/null || { echo "missing tool: $tool (use the Apptainer image or load modules)" >&2; exit 2; }
done
python3 -c 'import numpy' 2> /dev/null || { echo "python3 needs NumPy for the comparison" >&2; exit 2; }
# every run starts from a clean case and clean run directories (other files in --out are kept)
for f in case fortran gpu report.json summary.txt; do
    [[ ! -e "$out/$f" ]] || { echo "$out/$f exists from an earlier run; give a new --out directory" >&2; exit 2; }
done
mkdir -p "$out" "$cache/build"
log() { printf '[%(%H:%M:%S)T] %s\n' -1 "$*"; }

variant="$precision$( ((fast)) && echo -fast || true)"
cc="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')"
log "node ${SLURMD_NODENAME:-$(hostname)}, GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) (sm_$cc)"
log "case $case_dir, precision $precision, grid ${grid:-as configured}, steps ${steps:-as configured}," \
    "threads $threads, fast-fp $fast"

# ---- build the Fortran reference (sources are pinned: build once per variant) ----
elmm_rev="$(git -C "$src/elmm" rev-parse --short=12 HEAD)"
script_rev="$(sha1sum "$repo/tools/build_elmm_reference.sh" | cut -c1-8)"
# Builds are specific to the CPU (-march=native) and to the toolchain (container vs. native modules).
env_tag="$( { grep -m1 'model name' /proc/cpuinfo || uname -m; "${FC:-gfortran}" --version | head -1
              "${CXX:-c++}" --version | head -1; nvcc --version | tail -1; } | sha1sum | cut -c1-8)"
fdir="$cache/build/elmm-$elmm_rev-$script_rev-$variant-$env_tag"
(
    flock 9
    if [[ ! -x "$fdir/ELMM" ]]; then
        log "building Fortran ELMM ($variant) in $fdir"
        args=(--elmm "$src/elmm" --poisfft "$src/PoisFFT" --out "$fdir" --precision "$precision" --jobs "$jobs"
              --cgal "$src/cgal/CGAL-6.0.1")
        ((fast)) && args+=(--fast)
        "$repo/tools/build_elmm_reference.sh" "${args[@]}" > "$fdir.log" 2>&1 || { tail -20 "$fdir.log"; exit 1; }
    fi
) 9> "$fdir.lock"

# ---- build elmm-gpu (incremental CMake build per variant and GPU architecture) ----
gdir="$cache/build/gpu-$variant-sm$cc-$env_tag"
double=OFF; [[ "$precision" == dp ]] && double=ON
fast_math=OFF; ((fast)) && fast_math=ON
(
    flock 9
    log "building elmm-gpu ($variant, sm_$cc) in $gdir"
    cmake -S "$repo" -B "$gdir" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$cc" \
        -DELMM_BUILD_TESTS=OFF -DELMM_DOUBLE_PRECISION="$double" \
        -DELMM_FAST_MATH="$fast_math" -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
        -DFETCHCONTENT_SOURCE_DIR_POISSON_SOLVER="$src/poisson-solver" \
        -DFETCHCONTENT_SOURCE_DIR_VKFFT="$src/VkFFT" -DFETCHCONTENT_SOURCE_DIR_CXXOPTS="$src/cxxopts" \
        -DFETCHCONTENT_SOURCE_DIR_CGAL="$src/cgal/CGAL-6.0.1" \
        > "$gdir.configure.log" 2>&1 || { tail -30 "$gdir.configure.log"; exit 1; }
    cmake --build "$gdir" -j "$jobs" --target elmm-gpu > "$gdir.build.log" 2>&1 || { tail -30 "$gdir.build.log"; exit 1; }
) 9> "$gdir.lock"

# ---- case with overrides; both codes read the same configuration ----
case_args=("$case_dir" "$out/case")
[[ -n "$grid" ]] && case_args+=(--grid "$grid")
[[ -n "$steps" ]] && case_args+=(--steps "$steps")
python3 "$repo/tools/make_case.py" "${case_args[@]}"

# ---- runs ----
# ELMM's random initial field depends on its OpenMP thread count; elmm-gpu
# reproduces it with --rng-threads, so both start from the same state.
# ELMM leaves the schedule of its loops to OMP_SCHEDULE; unset means the OpenMP
# runtime's default (dynamic in libgomp), as in a plain run of ELMM.
unset OMP_SCHEDULE
export OMP_NUM_THREADS="$threads" OMP_DYNAMIC=FALSE OMP_PROC_BIND=close OMP_PLACES=cores
ref_logs=() gpu_logs=()
for r in $(seq 1 "$repeats"); do
    rdir="$out/fortran/run$r"
    mkdir -p "$rdir/output"
    cp "$out/case"/*.conf "$rdir/"
    [[ -d "$out/case/input" ]] && cp -r "$out/case/input" "$rdir/"
    log "Fortran run $r/$repeats ($threads threads)"
    timer=(); [[ -x /usr/bin/time ]] && timer=(/usr/bin/time -v)  # process stats in time.txt when available
    (cd "$rdir" && "${timer[@]}" "$fdir/ELMM" > log.txt 2> time.txt) || { tail -5 "$rdir/log.txt"; exit 1; }
    ref_logs+=("$rdir/log.txt")
    grep "Total wall clock time for time steps" "$rdir/log.txt" || true

    gdir_run="$out/gpu/run$r"
    mkdir -p "$gdir_run"
    log "GPU run $r/$repeats"
    "$gdir/src/elmm-gpu" -c "$out/case" -o "$gdir_run/output" --rng-threads "$threads" -q \
        > "$gdir_run/log.txt" 2>&1 || { tail -5 "$gdir_run/log.txt"; exit 1; }
    gpu_logs+=("$gdir_run/log.txt")
    grep "Total wall clock time for time steps" "$gdir_run/log.txt" || true
done

# ---- where the GPU time goes (a separate short run; profiling slows the loop down) ----
log "GPU kernel profile"
profile_steps=$(( ${steps:-400} < 400 ? ${steps:-400} : 400 ))
"$gdir/src/elmm-gpu" -c "$out/case" -o "$out/gpu/profile-output" --rng-threads "$threads" -q --no-output --profile \
    --max-steps "$profile_steps" > "$out/gpu/profile.log" 2>&1 || { tail -5 "$out/gpu/profile.log"; exit 1; }
sed -n '/Kernel profile/,$p' "$out/gpu/profile.log" > "$out/gpu/profile.txt"

# ---- comparison ----
# (built by Python, which quotes the strings, e.g. a case path with quotes in it)
meta="$(python3 -c 'import json, sys
k = ["node", "gpu_arch", "case", "grid", "steps", "threads", "fast_fp", "repeats", "elmm_rev", "elmm_gpu_rev"]
m = dict(zip(k, sys.argv[1:]))
for n in ("threads", "fast_fp", "repeats"):
    m[n] = int(m[n])
print(json.dumps(m))' "${SLURMD_NODENAME:-$(hostname)}" "sm_$cc" "$case_dir" "$grid" "$steps" "$threads" "$fast" \
    "$repeats" "$elmm_rev" "$(git -C "$repo" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)")"
log "comparing outputs of run 1"
status=0
python3 "$repo/tools/compare_runs.py" --ref "$out/fortran/run1/output" --gpu "$out/gpu/run1/output" \
    --ref-logs "${ref_logs[@]}" --gpu-logs "${gpu_logs[@]}" --precision "$precision" \
    --json "$out/report.json" --meta "$meta" | tee "$out/summary.txt" || status=$?
tee -a "$out/summary.txt" < "$out/gpu/profile.txt"
exit "$status"
