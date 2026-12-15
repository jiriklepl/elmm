#!/usr/bin/env bash
# Submits a Fortran ELMM vs. elmm-gpu comparison to one Slurm GPU node.
#
#   cluster/run_on_node.sh [options] NODE
#
# Example (option names follow the fortran-abomination launcher):
#   cluster/run_on_node.sh -p gpu-short -A kdss --steps 300 --case channel --precision dp \
#       --mem 0 --time 2:00:00 --fast-fp --grid 256x256x64 bw01
#
# On the submitting host it fills the source cache (needs git and network),
# writes OUTPUT/job.sbatch and submits it. On the worker, cluster/job.sh builds
# both codes (cached in the source cache directory), runs them and writes
# OUTPUT/report.json and OUTPUT/summary.txt.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
    cat <<'EOF'
Usage: run_on_node.sh [options] NODE

Comparison:
  --case NAME             case from cases/: channel (default), cbl, diplos or horseshoe
  --config DIR            use an ELMM case directory instead (e.g. tests/cases/inlet_walls)
  --precision sp|dp       floating-point precision of both builds (default: sp)
  --grid NXxNYxNZ         override the cell counts (domain size is kept)
  --steps N               cap the number of time steps
  --threads N|all         OpenMP threads of the Fortran run (default: all = one per
                          allocated core); also selects the shared random initial field
  --repeats N             timing repetitions of both runs (default: 1)
  --fast-fp               Fortran: built as ELMM's own release build (src/make_release);
                          GPU: --use_fast_math
Slurm:
  -p, --partition NAME    (presets: bw01 -> ffa-gpulab, hopper01 -> gpu-ffa-gpulab)
  -A, --account NAME
  -c, --cpus N|all        cpus-per-task (default: all = every CPU of the node, so that
                          the Fortran baseline has the whole machine)
  --mem SIZE              memory (default: 32G; 0 = whole node)
  -t, --time HH:MM:SS     time limit (default: 01:00:00)
  --gpus N                (default: 1)
Environment:
  --runtime auto|apptainer|native   (default: auto = apptainer if the image exists)
  --sif FILE              image (default: $SIF_FILE or REPO/elmm-compare.sif)
  --cache DIR             sources and builds, visible from workers (default: $CACHE_ROOT or REPO/.cache)
  -o, --output-dir DIR    (default: REPO/results/NODE-TIMESTAMP-PRECISION...)
Submission:
  --no-wait               do not wait for the job to finish
  --interactive           run through srun instead of sbatch
  --dry-run               only write and print the job script
EOF
}
fail() { echo "ERROR: $*" >&2; exit 2; }

node="" partition="" account="" cpus=all mem=32G time_limit=01:00:00 gpus=1
precision=sp grid="" steps="" threads="" repeats=1 fast=0 case_name=channel config=""
runtime=auto sif="${SIF_FILE:-$repo/elmm-compare.sif}" cache="${CACHE_ROOT:-$repo/.cache}" output=""
wait_job=1 interactive=0 dry_run=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --case) case_name="$2"; shift 2 ;;
        --config) config="$2"; shift 2 ;;
        --precision) precision="$2"; shift 2 ;;
        --grid) grid="$2"; shift 2 ;;
        --steps) steps="$2"; shift 2 ;;
        --threads) threads="$2"; shift 2 ;;
        --repeats) repeats="$2"; shift 2 ;;
        --fast-fp) fast=1; shift ;;
        -p|--partition) partition="$2"; shift 2 ;;
        -A|--account) account="$2"; shift 2 ;;
        -c|--cpus) cpus="$2"; shift 2 ;;
        --mem) mem="$2"; shift 2 ;;
        -t|--time) time_limit="$2"; shift 2 ;;
        --gpus) gpus="$2"; shift 2 ;;
        --runtime) runtime="$2"; shift 2 ;;
        --sif) sif="$2"; shift 2 ;;
        --cache) cache="$2"; shift 2 ;;
        -o|--output|--output-dir) output="$2"; shift 2 ;;
        --no-wait) wait_job=0; shift ;;
        --interactive) interactive=1; shift ;;
        --dry-run) dry_run=1; shift ;;
        -*) fail "unknown option $1 (see --help)" ;;
        *) [[ -z "$node" ]] || fail "only one node can be given"; node="$1"; shift ;;
    esac
done
[[ -n "$node" ]] || { usage; fail "a node is required"; }
[[ "$precision" == sp || "$precision" == dp ]] || fail "--precision must be sp or dp"
[[ "$runtime" == auto || "$runtime" == apptainer || "$runtime" == native ]] || fail "bad --runtime"
[[ -z "$grid" || "$grid" =~ ^[0-9]+[x,][0-9]+[x,][0-9]+$ ]] || fail "--grid must look like 256x256x64"

# CPUs and physical cores of the node, as Slurm counts them ("CPUS CORES", empty if unknown).
node_size() {
    local c x y
    read -r c x y _ < <(sinfo -h -N -n "$1" -o '%c %X %Y %Z' 2> /dev/null) || true
    [[ "$c" =~ ^[0-9]+$ && "$x" =~ ^[0-9]+$ && "$y" =~ ^[0-9]+$ ]] || return 0
    # Slurm's CPUs are hardware threads where it counts more of them than there are cores.
    if (( c > x * y )); then echo "$c $((x * y))"; else echo "$c $c"; fi
}
if [[ "$cpus" == all || "${threads:-all}" == all ]]; then
    read -r node_cpus node_cores < <(node_size "$node") || true
    if [[ "$cpus" == all ]]; then
        [[ -n "${node_cpus:-}" ]] || fail "cannot ask sinfo for the CPUs of $node; give -c N"
        cpus="$node_cpus"
    fi
    if [[ "${threads:-all}" == all ]]; then
        # one thread per core: all of the node's when the whole node is requested
        if [[ -n "${node_cpus:-}" && "$cpus" == "$node_cpus" ]]; then threads="$node_cores"; else threads="$cpus"; fi
    fi
fi
[[ "$cpus" =~ ^[1-9][0-9]*$ && "$threads" =~ ^[1-9][0-9]*$ ]] || fail "--cpus and --threads must be positive integers or 'all'"
(( threads <= cpus )) || fail "--threads ($threads) exceeds --cpus ($cpus)"
if [[ -z "$partition" ]]; then
    case "$node" in
        bw01) partition=ffa-gpulab ;;
        hopper01) partition=gpu-ffa-gpulab ;;
        *) fail "--partition is required for node $node" ;;
    esac
fi

if [[ -z "$output" ]]; then
    output="$repo/results/$node-$(date -u +%Y%m%dT%H%M%SZ)-$precision${grid:+-$grid}${steps:+-s$steps}$( ((fast)) && echo -fast || true)"
fi
for f in case fortran gpu report.json summary.txt; do  # job.sh refuses them as well, but only once queued
    [[ ! -e "$output/$f" ]] || fail "$output/$f exists from an earlier run; give a new --output-dir"
done
mkdir -p "$output" "$cache"
output="$(cd "$output" && pwd)"
cache="$(cd "$cache" && pwd)"
sif="$(realpath -m "$sif")"
case "$repo$cache$output" in *:*|*,*) fail "paths must not contain ':' or ',' (Apptainer bind syntax)" ;; esac

job_args=(--cache "$cache" --out "$output" --precision "$precision" --threads "$threads" --repeats "$repeats")
binds="$repo,$cache,$output"  # what the image sees
if [[ -n "$config" ]]; then
    config="$(cd "$config" && pwd)"
    case "$config" in *:*|*,*) fail "--config must not contain ':' or ',' (Apptainer bind syntax)" ;; esac
    case "$config/" in "$repo"/*|"$cache"/*|"$output"/*) ;; *) binds="$binds,$config" ;; esac
    job_args+=(--config "$config")
else
    job_args+=(--case "$case_name")
fi
[[ -n "$grid" ]] && job_args+=(--grid "$grid")
[[ -n "$steps" ]] && job_args+=(--steps "$steps")
((fast)) && job_args+=(--fast-fp)

script="$output/job.sbatch"
{
    echo '#!/usr/bin/env bash'
    echo "#SBATCH --job-name=elmm-compare-$node"
    echo "#SBATCH --nodelist=$node"
    echo "#SBATCH --partition=$partition"
    [[ -n "$account" ]] && echo "#SBATCH --account=$account"
    echo "#SBATCH --gpus=$gpus"
    echo "#SBATCH --cpus-per-task=$cpus"
    echo "#SBATCH --mem=$mem"
    echo "#SBATCH --time=$time_limit"
    echo "#SBATCH --output=$output/slurm-%j.out"
    echo 'set -euo pipefail'
    printf 'repo=%q\ncache=%q\noutput=%q\nsif=%q\nruntime=%q\nbinds=%q\n' "$repo" "$cache" "$output" "$sif" "$runtime" "$binds"
    printf 'job_args=('; printf ' %q' "${job_args[@]}"; printf ' )\n'
    cat <<'EOF'
job_args+=(--jobs "${SLURM_CPUS_PER_TASK:-$(nproc)}")
# environment modules (missing ones are fine when the tools are inherited)
if ! type module > /dev/null 2>&1 && [[ -f /etc/profile.d/modules.sh ]]; then
    source /etc/profile.d/modules.sh || true
fi
if type module > /dev/null 2>&1; then
    module load apptainer > /dev/null 2>&1 || true
fi
if [[ "$runtime" == auto ]]; then
    if [[ -f "$sif" ]] && command -v apptainer > /dev/null; then runtime=apptainer; else runtime=native; fi
fi
echo "runtime: $runtime"
if [[ "$runtime" == apptainer ]]; then
    # --cleanenv: sbatch exports the submitting shell's environment (modules,
    # LD_LIBRARY_PATH, CC/FC), which must not leak into the image's toolchain.
    env_args=(--cleanenv)
    [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]] && env_args+=(--env "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES")
    [[ -n "${SLURMD_NODENAME:-}" ]] && env_args+=(--env "SLURMD_NODENAME=$SLURMD_NODENAME")
    exec apptainer exec --nv "${env_args[@]}" --bind "$binds" "$sif" \
        bash "$repo/cluster/job.sh" "${job_args[@]}"
fi
if type module > /dev/null 2>&1; then
    module load cuda > /dev/null 2>&1 || true
    module load gcc > /dev/null 2>&1 || true
fi
exec bash "$repo/cluster/job.sh" "${job_args[@]}"
EOF
} > "$script"
chmod +x "$script"

echo "node $node, partition $partition, account ${account:-default}; $cpus CPUs, mem $mem, $gpus GPU(s), $time_limit"
echo "comparison: ${config:-$case_name}, $precision, grid ${grid:-as configured}, steps ${steps:-as configured}," \
     "$threads threads, fast-fp $fast, repeats $repeats"
echo "output: $output   (report.json, summary.txt, slurm-<id>.out)"
if ((dry_run)); then
    cat "$script"
    exit 0
fi

# Workers reach the internet unreliably: fetch the pinned sources here.
"$repo/cluster/fetch-sources.sh" "$cache"

if ((interactive)); then
    srun_args=(--nodelist="$node" --partition="$partition" --gpus="$gpus" --cpus-per-task="$cpus"
               --mem="$mem" --time="$time_limit")
    [[ -n "$account" ]] && srun_args+=(--account="$account")
    exec srun "${srun_args[@]}" bash "$script"
fi
sbatch_args=(--parsable)
((wait_job)) && sbatch_args+=(--wait)
echo "submitting ..."
status=0
sbatch "${sbatch_args[@]}" "$script" || status=$?
if [[ -f "$output/summary.txt" ]]; then
    echo "---- $output/summary.txt"
    cat "$output/summary.txt"
fi
exit "$status"
