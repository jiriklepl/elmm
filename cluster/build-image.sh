#!/usr/bin/env bash
# Builds the toolchain image. Run it on an allocated worker, e.g.
#   srun -p gpu-short -A kdss -c 8 --mem 16G -t 1:00:00 cluster/build-image.sh
# Fakeroot builds need the administrators to add you to /etc/subuid and /etc/subgid.
# Usage: build-image.sh [OUTPUT.sif]   (default: REPO/elmm-compare.sif)
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out="${1:-$repo/elmm-compare.sif}"
if ! command -v apptainer > /dev/null && type module > /dev/null 2>&1; then
    module load apptainer
fi
[[ ! -e "$out" ]] || { echo "refusing to overwrite $out" >&2; exit 2; }
apptainer build --fakeroot "$out" "$repo/cluster/Apptainer.def"
