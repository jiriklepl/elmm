#!/usr/bin/env bash
# Checks out the pinned sources of cluster/sources.lock into CACHE/src/<name>.
# Run it where the network works (the head node); workers then build offline.
# Usage: fetch-sources.sh CACHE_DIR
set -euo pipefail
cache="${1:?usage: fetch-sources.sh CACHE_DIR}"
lock="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/sources.lock"
mkdir -p "$cache/src"

while read -r name url commit; do
    [[ -z "$name" || "$name" == \#* ]] && continue
    dir="$cache/src/$name"
    if [[ ! -d "$dir/.git" ]]; then
        echo "clone  $name"
        git clone -q --no-checkout "$url" "$dir"
    fi
    if ! git -C "$dir" cat-file -e "$commit^{commit}" 2>/dev/null; then
        echo "fetch  $name"
        git -C "$dir" fetch -q origin
    fi
    # unconditional: a fresh --no-checkout clone may already point at the commit
    git -C "$dir" -c advice.detachedHead=false checkout -q -f --detach "$commit"
    echo "ok     $name @ ${commit:0:12}"
done < "$lock"
