#!/usr/bin/env bash
# Regenerate golden/golden.tsv with the independent Python reference.
# The C++ BFS is not involved, except as the generator of the edge list.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
out=$tmp/golden.tsv
echo "# graph scale ef root | reached | depth | unique_edges | depth_hash | source" > "$out"
while read -r kind scale nroots; do
    ./bfs --graph "$kind" --scale "$scale" --nroots "$nroots" --dump "$tmp/g"
    python3 -I tests/golden_ref.py "$kind" "$scale" 16 "$tmp/g" >> "$out"
    echo "golden: $kind scale=$scale" >&2
done < golden/cases.txt
mv "$out" golden/golden.tsv
