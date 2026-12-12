#!/usr/bin/env bash
# Correctness gate: run before any benchmark. Covers every algorithm in ALGORITHMS.
# usage: scripts/verify.sh [thread counts...]     (default: 1 2 4 8)
set -uo pipefail
cd "$(dirname "$0")/.."
threads=("$@"); [ $# -eq 0 ] && threads=(1 2 4 8)
fail=0
./test_validation || fail=1
for t in "${threads[@]}"; do
    echo "[golden, OMP_NUM_THREADS=$t]"
    while read -r kind scale nroots; do
        OMP_NUM_THREADS=$t ./bfs --graph "$kind" --scale "$scale" --nroots "$nroots" \
            --algo all --golden golden/golden.tsv || fail=1
    done < golden/cases.txt
done
[ $fail -eq 0 ] && echo "VERIFY PASSED" || echo "VERIFY FAILED"
exit $fail
