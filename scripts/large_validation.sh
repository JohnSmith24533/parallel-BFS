#!/usr/bin/env bash
# T0 (large part): tree validation at the benchmark sizes, beyond the golden set.
EXP=T0; source "$(dirname "$0")/common.sh"
export OMP_NUM_THREADS=40
for g in "kron 22" "kron 24" "er 22" "grid 22" "star 22"; do
    set -- $g
    "$RUN_DIR/bfs" --graph "$1" --scale "$2" --algo all --nroots 8 --validate
done
