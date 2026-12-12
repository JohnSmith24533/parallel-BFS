#!/usr/bin/env bash
# T6: the same 40 cores of one node split into ranks x threads.
EXP=T6; source "$(dirname "$0")/common.sh"; source "$(dirname "$0")/mpi_bench.sh"
for s in 22 24; do
    for c in "1 40" "2 20" "4 10" "8 5" "40 1"; do
        mpi_bench T6 1 $c --scale $s
        mpi_bench T6 1 $c --scale $s --alpha 0
    done
done
