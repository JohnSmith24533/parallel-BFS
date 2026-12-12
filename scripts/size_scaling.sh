#!/usr/bin/env bash
# T2: fixed 40 threads, growing graph.
EXP=T2; source "$(dirname "$0")/common.sh"
for s in 16 18 20 22 24; do
    bench T2 1 serial --scale $s
    for a in $ALL_PARALLEL; do bench T2 40 $a --scale $s; done
done
