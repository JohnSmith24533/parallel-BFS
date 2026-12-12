#!/usr/bin/env bash
# T1: fixed graph, growing thread count. 20 -> 40 crosses the socket, 80 uses SMT.
# usage: strong_scaling.sh SCALE
EXP=T1_s$1; source "$(dirname "$0")/common.sh"
bench T1 1 serial --scale "$1"
for a in $ALL_PARALLEL; do
    for t in 1 2 4 8 16 20 40 80; do bench T1 $t $a --scale "$1"; done
done
