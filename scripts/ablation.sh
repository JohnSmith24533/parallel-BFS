#!/usr/bin/env bash
# T3: one change at a time, V0 -> V4, at 1 and 40 threads.
# (Scale 24 with 1 thread is taken from T1, which measures the same points.)
EXP=T3; source "$(dirname "$0")/common.sh"
bench T3 1 serial --scale 22
bench T3 1 serial --scale 24
for a in $ALL_PARALLEL; do
    bench T3 1 $a --scale 22
    bench T3 40 $a --scale 22
    bench T3 40 $a --scale 24
    levels T3 40 $a --scale 22
done
bench T3/no-bottom-up 40 direction --scale 22 --alpha 0
bench T3/no-bottom-up 40 direction --scale 24 --alpha 0
levels T3 1 serial --scale 22
