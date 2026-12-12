#!/usr/bin/env bash
# T4: same vertex count, different degree distribution and diameter.
EXP=T4; source "$(dirname "$0")/common.sh"
for g in kron er grid star; do
    bench T4 1 serial --graph $g --scale 22
    for a in $ALL_PARALLEL; do
        bench T4 40 $a --graph $g --scale 22
        levels T4 40 $a --graph $g --scale 22
    done
done
