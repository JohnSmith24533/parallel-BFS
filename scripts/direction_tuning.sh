#!/usr/bin/env bash
# T3b: sensitivity of V4 to its two switching thresholds.
EXP=T3b; source "$(dirname "$0")/common.sh"
for alpha in 1 4 15 64 1e18; do
    for beta in 4 18 64; do
        bench "T3b/a$alpha/b$beta" 40 direction --scale 22 --alpha $alpha --beta $beta
    done
done
bench T3b/a0/b18 40 direction --scale 22 --alpha 0
