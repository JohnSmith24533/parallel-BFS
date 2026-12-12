#!/usr/bin/env bash
# T8: one V100, size scaling and topology. `seconds` is device time, `wall_seconds`
# adds the copy of parent[] back to the host.
EXP=T8; source "$(dirname "$0")/common.sh"
BIN=bfs_cuda
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader
for a in cuda cuda-td; do
    for s in 16 18 20 22 24; do bench T8 40 $a --scale $s; done
    for g in er grid star; do bench T8 40 $a --graph $g --scale 22; done
done
for a in cuda cuda-td; do
    OMP_NUM_THREADS=40 "$RUN_DIR/bfs_cuda" --tag T8 --algo $a --scale 22 --nroots 8 --levels "$RUN_DIR/T8.levels.csv" > /dev/null
done
