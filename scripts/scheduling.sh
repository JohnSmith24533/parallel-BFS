#!/usr/bin/env bash
# T5: OpenMP schedules for the vertex-centric versions against edge-centric V3.
EXP=T5; source "$(dirname "$0")/common.sh"
for g in kron er grid; do
    for s in static dynamic,1 dynamic,64 dynamic,1024 guided; do
        for a in omp local; do
            bench "T5/${s/,/:}" 40 $a --graph $g --scale 22 --schedule $s
            levels "T5/${s/,/:}" 40 $a --graph $g --scale 22 --schedule $s
        done
    done
    bench T5/edge 40 edge --graph $g --scale 22
    levels T5/edge 40 edge --graph $g --scale 22
done
