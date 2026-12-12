#!/usr/bin/env bash
# T7: art1 + art2 over InfiniBand. Strong scaling at scale 24, weak scaling 24 -> 25.
# RUN_DIR is local to art1, so the binary is started from a copy in $HOME (NFS).
EXP=T7; source "$(dirname "$0")/common.sh"
MPI_BIN=$HOME/pbfs-runs/$(basename "$RUN_DIR")/bfs_mpi
mkdir -p "$(dirname "$MPI_BIN")"; cp "$RUN_DIR/bfs_mpi" "$MPI_BIN"
source "$(dirname "$0")/mpi_bench.sh"
for alpha in 15 0; do
    for c in "2 20" "4 10"; do
        mpi_bench T7 1 $c --scale 24 --alpha $alpha
        mpi_bench T7 2 $c --scale 24 --alpha $alpha
        mpi_bench T7 2 $c --scale 25 --alpha $alpha
    done
done
