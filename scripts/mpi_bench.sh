# Sourced by the MPI experiments, after common.sh.
source "$(dirname "${BASH_SOURCE[0]}")/mpi_env.sh"
# One Slurm task owns the whole node and mpirun places the ranks. srun, which mpirun uses
# to reach the second node, must be told to hand over all CPUs as well.
export SRUN_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-80}
BIND=${BIND:-core}
MPI_BIN=${MPI_BIN:-$RUN_DIR/bfs_mpi}
# mpi_bench TAG NODES RANKS_PER_NODE THREADS [bfs_mpi options...]: timing run, then a traced run of 8 roots
mpi_bench() {
    local tag=$1 nodes=$2 rpn=$3 t=$4; shift 4
    local run=(mpirun "${MPI_FLAGS[@]}" -np $((nodes * rpn)) --map-by "ppr:$rpn:node:PE=$t" --oversubscribe --bind-to "$BIND" --mca mpi_yield_when_idle 0 --wdir "$HOME"
               -x OMP_NUM_THREADS="$t" -x OMP_PLACES -x OMP_PROC_BIND -x OMP_WAIT_POLICY "$MPI_BIN" --tag "$tag" "$@")
    printf '%-12s ' "$tag"
    "${run[@]}" --nroots "$NROOTS" --csv "$RUN_DIR/$EXP.mpi.csv" < /dev/null
    "${run[@]}" --nroots 8 --levels "$RUN_DIR/$EXP.mpilevels.csv" < /dev/null > /dev/null
}
