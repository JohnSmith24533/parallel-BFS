#!/usr/bin/env bash
# All experiments. Each is submitted as its own exclusive job, so other users' jobs can
# run in between. Binaries and scripts are snapshotted per commit: later edits or
# rebuilds cannot change what a queued job measures.
# usage: [RUN=N] scripts/bench.sh EXPERIMENT...     e.g. scripts/bench.sh T1b T6
# An experiment runs once per results directory. To repeat it, set RUN=2, 3, ...: the
# results go to results/<commit>-rN/, and plot.py combines the directories it is given.
set -euo pipefail
PARALLEL="omp local edge direction"
NROOTS=64

# ---- experiments, executed inside the job ----

# Tree validation at the benchmark sizes, beyond the golden set.
T0() {
    for g in "kron 22" "kron 24" "er 22" "grid 22" "star 22"; do
        set -- $g
        OMP_NUM_THREADS=40 "$RUN_DIR/bfs" --graph "$1" --scale "$2" --algo all --nroots 8 --validate
    done
}
# Strong scaling. 20 -> 40 threads crosses the socket, 80 uses SMT.
strong() {
    bench T1 1 serial --scale "$1"
    for a in $PARALLEL; do
        for t in 1 2 4 8 16 20 40 80; do bench T1 $t $a --scale "$1"; done
    done
}
T1_s22() { strong 22; }
T1_s24() { strong 24; }
# Where the memory is and where the threads are, independently of the thread count.
T1b() {
    local numactl=${NUMACTL:-/opt/numactl/bin/numactl}
    for a in local edge direction; do
        PREFIX="$numactl --membind=0"      bench T1b/20thr-1socket/mem-local      20 $a --scale 22
        PREFIX="$numactl --interleave=0,1" bench T1b/20thr-1socket/mem-interleave 20 $a --scale 22
        PREFIX="$numactl --membind=1"      bench T1b/20thr-1socket/mem-remote     20 $a --scale 22
        OMP_PROC_BIND=spread PREFIX="$numactl --interleave=0,1" \
                                           bench T1b/20thr-2sockets/mem-interleave 20 $a --scale 22
        PREFIX=""                          bench T1b/40thr-2sockets/mem-firsttouch 40 $a --scale 22
        PREFIX="$numactl --interleave=0,1" bench T1b/40thr-2sockets/mem-interleave 40 $a --scale 22
    done
}
# Fixed 40 threads, growing graph.
T2() {
    for s in 16 18 20 22 24; do
        bench T2 1 serial --scale $s
        for a in $PARALLEL; do bench T2 40 $a --scale $s; done
    done
}
# Ablation: one change at a time, V0 -> V4. (Scale 24 with 1 thread is in T1_s24.)
T3() {
    bench T3 1 serial --scale 22
    bench T3 1 serial --scale 24
    for a in $PARALLEL; do
        bench T3 1 $a --scale 22
        bench T3 40 $a --scale 22
        bench T3 40 $a --scale 24
        levels T3 40 $a --scale 22
    done
    bench T3/no-bottom-up 40 direction --scale 22 --alpha 0
    bench T3/no-bottom-up 40 direction --scale 24 --alpha 0
    levels T3 1 serial --scale 22
}
# Sensitivity of V4 to its two switching thresholds.
T3b() {
    for alpha in 1 4 15 64 1e18; do
        for beta in 4 18 64; do
            bench "T3b/a$alpha/b$beta" 40 direction --scale 22 --alpha $alpha --beta $beta
        done
    done
    bench T3b/a0/b18 40 direction --scale 22 --alpha 0
}
# Same vertex count, different degree distribution and diameter.
T4() {
    for g in kron er grid star; do
        bench T4 1 serial --graph $g --scale 22
        for a in $PARALLEL; do
            bench T4 40 $a --graph $g --scale 22
            levels T4 40 $a --graph $g --scale 22
        done
    done
}
# OpenMP schedules for the vertex-centric versions against edge-centric V3.
T5() {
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
}
# The same 40 cores of one node split into ranks x threads.
T6() {
    source "$SCRIPTS/mpi_env.sh"
    for s in 22 24; do
        for c in "1 40" "2 20" "4 10" "8 5" "40 1"; do
            mpi_bench 1 $c --scale $s
            mpi_bench 1 $c --scale $s --alpha 0
        done
    done
}
# art1 + art2 over InfiniBand: strong scaling at scale 24, weak scaling 24 -> 25.
T7() {
    source "$SCRIPTS/mpi_env.sh"
    # RUN_DIR is local to art1, so the binary is started from a copy in $HOME (NFS).
    MPI_BIN=$HOME/pbfs-runs/$(basename "$RUN_DIR")/bfs_mpi
    mkdir -p "$(dirname "$MPI_BIN")"; cp "$RUN_DIR/bfs_mpi" "$MPI_BIN"
    for alpha in 15 0; do
        for c in "2 20" "4 10"; do
            mpi_bench 1 $c --scale 24 --alpha $alpha
            mpi_bench 2 $c --scale 24 --alpha $alpha
            mpi_bench 2 $c --scale 25 --alpha $alpha
        done
    done
}
# One V100, size scaling and topology. `seconds` is device time, `wall_seconds` adds
# the copy of parent[] back to the host.
T8() {
    local BIN=bfs_cuda
    nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader
    for a in cuda cuda-td; do
        for s in 16 18 20 22 24; do bench T8 40 $a --scale $s; done
        for g in er grid star; do bench T8 40 $a --graph $g --scale 22; done
    done
    for a in cuda cuda-td; do levels T8 40 $a --scale 22; done
}

# ---- helpers, used inside the job ----

# bfs THREADS ALGO [options...]. PREFIX may hold a wrapper command such as numactl.
# Up to 20 threads everything, graph included, stays on socket 0; above that the
# graph is built by 40 threads and is therefore spread over both sockets.
bfs() {
    local t=$1 algo=$2 build=20; shift 2
    [ "$t" -gt 20 ] && build=40
    OMP_NUM_THREADS=$build ${PREFIX:-} "$RUN_DIR/${BIN:-bfs}" --threads "$t" --algo "$algo" "$@"
}
# bench TAG THREADS ALGO [options...]: timing run
bench() {
    printf '%-22s ' "$1"
    bfs "$2" "$3" --tag "$1" --nroots $NROOTS --csv "$RUN_DIR/$EXP.benchmark.csv" "${@:4}"
}
# levels TAG THREADS ALGO [options...]: per-level trace of 8 roots, not used for timing results
levels() {
    bfs "$2" "$3" --tag "$1" --nroots 8 --levels "$RUN_DIR/$EXP.levels.csv" "${@:4}" > /dev/null
}
# mpi_bench NODES RANKS_PER_NODE THREADS [options...]: timing run, then a traced run of 8 roots
mpi_bench() {
    local nodes=$1 rpn=$2 t=$3; shift 3
    # One Slurm task owns the whole node and mpirun places the ranks. srun, which mpirun
    # uses to reach the second node, must be told to hand over all CPUs as well.
    export SRUN_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-80}
    local run=(mpirun "${MPI_FLAGS[@]}" -np $((nodes * rpn)) --map-by "ppr:$rpn:node:PE=$t" --oversubscribe
               --bind-to core --mca mpi_yield_when_idle 0 --wdir "$HOME" -x OMP_NUM_THREADS="$t" -x OMP_PLACES
               -x OMP_PROC_BIND -x OMP_WAIT_POLICY "${MPI_BIN:-$RUN_DIR/bfs_mpi}" --tag "$EXP" "$@")
    printf '%-12s ' "$EXP"
    "${run[@]}" --nroots $NROOTS --csv "$RUN_DIR/$EXP.mpi.csv" < /dev/null
    "${run[@]}" --nroots 8 --levels "$RUN_DIR/$EXP.mpilevels.csv" < /dev/null > /dev/null
}

if [ "${1:-}" = --run ]; then  # inside the job started below
    EXP=$2 SCRIPTS=$(dirname "$0")
    export OMP_PLACES=cores OMP_PROC_BIND=close OMP_WAIT_POLICY=active
    echo "cpus=$(nproc --all)/$(taskset -cp $$ | sed "s/.*: //") host=$(hostname) start=$(date '+%F %T') load=$(cut -d' ' -f1-3 /proc/loadavg)"
    trap 'echo "end=$(date "+%F %T") load=$(cut -d" " -f1-3 /proc/loadavg)"' EXIT
    $EXP
    exit
fi

# ---- submission ----

# job NAME MINUTES [sbatch options...]
job() {
    local name=$1 minutes=$2 log=$RUN_DIR/$1.log id; shift 2
    # CSV files are appended to, so a second run here would silently mix with the first.
    if compgen -G "$RUN_DIR/$name.*" > /dev/null; then
        echo "$name already has results in $RUN_DIR: set RUN=N to repeat it" >&2; return 1
    fi
    : > "$log"  # claims the name while the job is still queued
    id=$(sbatch --parsable -J "bfs-$name" -t "$minutes" --exclusive --mem=40G -w art1 -N1 -n1 -c80 "$@" -o "$log" \
        --export=ALL --wrap "bash $RUN_DIR/scripts/bench.sh --run $name") || { rm -f "$log"; return 1; }
    echo "$name job $id"
}
submit() {
    case $1 in
        T0|T1b|T3b)  job $1 20 ;;
        T1_s22)      job $1 30 ;;
        T1_s24)      job $1 150 ;;
        T2|T3|T4|T6) job $1 40 ;;
        T5)          job $1 50 ;;
        T7)          job $1 40 -w art1,art2 -N2 -n2 --ntasks-per-node=1 --mem=28G ;;
        T8)          job $1 30 --gres=gpu:1 ;;
        *)           echo "unknown experiment $1" >&2; return 2 ;;
    esac
}

cd "$(dirname "$0")/.."
[ $# -gt 0 ] || { sed -n 5,7p "$0"; echo "experiments: T0 T1_s22 T1_s24 T1b T2 T3 T3b T4 T5 T6 T7 T8"; exit 2; }
[ -z "$(git status --porcelain -- . ':!results')" ] || { echo "commit your changes first: results are filed by commit" >&2; exit 1; }
RUN=${RUN:-1}
[[ $RUN =~ ^[1-9][0-9]*$ ]] || { echo "RUN must be a positive integer" >&2; exit 2; }
export RUN_DIR=$PWD/results/$(git rev-parse --short HEAD)
[ "$RUN" -gt 1 ] && RUN_DIR+=-r$RUN
if [ ! -e "$RUN_DIR" ]; then
    make -s -j8 all cuda mpi
    mkdir -p "$RUN_DIR"
    cp -r bfs bfs_cuda bfs_mpi scripts "$RUN_DIR/"
    { git log -1 --format='commit %H'; g++ --version | head -1; lscpu; } > "$RUN_DIR/environment.txt"
fi
for e in "$@"; do submit "$e"; done
echo "results: $RUN_DIR"
