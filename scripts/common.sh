# Sourced by every experiment. Expects to run inside a Slurm job started by submit.sh.
# RUN_DIR holds the benchmarked binary; each experiment writes its own CSV files there.
set -euo pipefail
: "${RUN_DIR:?set by scripts/submit.sh}"
export OMP_PLACES=cores OMP_PROC_BIND=close OMP_WAIT_POLICY=active
NROOTS=${NROOTS:-64}
ALL_PARALLEL="omp local edge direction"

echo "cpus=$(nproc --all)/$(taskset -cp $$ | sed "s/.*: //") host=$(hostname) start=$(date '+%F %T') load=$(cut -d' ' -f1-3 /proc/loadavg)"
trap 'echo "end=$(date "+%F %T") load=$(cut -d" " -f1-3 /proc/loadavg)"' EXIT

# PREFIX may hold a wrapper command such as numactl.
# bench TAG THREADS ALGO [bfs options...]
# Up to 20 threads everything, graph included, stays on socket 0; above that the
# graph is built by 40 threads and is therefore spread over both sockets.
bench() {
    local tag=$1 t=$2 algo=$3 build=20; shift 3
    [ "$t" -gt 20 ] && build=40
    printf '%-22s ' "$tag"
    OMP_NUM_THREADS=$build ${PREFIX:-} "$RUN_DIR/${BIN:-bfs}" --tag "$tag" --threads "$t" --algo "$algo" \
        --nroots "$NROOTS" --csv "$RUN_DIR/$EXP.benchmark.csv" "$@"
}
# levels TAG THREADS ALGO [bfs options...]: per-level trace of 8 roots, not used for timing results
levels() {
    local tag=$1 t=$2 algo=$3 build=20; shift 3
    [ "$t" -gt 20 ] && build=40
    OMP_NUM_THREADS=$build ${PREFIX:-} "$RUN_DIR/${BIN:-bfs}" --tag "$tag" --threads "$t" --algo "$algo" \
        --nroots 8 --levels "$RUN_DIR/$EXP.levels.csv" "$@" > /dev/null
}
