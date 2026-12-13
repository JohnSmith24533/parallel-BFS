#!/usr/bin/env bash
# Correctness gate: run before any benchmark.
# usage: scripts/verify.sh cpu [thread counts...]     V0-V4   (default: 1 2 4 8 40)
#        scripts/verify.sh cuda                       V5      (needs a GPU)
#        scripts/verify.sh mpi [rank counts...]       V6      (default: 1 2 3 4 7 8)
set -uo pipefail
cd "$(dirname "$0")/.."
fail=0 maxscale=99

# golden LABEL COMMAND...: every case up to maxscale against the golden reference
golden() {
    local label=$1 runs=0 bad=0 out; shift
    while read -r kind scale nroots; do
        [ "$scale" -gt $maxscale ] && continue
        if out=$("$@" --graph "$kind" --scale "$scale" --nroots "$nroots" --golden golden/golden.tsv 2>&1 < /dev/null) &&
           grep -q golden-ok <<< "$out"; then
            runs=$((runs + $(grep -c golden-ok <<< "$out")))
        else
            bad=1; echo "$kind $scale: $out"
        fi
    done < golden/cases.txt
    [ $runs -eq 0 ] && bad=1
    [ $bad -eq 0 ] && echo "  ok    $label ($runs graph/algorithm pairs)" || { echo "  FAIL  $label"; fail=1; }
}
bfs() {  # bfs THREADS ALGO [options...]
    golden "threads=$1 algo=$2 ${*:3}" $bin --threads "$1" --algo "$2" "${@:3}"
}
mpi() {  # mpi RANKS [options...]; the rank counts include ones that do not divide the vertex count
    golden "ranks=$1 threads=$OMP_NUM_THREADS ${*:2}" timeout 300 mpirun "${MPI_FLAGS[@]}" -np "$1" --oversubscribe \
        --bind-to none ./bfs_mpi "${@:2}"
}
unit() {  # unit BINARY THREADS
    if out=$(OMP_NUM_THREADS=$2 "$1"); then echo "unit tests, threads=$2: $(tail -1 <<< "$out")"
    else echo "$out"; fail=1; fi
}

mode=${1:-}; shift || true
all_cores=$(nproc --all)  # graph construction and validation; the BFS uses --threads
case $mode in
cpu)
    export OMP_NUM_THREADS=$all_cores
    bin=./bfs; [ $# -eq 0 ] && set -- 1 2 4 8 40
    for t in "$@"; do unit ./test_validation "$t"; done
    for t in "$@"; do bfs "$t" all; done
    t=${!#} maxscale=18  # every tuning used by the experiments
    for s in static static,1 static,64 dynamic,1 dynamic,1024 guided; do
        for a in omp local; do bfs "$t" $a --schedule $s; done
    done
    bfs "$t" direction --alpha 0                 # never bottom-up
    bfs "$t" direction --alpha 1e18 --beta 1e18  # bottom-up from the root to the end
    bfs "$t" direction --alpha 1 --beta 4
    bfs "$t" direction --alpha 64 --beta 64
    ;;
cuda)
    export OMP_NUM_THREADS=$all_cores
    bin=./bfs_cuda
    unit ./test_validation_cuda 40
    for a in cuda cuda-td; do bfs 40 $a; done
    bfs 40 cuda --alpha 1e18 --beta 1e18
    bfs 40 cuda --alpha 1 --beta 4
    ;;
mpi)
    source scripts/mpi_env.sh
    export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
    [ $# -eq 0 ] && set -- 1 2 3 4 7 8
    for p in "$@"; do mpi "$p"; mpi "$p" --alpha 0; done
    mpi "${!#}" --alpha 1e18 --beta 1e18
    ;;
*) sed -n 3,5p "$0"; exit 2 ;;
esac
[ $fail -eq 0 ] && echo "VERIFY PASSED" || echo "VERIFY FAILED"
exit $fail
