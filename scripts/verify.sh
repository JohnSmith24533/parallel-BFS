#!/usr/bin/env bash
# Correctness gate: run before any benchmark. Covers every algorithm in ALGORITHMS.
# usage: scripts/verify.sh [thread counts...]     (default: 1 2 4 8 40)
#        scripts/verify.sh cuda                   GPU versions only (needs `make cuda` and a GPU)
set -uo pipefail
cd "$(dirname "$0")/.."
bin=./bfs unit=./test_validation
cuda=0; [ "${1:-}" = cuda ] && { cuda=1; bin=./bfs_cuda; unit=./test_validation_cuda; set -- 40; }
threads=("$@"); [ $# -eq 0 ] && threads=(1 2 4 8 40)
fail=0
export OMP_NUM_THREADS=$(nproc --all)  # graph construction and validation; BFS uses --threads
maxscale=99

golden() {  # golden THREADS ALGO [options...]: every case up to maxscale, one summary line
    local t=$1 algo=$2 runs=0 bad=0 out; shift 2
    while read -r kind scale nroots; do
        [ "$scale" -gt $maxscale ] && continue
        if out=$($bin --threads "$t" --graph "$kind" --scale "$scale" --nroots "$nroots" \
                 --algo "$algo" --golden golden/golden.tsv "$@"); then
            runs=$((runs + $(grep -c golden-ok <<< "$out")))
        else
            bad=1; echo "$out"
        fi
    done < golden/cases.txt
    [ $runs -eq 0 ] && bad=1
    [ $bad -eq 0 ] && echo "  ok    threads=$t algo=$algo $* ($runs graph/algorithm pairs)" \
                   || { echo "  FAIL  threads=$t algo=$algo $*"; fail=1; }
}

for t in "${threads[@]}"; do
    if out=$(OMP_NUM_THREADS=$t $unit); then echo "unit tests, threads=$t: $(tail -1 <<< "$out")"
    else echo "$out"; fail=1; fi
done
finish() { [ $fail -eq 0 ] && echo "VERIFY PASSED" || echo "VERIFY FAILED"; exit $fail; }
if [ $cuda -eq 1 ]; then
    for a in cuda cuda-td; do golden 40 $a; done
    golden 40 cuda --alpha 1e18 --beta 1e18
    golden 40 cuda --alpha 1 --beta 4
    finish
fi
echo "[golden, default options]"
for t in "${threads[@]}"; do golden "$t" all; done
echo "[golden, every tuning used by the experiments]"
t=${threads[-1]}
maxscale=18
for s in static static,1 static,64 dynamic,1 dynamic,1024 guided; do
    golden "$t" omp --schedule $s
    golden "$t" local --schedule $s
done
golden "$t" direction --alpha 0             # never bottom-up
golden "$t" direction --alpha 1e18 --beta 1e18  # bottom-up from the root to the end
golden "$t" direction --alpha 1 --beta 4
golden "$t" direction --alpha 64 --beta 64
finish
