#!/usr/bin/env bash
# Correctness gate for the MPI version: golden reference for several rank counts,
# including ones that do not divide the vertex count.
# usage: scripts/verify_mpi.sh [max scale] [rank counts...]     (default: 20 1 2 3 4 7 8)
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/mpi_env.sh
maxscale=${1:-20}; shift || true
ranks=("$@"); [ $# -eq 0 ] && ranks=(1 2 3 4 7 8)
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
fail=0
golden() {  # golden RANKS [options...]
    local p=$1 runs=0 bad=0 out; shift
    while read -r kind scale nroots; do
        [ "$scale" -gt "$maxscale" ] && continue
        if out=$(timeout 300 mpirun "${MPI_FLAGS[@]}" -np "$p" --oversubscribe --bind-to none ./bfs_mpi --graph "$kind" \
                 --scale "$scale" --nroots "$nroots" --golden golden/golden.tsv "$@" 2>&1 < /dev/null) && grep -q golden-ok <<< "$out"; then
            runs=$((runs + 1))
        else
            bad=1; echo "$kind $scale: $out" | tail -5
        fi
    done < golden/cases.txt
    [ $bad -eq 0 ] && [ $runs -gt 0 ] && echo "  ok    ranks=$p threads=$OMP_NUM_THREADS $* ($runs graphs)" \
        || { echo "  FAIL  ranks=$p $*"; fail=1; }
}
for p in "${ranks[@]}"; do golden "$p"; golden "$p" --alpha 0; done
golden "${ranks[-1]}" --alpha 1e18 --beta 1e18  # bottom-up from the root to the end
[ $fail -eq 0 ] && echo "MPI VERIFY PASSED" || echo "MPI VERIFY FAILED"
exit $fail
