#!/usr/bin/env bash
# Submit experiments, each as its own exclusive job, so other users' jobs can run in
# between. Binaries and scripts are snapshotted per commit: later edits or rebuilds
# cannot change what a queued job measures.
# usage: [RUN=N] scripts/submit.sh EXPERIMENT...     e.g. scripts/submit.sh T1b T6
# An experiment runs once per results directory. To repeat it, set RUN=2, 3, ...: the
# results go to results/<commit>-rN/, and plot.py combines the directories it is given.
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -gt 0 ] || { sed -n 2,7p "$0"; grep -oE '^ +T[0-9a-z_]+\)' "$0" | tr -d ' )' | xargs; exit 2; }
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
# job NAME MINUTES "SBATCH OPTIONS" SCRIPT [args...]
job() {
    local name=$1 minutes=$2 opts=$3 script=$4 log=$RUN_DIR/$1.log id; shift 4
    # CSV files are appended to, so a second run here would silently mix with the first.
    if compgen -G "$RUN_DIR/$name.*" > /dev/null; then
        echo "$name already has results in $RUN_DIR: set RUN=N to repeat it" >&2; return 1
    fi
    : > "$log"  # claims the name while the job is still queued
    id=$(sbatch --parsable -J "bfs-$name" -t "$minutes" --exclusive --mem=40G $opts -o "$log" --export=ALL \
        --wrap "bash $RUN_DIR/scripts/$script $*") || { rm -f "$log"; return 1; }
    echo "$name job $id"
}
ONE="-w art1 -N1 -n1 -c80"
for e in "$@"; do
    case $e in
        T0)     job $e 20  "$ONE" large_validation.sh ;;
        T1_s22) job $e 30  "$ONE" strong_scaling.sh 22 ;;
        T1_s24) job $e 150 "$ONE" strong_scaling.sh 24 ;;
        T1b)    job $e 20  "$ONE" numa.sh ;;
        T2)     job $e 40  "$ONE" size_scaling.sh ;;
        T3)     job $e 40  "$ONE" ablation.sh ;;
        T3b)    job $e 20  "$ONE" direction_tuning.sh ;;
        T4)     job $e 40  "$ONE" topology.sh ;;
        T5)     job $e 50  "$ONE" scheduling.sh ;;
        T6)     job $e 40  "$ONE" hybrid.sh ;;
        T7)     job $e 40  "-w art1,art2 -N2 --ntasks-per-node=1 -c80 --mem=28G" two_nodes.sh ;;
        T8)     job $e 30  "$ONE --gres=gpu:1" gpu.sh ;;
        *)      echo "unknown experiment $e" >&2; exit 2 ;;
    esac
done
echo "results: $RUN_DIR"
