#!/usr/bin/env bash
# Submit each experiment as its own exclusive job on art1, so other users' jobs can
# run in between. The binary and scripts are snapshotted: later edits or rebuilds
# cannot change what a queued job measures.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -z "$(git status --porcelain)" ] || { echo "commit your changes first: results are filed by commit" >&2; exit 1; }
make -s -j8
export RUN_DIR=$PWD/results/$(git rev-parse --short HEAD)
[ -e "$RUN_DIR" ] && { echo "$RUN_DIR already exists" >&2; exit 1; }
mkdir -p "$RUN_DIR"
cp -r bfs scripts "$RUN_DIR/"
{ git log -1 --format='commit %H'; g++ --version | head -1; lscpu; } > "$RUN_DIR/environment.txt"

submit() {  # submit NAME MINUTES SCRIPT [args...]
    local name=$1 minutes=$2 script=$3; shift 3
    sbatch --parsable -J "bfs-$name" -w art1 -N1 -n1 -c80 --exclusive --mem=40G -t "$minutes" \
        -o "$RUN_DIR/$name.log" --export=ALL \
        --wrap "bash $RUN_DIR/scripts/$script $*" | sed "s/^/$name job /"
}
submit T0     20  large_validation.sh
submit T1_s22 30  strong_scaling.sh 22
submit T2     40  size_scaling.sh
submit T3     40  ablation.sh
submit T3b    20  direction_tuning.sh
submit T4     40  topology.sh
submit T5     50  scheduling.sh
submit T1_s24 150 strong_scaling.sh 24
echo "results: $RUN_DIR"
