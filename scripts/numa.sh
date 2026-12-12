#!/usr/bin/env bash
# T1b: why does V4 stop scaling at the second socket? Vary where the memory is and
# where the threads are, independently of the thread count.
EXP=T1b; source "$(dirname "$0")/common.sh"
NUMACTL=${NUMACTL:-/opt/numactl/bin/numactl}
for a in local edge direction; do
    PREFIX="$NUMACTL --membind=0"     bench T1b/20thr-1socket/mem-local      20 $a --scale 22
    PREFIX="$NUMACTL --interleave=0,1" bench T1b/20thr-1socket/mem-interleave 20 $a --scale 22
    PREFIX="$NUMACTL --membind=1"     bench T1b/20thr-1socket/mem-remote     20 $a --scale 22
    OMP_PROC_BIND=spread PREFIX="$NUMACTL --interleave=0,1" \
                                      bench T1b/20thr-2sockets/mem-interleave 20 $a --scale 22
    PREFIX=""                         bench T1b/40thr-2sockets/mem-firsttouch 40 $a --scale 22
    PREFIX="$NUMACTL --interleave=0,1" bench T1b/40thr-2sockets/mem-interleave 40 $a --scale 22
done
