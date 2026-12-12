#!/usr/bin/env python3
"""Independent golden reference.

Reads the raw edge list dumped by `bfs --dump`, so it shares neither the CSR
builder, the BFS nor the validator with the C++ code. Prints golden rows.
usage: golden_ref.py KIND SCALE EF PREFIX
"""
import sys
import numpy as np

M64 = (1 << 64) - 1


def mix64(x):
    x = x + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def main():
    kind, scale, ef, prefix = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    n = 1 << scale
    e = np.fromfile(prefix + ".edges", dtype=np.uint32).reshape(-1, 2).astype(np.int64)
    e = e[e[:, 0] != e[:, 1]]
    key = np.unique(np.minimum(e[:, 0], e[:, 1]) * n + np.maximum(e[:, 0], e[:, 1]))
    a, b = key // n, key % n
    src, dst = np.concatenate([a, b]), np.concatenate([b, a])
    order = np.argsort(src, kind="stable")
    dst = dst[order]
    start = np.concatenate([[0], np.cumsum(np.bincount(src, minlength=n))])

    for root in map(int, open(prefix + ".roots")):
        depth = np.full(n, -1, dtype=np.int64)
        depth[root] = 0
        frontier, d = np.array([root]), 0
        while len(frontier):
            cnt = start[frontier + 1] - start[frontier]
            # indices of all adjacency entries of the frontier, concatenated
            idx = np.repeat(start[frontier] - np.concatenate([[0], np.cumsum(cnt)[:-1]]), cnt) + np.arange(cnt.sum())
            nxt = np.unique(dst[idx])
            frontier = nxt[depth[nxt] < 0]
            d += 1
            depth[frontier] = d
        v = np.flatnonzero(depth >= 0)
        h = mix64((v.astype(np.uint64) << np.uint64(32)) | depth[v].astype(np.uint64))
        total = int(np.add.reduce(h)) & M64  # uint64 addition wraps mod 2^64
        edges = int(np.count_nonzero(depth[a] >= 0))
        print(f"{kind} {scale} {ef} {root}\t{len(v)}\t{depth.max()}\t{edges}\t{total}\tpython")


main()
