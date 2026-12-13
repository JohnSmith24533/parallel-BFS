#!/usr/bin/env python3
"""Independent golden reference: regenerates golden/golden.tsv for golden/cases.txt.

Reads the raw edge list dumped by `bfs --dump`, so it shares neither the CSR
builder, the BFS nor the validator with the C++ code.
usage: golden_ref.py     (needs ./bfs, which only generates the edge lists)
"""
import os
import subprocess
import tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EF = 16

M64 = (1 << 64) - 1


def mix64(x):
    x = x + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def rows(kind, scale, prefix):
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
        yield f"{kind} {scale} {EF} {root}\t{len(v)}\t{depth.max()}\t{edges}\t{total}\tpython\n"


def main():
    out = ROOT / "golden/golden.tsv"
    partial = out.with_suffix(".tmp")  # renamed only when complete
    with tempfile.TemporaryDirectory() as tmp, open(partial, "w") as f:
        f.write("# graph scale ef root | reached | depth | unique_edges | depth_hash | source\n")
        for line in open(ROOT / "golden/cases.txt"):
            kind, scale, nroots = line.split()
            subprocess.run([ROOT / "bfs", "--graph", kind, "--scale", scale, "--ef", str(EF), "--nroots", nroots,
                            "--dump", f"{tmp}/g"], check=True)
            f.writelines(rows(kind, int(scale), f"{tmp}/g"))
            print(f"golden: {kind} scale={scale}")
    os.replace(partial, out)


main()
