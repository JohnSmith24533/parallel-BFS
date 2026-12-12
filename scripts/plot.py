#!/usr/bin/env python3
"""Summarise one results/<commit>/ directory: summary.csv and one figure per experiment.

usage: scripts/plot.py results/<commit>
Experiments whose CSV is missing are skipped and named.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

run = Path(sys.argv[1])
ALGOS = ["serial", "omp", "local", "edge", "direction"]
NAME = {"serial": "V0 serial", "omp": "V1 OpenMP", "local": "V2 thread-local",
        "edge": "V3 edge-centric", "direction": "V4 direction-opt"}
COLOR = {"serial": "#999999", "omp": "#257de0", "local": "#f47230", "edge": "#00b894", "direction": "#191919"}
MARK = {"serial": "x", "omp": "o", "local": "s", "edge": "^", "direction": "D"}
GRAPHS = {"kron": "Kronecker", "er": "Erdős–Rényi", "grid": "2D grid", "star": "star"}
plt.rcParams.update({
    "font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e6e6", "axes.edgecolor": "#999999", "text.color": "#191919", "axes.axisbelow": True,
    "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
    "lines.linewidth": 2, "lines.markersize": 8, "legend.frameon": False, "savefig.dpi": 200,
    "savefig.bbox": "tight"})


def load(exp, kind="benchmark"):
    f = run / f"{exp}.{kind}.csv"
    return list(csv.DictReader(open(f))) if f.exists() else []


# Harmonic-mean TEPS per configuration, with the Graph500 harmonic standard error.
class Point:
    def __init__(self, rows):
        inv = np.array([float(r["seconds"]) / float(r["edges"]) for r in rows])
        self.n = len(inv)
        self.gteps = 1 / inv.mean() / 1e9
        self.err = inv.std(ddof=1) / inv.mean() ** 2 / np.sqrt(self.n - 1) / 1e9 if self.n > 1 else 0
        self.ms = 1e3 * np.mean([float(r["seconds"]) for r in rows])


def points(exp):
    g = defaultdict(list)
    for r in load(exp):
        g[r["tag"], r["algo"], r["graph"], int(r["scale"]), int(r["threads"])].append(r)
    return {k: Point(v) for k, v in g.items()}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(run / f"{name}.png")
    plt.close(fig)
    print("wrote", run / f"{name}.png")


def log2_ticks(ax, values):
    ax.set_xscale("log", base=2)
    ax.set_xticks(values, ["" if v == 16 else str(v) for v in values])  # 16 would collide with 20
    ax.minorticks_off()


def strong(scale):
    p = points(f"T1_s{scale}")
    if not p: return False
    base = p["T1", "serial", "kron", scale, 1].gteps
    ts = sorted({k[4] for k in p})
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8))
    for alg in ALGOS[1:]:
        y = np.array([p["T1", alg, "kron", scale, t].gteps for t in ts])
        a.plot(ts, y / base, color=COLOR[alg], marker=MARK[alg], label=NAME[alg])
        cores = np.minimum(ts, 40)
        b.plot(ts, 100 * y / y[0] / cores, color=COLOR[alg], marker=MARK[alg], label=NAME[alg])
    a.plot(ts[:-1], ts[:-1], color="#999999", ls="--", lw=1, label="linear vs V0")
    a.set_yscale("log", base=2)
    a.yaxis.set_major_formatter(lambda v, _: f"{v:g}×")
    a.set(title="Speedup over V0", xlabel="threads", ylabel="speedup (harmonic-mean TEPS)")
    b.set(title="Parallel efficiency vs own 1-thread run", xlabel="threads", ylabel="efficiency per core (%)", ylim=0)
    for ax in (a, b):
        log2_ticks(ax, ts)
        ax.axvline(20, color="#999999", lw=1, ls=":")
        ax.axvline(40, color="#999999", lw=1, ls=":")
    b.set_ylim(0, 125)
    b.text(20, 123, "2nd\nsocket ", fontsize=9, color="#666666", va="top", ha="right")
    b.text(40, 123, " SMT", fontsize=9, color="#666666", va="top")
    a.legend(fontsize=10)
    fig.suptitle(f"Strong scaling, Kronecker scale {scale}")
    save(fig, f"T1_strong_scaling_s{scale}")


def size():
    p = points("T2")
    if not p: return False
    ss = sorted({k[3] for k in p})
    fig, ax = plt.subplots(figsize=(8, 5))
    for alg in ALGOS:
        t = 1 if alg == "serial" else 40
        ax.errorbar(ss, [p["T2", alg, "kron", s, t].gteps for s in ss], yerr=[p["T2", alg, "kron", s, t].err for s in ss],
                    color=COLOR[alg], marker=MARK[alg], label=NAME[alg])
    ax.set_yscale("log")
    ax.set_xticks(ss)
    ax.set(title="Problem-size scaling, Kronecker, 40 threads (V0: 1 thread)", xlabel="scale (n = 2^scale)", ylabel="GTEPS (harmonic mean)")
    ax.legend(fontsize=10, loc="center left", bbox_to_anchor=(1, .5))
    save(fig, "T2_size_scaling")


def bars(ax, labels, values, colors, fmt="{:.2f}"):
    ax.bar(labels, values, color=colors, width=.65)
    for i, v in enumerate(values):
        ax.annotate(fmt.format(v), (i, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=10)
    ax.grid(axis="x", visible=False)


def ablation():
    p = points("T3")
    if not p: return False
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    short = [NAME[a].replace(" ", "\n", 1).replace("-", "-\n") for a in ALGOS]
    for ax, s, t in zip(axes, (22, 22, 24), (1, 40, 40)):
        v = [p["T3", a, "kron", s, 1 if a == "serial" else t].gteps for a in ALGOS]
        v = np.array(v) / v[0]
        bars(ax, short, v, [COLOR[a] for a in ALGOS], "{:.2f}×" if t == 1 else "{:.1f}×")
        ax.tick_params(axis="x", labelsize=9)
        ax.set(title=f"scale {s}, {t} thread{'s' * (t > 1)}", ylabel="speedup over V0")
    fig.suptitle("Ablation: each version adds one change (Kronecker)")
    save(fig, "T3_ablation")

    lev = [r for r in load("T3", "levels") if r["scale"] == "22"]
    if not lev: return
    root = lev[0]["root"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8))
    for alg in ("edge", "direction"):
        rows = [r for r in lev if r["algo"] == alg and r["root"] == root]
        x = [int(r["level"]) for r in rows]
        a.plot(x, [int(r["edges_examined"]) for r in rows], color=COLOR[alg], marker=MARK[alg], label=NAME[alg])
        b.plot(x, [1e3 * float(r["seconds"]) for r in rows], color=COLOR[alg], marker=MARK[alg], label=NAME[alg])
        if alg == "direction":
            for r in rows:
                if r["direction"] == "B":
                    a.annotate("bottom-up", (int(r["level"]), int(r["edges_examined"])), xytext=(-10, -14),
                               textcoords="offset points", ha="right", fontsize=9, color="#666666")
    a.set(title="Edges examined per level", xlabel="BFS level", ylabel="edges", yscale="log")
    b.set(title="Time per level", xlabel="BFS level", ylabel="ms", yscale="log")
    a.legend()
    fig.suptitle(f"Why V4 wins: one search, scale 22, root {root}, 40 threads")
    save(fig, "T3_levels")


def tuning():
    p = points("T3b")
    if not p: return False
    al, be = ["1", "4", "15", "64", "1e18"], ["4", "18", "64"]
    m = np.array([[p[f"T3b/a{a}/b{b}", "direction", "kron", 22, 40].gteps for a in al] for b in be])
    fig, ax = plt.subplots(figsize=(8, 3.8))
    im = ax.imshow(m, cmap="Blues", vmin=0, aspect="auto")
    for i in range(len(be)):
        for j in range(len(al)):
            ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", color="white" if m[i, j] > .6 * m.max() else "#191919")
    ax.set_xticks(range(len(al)), al[:-1] + ["∞"])
    ax.set_yticks(range(len(be)), be)
    ax.grid(False)
    never = p["T3b/a0/b18", "direction", "kron", 22, 40].gteps
    ax.set(title=f"V4 switching thresholds, GTEPS (never bottom-up: {never:.2f})", xlabel="α", ylabel="β")
    fig.colorbar(im, label="GTEPS")
    save(fig, "T3b_thresholds")


def topology():
    p = points("T4")
    if not p: return False
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.4))
    for ax, g in zip(axes, GRAPHS):
        v = np.array([p["T4", a, g, 22, 1 if a == "serial" else 40].gteps for a in ALGOS])
        bars(ax, [NAME[a].split()[0] for a in ALGOS], v / v[0], [COLOR[a] for a in ALGOS], "{:.2f}×")
        ax.axhline(1, color="#999999", lw=1, ls="--")
        ax.set_title(GRAPHS[g])
    axes[0].set_ylabel("speedup over V0")
    fig.suptitle("Graph topology, scale 22, 40 threads (each panel has its own y-axis)")
    save(fig, "T4_topology")


def scheduling():
    p = points("T5")
    if not p: return False
    sch = ["static", "dynamic:1", "dynamic:64", "dynamic:1024", "guided"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for ax, g in zip(axes, ("kron", "er", "grid")):
        x = np.arange(len(sch))
        for k, a in enumerate(("omp", "local")):
            ax.bar(x + (k - .5) * .38, [p[f"T5/{s}", a, g, 22, 40].gteps for s in sch], .35, color=COLOR[a], label=NAME[a])
        ax.axhline(p["T5/edge", "edge", g, 22, 40].gteps, color=COLOR["edge"], label=NAME["edge"] + " (no schedule)")
        ax.set_xticks(x, [s.replace(":", "\n") for s in sch], fontsize=10)
        ax.grid(axis="x", visible=False)
        ax.set_title(GRAPHS[g])
    axes[0].set_ylabel("GTEPS (harmonic mean)")
    axes[0].legend(fontsize=10, loc="upper left", bbox_to_anchor=(0, -.14), ncol=3)
    fig.suptitle("OpenMP schedule, scale 22, 40 threads")
    save(fig, "T5_scheduling")


def summary():
    """One row per configuration; also prints load imbalance weighted by level time."""
    with open(run / "summary.csv", "w") as f:
        f.write("experiment,tag,algo,graph,scale,threads,roots,gteps,gteps_stderr,mean_ms\n")
        for src in sorted(run.glob("*.benchmark.csv")):
            exp = src.name.split(".")[0]
            for k, v in points(exp).items():
                f.write(",".join(map(str, (exp, *k, v.n))) + f",{v.gteps:.5g},{v.err:.2g},{v.ms:.5g}\n")
    with open(run / "imbalance.csv", "w") as f:
        f.write("experiment,tag,algo,graph,levels,edge_imbalance,time_imbalance\n")
        for src in sorted(run.glob("*.levels.csv")):
            g = defaultdict(list)
            for r in csv.DictReader(open(src)):
                g[r["tag"], r["algo"], r["graph"]].append([float(r[c]) for c in ("seconds", "edge_imbalance", "time_imbalance")])
            for k, rows in g.items():
                a = np.array(rows)
                w = np.average(a[:, 1:], axis=0, weights=a[:, 0])
                f.write(",".join((src.name.split(".")[0], *k)) + f",{len(a)},{w[0]:.3f},{w[1]:.3f}\n")


summary()
for label, fn in (("T1_s22", lambda: strong(22)), ("T1_s24", lambda: strong(24)), ("T2", size), ("T3", ablation),
                  ("T3b", tuning), ("T4", topology), ("T5", scheduling)):
    if fn() is False: print("skipped", label, "(no data)")
