#!/usr/bin/env python3
"""Tables and one figure per experiment, written to results/figures/.

usage: scripts/plot.py results/<commit>...
An experiment present in several directories was repeated: throughput is the mean over
those runs, with the range. So give only directories that measured the same code.
Per-level traces are diagnostic and come from the last directory.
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

RUNS = [Path(p) for p in sys.argv[1:]]
run = Path(__file__).resolve().parent.parent / "results" / "figures"  # output
run.mkdir(parents=True, exist_ok=True)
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


def load_runs(exp, kind):
    """Rows of every directory that holds this experiment, one list per directory."""
    files = [d / f"{exp}.{kind}.csv" for d in RUNS]
    return [list(csv.DictReader(open(f))) for f in files if f.exists()]


def load(exp, kind):
    return (load_runs(exp, kind) or [[]])[-1]


def experiments(kind):
    return sorted({f.name.split(".")[0] for d in RUNS for f in d.glob(f"*.{kind}.csv")})


# One configuration: harmonic-mean TEPS over the roots of each run, then the mean and
# range over runs. err is the Graph500 harmonic standard error within a run.
class Point:
    def __init__(self, runs):
        inv = [np.array([float(r["seconds"]) / float(r["edges"]) for r in rows]) for rows in runs]
        g = [1 / x.mean() / 1e9 for x in inv]
        self.n, self.runs = len(inv[0]), len(runs)
        self.gteps, self.lo, self.hi = np.mean(g), min(g), max(g)
        self.err = np.mean([x.std(ddof=1) / x.mean() ** 2 / np.sqrt(len(x) - 1) / 1e9 if len(x) > 1 else 0 for x in inv])
        self.ms = 1e3 * np.mean([np.mean([float(r["seconds"]) for r in rows]) for rows in runs])

    def csv(self):
        return f"{self.n},{self.runs},{self.gteps:.5g},{self.lo:.5g},{self.hi:.5g},{self.err:.2g},{self.ms:.5g}"


POINT_COLUMNS = "roots,runs,gteps,gteps_min,gteps_max,gteps_stderr,mean_ms"


def group(exp, kind, key):
    g = defaultdict(list)
    for rows in load_runs(exp, kind):
        one = defaultdict(list)
        for r in rows: one[key(r)].append(r)
        for k, v in one.items(): g[k].append(v)
    return {k: Point(v) for k, v in g.items()}


def points(exp):
    return group(exp, "benchmark", lambda r: (r["tag"], r["algo"], r["graph"], int(r["scale"]), int(r["threads"])))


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
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=11, loc="upper center", bbox_to_anchor=(.5, 0), ncol=3)
    fig.suptitle("OpenMP schedule, scale 22, 40 threads")
    save(fig, "T5_scheduling")


def summary():
    """One row per configuration; also prints load imbalance weighted by level time."""
    with open(run / "summary.csv", "w") as f:
        f.write("experiment,tag,algo,graph,scale,threads," + POINT_COLUMNS + "\n")
        for exp in experiments("benchmark"):
            for k, v in points(exp).items():
                f.write(",".join(map(str, (exp, *k, v.csv()))) + "\n")
    with open(run / "imbalance.csv", "w") as f:
        f.write("experiment,tag,algo,graph,levels,edge_imbalance,time_imbalance\n")
        for exp in experiments("levels"):
            g = defaultdict(list)
            for r in load(exp, "levels"):
                g[r["tag"], r["algo"], r["graph"]].append([float(r[c]) for c in ("seconds", "edge_imbalance", "time_imbalance")])
            for k, rows in g.items():
                a = np.array(rows)
                w = np.average(a[:, 1:], axis=0, weights=a[:, 0])
                f.write(",".join((exp, *k)) + f",{len(a)},{w[0]:.3f},{w[1]:.3f}\n")


    with open(run / "mpi_summary.csv", "w") as f:
        f.write("experiment,algo,scale,nodes,ranks,threads," + POINT_COLUMNS + ",compute_ms,wait_ms,comm_ms,MiB_per_search\n")
        for exp in experiments("mpi"):
            b = breakdown(exp)
            for k, v in mpi_points(exp).items():
                f.write(",".join(map(str, (exp, *k, v.csv()))) + ","
                        + ",".join(f"{x:.4g}" for x in b[k]) + "\n")


def mpi_key(r):
    return r["algo"], int(r["scale"]), int(r["nodes"]), int(r["ranks"]), int(r["threads"])


def mpi_points(exp):
    return group(exp, "mpi", mpi_key)


def breakdown(exp):
    """Mean ms per search in compute, wait, communication; and MiB sent per search."""
    g = defaultdict(list)
    for r in load(exp, "mpilevels"): g[mpi_key(r)].append(r)
    return {k: [1e3 * sum(float(r[c]) for r in v) / len({r["root"] for r in v}) for c in ("compute", "wait", "comm")]
            + [sum(int(r["bytes"]) for r in v) / len({r["root"] for r in v}) / 2**20] for k, v in g.items()}


PHASE = {"compute": "#257de0", "wait": "#f47230", "communication": "#00b894"}


def stacked(ax, labels, rows):
    bottom = np.zeros(len(rows))
    for i, (name, color) in enumerate(PHASE.items()):
        v = np.array([r[i] for r in rows])
        ax.bar(labels, v, .65, bottom=bottom, color=color, label=name, edgecolor="white", linewidth=1)
        bottom += v
    for i, b in enumerate(bottom):
        ax.annotate(f"{b:.1f}", (i, b), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=10)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("ms per search (traced run)")


def numa():
    p = points("T1b")
    if not p: return False
    cases = [("20thr-1socket/mem-local", "20 threads, 1 socket\nlocal memory"),
             ("20thr-1socket/mem-interleave", "20 threads, 1 socket\ninterleaved"),
             ("20thr-1socket/mem-remote", "20 threads, 1 socket\nremote memory"),
             ("20thr-2sockets/mem-interleave", "20 threads, 2 sockets\ninterleaved"),
             ("40thr-2sockets/mem-interleave", "40 threads, 2 sockets\ninterleaved"),
             ("40thr-2sockets/mem-firsttouch", "40 threads, 2 sockets\nfirst touch")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True)
    for ax, a in zip(axes, ("local", "edge", "direction")):
        v = [p[f"T1b/{c}", a, "kron", 22, 20 if c[0] == "2" else 40] for c, _ in cases]
        ax.barh([n for _, n in cases], [x.gteps for x in v], color=COLOR[a], height=.65)
        for i, x in enumerate(v):
            ax.plot([x.lo, x.hi], [i, i], color="#999999", lw=2)
            ax.annotate(f"{x.gteps:.2f}", (x.hi, i), xytext=(3, 0), textcoords="offset points", va="center", fontsize=10)
        ax.set(title=NAME[a], xlabel="GTEPS")
        ax.margins(x=.12)
        ax.grid(axis="y", visible=False)
    axes[0].invert_yaxis()
    fig.suptitle(f"Thread and memory placement, Kronecker scale 22 (mean and range of {v[0].runs} runs)")
    save(fig, "T1b_numa")


def hybrid():
    p, b = mpi_points("T6"), breakdown("T6")
    if not p: return False
    cfg = [(1, 40), (2, 20), (4, 10), (8, 5), (40, 1)]
    names = [f"{r}×{t}" for r, t in cfg]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for row, s in zip(axes, (22, 24)):
        x = np.arange(len(cfg))
        for k, (a, c, n) in enumerate((("mpi-td", COLOR["edge"], "top-down only"), ("mpi", COLOR["direction"], "direction-optimizing"))):
            v = [p[a, s, 1, r, t].gteps for r, t in cfg]
            row[0].bar(x + (k - .5) * .4, v, .37, color=c, label=n)
            for i, y in enumerate(v):
                row[0].annotate(f"{y:.1f}", (i + (k - .5) * .4, y), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
        row[0].set_xticks(x, names)
        row[0].grid(axis="x", visible=False)
        row[0].set(title=f"Throughput, scale {s}", ylabel="GTEPS", xlabel="MPI ranks × OpenMP threads")
        stacked(row[1], names, [b["mpi", s, 1, r, t] for r, t in cfg])
        row[1].set(title=f"Where the time goes (direction-optimizing), scale {s}", xlabel="MPI ranks × OpenMP threads")
    axes[0][0].legend(fontsize=10)
    axes[0][1].legend(fontsize=10)
    fig.suptitle("MPI + OpenMP on the 40 cores of one node, Kronecker")
    save(fig, "T6_hybrid")


def two_nodes():
    p, b = mpi_points("T7"), breakdown("T7")
    if not p: return False
    cases = [(24, 1), (24, 2), (25, 2)]
    names = ["1 node\nscale 24", "2 nodes\nscale 24", "2 nodes\nscale 25"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for row, a, n in zip(axes, ("mpi", "mpi-td"), ("direction-optimizing", "top-down only")):
        best = {c: max((k for k in p if k[0] == a and k[1:3] == c), key=lambda k: p[k].gteps) for c in cases}
        bars(row[0], names, [p[best[c]].gteps for c in cases], COLOR["direction" if a == "mpi" else "edge"])
        row[0].set(title=f"Throughput, {n}", ylabel="GTEPS")
        stacked(row[1], names, [b[best[c]] for c in cases])
        row[1].set_title(f"Where the time goes, {n}")
    axes[0][1].legend(fontsize=10)
    fig.suptitle("Two nodes over InfiniBand, best ranks × threads per case")
    save(fig, "T7_two_nodes")


def gpu():
    p, c2, c4 = points("T8"), points("T2"), points("T4")
    if not p or not c2 or not c4: return False
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5))
    ss = [16, 18, 20, 22, 24]
    a.plot(ss, [c2["T2", "edge", "kron", s, 40].gteps for s in ss], color=COLOR["edge"], marker="^", ls="--", label="CPU top-down (V3, 40 threads)")
    a.plot(ss, [c2["T2", "direction", "kron", s, 40].gteps for s in ss], color=COLOR["direction"], marker="D", ls="--", label="CPU direction-opt (V4, 40 threads)")
    a.plot(ss, [p["T8", "cuda-td", "kron", s, 40].gteps for s in ss], color=COLOR["edge"], marker="^", label="GPU top-down")
    a.plot(ss, [p["T8", "cuda", "kron", s, 40].gteps for s in ss], color=COLOR["direction"], marker="D", label="GPU direction-opt (V5)")
    a.set_yscale("log")
    a.set_xticks(ss)
    a.set(title="Kronecker, growing size", xlabel="scale", ylabel="GTEPS (device time for GPU)")
    a.legend(fontsize=10)
    x = np.arange(len(GRAPHS))
    for k, (src, tag, alg, col, n) in enumerate(((c4, "T4", "serial", COLOR["serial"], "V0, 1 thread"), (c4, "T4", "direction", COLOR["direction"], "V4, 40 threads"),
                                                 (p, "T8", "cuda", "#257de0", "V5, V100"))):
        v = [src[tag, alg, g, 22, 1 if alg == "serial" else 40].gteps for g in GRAPHS]
        b.bar(x + (k - 1) * .28, v, .26, color=col, label=n)
        for i, y in enumerate(v):
            b.annotate(f"{y:.2g}", (i + (k - 1) * .28, y), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    b.set_yscale("log")
    b.set_xticks(x, GRAPHS.values())
    b.grid(axis="x", visible=False)
    b.set(title="Topology, scale 22", ylabel="GTEPS")
    b.legend(fontsize=10)
    fig.suptitle("One Tesla V100 against two 20-core Xeon Gold 6230")
    save(fig, "T8_gpu")


summary()
for label, fn in (("T1_s22", lambda: strong(22)), ("T1_s24", lambda: strong(24)), ("T2", size), ("T3", ablation),
                  ("T3b", tuning), ("T4", topology), ("T5", scheduling),
                  ("T1b", numa), ("T6", hybrid), ("T7", two_nodes), ("T8", gpu)):
    if fn() is False: print("skipped", label, "(no data)")
