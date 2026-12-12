// Parent-array validator following the Graph500 result checks.
//   1. parent[root] == root and every parent is in range
//   2. following parents from any reached vertex ends at the root (no cycles)
//   3. every tree edge exists in the graph
//   4. every graph edge joins two reached or two unreached vertices
//   5. the depths of the endpoints of every graph edge differ by at most 1
// Why this is complete: tree depth >= true distance because the tree is a subgraph
// (1-3); walking a shortest path and applying 4-5 gives tree depth <= true distance.
#include "benchmark.hpp"
#include <algorithm>
#include <atomic>

static constexpr int32_t UNKNOWN = -1;

// Depth of every reached vertex by chasing parents up to a known ancestor, then
// writing back. Threads may recompute a depth, but they always write the same value.
static bool tree_depths(vid_t n, vid_t root, const vid_t* parent, int32_t* depth) {
    auto get = [&](vid_t v) { return __atomic_load_n(&depth[v], __ATOMIC_RELAXED); };
    auto set = [&](vid_t v, int32_t d) { __atomic_store_n(&depth[v], d, __ATOMIC_RELAXED); };
#pragma omp parallel for schedule(static)
    for (int64_t v = 0; v < n; ++v) depth[v] = UNKNOWN;
    depth[root] = 0;
    std::atomic<bool> ok{true};
#pragma omp parallel for schedule(dynamic, 4096)
    for (int64_t s = 0; s < n; ++s) {
        if (parent[s] == NO_PARENT || get(s) != UNKNOWN || !ok.load(std::memory_order_relaxed)) continue;
        int64_t steps = 0;
        vid_t v = s;
        while (v != NO_PARENT && get(v) == UNKNOWN && steps <= n) { v = parent[v]; ++steps; }
        if (v == NO_PARENT || steps > n) { ok = false; continue; }  // broken chain or cycle
        int64_t d = get(v) + steps;
        for (v = s; get(v) == UNKNOWN; v = parent[v]) set(v, int32_t(d--));
    }
    return ok;
}

std::string validate(const CSR& g, vid_t root, const vid_t* parent, Summary& out) {
    const int64_t n = g.n;
    if (parent[root] != root) return "root is not its own parent";
    int64_t bad = 0;
#pragma omp parallel for reduction(+ : bad)
    for (int64_t v = 0; v < n; ++v) bad += parent[v] != NO_PARENT && parent[v] >= n;
    if (bad) return "parent id out of range";

    Array<int32_t> depth(n);
    if (!tree_depths(g.n, root, parent, depth.data())) return "parent chain does not reach the root";

    int64_t no_edge = 0, split = 0, skip = 0, reached = 0, entries = 0;
    int maxd = 0;
    uint64_t hash = 0;
#pragma omp parallel for schedule(dynamic, 1024) reduction(max : maxd) \
    reduction(+ : no_edge, split, skip, reached, entries, hash)
    for (int64_t v = 0; v < n; ++v) {
        const vid_t *b = g.adj.data() + g.off[v], *e = g.adj.data() + g.off[v + 1];
        const int32_t dv = depth[v];
        if (dv != UNKNOWN) {
            ++reached;
            entries += e - b;
            maxd = std::max(maxd, dv);
            hash += mix64(uint64_t(v) << 32 | uint32_t(dv));
            if (v != root && !std::binary_search(b, e, parent[v])) ++no_edge;
        }
        for (; b < e; ++b) {
            const int32_t du = depth[*b];
            if ((du == UNKNOWN) != (dv == UNKNOWN)) ++split;
            else if (du - dv > 1 || dv - du > 1) ++skip;
        }
    }
    if (no_edge) return "tree edge is not a graph edge";
    if (split) return "edge joins reached and unreached vertices";
    if (skip) return "edge spans more than one level";
    out = {vid_t(reached), maxd, entries / 2, hash};
    return "";
}
