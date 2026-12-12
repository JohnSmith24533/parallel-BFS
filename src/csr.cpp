#include "graph.hpp"
#include <algorithm>

CSR build_csr(const EdgeList& el) {
    const vid_t n = el.n;
    const int64_t m = el.edges.size();

    // Count both directions of every non-loop edge.
    Array<eid_t> pos(size_t(n) + 1);
#pragma omp parallel for schedule(static)
    for (int64_t v = 0; v <= n; ++v) pos[v] = 0;
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < m; ++i) {
        const auto [u, v] = el.edges[i];
        if (u == v) continue;
        __atomic_fetch_add(&pos[u], 1, __ATOMIC_RELAXED);
        __atomic_fetch_add(&pos[v], 1, __ATOMIC_RELAXED);
    }
    eid_t sum = 0;
    for (int64_t v = 0; v <= n; ++v) { sum += pos[v]; pos[v] = sum; }  // end of each row

    Array<vid_t> raw(sum);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < m; ++i) {
        const auto [u, v] = el.edges[i];
        if (u == v) continue;
        raw[__atomic_sub_fetch(&pos[u], 1, __ATOMIC_RELAXED)] = v;
        raw[__atomic_sub_fetch(&pos[v], 1, __ATOMIC_RELAXED)] = u;
    }
    // pos[v] is now the start of row v. Sorting makes the CSR independent of the
    // thread interleaving above.
    CSR g;
    g.n = n;
    g.off = Array<eid_t>(size_t(n) + 1);
    // First touch with a static schedule: rows are spread evenly over NUMA nodes.
#pragma omp parallel for schedule(static)
    for (int64_t v = 0; v <= n; ++v) g.off[v] = 0;
#pragma omp parallel for schedule(dynamic, 1024)
    for (int64_t v = 0; v < n; ++v) {
        vid_t *b = raw.data() + pos[v], *e = raw.data() + pos[v + 1];
        std::sort(b, e);
        g.off[v] = std::unique(b, e) - b;
    }
    eid_t nnz = 0;
    for (int64_t v = 0; v < n; ++v) { const eid_t d = g.off[v]; g.off[v] = nnz; nnz += d; }
    g.off[n] = nnz;

    g.adj = Array<vid_t>(nnz);
#pragma omp parallel for schedule(static)
    for (int64_t v = 0; v < n; ++v)
        std::copy_n(raw.data() + pos[v], g.degree(v), g.adj.data() + g.off[v]);
    return g;
}
