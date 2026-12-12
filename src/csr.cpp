#include "graph.hpp"
#include <algorithm>
#include <atomic>

// each(i, emit) calls emit(row, neighbour) for the arcs contributed by input i.
template <class Each>
static CSR build(vid_t n, int64_t m, Each each) {
    Array<eid_t> pos(size_t(n) + 1);
#pragma omp parallel for schedule(static)
    for (int64_t v = 0; v <= n; ++v) pos[v] = 0;
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < m; ++i) {
        each(i, [&](vid_t u, vid_t) { __atomic_fetch_add(&pos[u], 1, __ATOMIC_RELAXED); });
    }
    eid_t sum = 0;
    for (int64_t v = 0; v <= n; ++v) { sum += pos[v]; pos[v] = sum; }  // end of each row

    Array<vid_t> raw(sum);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < m; ++i) {
        each(i, [&](vid_t u, vid_t v) { raw[__atomic_sub_fetch(&pos[u], 1, __ATOMIC_RELAXED)] = v; });
    }
    // pos[v] is now the start of row v. Sorting makes the CSR independent of the
    // thread interleaving above.
    static std::atomic<uint64_t> next_id{1};
    CSR g;
    g.id = next_id++;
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

CSR build_csr(const EdgeList& el) {
    return build(el.n, el.edges.size(), [&](int64_t i, auto emit) {
        const auto [u, v] = el.edges[i];
        if (u == v) return;
        emit(u, v);
        emit(v, u);
    });
}

CSR build_csr_from_arcs(vid_t rows, const Edge* arcs, int64_t count) {
    return build(rows, count, [&](int64_t i, auto emit) { emit(arcs[i].u, arcs[i].v); });
}
