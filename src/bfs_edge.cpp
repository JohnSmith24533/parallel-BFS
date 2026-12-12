// V3: edge-centric work division. A prefix sum over frontier degrees maps the
// level's edges to [0, E); threads take fixed-size edge ranges, and a range may
// start or end in the middle of a vertex.
#include "frontier.hpp"

void EdgeExpander::step(const CSR& g, vid_t* parent, const Queue& cur, Queue& next, LevelTimer& timer) {
    const int64_t nf = cur.size;
    const vid_t* f = cur.data.data();
    next.size = 0;
    alignas(64) std::atomic<eid_t> cursor{0};
    eid_t total = 0, chunk = 0;
    partial_.assign(omp_get_max_threads() + 1, 0);

#pragma omp parallel
    {
        const int T = omp_get_num_threads(), id = omp_get_thread_num();
        // Two-pass prefix sum: per-block sums, then offsets.
        const int64_t lo = nf * id / T, hi = nf * (id + 1) / T;
        eid_t s = 0;
        for (int64_t i = lo; i < hi; ++i) { prefix_[i] = s; s += g.degree(f[i]); }
        partial_[id + 1] = s;
#pragma omp barrier
#pragma omp single
        {
            for (int t = 0; t < T; ++t) partial_[t + 1] += partial_[t];
            total = partial_[T];
            prefix_[nf] = total;
            // ~32 chunks per thread absorbs speed differences; the floor bounds claim overhead.
            chunk = std::max<eid_t>(1024, total / (int64_t(T) * 32));
        }
        const eid_t base = partial_[id];
        if (base) for (int64_t i = lo; i < hi; ++i) prefix_[i] += base;
#pragma omp barrier

        const double t = timer.thread_begin();
        LocalBuffer out(next);
        eid_t edges = 0;
        for (eid_t b; (b = cursor.fetch_add(chunk, std::memory_order_relaxed)) < total;) {
            const eid_t end = std::min(b + chunk, total);
            edges += end - b;
            // Vertex that owns edge b: last i with prefix_[i] <= b.
            int64_t i = std::upper_bound(prefix_.data(), prefix_.data() + nf, b) - prefix_.data() - 1;
            for (eid_t e = b; e < end; ++i) {
                const vid_t u = f[i];
                const eid_t stop = std::min(end, prefix_[i + 1]);
                const vid_t* adj = g.adj.data() + (g.off[u] - prefix_[i]);
                for (; e < stop; ++e)
                    if (claim(parent, adj[e], u)) out.push(adj[e]);
            }
        }
        out.flush();
        timer.thread_end(t, edges);
    }
}

void bfs_edge(const CSR& g, vid_t root, vid_t* parent, const Options&, Trace* trace) {
    static Queue cur, next;
    cur.reserve(g.n);
    next.reserve(g.n);
    static std::unique_ptr<EdgeExpander> expander;
    static vid_t capacity = 0;
    if (capacity < g.n) { expander = std::make_unique<EdgeExpander>(g.n); capacity = g.n; }
    init_parents(parent, g.n, root);
    cur.data[0] = root;
    cur.size = 1;
    LevelTimer timer(trace);

    while (const int64_t nf = cur.size) {
        timer.start();
        expander->step(g, parent, cur, next, timer);
        timer.stop('T', nf);
        std::swap(cur.data, next.data);
        cur.size = next.size.load();
    }
}
