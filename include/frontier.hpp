#pragma once
// Building blocks shared by the parallel kernels.
#include "benchmark.hpp"
#include <algorithm>
#include <atomic>

inline void init_parents(vid_t* parent, vid_t n, vid_t root) {
#pragma omp parallel for schedule(static)
    for (int64_t v = 0; v < n; ++v) parent[v] = NO_PARENT;
    parent[root] = root;
}

// Claim v for parent u. The plain read first avoids a locked instruction for the
// large majority of edges, whose endpoint is already visited.
inline bool claim(vid_t* parent, vid_t v, vid_t u) {
    vid_t expected = NO_PARENT;
    return __atomic_load_n(&parent[v], __ATOMIC_RELAXED) == NO_PARENT &&
           __atomic_compare_exchange_n(&parent[v], &expected, u, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
}

// Vertex array with a shared append position on its own cache line.
struct Queue {
    Array<vid_t> data;
    alignas(64) std::atomic<int64_t> size{0};
    alignas(64) char pad_[1]{};
    void reserve(size_t n) { if (data.size() < n) data = Array<vid_t>(n); }
};

// Thread-local append buffer: one fetch_add on the shared queue per CAP vertices.
class LocalBuffer {
    static constexpr int CAP = 1024;
    Queue& q_;
    int n_ = 0;
    vid_t buf_[CAP];
public:
    explicit LocalBuffer(Queue& q) : q_(q) {}
    void push(vid_t v) {
        if (n_ == CAP) flush();
        buf_[n_++] = v;
    }
    void flush() {
        if (!n_) return;
        std::copy_n(buf_, n_, q_.data.data() + q_.size.fetch_add(n_, std::memory_order_relaxed));
        n_ = 0;
    }
};

// Per-thread work counters of one level.
struct alignas(64) ThreadStat { eid_t edges = 0; double busy = 0; };

// Collects per-level statistics; does nothing when no trace was requested.
class LevelTimer {
    Trace* trace_;
    std::vector<ThreadStat> stats_;
    double t0_ = 0;
public:
    explicit LevelTimer(Trace* t) : trace_(t), stats_(t ? omp_get_max_threads() : 0) {}
    void start() { if (trace_) { std::fill(stats_.begin(), stats_.end(), ThreadStat{}); t0_ = now(); } }
    double thread_begin() const { return trace_ ? now() : 0; }
    void thread_end(double begin, eid_t edges) {
        if (trace_) stats_[omp_get_thread_num()] = {edges, now() - begin};
    }
    void stop(char direction, vid_t frontier) {
        if (!trace_) return;
        LevelStat l;
        l.seconds = now() - t0_;
        l.level = int(trace_->size());
        l.direction = direction;
        l.frontier = frontier;
        eid_t maxe = 0;
        double sumt = 0, maxt = 0;
        for (const auto& s : stats_) {
            l.edges += s.edges;
            maxe = std::max(maxe, s.edges);
            sumt += s.busy;
            maxt = std::max(maxt, s.busy);
        }
        const double n = double(stats_.size());
        if (l.edges) l.edge_imbalance = maxe * n / l.edges;
        if (sumt > 0) l.time_imbalance = maxt * n / sumt;
        trace_->push_back(l);
    }
};

// Expands a frontier by splitting its *edges*, not its vertices, into equal chunks,
// so one hub can be expanded by many threads (V3, V4 and the MPI version).
class EdgeExpander {
    Array<eid_t> prefix_;  // prefix_[i] = edges of frontier[0..i)
    std::vector<eid_t> partial_;
public:
    explicit EdgeExpander(size_t n) : prefix_(n + 1) {}

    // make() is called once per thread and returns a visitor with
    //   visit(row u, neighbour v)  and  finish().
    template <class Make>
    void expand(const CSR& g, const Queue& cur, LevelTimer& timer, Make make) {
        const int64_t nf = cur.size;
        const vid_t* f = cur.data.data();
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
            auto visitor = make();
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
                    for (; e < stop; ++e) visitor.visit(u, adj[e]);
                }
            }
            visitor.finish();
            timer.thread_end(t, edges);
        }
    }

    // Shared-memory step: claim unvisited neighbours and append them to `next`.
    void step(const CSR& g, vid_t* parent, const Queue& cur, Queue& next, LevelTimer& timer) {
        struct Claimer {
            vid_t* parent;
            LocalBuffer out;
            void visit(vid_t u, vid_t v) { if (claim(parent, v, u)) out.push(v); }
            void finish() { out.flush(); }
        };
        next.size = 0;
        expand(g, cur, timer, [&] { return Claimer{parent, LocalBuffer(next)}; });
    }
};

// One bit per vertex.
inline int64_t bitmap_words(int64_t n) { return (n + 63) / 64; }
inline bool test_bit(const uint64_t* bm, vid_t v) { return bm[v >> 6] >> (v & 63) & 1; }

// The bitmap covers vertices [0, n); the queue holds ids in the same numbering.
inline void queue_to_bitmap(const Queue& q, uint64_t* bm, vid_t n) {
    const int64_t w = bitmap_words(n), nf = q.size;
#pragma omp parallel
    {
#pragma omp for schedule(static)
        for (int64_t i = 0; i < w; ++i) bm[i] = 0;
#pragma omp for schedule(static)
        for (int64_t i = 0; i < nf; ++i)
            __atomic_fetch_or(&bm[q.data[i] >> 6], uint64_t{1} << (q.data[i] & 63), __ATOMIC_RELAXED);
    }
}

inline void bitmap_to_queue(const uint64_t* bm, vid_t n, Queue& q) {
    const int64_t w = bitmap_words(n);
    q.size = 0;
#pragma omp parallel
    {
        LocalBuffer out(q);
#pragma omp for schedule(static) nowait
        for (int64_t i = 0; i < w; ++i)
            for (uint64_t b = bm[i]; b; b &= b - 1) out.push(vid_t(i * 64 + __builtin_ctzll(b)));
        out.flush();
    }
}

inline eid_t frontier_edges(const CSR& g, const Queue& q) {
    eid_t s = 0;
    const int64_t nf = q.size;
#pragma omp parallel for schedule(static) reduction(+ : s)
    for (int64_t i = 0; i < nf; ++i) s += g.degree(q.data[i]);
    return s;
}

// Bottom-up step over the rows of g: every unvisited row looks for a neighbour in
// `front` (global ids) and stops at the first hit. `found` gets one bit per row.
// Each thread owns whole bitmap words and their rows, so no atomics are needed.
struct Found { int64_t vertices; eid_t edges; };
inline Found bottom_up_step(const CSR& g, vid_t* parent, const uint64_t* front, uint64_t* found, LevelTimer& timer) {
    const int64_t w = bitmap_words(g.n);
    int64_t vertices = 0;
    eid_t degrees = 0;
#pragma omp parallel reduction(+ : vertices, degrees)
    {
        const double t = timer.thread_begin();
        eid_t examined = 0;
#pragma omp for schedule(dynamic, 64) nowait
        for (int64_t i = 0; i < w; ++i) {
            uint64_t bits = 0;
            const vid_t first = vid_t(i * 64), last = vid_t(std::min<int64_t>(g.n, (i + 1) * 64));
            for (vid_t v = first; v < last; ++v) {
                if (parent[v] != NO_PARENT) continue;
                const eid_t b = g.off[v], end = g.off[v + 1];
                eid_t e = b;
                for (; e < end; ++e) {
                    const vid_t u = g.adj[e];
                    if (test_bit(front, u)) {
                        parent[v] = u;
                        bits |= uint64_t{1} << (v - first);
                        ++vertices;
                        degrees += end - b;
                        ++e;
                        break;
                    }
                }
                examined += e - b;
            }
            found[i] = bits;
        }
        timer.thread_end(t, examined);
    }
    return {vertices, degrees};
}
