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

// Top-down step that splits the *edges* of the frontier, not its vertices, into
// equal chunks, so one hub can be expanded by many threads (used by V3 and V4).
class EdgeExpander {
    Array<eid_t> prefix_;  // prefix_[i] = edges of frontier[0..i)
    std::vector<eid_t> partial_;
public:
    explicit EdgeExpander(size_t n) : prefix_(n + 1) {}
    // Expands `cur`, appends discovered vertices to `next` (emptied first).
    void step(const CSR& g, vid_t* parent, const Queue& cur, Queue& next, LevelTimer& timer);
};
