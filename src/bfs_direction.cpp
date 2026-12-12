// V4: direction-optimizing BFS (Beamer, Asanovic, Patterson, SC'12).
// Small frontiers use V3's top-down step. When the frontier holds a large share
// of the unexplored edges, each unvisited vertex instead looks for any parent in
// the frontier and stops at the first hit, skipping most of the edges.
#include "frontier.hpp"

namespace {

struct Workspace {
    vid_t n = 0;
    Queue cur, next;
    Array<uint64_t> front, found;  // one bit per vertex
    std::unique_ptr<EdgeExpander> expander;
    void reserve(vid_t want) {
        if (n >= want) return;
        n = want;
        cur.reserve(n);
        next.reserve(n);
        front = Array<uint64_t>(words(n));
        found = Array<uint64_t>(words(n));
        expander = std::make_unique<EdgeExpander>(n);
    }
    static int64_t words(vid_t n) { return (int64_t(n) + 63) / 64; }
};

eid_t frontier_edges(const CSR& g, const Queue& q) {
    eid_t s = 0;
    const int64_t nf = q.size;
#pragma omp parallel for schedule(static) reduction(+ : s)
    for (int64_t i = 0; i < nf; ++i) s += g.degree(q.data[i]);
    return s;
}

void queue_to_bitmap(const Queue& q, uint64_t* bm, vid_t n) {
    const int64_t w = Workspace::words(n), nf = q.size;
#pragma omp parallel
    {
#pragma omp for schedule(static)
        for (int64_t i = 0; i < w; ++i) bm[i] = 0;
#pragma omp for schedule(static)
        for (int64_t i = 0; i < nf; ++i)
            __atomic_fetch_or(&bm[q.data[i] >> 6], uint64_t{1} << (q.data[i] & 63), __ATOMIC_RELAXED);
    }
}

void bitmap_to_queue(const uint64_t* bm, vid_t n, Queue& q) {
    const int64_t w = Workspace::words(n);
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

struct Found { int64_t vertices; eid_t edges; };

// Each thread owns whole bitmap words and their vertices: no atomics needed.
Found bottom_up_step(const CSR& g, vid_t* parent, const uint64_t* front, uint64_t* found, LevelTimer& timer) {
    const int64_t w = Workspace::words(g.n);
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
                    if (front[u >> 6] >> (u & 63) & 1) {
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

}  // namespace

void bfs_direction(const CSR& g, vid_t root, vid_t* parent, const Options& opt, Trace* trace) {
    static Workspace ws;
    ws.reserve(g.n);
    init_parents(parent, g.n, root);
    ws.cur.data[0] = root;
    ws.cur.size = 1;
    LevelTimer timer(trace);

    int64_t nf = 1, previous = 0;               // frontier size, now and one level ago
    eid_t mf = g.degree(root);                  // edges leaving the frontier
    eid_t unexplored = g.nnz();                 // edges of vertices not yet expanded
    bool bottom_up = false;

    while (nf > 0) {
        timer.start();
        const bool growing = nf > previous;
        // Requiring growth keeps the tiny last levels from triggering a full scan.
        if (!bottom_up && growing && opt.alpha > 0 && mf > unexplored / opt.alpha) {
            queue_to_bitmap(ws.cur, ws.front.data(), g.n);
            bottom_up = true;
        } else if (bottom_up && !growing && nf < g.n / opt.beta) {
            bitmap_to_queue(ws.front.data(), g.n, ws.cur);
            bottom_up = false;
        }
        unexplored -= mf;
        previous = nf;
        if (bottom_up) {
            const Found f = bottom_up_step(g, parent, ws.front.data(), ws.found.data(), timer);
            std::swap(ws.front, ws.found);
            nf = f.vertices;
            mf = f.edges;
        } else {
            ws.expander->step(g, parent, ws.cur, ws.next, timer);
            std::swap(ws.cur.data, ws.next.data);
            ws.cur.size = ws.next.size.load();
            nf = ws.cur.size;
            mf = frontier_edges(g, ws.cur);
        }
        timer.stop(bottom_up ? 'B' : 'T', vid_t(previous));
    }
}
