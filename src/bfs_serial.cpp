// V0: textbook queue-based top-down BFS. Baseline for every speedup number.
#include "benchmark.hpp"
#include <algorithm>

void bfs_serial(const CSR& g, vid_t root, vid_t* parent, const Options&, Trace* trace) {
    std::fill_n(parent, g.n, NO_PARENT);
    static thread_local Array<vid_t> queue;  // reused across roots
    if (queue.size() < g.n) queue = Array<vid_t>(g.n);

    size_t head = 0, tail = 0;
    queue[tail++] = root;
    parent[root] = root;
    for (int level = 0; head < tail; ++level) {
        const double t0 = trace ? now() : 0;
        const size_t first = head, last = tail;
        for (; head < last; ++head) {
            const vid_t u = queue[head];
            for (eid_t e = g.off[u]; e < g.off[u + 1]; ++e) {
                const vid_t v = g.adj[e];
                if (parent[v] == NO_PARENT) {
                    parent[v] = u;
                    queue[tail++] = v;
                }
            }
        }
        if (trace) {
            const double t1 = now();
            eid_t edges = 0;
            for (size_t i = first; i < last; ++i) edges += g.degree(queue[i]);
            trace->push_back({.level = level, .frontier = vid_t(last - first), .edges = edges, .seconds = t1 - t0});
        }
    }
}
