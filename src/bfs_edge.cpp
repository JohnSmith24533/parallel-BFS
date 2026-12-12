// V3: edge-centric work division. A prefix sum over frontier degrees maps the
// level's edges to [0, E); threads take fixed-size edge ranges, and a range may
// start or end in the middle of a vertex. The division itself is EdgeExpander in
// frontier.hpp, because V4 and the MPI version reuse it.
#include "frontier.hpp"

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
