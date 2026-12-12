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
        front = Array<uint64_t>(bitmap_words(n));
        found = Array<uint64_t>(bitmap_words(n));
        expander = std::make_unique<EdgeExpander>(n);
    }
};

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
