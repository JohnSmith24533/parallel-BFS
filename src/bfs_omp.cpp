// V1: level-synchronous BFS. Frontier vertices are shared among threads by an
// OpenMP loop; every discovered vertex is appended with its own atomic increment
// of one shared tail, which is the synchronisation cost V2 removes.
#include "frontier.hpp"

void bfs_omp(const CSR& g, vid_t root, vid_t* parent, const Options& opt, Trace* trace) {
    static Queue cur, next;
    cur.reserve(g.n);
    next.reserve(g.n);
    omp_set_schedule(opt.sched, opt.chunk);
    init_parents(parent, g.n, root);
    cur.data[0] = root;
    cur.size = 1;
    LevelTimer timer(trace);

    while (const int64_t nf = cur.size) {
        timer.start();
        next.size = 0;
#pragma omp parallel
        {
            const double t = timer.thread_begin();
            eid_t edges = 0;
#pragma omp for schedule(runtime) nowait
            for (int64_t i = 0; i < nf; ++i) {
                const vid_t u = cur.data[i];
                const eid_t end = g.off[u + 1];
                for (eid_t e = g.off[u]; e < end; ++e) {
                    const vid_t v = g.adj[e];
                    if (claim(parent, v, u)) next.data[next.size.fetch_add(1, std::memory_order_relaxed)] = v;
                }
                edges += end - g.off[u];
            }
            timer.thread_end(t, edges);
        }
        timer.stop('T', nf);
        std::swap(cur.data, next.data);
        cur.size = next.size.load();
    }
}
