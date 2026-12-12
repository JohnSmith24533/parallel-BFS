#pragma once
// BFS kernels share one interface so the verifier and the benchmark treat
// every version identically. Add a version by adding a row to ALGORITHMS.
#include "graph.hpp"

struct LevelStat {
    int level = 0;
    vid_t frontier = 0;      // vertices expanded at this level
    eid_t edges = 0;         // adjacency entries examined
    double seconds = 0;
};
using Trace = std::vector<LevelStat>;

// parent[] has g.n entries and is fully initialised by the kernel (timed, as in
// Graph500 kernel 2). parent[root] == root; unreached vertices are NO_PARENT.
// trace may be null, in which case the kernel must not collect statistics.
using BfsFn = void (*)(const CSR& g, vid_t root, vid_t* parent, Trace* trace);

struct Algorithm {
    const char* name;
    BfsFn run;
    bool parallel;
};
extern const std::vector<Algorithm> ALGORITHMS;
const Algorithm& find_algorithm(const std::string& name);

void bfs_serial(const CSR&, vid_t, vid_t*, Trace*);  // V0
