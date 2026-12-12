#pragma once
// BFS kernels share one interface so the verifier and the benchmark treat
// every version identically. Add a version by adding a row to ALGORITHMS.
#include "graph.hpp"
#include <omp.h>

struct Options {
    // Loop schedule for the vertex-centric versions (V1, V2).
    omp_sched_t sched = omp_sched_dynamic;
    int chunk = 64;  // 0 = OpenMP default for that schedule
    // Direction switching (V4), after Beamer et al. SC'12. alpha = 0: never go bottom-up.
    double alpha = 15;
    double beta = 18;
};

struct LevelStat {
    int level = 0;
    char direction = 'T';    // T = top-down, B = bottom-up
    vid_t frontier = 0;      // vertices expanded at this level
    eid_t edges = 0;         // adjacency entries examined
    double seconds = 0;
    double edge_imbalance = 1;  // max / mean over threads of edges examined
    double time_imbalance = 1;  // max / mean over threads of time spent in the work loop
};
using Trace = std::vector<LevelStat>;

// parent[] has g.n entries and is fully initialised by the kernel (timed, as in
// Graph500 kernel 2). parent[root] == root; unreached vertices are NO_PARENT.
// trace may be null, in which case the kernel must not collect statistics.
using BfsFn = void (*)(const CSR& g, vid_t root, vid_t* parent, const Options& opt, Trace* trace);

struct Algorithm {
    const char* name;
    BfsFn run;
    bool parallel;
    const double* device_seconds = nullptr;  // if set, the kernel reports its own time here
};
extern const std::vector<Algorithm> ALGORITHMS;
const Algorithm& find_algorithm(const std::string& name);

void bfs_serial(const CSR&, vid_t, vid_t*, const Options&, Trace*);     // V0
void bfs_omp(const CSR&, vid_t, vid_t*, const Options&, Trace*);        // V1
void bfs_local(const CSR&, vid_t, vid_t*, const Options&, Trace*);      // V2
void bfs_edge(const CSR&, vid_t, vid_t*, const Options&, Trace*);       // V3
void bfs_direction(const CSR&, vid_t, vid_t*, const Options&, Trace*);  // V4
// V5: V4 on one GPU. cuda_seconds excludes copying parent[] back to the host;
// bfs_cuda_topdown never goes bottom-up and is the GPU counterpart of V3.
void bfs_cuda(const CSR&, vid_t, vid_t*, const Options&, Trace*);
void bfs_cuda_topdown(const CSR&, vid_t, vid_t*, const Options&, Trace*);
extern double cuda_seconds;
