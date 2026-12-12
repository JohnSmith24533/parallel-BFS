#pragma once
// Distributed graph and BFS: 1-D block partition of the vertices over MPI ranks,
// OpenMP threads inside each rank.
#include "frontier.hpp"
#include <mpi.h>

// Vertices are split in whole 64-vertex words so that every bitmap word has one owner.
// The Graph500 generator scrambles vertex ids, so blocks get a similar share of hubs.
struct Partition {
    int64_t n = 0;
    int64_t words_per_rank = 1;
    Partition() = default;
    Partition(int64_t n, int ranks) : n(n), words_per_rank((bitmap_words(n) + ranks - 1) / ranks) {}
    int64_t first(int rank) const { return std::min(n, rank * words_per_rank * 64); }
    int owner(vid_t v) const { return int((v >> 6) / words_per_rank); }
};

struct DistGraph {
    Partition part;
    vid_t first = 0;      // global id of local row 0
    CSR local;            // rows: owned vertices; neighbours: global ids
    eid_t global_nnz = 0;
};
DistGraph build_distributed(const GraphSpec& spec, MPI_Comm comm);

// Times are means over ranks; compute + wait + comm is the level's wall time.
struct DistLevel {
    char direction = 'T';
    int64_t frontier = 0;
    double compute = 0;
    double wait = 0;      // load imbalance: idle time before a collective
    double comm = 0;
    int64_t bytes = 0;    // payload sent between ranks, all ranks together
};

class DistBfs {
public:
    DistBfs(const DistGraph& g, MPI_Comm comm);
    // parent[] covers the owned vertices and holds global ids.
    void run(vid_t root, vid_t* parent, const Options& opt, std::vector<DistLevel>* trace);

private:
    void top_down(vid_t* parent);
    void share_frontier();

    const DistGraph& g_;
    MPI_Comm comm_;
    int rank_, ranks_;
    Queue cur_, next_;                  // local row indices
    Array<uint64_t> seen_;              // all vertices: visited, or already reported to the owner
    Array<uint64_t> front_;             // all vertices: current frontier (bottom-up)
    Array<uint64_t> found_;             // owned vertices
    EdgeExpander expander_;
    LevelTimer no_timer_{nullptr};
    std::vector<std::vector<std::vector<uint64_t>>> out_;  // [thread][destination]: v << 32 | parent
    std::vector<int> send_count_, send_disp_, recv_count_, recv_disp_, word_count_, word_disp_;
    std::vector<uint64_t> send_, recv_;

    // Phase clock; barriers are inserted only when tracing, to separate wait from comm.
    void lap(double DistLevel::* phase);
    void before_comm();
    bool tracing_ = false;
    double clock_ = 0;
    DistLevel level_;
};
