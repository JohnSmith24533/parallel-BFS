#pragma once
// Validation, golden comparison and timing helpers.
#include "bfs.hpp"
#include <chrono>
#include <fstream>
#include <map>

inline double now() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// Values that any correct BFS must reproduce, whatever parents it picked.
struct Summary {
    vid_t reached = 0;      // vertices in the BFS tree, root included
    int depth = 0;          // eccentricity of the root
    eid_t edges = 0;        // unique undirected edges inside the component (TEPS numerator)
    uint64_t hash = 0;      // sum over reached v of mix64(v << 32 | depth(v)), mod 2^64
    bool operator==(const Summary&) const = default;
};

// Graph500-style checks on a parent array. Returns "" if valid, else the reason.
// The checks together prove depth(v) equals the true distance for every v.
std::string validate(const CSR& g, vid_t root, const vid_t* parent, Summary& out);

// Golden reference (golden/golden.tsv) and csv output, shared by both drivers.
using GoldenMap = std::map<std::string, Summary>;
std::string golden_key(const GraphSpec& s, vid_t root);
GoldenMap load_golden(const std::string& path);
// Returns "" if s equals the golden row for this graph and root, else the reason.
std::string check_golden(const GoldenMap& golden, const GraphSpec& g, vid_t root, const Summary& s);
std::ofstream open_csv(const std::string& path, const char* header);  // appends; writes the header once
