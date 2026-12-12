#include "bfs.hpp"
#include <stdexcept>

const std::vector<Algorithm> ALGORITHMS = {
    {"serial", bfs_serial, false},       // V0
    {"omp", bfs_omp, true},              // V1
    {"local", bfs_local, true},          // V2
    {"edge", bfs_edge, true},            // V3
    {"direction", bfs_direction, true},  // V4
#ifdef WITH_CUDA
    {"cuda-td", bfs_cuda_topdown, true, &cuda_seconds},  // V5 without bottom-up
    {"cuda", bfs_cuda, true, &cuda_seconds},             // V5
#endif
};

const Algorithm& find_algorithm(const std::string& name) {
    for (const auto& a : ALGORITHMS)
        if (name == a.name) return a;
    throw std::invalid_argument("unknown algorithm: " + name);
}
