#include "bfs.hpp"
#include <stdexcept>

const std::vector<Algorithm> ALGORITHMS = {
    {"serial", bfs_serial, false},
};

const Algorithm& find_algorithm(const std::string& name) {
    for (const auto& a : ALGORITHMS)
        if (name == a.name) return a;
    throw std::invalid_argument("unknown algorithm: " + name);
}
