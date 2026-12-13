#include "benchmark.hpp"
#include <sstream>
#include <stdexcept>

std::string golden_key(const GraphSpec& s, vid_t root) {
    std::ostringstream o;
    o << kind_name(s.kind) << ' ' << s.scale << ' ' << s.edgefactor << ' ' << root;
    return o.str();
}

GoldenMap load_golden(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    GoldenMap m;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream f(line);
        std::string kind, scale, ef, root;
        Summary s;
        if (!(f >> kind >> scale >> ef >> root >> s.reached >> s.depth >> s.edges >> s.hash))
            throw std::runtime_error("bad golden row: " + line);
        m[kind + ' ' + scale + ' ' + ef + ' ' + root] = s;
    }
    return m;
}

std::string check_golden(const GoldenMap& golden, const GraphSpec& g, vid_t root, const Summary& s) {
    const auto it = golden.find(golden_key(g, root));
    if (it == golden.end()) return "no golden entry";
    return it->second == s ? "" : "differs from golden reference";
}

std::ofstream open_csv(const std::string& path, const char* header) {
    const bool fresh = !std::ifstream(path).good();
    std::ofstream f(path, std::ios::app);
    if (!f) throw std::runtime_error("cannot write " + path);
    if (fresh) f << header << '\n';
    return f;
}
