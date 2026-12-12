#include "graph.hpp"
#include <algorithm>
#include <stdexcept>
extern "C" {
#include "graph_generator.h"
#include "make_graph.h"
#include "utils.h"
}

GraphKind parse_kind(const std::string& s) {
    for (auto k : {GraphKind::Kron, GraphKind::ER, GraphKind::Grid, GraphKind::Star, GraphKind::Path})
        if (s == kind_name(k)) return k;
    throw std::invalid_argument("unknown graph: " + s);
}

const char* kind_name(GraphKind k) {
    switch (k) {
        case GraphKind::Kron: return "kron";
        case GraphKind::ER:   return "er";
        case GraphKind::Grid: return "grid";
        case GraphKind::Star: return "star";
        case GraphKind::Path: return "path";
    }
    return "?";
}

// Official Graph500 generator (A,B,C,D = .57,.19,.19,.05, vertex scrambling on).
static void kronecker(const GraphSpec& s, int64_t first, int64_t last, Edge* out) {
    uint_fast32_t seed[5];
    make_mrg_seed(s.seed1, s.seed2, seed);
    constexpr int64_t CHUNK = 1 << 14;
#pragma omp parallel
    {
        std::vector<packed_edge> buf(CHUNK);
#pragma omp for schedule(static)
        for (int64_t b = first; b < last; b += CHUNK) {
            const int64_t end = std::min(b + CHUNK, last);
            generate_kronecker_range(seed, s.scale, b, end, buf.data());
            for (int64_t i = b; i < end; ++i)
                out[i - first] = {vid_t(get_v0_from_edge(&buf[i - b])), vid_t(get_v1_from_edge(&buf[i - b]))};
        }
    }
}

static int64_t grid_width(const GraphSpec& s) { return int64_t{1} << ((s.scale + 1) / 2); }

int64_t edge_count(const GraphSpec& s) {
    if (s.scale < 1 || s.scale > 31) throw std::invalid_argument("scale must be in [1,31]");
    if (s.edgefactor < 1) throw std::invalid_argument("edgefactor must be positive");
    const int64_t n = int64_t{1} << s.scale;
    switch (s.kind) {
        case GraphKind::Kron:
        case GraphKind::ER: return n * s.edgefactor;
        case GraphKind::Grid: { const int64_t w = grid_width(s), h = n / w; return h * (w - 1) + (h - 1) * w; }
        case GraphKind::Star:
        case GraphKind::Path: return n - 1;
    }
    return 0;
}

void generate_range(const GraphSpec& s, int64_t first, int64_t last, Edge* out) {
    const int64_t n = int64_t{1} << s.scale;
    auto fill = [&](auto edge) {
#pragma omp parallel for schedule(static)
        for (int64_t i = first; i < last; ++i) out[i - first] = edge(i);
    };
    switch (s.kind) {
        case GraphKind::Kron: kronecker(s, first, last, out); break;
        case GraphKind::ER: {  // uniform endpoints, same n and m as kron
            const uint64_t key = mix64(s.seed1) ^ (s.seed2 << 1);
            fill([=](int64_t i) {
                const uint64_t r = mix64(key + i);
                return Edge{vid_t(r & (n - 1)), vid_t((r >> 32) & (n - 1))};
            });
            break;
        }
        case GraphKind::Grid: {  // 4-neighbour mesh, row-major ids
            const int64_t w = grid_width(s), h = n / w, row = 2 * w - 1;  // edges that start in a row
            fill([=](int64_t i) {
                const int64_t y = i / row, r = i % row;
                if (y == h - 1) return Edge{vid_t(y * w + r), vid_t(y * w + r + 1)};  // last row: horizontal only
                const int64_t x = r / 2, v = y * w + x;
                const bool down = r % 2 || x == w - 1;
                return Edge{vid_t(v), vid_t(down ? v + w : v + 1)};
            });
            break;
        }
        case GraphKind::Star: fill([](int64_t i) { return Edge{0, vid_t(i + 1)}; }); break;
        case GraphKind::Path: fill([](int64_t i) { return Edge{vid_t(i), vid_t(i + 1)}; }); break;
    }
}

EdgeList generate(const GraphSpec& s) {
    EdgeList el;
    el.edges = Array<Edge>(edge_count(s));
    el.n = vid_t{1} << s.scale;
    generate_range(s, 0, el.edges.size(), el.edges.data());
    return el;
}

std::vector<vid_t> sample_roots(const GraphSpec& s, int count, const std::function<bool(vid_t)>& has_edges) {
    std::vector<vid_t> roots;
    const int64_t n = int64_t{1} << s.scale;
    // Same sampling rule as the Graph500 reference main.c.
    for (int64_t counter = 0; int(roots.size()) < count && counter < 2 * (n + count) * 16; counter += 2) {
        double d[2];
        make_random_numbers(2, s.seed1, s.seed2, counter, d);
        const vid_t r = int64_t((d[0] + d[1]) * n) % n;
        if (std::find(roots.begin(), roots.end(), r) == roots.end() && has_edges(r)) roots.push_back(r);
    }
    return roots;
}

std::vector<vid_t> sample_roots(const CSR& g, const GraphSpec& s, int count) {
    return sample_roots(s, count, [&](vid_t v) { return g.degree(v) > 0; });
}
