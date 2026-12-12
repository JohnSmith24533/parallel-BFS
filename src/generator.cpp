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
// Edge i depends only on (seed, i), so the result is independent of chunking.
static void kronecker(const GraphSpec& s, Array<Edge>& e) {
    uint_fast32_t seed[5];
    make_mrg_seed(s.seed1, s.seed2, seed);
    constexpr int64_t CHUNK = 1 << 14;
    const int64_t m = e.size();
#pragma omp parallel
    {
        std::vector<packed_edge> buf(CHUNK);
#pragma omp for schedule(static)
        for (int64_t b = 0; b < m; b += CHUNK) {
            const int64_t end = std::min(b + CHUNK, m);
            generate_kronecker_range(seed, s.scale, b, end, buf.data());
            for (int64_t i = b; i < end; ++i)
                e[i] = {vid_t(get_v0_from_edge(&buf[i - b])), vid_t(get_v1_from_edge(&buf[i - b]))};
        }
    }
}

EdgeList generate(const GraphSpec& s) {
    if (s.scale < 1 || s.scale > 31) throw std::invalid_argument("scale must be in [1,31]");
    if (s.edgefactor < 1) throw std::invalid_argument("edgefactor must be positive");
    EdgeList el;
    const vid_t n = el.n = vid_t{1} << s.scale;
    switch (s.kind) {
        case GraphKind::Kron:
            el.edges = Array<Edge>(size_t(n) * s.edgefactor);
            kronecker(s, el.edges);
            break;
        case GraphKind::ER: {  // uniform endpoints, same n and m as kron
            const int64_t m = int64_t(n) * s.edgefactor;
            el.edges = Array<Edge>(m);
            const uint64_t key = mix64(s.seed1) ^ (s.seed2 << 1);
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < m; ++i) {
                const uint64_t r = mix64(key + i);
                el.edges[i] = {vid_t(r) & (n - 1), vid_t(r >> 32) & (n - 1)};
            }
            break;
        }
        case GraphKind::Grid: {  // 4-neighbour mesh, row-major ids
            const int64_t w = int64_t{1} << ((s.scale + 1) / 2), h = n / w;
            el.edges = Array<Edge>(h * (w - 1) + (h - 1) * w);
#pragma omp parallel for schedule(static)
            for (int64_t y = 0; y < h; ++y) {
                int64_t k = y * (2 * w - 1);
                for (int64_t x = 0; x < w; ++x) {
                    const vid_t v = y * w + x;
                    if (x + 1 < w) el.edges[k++] = {v, v + 1};
                    if (y + 1 < h) el.edges[k++] = {v, vid_t(v + w)};
                }
            }
            break;
        }
        case GraphKind::Star:
            el.edges = Array<Edge>(n - 1);
            for (vid_t v = 1; v < n; ++v) el.edges[v - 1] = {0, v};
            break;
        case GraphKind::Path:
            el.edges = Array<Edge>(n - 1);
            for (vid_t v = 1; v < n; ++v) el.edges[v - 1] = {v - 1, v};
            break;
    }
    return el;
}

std::vector<vid_t> sample_roots(const CSR& g, const GraphSpec& s, int count) {
    std::vector<vid_t> roots;
    // Same sampling rule as the Graph500 reference main.c.
    for (int64_t counter = 0; int(roots.size()) < count && counter < 2 * (int64_t(g.n) + count) * 16; counter += 2) {
        double d[2];
        make_random_numbers(2, s.seed1, s.seed2, counter, d);
        const vid_t r = int64_t((d[0] + d[1]) * g.n) % g.n;
        if (g.degree(r) > 0 && std::find(roots.begin(), roots.end(), r) == roots.end()) roots.push_back(r);
    }
    return roots;
}
