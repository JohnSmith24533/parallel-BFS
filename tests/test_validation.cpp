// Tests the tests: known answers for analytic graphs, and proof that the
// validator rejects each kind of corrupted BFS tree.
#include "benchmark.hpp"
#include <cstdio>
#include <functional>

static int failures = 0;
static void expect(bool ok, const std::string& what) {
    printf("  %s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
    failures += !ok;
}

static CSR make(GraphKind k, int scale, int ef = 16) {
    GraphSpec s;
    s.kind = k; s.scale = scale; s.edgefactor = ef;
    return build_csr(generate(s));
}
static CSR from_edges(vid_t n, std::vector<Edge> e) {
    EdgeList el;
    el.n = n;
    el.edges = Array<Edge>(e.size());
    std::copy(e.begin(), e.end(), el.edges.begin());
    return build_csr(el);
}

static void known(const char* name, const CSR& g, vid_t root, const std::function<int(vid_t)>& depth) {
    Summary want;  // built from the closed-form depth, not from any BFS
    for (vid_t v = 0; v < g.n; ++v) {
        const int d = depth(v);
        if (d < 0) continue;
        ++want.reached;
        want.depth = std::max(want.depth, d);
        want.edges += g.degree(v);
        want.hash += mix64(uint64_t(v) << 32 | uint32_t(d));
    }
    want.edges /= 2;
    for (const auto& a : ALGORITHMS) {
        std::vector<vid_t> p(g.n);
        a.run(g, root, p.data(), {}, nullptr);
        Summary got;
        const std::string err = validate(g, root, p.data(), got);
        expect(err.empty() && got == want, std::string(a.name) + " on " + name + (err.empty() ? "" : ": " + err));
    }
}

int main() {
    puts("[CSR]");
    {
        const CSR g = from_edges(4, {{0, 1}, {1, 0}, {0, 1}, {2, 2}, {1, 2}});
        expect(g.nnz() == 4 && g.degree(0) == 1 && g.degree(1) == 2 && g.degree(2) == 1 && g.degree(3) == 0,
               "duplicates and self loops removed, symmetric");
    }
    puts("[known answers]");
    known("path, root at end", make(GraphKind::Path, 10), 0, [](vid_t v) { return int(v); });
    known("path, root in middle", make(GraphKind::Path, 10), 500, [](vid_t v) { return std::abs(int(v) - 500); });
    known("star, root at hub", make(GraphKind::Star, 12), 0, [](vid_t v) { return v ? 1 : 0; });
    known("star, root at leaf", make(GraphKind::Star, 12), 7, [](vid_t v) { return v == 7 ? 0 : v == 0 ? 1 : 2; });
    known("grid 128x64 (Manhattan distance)", make(GraphKind::Grid, 13), 128 * 10 + 20, [](vid_t v) {
        return std::abs(int(v / 128) - 10) + std::abs(int(v % 128) - 20);
    });
    known("two components", from_edges(6, {{0, 1}, {1, 2}, {3, 4}, {4, 5}}), 0, [](vid_t v) { return v < 3 ? int(v) : -1; });
    known("isolated root", from_edges(3, {{1, 2}}), 0, [](vid_t v) { return v ? -1 : 0; });
    {
        std::vector<Edge> e;
        for (vid_t u = 0; u < 200; ++u) for (vid_t v = 0; v < u; ++v) e.push_back({u, v});
        known("complete K200", from_edges(200, e), 3, [](vid_t v) { return v != 3; });
        e.clear();
        for (vid_t v = 1; v < 4095; ++v) e.push_back({(v - 1) / 2, v});
        known("binary tree", from_edges(4095, e), 0, [](vid_t v) { return 31 - __builtin_clz(v + 1); });
    }

    puts("[validator rejects corrupted trees]");
    const CSR g = make(GraphKind::Kron, 12);
    const vid_t root = sample_roots(g, GraphSpec{.scale = 12}, 1)[0];
    std::vector<vid_t> good(g.n);
    bfs_serial(g, root, good.data(), {}, nullptr);
    std::vector<int> depth(g.n, -1);
    for (vid_t v = 0; v < g.n; ++v) {
        if (good[v] == NO_PARENT) continue;
        int d = 0;
        for (vid_t x = v; x != root; x = good[x]) ++d;
        depth[v] = d;
    }
    std::vector<bool> has_child(g.n);
    for (vid_t v = 0; v < g.n; ++v) if (good[v] != NO_PARENT && v != root) has_child[good[v]] = true;
    auto adjacent = [&](vid_t a, vid_t b) {
        for (eid_t e = g.off[a]; e < g.off[a + 1]; ++e) if (g.adj[e] == b) return true;
        return false;
    };
    // Apply `f` and require the specific rejection reason that f should trigger.
    auto corrupt = [&](const char* what, const char* reason, const std::function<bool(std::vector<vid_t>&)>& f) {
        auto p = good;
        Summary s;
        const bool applied = f(p);
        const std::string err = applied ? validate(g, root, p.data(), s) : "mutation not applicable";
        expect(err == reason, std::string(what) + " -> \"" + err + "\"");
    };
    corrupt("root lost", "root is not its own parent", [&](auto& p) { p[root] = NO_PARENT; return true; });
    corrupt("parent out of range", "parent id out of range", [&](auto& p) {
        for (vid_t v = 0; v < g.n; ++v) if (v != root && p[v] != NO_PARENT) { p[v] = g.n; return true; }
        return false; });
    corrupt("two-vertex cycle", "parent chain does not reach the root", [&](auto& p) {
        for (vid_t v = 0; v < g.n; ++v) if (depth[v] >= 2) { p[p[v]] = v; return true; }
        return false; });
    corrupt("parent is an unreached vertex", "parent chain does not reach the root", [&](auto& p) {
        for (vid_t v = 0; v < g.n; ++v) if (v != root && has_child[v]) { p[v] = NO_PARENT; return true; }
        return false; });
    corrupt("parent at right depth but not a neighbour", "tree edge is not a graph edge", [&](auto& p) {
        for (vid_t v = 0; v < g.n; ++v) if (depth[v] == 2)
            for (vid_t u = 0; u < g.n; ++u) if (depth[u] == 1 && !adjacent(u, v)) { p[v] = u; return true; }
        return false; });
    corrupt("leaf vertex missed", "edge joins reached and unreached vertices", [&](auto& p) {
        for (vid_t v = 0; v < g.n; ++v) if (v != root && p[v] != NO_PARENT && !has_child[v]) { p[v] = NO_PARENT; return true; }
        return false; });
    {   // A valid spanning tree that is not a BFS tree: ring entered one way round.
        const CSR ring = from_edges(8, {{0,1},{1,2},{2,3},{3,4},{4,5},{5,6},{6,7},{7,0}});
        std::vector<vid_t> p{0, 0, 1, 2, 3, 4, 5, 6};
        Summary s;
        const std::string err = validate(ring, 0, p.data(), s);
        expect(err == "edge spans more than one level", "non-shortest tree -> \"" + err + "\"");
    }
    printf("%s\n", failures ? "UNIT TESTS FAILED" : "all unit tests passed");
    return failures != 0;
}
