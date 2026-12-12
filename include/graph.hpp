#pragma once
// Graph types, generators and CSR construction.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <new>
#include <string>
#include <sys/mman.h>
#include <vector>

using vid_t = uint32_t;  // vertex id  (scale <= 31)
using eid_t = int64_t;   // edge index
inline constexpr vid_t NO_PARENT = UINT32_MAX;

// Uninitialised, huge-page-advised array. Pages are placed by whichever thread
// touches them first, so NUMA placement is decided by the code that fills it.
template <class T>
class Array {
    struct Free { void operator()(T* p) const { std::free(p); } };
    std::unique_ptr<T[], Free> p_;
    size_t n_ = 0;
public:
    Array() = default;
    explicit Array(size_t n) : n_(n) {
        constexpr size_t A = size_t{1} << 21;
        const size_t bytes = (n * sizeof(T) + A - 1) / A * A;
        void* p = std::aligned_alloc(A, bytes ? bytes : A);
        if (!p) throw std::bad_alloc();
        madvise(p, bytes, MADV_HUGEPAGE);
        p_.reset(static_cast<T*>(p));
    }
    T* data() { return p_.get(); }
    const T* data() const { return p_.get(); }
    size_t size() const { return n_; }
    T& operator[](size_t i) { return p_[i]; }
    const T& operator[](size_t i) const { return p_[i]; }
    T* begin() { return p_.get(); }
    T* end() { return p_.get() + n_; }
};

struct Edge { vid_t u, v; };

struct EdgeList {
    vid_t n = 0;
    Array<Edge> edges;
};

enum class GraphKind { Kron, ER, Grid, Star, Path };

struct GraphSpec {
    GraphKind kind = GraphKind::Kron;
    int scale = 16;        // n = 2^scale
    int edgefactor = 16;   // kron / er only
    uint64_t seed1 = 2, seed2 = 3;  // Graph500 reference defaults
};

GraphKind parse_kind(const std::string& s);
const char* kind_name(GraphKind k);

// Edge i depends only on (spec, i), so any range can be generated anywhere: each MPI
// rank produces its own slice and the union is identical to the full edge list.
int64_t edge_count(const GraphSpec& spec);
void generate_range(const GraphSpec& spec, int64_t first, int64_t last, Edge* out);
EdgeList generate(const GraphSpec& spec);

// Symmetric CSR: self loops and duplicate edges removed, neighbours sorted.
struct CSR {
    vid_t n = 0;
    Array<eid_t> off;  // n + 1
    Array<vid_t> adj;  // off[n]; every undirected edge is stored twice
    uint64_t id = 0;   // unique per built graph, so a device copy can be cached
    eid_t nnz() const { return off[n]; }
    eid_t degree(vid_t v) const { return off[v + 1] - off[v]; }
};

CSR build_csr(const EdgeList& el);
// Rows only for the sources that occur: arcs (u -> v) with u in [0, rows).
// Used by MPI ranks, where rows are local indices and neighbours global ids.
CSR build_csr_from_arcs(vid_t rows, const Edge* arcs, int64_t count);

// Graph500 search-key sampling: distinct, non-isolated vertices.
std::vector<vid_t> sample_roots(const GraphSpec& spec, int count, const std::function<bool(vid_t)>& has_edges);
std::vector<vid_t> sample_roots(const CSR& g, const GraphSpec& spec, int count);

inline uint64_t mix64(uint64_t x) {  // splitmix64 finaliser
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
