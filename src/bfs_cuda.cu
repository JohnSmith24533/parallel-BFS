// V5: direction-optimizing BFS on one GPU.
//   top-down : the GPU form of V3. A prefix sum over frontier degrees numbers the
//              level's edges; each GPU thread takes EDGES_PER_THREAD consecutive ones.
//   bottom-up: one GPU thread per vertex, with early exit, over a frontier bitmap.
#include "benchmark.hpp"
#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <stdexcept>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

double cuda_seconds = 0;

namespace {

constexpr int EDGES_PER_THREAD = 32;
constexpr int BLOCK = 256;
using count_t = unsigned long long;  // type accepted by 64-bit atomicAdd

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("CUDA ") + what + ": " + cudaGetErrorString(e));
}

// Reserve one slot per calling thread with a single atomic per group of active lanes.
__device__ count_t grouped_increment(count_t* counter) {
    const unsigned mask = __activemask();
    const int leader = __ffs(mask) - 1;
    const unsigned lane = threadIdx.x & 31;
    count_t old = 0;
    if (int(lane) == leader) old = atomicAdd(counter, count_t(__popc(mask)));
    old = __shfl_sync(mask, old, leader);
    return old + __popc(mask & ((1u << lane) - 1));
}

struct DegreeOfFrontier {  // element nf is 0, so prefix[nf] is the total
    const eid_t* off;
    const vid_t* frontier;
    int64_t nf;
    __host__ __device__ eid_t operator()(int64_t i) const {
        return i < nf ? off[frontier[i] + 1] - off[frontier[i]] : 0;
    }
};

__global__ void expand(const eid_t* off, const vid_t* adj, vid_t* parent, const vid_t* frontier, const eid_t* prefix,
                       int64_t nf, eid_t total, vid_t* next, count_t* next_size) {
    eid_t e = (eid_t(blockIdx.x) * BLOCK + threadIdx.x) * EDGES_PER_THREAD;
    const eid_t end = min(e + EDGES_PER_THREAD, total);
    if (e >= end) return;
    int64_t lo = 0, hi = nf;  // last i with prefix[i] <= e
    while (hi - lo > 1) {
        const int64_t mid = (lo + hi) / 2;
        if (prefix[mid] <= e) lo = mid; else hi = mid;
    }
    for (int64_t i = lo; e < end; ++i) {
        const vid_t u = frontier[i];
        const vid_t* a = adj + (off[u] - prefix[i]);
        for (const eid_t stop = min(end, prefix[i + 1]); e < stop; ++e) {
            const vid_t v = a[e];
            if (parent[v] == NO_PARENT && atomicCAS(&parent[v], NO_PARENT, u) == NO_PARENT)
                next[grouped_increment(next_size)] = v;
        }
    }
}

template <bool COUNT>
__global__ void bottom_up(const eid_t* off, const vid_t* adj, vid_t* parent, vid_t n, const unsigned* front, unsigned* found,
                          count_t* found_size, count_t* examined) {
    const int64_t id = int64_t(blockIdx.x) * BLOCK + threadIdx.x;
    if (id >= n) return;
    const vid_t v = vid_t(id);
    if (parent[v] != NO_PARENT) return;
    const eid_t begin = off[v], end = off[v + 1];
    eid_t e = begin;
    bool hit = false;
    for (; e < end && !hit; ++e) {
        const vid_t u = adj[e];
        if (front[u >> 5] >> (u & 31) & 1) {
            parent[v] = u;
            hit = true;
        }
    }
    if (COUNT && e > begin) atomicAdd(examined, count_t(e - begin));
    if (hit) {
        atomicOr(&found[v >> 5], 1u << (v & 31));
        grouped_increment(found_size);
    }
}

__global__ void queue_to_bits(const vid_t* q, int64_t nf, unsigned* bits) {
    const int64_t i = int64_t(blockIdx.x) * BLOCK + threadIdx.x;
    if (i < nf) atomicOr(&bits[q[i] >> 5], 1u << (q[i] & 31));
}

__global__ void bits_to_queue(const unsigned* bits, int64_t words, vid_t* q, count_t* size) {
    const int64_t i = int64_t(blockIdx.x) * BLOCK + threadIdx.x;
    if (i >= words || !bits[i]) return;
    count_t at = atomicAdd(size, count_t(__popc(bits[i])));
    for (unsigned b = bits[i]; b; b &= b - 1) q[at++] = vid_t(i * 32 + __ffs(b) - 1);
}

int blocks(int64_t threads) { return int((threads + BLOCK - 1) / BLOCK); }

template <class T>
class DeviceArray {
    T* p_ = nullptr;
public:
    DeviceArray() = default;
    DeviceArray(const DeviceArray&) = delete;
    void resize(size_t n) {
        check(cudaFree(p_), "free");
        p_ = nullptr;
        check(cudaMalloc(&p_, std::max<size_t>(n, 1) * sizeof(T)), "malloc");
    }
    operator T*() const { return p_; }
    void swap(DeviceArray& o) { std::swap(p_, o.p_); }
    // Never freed at exit: the driver may already be shut down when statics are destroyed.
};

class GpuBfs {
    uint64_t graph_id_ = 0;
    vid_t n_ = 0;
    int64_t words_ = 0;
    DeviceArray<eid_t> off_, prefix_;
    DeviceArray<vid_t> adj_, parent_, cur_, next_;
    DeviceArray<unsigned> front_, found_;
    DeviceArray<count_t> counters_;  // [0] vertices found, [1] edges examined (trace only)
    DeviceArray<char> temp_;
    size_t temp_bytes_ = 0;

    void load(const CSR& g) {
        if (graph_id_ == g.id) return;
        graph_id_ = 0;
        n_ = g.n;
        words_ = (int64_t(n_) + 31) / 32;
        off_.resize(size_t(n_) + 1);
        adj_.resize(g.nnz());
        parent_.resize(n_);
        cur_.resize(n_);
        next_.resize(n_);
        prefix_.resize(size_t(n_) + 1);
        front_.resize(words_);
        found_.resize(words_);
        counters_.resize(2);
        check(cudaMemcpy(off_, g.off.data(), (size_t(n_) + 1) * sizeof(eid_t), cudaMemcpyHostToDevice), "upload");
        if (g.nnz()) check(cudaMemcpy(adj_, g.adj.data(), g.nnz() * sizeof(vid_t), cudaMemcpyHostToDevice), "upload");
        check(scan(int64_t(n_), nullptr, temp_bytes_), "scan size");
        temp_.resize(temp_bytes_);
        graph_id_ = g.id;
    }
    cudaError_t scan(int64_t nf, void* temp, size_t& bytes) {
        auto degrees = thrust::make_transform_iterator(thrust::counting_iterator<int64_t>(0), DegreeOfFrontier{off_, cur_, nf});
        return cub::DeviceScan::ExclusiveSum(temp, bytes, degrees, static_cast<eid_t*>(prefix_), nf + 1);
    }
    eid_t scan_frontier(int64_t nf) {  // fills prefix_, returns the number of frontier edges
        size_t bytes = temp_bytes_;
        check(scan(nf, temp_, bytes), "scan");
        eid_t total;
        check(cudaMemcpy(&total, prefix_ + nf, sizeof total, cudaMemcpyDeviceToHost), "read");
        return total;
    }
    void clear_counters() { check(cudaMemset(counters_, 0, 2 * sizeof(count_t)), "memset"); }

public:
    void run(const CSR& g, vid_t root, vid_t* parent, double alpha, double beta, Trace* trace) {
        load(g);
        check(cudaDeviceSynchronize(), "sync");
        const double start = now();

        check(cudaMemset(parent_, 0xFF, size_t(n_) * sizeof(vid_t)), "memset");
        check(cudaMemcpy(parent_ + root, &root, sizeof root, cudaMemcpyHostToDevice), "write");
        check(cudaMemcpy(cur_, &root, sizeof root, cudaMemcpyHostToDevice), "write");
        int64_t nf = 1, previous = 0;
        eid_t unexplored = g.nnz();
        bool bottom = false, used_bottom = false;
        for (int level = 0; nf > 0; ++level) {
            const double t0 = trace ? now() : 0;
            const bool growing = nf > previous;
            if (bottom && !growing && nf < n_ / beta) {
                clear_counters();
                bits_to_queue<<<blocks(words_), BLOCK>>>(front_, words_, cur_, counters_);
                bottom = false;
            }
            eid_t mf = 0;
            if (!bottom) {
                mf = scan_frontier(nf);
                // Unlike V4, switch at most once: frontier edges are not counted during
                // bottom-up levels, so `unexplored` is only known before the first switch.
                if (!used_bottom && growing && alpha > 0 && mf > unexplored / alpha) {
                    check(cudaMemset(front_, 0, words_ * sizeof(unsigned)), "memset");
                    queue_to_bits<<<blocks(nf), BLOCK>>>(cur_, nf, front_);
                    bottom = used_bottom = true;
                }
                unexplored -= mf;
            }
            clear_counters();
            if (bottom) {
                check(cudaMemset(found_, 0, words_ * sizeof(unsigned)), "memset");
                if (trace) bottom_up<true><<<blocks(n_), BLOCK>>>(off_, adj_, parent_, n_, front_, found_, counters_, counters_ + 1);
                else bottom_up<false><<<blocks(n_), BLOCK>>>(off_, adj_, parent_, n_, front_, found_, counters_, counters_ + 1);
                front_.swap(found_);
            } else if (mf > 0) {
                expand<<<blocks((mf + EDGES_PER_THREAD - 1) / EDGES_PER_THREAD), BLOCK>>>(off_, adj_, parent_, cur_, prefix_, nf, mf,
                                                                                         next_, counters_);
                cur_.swap(next_);
            }
            count_t c[2];
            check(cudaMemcpy(c, counters_, sizeof c, cudaMemcpyDeviceToHost), "read");  // also waits for the kernels
            previous = nf;
            nf = int64_t(c[0]);
            if (trace)
                trace->push_back({.level = level, .direction = bottom ? 'B' : 'T', .frontier = vid_t(previous),
                                  .edges = bottom ? eid_t(c[1]) : mf, .seconds = now() - t0});
        }
        check(cudaDeviceSynchronize(), "sync");
        check(cudaGetLastError(), "kernel launch");
        cuda_seconds = now() - start;
        check(cudaMemcpy(parent, parent_, size_t(n_) * sizeof(vid_t), cudaMemcpyDeviceToHost), "download");
    }
};

GpuBfs& gpu() {
    static GpuBfs* instance = new GpuBfs;  // both variants share one device copy of the graph
    return *instance;
}

}  // namespace

void bfs_cuda(const CSR& g, vid_t root, vid_t* parent, const Options& opt, Trace* trace) {
    gpu().run(g, root, parent, opt.alpha, opt.beta, trace);
}
void bfs_cuda_topdown(const CSR& g, vid_t root, vid_t* parent, const Options& opt, Trace* trace) {
    gpu().run(g, root, parent, 0, opt.beta, trace);
}
