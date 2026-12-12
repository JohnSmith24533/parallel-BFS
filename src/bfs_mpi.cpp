// V6: MPI + OpenMP direction-optimizing BFS.
//   top-down : edge-balanced expansion (V3) of the owned frontier; a newly seen remote
//              vertex is sent to its owner as a (vertex, parent) pair with Alltoallv.
//   bottom-up: ranks exchange the whole frontier as a bitmap with Allgatherv, then
//              search their own unvisited vertices without further communication.
// MPI is called only outside parallel regions (MPI_THREAD_FUNNELED).
#include "dist.hpp"
#include <numeric>

static void exclusive_sum(const std::vector<int>& count, std::vector<int>& disp) {
    std::exclusive_scan(count.begin(), count.end(), disp.begin(), 0);
}

DistGraph build_distributed(const GraphSpec& spec, MPI_Comm comm) {
    int rank, ranks;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &ranks);
    DistGraph d;
    const int64_t n = int64_t{1} << spec.scale, m = edge_count(spec);
    d.part = Partition(n, ranks);
    d.first = vid_t(d.part.first(rank));

    // Every rank generates an equal slice of the edge list and sends each arc to its owner.
    const int64_t lo = m / ranks * rank + std::min<int64_t>(rank, m % ranks);
    const int64_t hi = lo + m / ranks + (rank < m % ranks);
    Array<Edge> slice(hi - lo);
    generate_range(spec, lo, hi, slice.data());

    const int T = omp_get_max_threads();
    std::vector<std::vector<int64_t>> pos(T, std::vector<int64_t>(ranks));
    auto each_arc = [&](auto f) {  // same static split in both passes
#pragma omp parallel num_threads(T)
        {
            auto& p = pos[omp_get_thread_num()];
#pragma omp for schedule(static)
            for (int64_t i = 0; i < int64_t(slice.size()); ++i) {
                const auto [u, v] = slice[i];
                if (u == v) continue;
                f(p[d.part.owner(u)], Edge{u, v});
                f(p[d.part.owner(v)], Edge{v, u});
            }
        }
    };
    each_arc([](int64_t& p, Edge) { ++p; });
    std::vector<int> sc(ranks), sd(ranks), rc(ranks), rd(ranks);
    int64_t at = 0;
    for (int r = 0; r < ranks; ++r) {
        const int64_t start = at;
        for (int t = 0; t < T; ++t) at += std::exchange(pos[t][r], at);
        sc[r] = int(at - start);
    }
    if (at > INT32_MAX) MPI_Abort(comm, 3);  // would need more ranks or chunked exchange
    exclusive_sum(sc, sd);
    Array<Edge> send(at);
    each_arc([&](int64_t& p, Edge e) { send[p++] = e; });
    slice = Array<Edge>();

    MPI_Alltoall(sc.data(), 1, MPI_INT, rc.data(), 1, MPI_INT, comm);
    const int64_t total = std::accumulate(rc.begin(), rc.end(), int64_t{0});
    if (total > INT32_MAX) MPI_Abort(comm, 3);
    exclusive_sum(rc, rd);
    Array<Edge> arcs(total);
    MPI_Alltoallv(send.data(), sc.data(), sd.data(), MPI_UINT64_T, arcs.data(), rc.data(), rd.data(), MPI_UINT64_T, comm);
    send = Array<Edge>();
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < total; ++i) arcs[i].u -= d.first;
    d.local = build_csr_from_arcs(vid_t(d.part.first(rank + 1) - d.first), arcs.data(), total);
    d.global_nnz = d.local.nnz();
    MPI_Allreduce(MPI_IN_PLACE, &d.global_nnz, 1, MPI_INT64_T, MPI_SUM, comm);
    return d;
}

DistBfs::DistBfs(const DistGraph& g, MPI_Comm comm) : g_(g), comm_(comm), expander_(g.local.n) {
    MPI_Comm_rank(comm, &rank_);
    MPI_Comm_size(comm, &ranks_);
    cur_.reserve(g.local.n + 1);
    next_.reserve(g.local.n + 1);
    seen_ = Array<uint64_t>(bitmap_words(g.part.n));
    front_ = Array<uint64_t>(bitmap_words(g.part.n));
    found_ = Array<uint64_t>(bitmap_words(g.local.n));
    out_.assign(omp_get_max_threads(), std::vector<std::vector<uint64_t>>(ranks_));
    for (auto* v : {&send_count_, &send_disp_, &recv_count_, &recv_disp_, &word_count_, &word_disp_}) v->resize(ranks_);
    for (int r = 0; r < ranks_; ++r) {
        word_disp_[r] = int(bitmap_words(g.part.first(r)));
        word_count_[r] = int(bitmap_words(g.part.first(r + 1))) - word_disp_[r];
    }
}

void DistBfs::lap(double DistLevel::* phase) {
    if (!tracing_) return;
    const double t = now();
    level_.*phase += t - clock_;
    clock_ = t;
}

void DistBfs::before_comm() {
    if (!tracing_) return;
    lap(&DistLevel::compute);
    MPI_Barrier(comm_);
    lap(&DistLevel::wait);
}

// Returns true for the single caller that turns the bit on.
static inline bool first_to_set(uint64_t* bm, vid_t v) {
    const uint64_t bit = uint64_t{1} << (v & 63);
    uint64_t* w = &bm[v >> 6];
    return !(__atomic_load_n(w, __ATOMIC_RELAXED) & bit) && !(__atomic_fetch_or(w, bit, __ATOMIC_RELAXED) & bit);
}

// Expands cur_ and leaves the owned part of the next frontier in next_.
void DistBfs::top_down(vid_t* parent) {
    struct Visitor {
        DistBfs& b;
        vid_t* parent;
        std::vector<std::vector<uint64_t>>& out;
        LocalBuffer local;
        void visit(vid_t row, vid_t v) {
            if (!first_to_set(b.seen_.data(), v)) return;
            const vid_t u = b.g_.first + row;
            if (v - b.g_.first < b.g_.local.n) {  // unsigned: also false for v < first
                parent[v - b.g_.first] = u;
                local.push(v - b.g_.first);
            } else {
                out[b.g_.part.owner(v)].push_back(uint64_t(v) << 32 | u);
            }
        }
        void finish() { local.flush(); }
    };
    for (auto& t : out_) for (auto& d : t) d.clear();
    next_.size = 0;
    expander_.expand(g_.local, cur_, no_timer_,
                     [&] { return Visitor{*this, parent, out_[omp_get_thread_num()], LocalBuffer(next_)}; });
    if (ranks_ == 1) return;

    // Merge the thread buffers into one contiguous block per destination.
    const int T = int(out_.size());
    std::vector<size_t> at(size_t(T) * ranks_);
    size_t total = 0;
    for (int r = 0; r < ranks_; ++r) {
        send_disp_[r] = int(total);
        for (int t = 0; t < T; ++t) { at[size_t(t) * ranks_ + r] = total; total += out_[t][r].size(); }
        send_count_[r] = int(total) - send_disp_[r];
    }
    if (send_.size() < total) send_.resize(total);
#pragma omp parallel for schedule(static, 1)
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < ranks_; ++r) std::copy(out_[t][r].begin(), out_[t][r].end(), send_.begin() + at[size_t(t) * ranks_ + r]);

    before_comm();
    MPI_Alltoall(send_count_.data(), 1, MPI_INT, recv_count_.data(), 1, MPI_INT, comm_);
    exclusive_sum(recv_count_, recv_disp_);
    const int64_t got = int64_t(recv_disp_.back()) + recv_count_.back();
    if (int64_t(recv_.size()) < got) recv_.resize(got);
    MPI_Alltoallv(send_.data(), send_count_.data(), send_disp_.data(), MPI_UINT64_T, recv_.data(), recv_count_.data(),
                  recv_disp_.data(), MPI_UINT64_T, comm_);
    level_.bytes += int64_t(total) * 8;
    lap(&DistLevel::comm);

#pragma omp parallel
    {
        LocalBuffer local(next_);
#pragma omp for schedule(static) nowait
        for (int64_t i = 0; i < got; ++i) {
            const vid_t v = vid_t(recv_[i] >> 32);
            if (!first_to_set(seen_.data(), v)) continue;
            parent[v - g_.first] = vid_t(recv_[i]);
            local.push(v - g_.first);
        }
        local.flush();
    }
}

// Completes front_ from every rank's own words. The full frontier is also a free
// update of seen_, which saves messages in later top-down levels.
void DistBfs::share_frontier() {
    if (ranks_ > 1) {
        before_comm();
        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, front_.data(), word_count_.data(), word_disp_.data(), MPI_UINT64_T, comm_);
        level_.bytes += int64_t(word_count_[rank_]) * 8 * (ranks_ - 1);
        lap(&DistLevel::comm);
    }
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < int64_t(front_.size()); ++i) seen_[i] |= front_[i];
}

void DistBfs::run(vid_t root, vid_t* parent, const Options& opt, std::vector<DistLevel>* trace) {
    const vid_t rows = g_.local.n;
    uint64_t* own_front = front_.data() + word_disp_[rank_];
    uint64_t* own_seen = seen_.data() + word_disp_[rank_];
#pragma omp parallel
    {
#pragma omp for schedule(static)
        for (int64_t v = 0; v < rows; ++v) parent[v] = NO_PARENT;
#pragma omp for schedule(static)
        for (int64_t i = 0; i < int64_t(seen_.size()); ++i) seen_[i] = 0;
    }
    seen_[root >> 6] |= uint64_t{1} << (root & 63);
    cur_.size = 0;
    int64_t nm[2] = {1, 0};  // global frontier: vertices, edges
    if (root - g_.first < rows) {
        parent[root - g_.first] = root;
        cur_.data[0] = root - g_.first;
        cur_.size = 1;
        nm[1] = g_.local.degree(root - g_.first);
    }
    MPI_Allreduce(MPI_IN_PLACE, &nm[1], 1, MPI_INT64_T, MPI_SUM, comm_);

    tracing_ = trace != nullptr;
    int64_t previous = 0;
    eid_t unexplored = g_.global_nnz;
    bool bottom_up = false;
    while (nm[0] > 0) {
        level_ = DistLevel{};
        if (tracing_) { MPI_Barrier(comm_); clock_ = now(); }
        // Same switching rule as V4, on global counts, so all ranks decide alike.
        const bool growing = nm[0] > previous;
        if (!bottom_up && growing && opt.alpha > 0 && nm[1] > unexplored / opt.alpha) {
            queue_to_bitmap(cur_, own_front, rows);
            bottom_up = true;
        } else if (bottom_up && !growing && nm[0] < g_.part.n / opt.beta) {
            bitmap_to_queue(own_front, rows, cur_);
            bottom_up = false;
        }
        unexplored -= nm[1];
        previous = nm[0];
        if (bottom_up) {
            share_frontier();
            const Found f = bottom_up_step(g_.local, parent, front_.data(), found_.data(), no_timer_);
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < int64_t(word_count_[rank_]); ++i) {
                own_front[i] = found_[i];
                own_seen[i] |= found_[i];
            }
            nm[0] = f.vertices;
            nm[1] = f.edges;
        } else {
            top_down(parent);
            std::swap(cur_.data, next_.data);
            cur_.size = next_.size.load();
            nm[0] = cur_.size;
            nm[1] = frontier_edges(g_.local, cur_);
        }
        before_comm();
        MPI_Allreduce(MPI_IN_PLACE, nm, 2, MPI_INT64_T, MPI_SUM, comm_);
        lap(&DistLevel::comm);
        if (trace) {
            double t[3] = {level_.compute / ranks_, level_.wait / ranks_, level_.comm / ranks_};
            MPI_Allreduce(MPI_IN_PLACE, t, 3, MPI_DOUBLE, MPI_SUM, comm_);
            MPI_Allreduce(MPI_IN_PLACE, &level_.bytes, 1, MPI_INT64_T, MPI_SUM, comm_);
            trace->push_back({bottom_up ? 'B' : 'T', previous, t[0], t[1], t[2], level_.bytes});
        }
    }
}
