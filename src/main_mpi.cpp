// Driver for the MPI + OpenMP version. Same graphs, roots, metrics and golden
// reference as main.cpp; validation gathers the parent array on rank 0.
#include "dist.hpp"
#include <cstdio>
#include <numeric>
#include <stdexcept>

static const char* USAGE =
    "usage: mpirun -np P bfs_mpi [--graph kron|er|grid|star|path] [--scale S] [--ef E] [--nroots K]\n"
    "       [--alpha A] [--beta B] [--validate] [--golden FILE] [--csv FILE] [--levels FILE] [--tag TEXT]\n";

static int run(int argc, char** argv, int rank, int ranks) {
    GraphSpec spec;
    Options opt;
    std::string golden, csv, levels, tag = "-";
    int nroots = 64;
    bool check = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> std::string {
            if (++i >= argc) throw std::invalid_argument("missing value for " + a);
            return argv[i];
        };
        if (a == "--graph") spec.kind = parse_kind(val());
        else if (a == "--scale") spec.scale = std::stoi(val());
        else if (a == "--ef") spec.edgefactor = std::stoi(val());
        else if (a == "--nroots") nroots = std::stoi(val());
        else if (a == "--alpha") opt.alpha = std::stod(val());
        else if (a == "--beta") opt.beta = std::stod(val());
        else if (a == "--validate") check = true;
        else if (a == "--golden") golden = val(), check = true;
        else if (a == "--csv") csv = val();
        else if (a == "--levels") levels = val();
        else if (a == "--tag") tag = val();
        else throw std::invalid_argument(USAGE);
    }
    const MPI_Comm comm = MPI_COMM_WORLD;
    const char* algo = opt.alpha > 0 ? "mpi" : "mpi-td";
    const int threads = omp_get_max_threads();
    MPI_Comm node;
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
    int node_rank, nodes;
    MPI_Comm_rank(node, &node_rank);
    nodes = node_rank == 0;
    MPI_Allreduce(MPI_IN_PLACE, &nodes, 1, MPI_INT, MPI_SUM, comm);

    const DistGraph g = build_distributed(spec, comm);
    const vid_t rows = g.local.n;
    const auto roots = sample_roots(spec, nroots, [&](vid_t v) {
        int has = v - g.first < rows && g.local.degree(v - g.first) > 0;
        MPI_Allreduce(MPI_IN_PLACE, &has, 1, MPI_INT, MPI_MAX, comm);
        return has != 0;
    });
    CSR whole;
    if (check && rank == 0) whole = build_csr(generate(spec));
    GoldenMap gold;
    if (!golden.empty()) gold = load_golden(golden);
    std::ofstream fcsv, flev;
    if (rank == 0 && !csv.empty())
        fcsv = open_csv(csv, "tag,algo,graph,scale,edgefactor,threads,root,seconds,edges,reached,depth,nodes,ranks");
    if (rank == 0 && !levels.empty())
        flev = open_csv(levels, "tag,algo,graph,scale,nodes,ranks,threads,root,level,direction,frontier,compute,wait,comm,bytes");

    std::vector<int> count(ranks), disp(ranks);
    for (int r = 0; r < ranks; ++r) {
        disp[r] = int(g.part.first(r));
        count[r] = int(g.part.first(r + 1) - g.part.first(r));
    }
    Array<vid_t> parent(rows), all(rank == 0 && check ? g.part.n : 0);
    DistBfs bfs(g, comm);
    bfs.run(roots.at(0), parent.data(), opt, nullptr);  // warm-up: page faults, connections
    double inv_teps = 0, total = 0;
    int failed = 0;
    for (const vid_t root : roots) {
        MPI_Barrier(comm);
        double sec = MPI_Wtime();
        bfs.run(root, parent.data(), opt, nullptr);
        sec = MPI_Wtime() - sec;
        MPI_Allreduce(MPI_IN_PLACE, &sec, 1, MPI_DOUBLE, MPI_MAX, comm);

        int64_t sum[2] = {0, 0};  // adjacency entries and vertices reached
        for (vid_t v = 0; v < rows; ++v)
            if (parent[v] != NO_PARENT) sum[0] += g.local.degree(v), ++sum[1];
        MPI_Allreduce(MPI_IN_PLACE, sum, 2, MPI_INT64_T, MPI_SUM, comm);
        int depth = -1, bad = 0;
        if (check) {
            MPI_Gatherv(parent.data(), int(rows), MPI_UINT32_T, all.data(), count.data(), disp.data(), MPI_UINT32_T, 0, comm);
            if (rank == 0) {
                Summary s;
                std::string err = validate(whole, root, all.data(), s);
                if (err.empty() && (s.edges != sum[0] / 2 || s.reached != sum[1])) err = "distributed totals are wrong";
                if (err.empty() && !golden.empty()) {
                    const auto it = gold.find(golden_key(spec, root));
                    if (it == gold.end()) err = "no golden entry";
                    else if (!(it->second == s)) err = "differs from golden reference";
                }
                depth = s.depth;
                bad = !err.empty();
                if (bad) fprintf(stderr, "FAIL %s %s scale=%d root=%u: %s\n", algo, kind_name(spec.kind), spec.scale, root, err.c_str());
            }
            MPI_Bcast(&bad, 1, MPI_INT, 0, comm);
        }
        if (bad) { ++failed; continue; }
        const int64_t edges = sum[0] / 2;
        inv_teps += sec / double(edges);
        total += sec;
        if (fcsv.is_open())
            fcsv << tag << ',' << algo << ',' << kind_name(spec.kind) << ',' << spec.scale << ',' << spec.edgefactor << ','
                 << threads << ',' << root << ',' << sec << ',' << edges << ',' << sum[1] << ',' << depth << ',' << nodes
                 << ',' << ranks << '\n';
        if (!levels.empty()) {  // separate run: tracing adds barriers
            std::vector<DistLevel> tr;
            bfs.run(root, parent.data(), opt, &tr);
            if (flev.is_open())
                for (size_t l = 0; l < tr.size(); ++l)
                    flev << tag << ',' << algo << ',' << kind_name(spec.kind) << ',' << spec.scale << ',' << nodes << ',' << ranks
                         << ',' << threads << ',' << root << ',' << l << ',' << tr[l].direction << ',' << tr[l].frontier << ','
                         << tr[l].compute << ',' << tr[l].wait << ',' << tr[l].comm << ',' << tr[l].bytes << '\n';
        }
    }
    const int ok = int(roots.size()) - failed;
    if (rank == 0)
        printf("%-8s %-5s scale=%-2d nodes=%d ranks=%-2d threads=%-2d roots=%d/%zu %s mean=%.3f ms harmonic_mean=%.1f MTEPS\n",
               algo, kind_name(spec.kind), spec.scale, nodes, ranks, threads, ok, roots.size(),
               failed ? "FAILED" : !golden.empty() ? "golden-ok" : check ? "valid" : "unchecked", ok ? total / ok * 1e3 : 0,
               ok ? ok / inv_teps / 1e6 : 0);
    return failed ? 1 : 0;
}

int main(int argc, char** argv) {
    int provided, rank, ranks, status;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    try {
        if (provided < MPI_THREAD_FUNNELED) throw std::runtime_error("MPI lacks MPI_THREAD_FUNNELED");
        status = run(argc, argv, rank, ranks);
    } catch (const std::exception& e) {
        fprintf(stderr, "rank %d error: %s\n", rank, e.what());
        MPI_Abort(MPI_COMM_WORLD, 2);
        return 2;
    }
    MPI_Finalize();
    return status;
}
