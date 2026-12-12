#include "benchmark.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <omp.h>
#include <sstream>
#include <stdexcept>

static const char* USAGE =
    "usage: bfs [options]\n"
    "  --graph kron|er|grid|star|path   --scale S   --ef E\n"
    "  --algo NAME|all     --nroots K (default 64)\n"
    "  --validate          check the parent array of every run\n"
    "  --golden FILE       also compare with the golden reference (implies --validate)\n"
    "  --emit-golden       print golden rows computed by --algo\n"
    "  --csv FILE          append one row per root;  --levels FILE  append per-level rows\n"
    "  --dump PREFIX       write PREFIX.edges and PREFIX.roots for golden_ref.py, then exit\n"
    "  --info              print graph statistics, then exit\n"
    "  --list              print algorithm names, then exit\n"
    "  --threads T         threads for the BFS (default OMP_NUM_THREADS, which is also used to build)\n"
    "  --schedule KIND[,CHUNK]   static|dynamic|guided, for omp and local (default dynamic,64)\n"
    "  --alpha A --beta B  direction switching (default 15, 18; alpha 0 = top-down only)\n"
    "  --tag TEXT          label written to the csv files\n";

static void parse_schedule(const std::string& s, Options& o) {
    const size_t comma = s.find(',');
    const std::string kind = s.substr(0, comma);
    if (kind == "static") o.sched = omp_sched_static;
    else if (kind == "dynamic") o.sched = omp_sched_dynamic;
    else if (kind == "guided") o.sched = omp_sched_guided;
    else throw std::invalid_argument("unknown schedule: " + s);
    o.chunk = comma == std::string::npos ? 0 : std::stoi(s.substr(comma + 1));
}

using GoldenMap = std::map<std::string, Summary>;

static std::string golden_key(const GraphSpec& s, vid_t root) {
    std::ostringstream o;
    o << kind_name(s.kind) << ' ' << s.scale << ' ' << s.edgefactor << ' ' << root;
    return o.str();
}

static GoldenMap load_golden(const std::string& path) {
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

static std::ofstream open_csv(const std::string& path, const char* header) {
    const bool fresh = !std::ifstream(path).good();
    std::ofstream f(path, std::ios::app);
    if (!f) throw std::runtime_error("cannot write " + path);
    if (fresh) f << header << '\n';
    return f;
}

static void print_info(const GraphSpec& s, const CSR& g) {
    eid_t maxd = 0;
    int64_t isolated = 0;
    std::vector<eid_t> deg(g.n);
    for (vid_t v = 0; v < g.n; ++v) {
        deg[v] = g.degree(v);
        maxd = std::max(maxd, deg[v]);
        isolated += deg[v] == 0;
    }
    std::sort(deg.begin(), deg.end(), std::greater<>());
    eid_t top = 0;
    for (vid_t i = 0; i < std::max<vid_t>(1, g.n / 100); ++i) top += deg[i];
    const double csr = (double(g.n + 1) * sizeof(eid_t) + double(g.nnz()) * sizeof(vid_t)) / (1 << 20);
    printf("graph=%s scale=%d n=%u unique_edges=%ld max_degree=%ld isolated=%.1f%% "
           "top1%%_edge_share=%.1f%% csr_MiB=%.1f parent_MiB=%.2f\n",
           kind_name(s.kind), s.scale, g.n, long(g.nnz() / 2), long(maxd), 100.0 * isolated / g.n,
           100.0 * top / g.nnz(), csr, g.n * 4.0 / (1 << 20));
}

static int run(int argc, char** argv) {
    GraphSpec spec;
    std::string algo = "serial", golden, csv, levels, dump;
    std::string tag = "-";
    Options opt;
    const int build_threads = omp_get_max_threads();
    int nroots = 64, threads = build_threads;
    bool check = false, emit = false, info = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> std::string {
            if (++i >= argc) throw std::invalid_argument("missing value for " + a);
            return argv[i];
        };
        if (a == "--graph") spec.kind = parse_kind(val());
        else if (a == "--scale") spec.scale = std::stoi(val());
        else if (a == "--ef") spec.edgefactor = std::stoi(val());
        else if (a == "--algo") algo = val();
        else if (a == "--nroots") nroots = std::stoi(val());
        else if (a == "--validate") check = true;
        else if (a == "--golden") golden = val(), check = true;
        else if (a == "--emit-golden") emit = check = true;
        else if (a == "--csv") csv = val();
        else if (a == "--levels") levels = val();
        else if (a == "--dump") dump = val();
        else if (a == "--info") info = true;
        else if (a == "--threads") threads = std::stoi(val());
        else if (a == "--schedule") parse_schedule(val(), opt);
        else if (a == "--alpha") opt.alpha = std::stod(val());
        else if (a == "--beta") opt.beta = std::stod(val());
        else if (a == "--tag") tag = val();
        else if (a == "--list") { for (auto& x : ALGORITHMS) puts(x.name); return 0; }
        else { fputs(USAGE, stderr); return 2; }
    }
    std::vector<Algorithm> algos;
    if (algo == "all") algos = ALGORITHMS;
    else algos.push_back(find_algorithm(algo));

    CSR g;
    std::vector<vid_t> roots;
    {
        const EdgeList el = generate(spec);
        g = build_csr(el);
        roots = sample_roots(g, spec, nroots);
        if (!dump.empty()) {
            std::ofstream e(dump + ".edges", std::ios::binary), r(dump + ".roots");
            e.write(reinterpret_cast<const char*>(el.edges.data()), el.edges.size() * sizeof(Edge));
            for (vid_t x : roots) r << x << '\n';
            if (!e.flush() || !r.flush()) throw std::runtime_error("dump failed");
            return 0;
        }
    }
    if (info) { print_info(spec, g); return 0; }

    GoldenMap gold;
    if (!golden.empty()) gold = load_golden(golden);
    std::ofstream fcsv, flev;
    if (!csv.empty()) fcsv = open_csv(csv, "tag,algo,graph,scale,edgefactor,threads,root,seconds,edges,reached,depth");
    if (!levels.empty()) flev = open_csv(levels, "tag,algo,graph,scale,threads,root,level,direction,frontier,edges_examined,seconds,edge_imbalance,time_imbalance");

    auto timed_run = [&](const Algorithm& a, vid_t root, vid_t* parent, Trace* tr) {
        omp_set_num_threads(a.parallel ? threads : 1);
#pragma omp parallel
        { __asm__ volatile("" ::: "memory"); }  // resize the thread pool before the clock starts
        const double t0 = now();
        a.run(g, root, parent, opt, tr);
        const double sec = now() - t0;
        omp_set_num_threads(build_threads);
        return sec;
    };
    int failures = 0;
    for (const auto& alg : algos) {
        const int t = alg.parallel ? threads : 1;
        Array<vid_t> parent(g.n);  // fresh, so each algorithm does its own first touch
        timed_run(alg, roots.at(0), parent.data(), nullptr);  // warm-up: page faults, thread pool
        double inv_teps = 0, total = 0;
        int failed = 0;
        for (vid_t root : roots) {
            const double sec = timed_run(alg, root, parent.data(), nullptr);
            Summary s;
            if (check) {
                std::string err = validate(g, root, parent.data(), s);
                if (err.empty() && !golden.empty()) {
                    const auto it = gold.find(golden_key(spec, root));
                    if (it == gold.end()) err = "no golden entry";
                    else if (!(it->second == s)) err = "differs from golden reference";
                }
                if (!err.empty()) {
                    ++failed;
                    fprintf(stderr, "FAIL %s %s scale=%d root=%u: %s\n", alg.name, kind_name(spec.kind),
                            spec.scale, root, err.c_str());
                    continue;
                }
            } else {  // only the TEPS numerator is needed
                int64_t e2 = 0, r = 0;
#pragma omp parallel for reduction(+ : e2, r)
                for (int64_t v = 0; v < g.n; ++v)
                    if (parent[v] != NO_PARENT) e2 += g.degree(v), ++r;
                s.edges = e2 / 2;
                s.reached = r;
                s.depth = -1;  // unknown without validation
            }
            inv_teps += sec / s.edges;
            total += sec;
            if (emit)
                printf("%s\t%u\t%d\t%ld\t%lu\t%s\n", golden_key(spec, root).c_str(), s.reached, s.depth,
                       long(s.edges), (unsigned long)s.hash, alg.name);
            if (fcsv.is_open())
                fcsv << tag << ',' << alg.name << ',' << kind_name(spec.kind) << ',' << spec.scale << ',' << spec.edgefactor << ','
                     << t << ',' << root << ',' << sec << ',' << s.edges << ',' << s.reached << ',' << s.depth << '\n';
            if (flev.is_open()) {  // separate untimed run, so tracing never affects results
                Trace tr;
                timed_run(alg, root, parent.data(), &tr);
                for (const auto& l : tr)
                    flev << tag << ',' << alg.name << ',' << kind_name(spec.kind) << ',' << spec.scale << ',' << t << ',' << root << ','
                         << l.level << ',' << l.direction << ',' << l.frontier << ',' << l.edges << ',' << l.seconds << ','
                         << l.edge_imbalance << ',' << l.time_imbalance << '\n';
            }
        }
        failures += failed;
        const int ok = int(roots.size()) - failed;
        if (!emit)
            printf("%-10s %-5s scale=%-2d threads=%-2d roots=%d/%zu %s mean=%.3f ms harmonic_mean=%.1f MTEPS\n", alg.name,
                   kind_name(spec.kind), spec.scale, t, ok, roots.size(),
                   failed ? "FAILED" : !golden.empty() ? "golden-ok" : check ? "valid" : "unchecked",
                   ok ? total / ok * 1e3 : 0, ok ? ok / inv_teps / 1e6 : 0);
    }
    return failures ? 1 : 0;
}

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
