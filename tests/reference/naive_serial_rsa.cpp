#include "naive_serial_rsa.hpp"

#include <cstring>
#include <iostream>

// Standalone CLI for the Naive Serial Reference RSA Oracle.
// Compiles cleanly with zero external dependencies:
//   g++ -std=c++20 -O2 -fno-fast-math -ffp-contract=off tests/reference/naive_serial_rsa.cpp -o build/naive_serial_rsa

namespace {

using namespace naive_rsa;

// Minimal self-contained JSON loader for union shapes (disk, capsule, poly primitives).
// Supports the exact primitive schema used in reference/ and geometry/.
Shape load_union_shape_json(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open shape JSON: " + path);
    std::string s((std::istreambuf_iterator<char>(in)), {});
    Shape sh;
    sh.id = path;
    auto find_str = [&](const std::string& key, size_t from) -> std::string {
        auto p = s.find("\"" + key + "\"", from);
        if (p == std::string::npos) return "";
        auto c = s.find(':', p);
        auto q1 = s.find('"', c + 1);
        auto q2 = s.find('"', q1 + 1);
        if (q1 == std::string::npos || q2 == std::string::npos) return "";
        return s.substr(q1 + 1, q2 - q1 - 1);
    };
    auto find_num = [&](const std::string& key, size_t from, size_t lim, ld def_val) -> ld {
        auto p = s.find("\"" + key + "\"", from);
        if (p == std::string::npos || p >= lim) return def_val;
        auto c = s.find(':', p);
        if (c == std::string::npos || c >= lim) return def_val;
        return std::stold(s.substr(c + 1));
    };
    std::string id = find_str("id", 0);
    if (!id.empty()) sh.id = id;
    auto p_prims = s.find("\"primitives\"");
    if (p_prims == std::string::npos) throw std::runtime_error("JSON missing \"primitives\": " + path);
    auto arr_start = s.find('[', p_prims);
    size_t pos = arr_start + 1;
    while (pos < s.size()) {
        auto obj_s = s.find('{', pos);
        if (obj_s == std::string::npos) break;
        int depth = 0;
        size_t obj_e = obj_s;
        for (; obj_e < s.size(); ++obj_e) {
            if (s[obj_e] == '{') ++depth;
            else if (s[obj_e] == '}') { if (--depth == 0) break; }
        }
        if (depth != 0) break;
        std::string kind = find_str("kind", obj_s);
        Prim p;
        if (kind == "disk") {
            p.kind = PrimKind::Disk;
            p.c.x = find_num("x", obj_s, obj_e, 0.0L);
            p.c.y = find_num("y", obj_s, obj_e, 0.0L);
            p.r   = find_num("r", obj_s, obj_e, 0.0L);
            sh.prims.push_back(p);
        } else if (kind == "capsule") {
            p.kind = PrimKind::Capsule;
            p.p0.x = find_num("x0", obj_s, obj_e, 0.0L);
            p.p0.y = find_num("y0", obj_s, obj_e, 0.0L);
            p.p1.x = find_num("x1", obj_s, obj_e, 0.0L);
            p.p1.y = find_num("y1", obj_s, obj_e, 0.0L);
            p.r    = find_num("r", obj_s, obj_e, 0.0L);
            sh.prims.push_back(p);
        } else if (kind == "poly") {
            p.kind = PrimKind::Poly;
            p.r = find_num("r", obj_s, obj_e, 0.0L);
            auto vp = s.find("\"vertices\"", obj_s);
            if (vp != std::string::npos && vp < obj_e) {
                auto b0 = s.find('[', vp);
                int vd = 0;
                for (size_t i = b0; i < obj_e; ++i) {
                    if (s[i] == '[') {
                        ++vd;
                        if (vd == 2) {
                            auto e = s.find(']', i);
                            std::string tup = s.substr(i + 1, e - i - 1);
                            for (char& ch : tup) if (ch == ',') ch = ' ';
                            std::istringstream iss(tup);
                            Vec2LD q{};
                            if (iss >> q.x >> q.y) p.v.push_back(q);
                            i = e; --vd;
                        }
                    } else if (s[i] == ']') {
                        if (--vd == 0) break;
                    }
                }
            }
            sh.prims.push_back(p);
        }
        pos = obj_e + 1;
        // Stop at end of primitives array
        auto next_brace = s.find('{', pos);
        auto arr_end = s.find(']', pos);
        if (arr_end != std::string::npos && (next_brace == std::string::npos || arr_end < next_brace)) break;
    }
    if (sh.prims.empty()) throw std::runtime_error("No primitives loaded from JSON: " + path);
    sh.finalize();
    return sh;
}

std::vector<DecisionRecord> read_decisions_file(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open decisions file: " + path);
    std::vector<DecisionRecord> out;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        DecisionRecord r;
        std::string ts_s, dec_s;
        if (!(iss >> r.idx >> ts_s >> r.x >> r.y >> r.theta >> dec_s
                  >> r.blocker_pid >> r.blocker_prop_idx >> r.blocker_sx >> r.blocker_sy >> r.clearance))
            continue;
        if (ts_s != "-") { r.has_timestamp = true; r.timestamp = std::stod(ts_s); }
        if (dec_s == "ACCEPT") r.decision = Decision::ACCEPT;
        else if (dec_s == "REJECT") r.decision = Decision::REJECT;
        else r.decision = Decision::UNDECIDED;
        out.push_back(r);
    }
    return out;
}

void print_usage() {
    std::cout
        << "Usage: naive_serial_rsa [options]\n"
        << "  --shape <disk|dimer|arrow|c_ring16>   Built-in independent-oracle shape\n"
        << "  --shape-json <path>                   Load union shape JSON (disk/capsule/poly)\n"
        << "  --L <double>                          Periodic torus side length\n"
        << "  --tape-in <path>                      Read fixed proposal tape (TSV/CSV)\n"
        << "  --gen-tape <path>                     Generate uniform continuous tape to file\n"
        << "  --n-proposals <N>                     Proposals to generate with --gen-tape\n"
        << "  --seed <u64>                          RNG seed for --gen-tape\n"
        << "  --with-timestamps                     Include Poisson arrival timestamps on generated tape\n"
        << "  --eps-guard <double>                  Undecided tangency guard (default 1e-11)\n"
        << "  --continue-on-undecided               Record UNDECIDED and continue instead of stopping\n"
        << "  --out-decisions <path>                Write per-proposal decisions\n"
        << "  --out-accepted <path>                 Write accepted poses with original idx & timestamp\n"
        << "  --out-summary <path>                  Write JSON summary (always saturated=false)\n"
        << "  --diff <ref_dec> <cand_dec>           Locate first divergence between two decision files\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string shape_name = "disk", shape_json;
        std::string tape_in, gen_tape;
        std::string out_dec, out_acc, out_sum;
        std::string diff_a, diff_b;
        double L = 16.0, eps_guard = 1e-11;
        uint64_t n_props = 1000, seed = 42;
        bool with_ts = false, stop_on_undec = true;

        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            auto need = [&](const char* name) -> std::string {
                if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + name);
                return argv[++i];
            };
            if (arg == "--help" || arg == "-h") { print_usage(); return 0; }
            else if (arg == "--shape") shape_name = need("--shape");
            else if (arg == "--shape-json") shape_json = need("--shape-json");
            else if (arg == "--L") L = std::stod(need("--L"));
            else if (arg == "--tape-in") tape_in = need("--tape-in");
            else if (arg == "--gen-tape") gen_tape = need("--gen-tape");
            else if (arg == "--n-proposals") n_props = std::stoull(need("--n-proposals"));
            else if (arg == "--seed") seed = std::stoull(need("--seed"));
            else if (arg == "--with-timestamps") with_ts = true;
            else if (arg == "--eps-guard") eps_guard = std::stod(need("--eps-guard"));
            else if (arg == "--continue-on-undecided") stop_on_undec = false;
            else if (arg == "--out-decisions") out_dec = need("--out-decisions");
            else if (arg == "--out-accepted") out_acc = need("--out-accepted");
            else if (arg == "--out-summary") out_sum = need("--out-summary");
            else if (arg == "--diff") { diff_a = need("--diff"); diff_b = need("--diff"); }
            else throw std::runtime_error("Unknown argument: " + arg);
        }

        if (!diff_a.empty()) {
            auto ra = read_decisions_file(diff_a);
            auto rb = read_decisions_file(diff_b);
            auto rep = find_first_divergence(ra, rb);
            if (rep.identical) {
                std::cout << "IDENTICAL: compared=" << rep.compared << " proposals, 0 divergences.\n";
                return 0;
            }
            std::cout << std::setprecision(17)
                      << "FIRST_DIVERGENCE pos=" << rep.first_idx_pos
                      << " reason=" << rep.reason << "\n"
                      << "  REF : idx=" << rep.ref_rec.idx
                      << " ts=" << (rep.ref_rec.has_timestamp ? std::to_string(rep.ref_rec.timestamp) : "-")
                      << " pose=(" << rep.ref_rec.x << ", " << rep.ref_rec.y << ", " << rep.ref_rec.theta << ")"
                      << " dec=" << decision_str(rep.ref_rec.decision)
                      << " blocker_pid=" << rep.ref_rec.blocker_pid
                      << " blocker_prop=" << rep.ref_rec.blocker_prop_idx
                      << " img=(" << rep.ref_rec.blocker_sx << "," << rep.ref_rec.blocker_sy << ")"
                      << " cl=" << rep.ref_rec.clearance << "\n"
                      << "  CAND: idx=" << rep.cand_rec.idx
                      << " ts=" << (rep.cand_rec.has_timestamp ? std::to_string(rep.cand_rec.timestamp) : "-")
                      << " pose=(" << rep.cand_rec.x << ", " << rep.cand_rec.y << ", " << rep.cand_rec.theta << ")"
                      << " dec=" << decision_str(rep.cand_rec.decision)
                      << " blocker_pid=" << rep.cand_rec.blocker_pid
                      << " blocker_prop=" << rep.cand_rec.blocker_prop_idx
                      << " img=(" << rep.cand_rec.blocker_sx << "," << rep.cand_rec.blocker_sy << ")"
                      << " cl=" << rep.cand_rec.clearance << "\n";
            return 2;
        }

        Shape sh;
        if (!shape_json.empty()) sh = load_union_shape_json(shape_json);
        else if (shape_name == "disk") sh = make_unit_disk();
        else if (shape_name == "dimer") sh = make_unit_dimer();
        else if (shape_name == "arrow") sh = make_nonconvex_arrow();
        else if (shape_name == "c_ring16") sh = make_c_ring16();
        else throw std::runtime_error("Unknown built-in shape: " + shape_name);

        std::vector<Proposal> tape;
        if (!gen_tape.empty()) {
            tape = generate_uniform_tape(L, static_cast<double>(sh.theta_period), n_props, seed, with_ts);
            write_tape(gen_tape, tape);
            std::cout << "Generated tape: " << gen_tape << " (" << tape.size() << " proposals, L=" << L << ")\n";
        }
        if (!tape_in.empty()) {
            tape = read_tape(tape_in);
        } else if (tape.empty()) {
            tape = generate_uniform_tape(L, static_cast<double>(sh.theta_period), n_props, seed, with_ts);
        }

        RunResult res = run_naive_serial_rsa(sh, L, tape, eps_guard, stop_on_undec);
        if (!out_dec.empty()) write_decisions(out_dec, res.decisions);
        if (!out_acc.empty()) write_accepted(out_acc, res.accepted);
        if (!out_sum.empty()) write_summary_json(out_sum, res);

        std::cout << "shape=" << res.shape_id
                  << " oracle=" << res.oracle_mode
                  << " L=" << res.L
                  << " lim=" << res.periodic_lim
                  << " proposals=" << res.n_proposals
                  << " accepted=" << res.n_accepted
                  << " rejected=" << res.n_rejected
                  << " undecided=" << res.n_undecided
                  << " pair_img_checks=" << res.total_pair_image_checks
                  << " saturated=false"
                  << " stop=" << res.stop_reason << "\n";
        return (res.n_undecided > 0 && stop_on_undec) ? 3 : 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
