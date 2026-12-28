// ============================================================================
// Independent Zero-Shared-Code FLINT 3.3.1 Arb Cold Verifier
//           for General-Shape Infinite-Plane Moat Receipts ("MGCRT001")
//
// Only this verifier uses the headers in detail/. It shares no code with the solver.
// Independently verifies in FLINT 3.3.1 (arb_t + fmpq_t, 128->256->512-bit):
//   1. SHA-256 footer integrity of the binary MGCRT001 receipt file
//   2. Frozen shape identity, bit-exact arc/capsule tables, Arb r_max/r_in,
//      asymmetry (2-chart necessity), and Arb actual area enclosure [A_lo, A_hi]
//   3. Immutable zero-overlap tile/slab Philox-4x32-10 rain regeneration,
//      exact 192-bit integer Haar rejection, exact rational delta_half rotation
//   4. Soundness of 3-state {R, A, U} causal prefix (including tight M(p)+R_*<=R_out)
//   5. DIRECT_STRICT: exact non-periodic dyadic trie partition completeness over
//      [-B_root, B_root]^2 x S^1 + Arb verification of every OutOfWindow,
//      SingleOwner, and FourCornerConvex leaf (fixed (pa,pb) for C-ring!)
//   6. ISOLATED_ACTIVE / FINISHED_STRICT: exact 4-condition Isolation Theorem
//      in Arb (tile partition completeness, window coverage, exterior safety,
//      U-disjointness, surviving-voxel disjointness, moat-leaf witnesses) +
//      step-by-step bit-exact finisher replay (SPLIT/ELIM/CLEAR/DRAW) in Arb!
//   7. Exact integer L_int, U_int and density interval [X_lo, X_hi] soundness.
//
// Build:
//   make cold-verifier
// ============================================================================

#include "detail/arithmetic.hpp"
#include "detail/binary_reader.hpp"
#include "detail/frozen_shapes.hpp"
#include "detail/rain_replay.hpp"
#include "detail/geometry.hpp"
#include "detail/partition.hpp"
#include "detail/receipt.hpp"
#include "detail/prefix.hpp"
#include "detail/finisher.hpp"
#include "detail/bounds.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <iomanip>
#include <ios>
#include <iostream>
#include <mutex>
#include <ratio>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            std::cerr << "Usage: moat_general_cold_verify FILE [--threads N] [--out-json PATH]\n";
            return 2;
        }
        const std::string path = argv[1];
        int threads = 6;
        std::string out_json;
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--threads" && i + 1 < argc) threads = std::max(1, std::stoi(argv[++i]));
            else if (arg == "--out-json" && i + 1 < argc) out_json = argv[++i];
            else throw std::runtime_error("Unknown option: " + arg);
        }

        const auto t0 = std::chrono::steady_clock::now();
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        require(bool(ifs), "cannot open receipt file: " + path);
        const size_t fsize = static_cast<size_t>(ifs.tellg());
        require(fsize > 64 + 32, "receipt file too small");
        ifs.seekg(0);
        std::vector<uint8_t> raw(fsize);
        ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(fsize));
        require(bool(ifs), "failed reading receipt file");

        // 1. Verify SHA-256 footer!
        const Bytes body(raw.data(), fsize - 64);
        const std::string footer_sha(reinterpret_cast<const char*>(raw.data() + fsize - 64), 64);
        const std::string calc_sha = sha256_hex(body);
        require(footer_sha == calc_sha, "SHA-256 footer mismatch!");

        // 2. Parse Header & Verify Frozen Shapes in FLINT Arb!
        BinReader r{body, 0};
        auto magic = r.take(8);
        require(std::memcmp(magic.data(), "MGCRT001", 8) == 0, "bad MGCRT001 magic");
        const uint32_t version = r.u32();
        require(version == 1u, "unsupported MGCRT version");
        const uint8_t is_paired = r.u8();
        r.take(3);
        const uint32_t n_records    = r.u32();
        const uint32_t params_bytes = r.u32();
        const uint32_t shape_bytes  = r.u32();
        const uint32_t meta_bytes   = r.u32();
        require(params_bytes == 96u && shape_bytes == 26400u, "ABI size mismatch in header");

        Params params{};
        {
            auto pb = r.take(params_bytes);
            BinReader pr{pb, 0};
            params.seed_base = pr.u64();
            params.R_W = pr.f64(); params.R_out = pr.f64(); params.T_1 = pr.f64();
            params.tile_size = pr.f64(); params.slab_dt = pr.f64(); params.B_root = pr.f64();
            params.delta_half_a = pr.f64(); params.delta_half_b = pr.f64();
            params.max_cover_leaves = pr.u32();
            params.max_cover_depth = pr.u8();
            params.iso_lxy_coarse = pr.u8(); params.iso_lt_coarse = pr.u8();
            params.iso_lxy_fine = pr.u8(); params.iso_lt_fine = pr.u8();
            params.iso_tile_shift = pr.u8(); params.enable_stage3 = pr.u8(); params.enable_finisher = pr.u8();
            params.fin_max_steps = pr.u32();
            params.fin_max_depth = pr.u8(); params.fin_refine_rej = pr.u8();
            params.fin_ang_shift = pr.u8();
        }

        const Bytes sh_a_raw = r.take(shape_bytes);
        const Bytes mt_a_raw = r.take(meta_bytes);
        const VerifiedShape sh_a = verify_frozen_shape(sh_a_raw, mt_a_raw);

        VerifiedShape sh_b{};
        if (is_paired) {
            const Bytes sh_b_raw = r.take(shape_bytes);
            const Bytes mt_b_raw = r.take(meta_bytes);
            sh_b = verify_frozen_shape(sh_b_raw, mt_b_raw);
        }

        // Strictly validate ALL header parameters BEFORE parsing or touching rain!
        const double max_rmax = is_paired ? std::max(sh_a.r_max_arb, sh_b.r_max_arb) : sh_a.r_max_arb;
        validate_header_params(params, max_rmax);

        // Parse all records into memory for parallel FLINT verification
        std::vector<ArmReceipt> single_recs;
        std::vector<PairReceipt> pair_recs;
        if (!is_paired) {
            single_recs.reserve(n_records);
            for (uint32_t i = 0; i < n_records; ++i) single_recs.push_back(read_arm_receipt(r));
        } else {
            pair_recs.reserve(n_records);
            for (uint32_t i = 0; i < n_records; ++i) {
                PairReceipt pr{};
                pr.pair_id = r.u64();
                pr.is_paired = r.u8();
                pr.coupled_finisher = r.u8();
                r.take(6);
                pr.arm_a = read_arm_receipt(r);
                pr.arm_b = read_arm_receipt(r);
                const uint32_t nc = r.u32();
                pr.coupled_init_C.resize(nc);
                for (uint32_t k = 0; k < nc; ++k) {
                    pr.coupled_init_C[k].ix = r.u32(); pr.coupled_init_C[k].iy = r.u32(); pr.coupled_init_C[k].it = r.u32();
                    pr.coupled_init_C[k].lx = r.u8(); pr.coupled_init_C[k].ly = r.u8(); pr.coupled_init_C[k].lt = r.u8();
                    pr.coupled_init_C[k].mask = r.u8();
                }
                const uint32_t no = r.u32();
                pr.coupled_fin_ops.resize(no);
                for (uint32_t k = 0; k < no; ++k) {
                    pr.coupled_fin_ops[k].op = r.u8(); pr.coupled_fin_ops[k].axis_or_arm = r.u8();
                    pr.coupled_fin_ops[k].leaf_kind = r.u8(); pr.coupled_fin_ops[k].blocker_fin = r.u8();
                    pr.coupled_fin_ops[k].idx = r.u16(); pr.coupled_fin_ops[k].pa = r.u16(); pr.coupled_fin_ops[k].pb = r.u16(); r.u16();
                    pr.coupled_fin_ops[k].blocker_id = r.u32();
                }
                pair_recs.push_back(std::move(pr));
            }
        }
        require(r.pos == body.size(), "trailing unparsed bytes before SHA-256 footer");

        // 3. Multi-threaded FLINT Arb Verification of ALL Records!
        std::atomic<uint32_t> next_i{0};
        std::atomic<uint32_t> n_pass{0}, n_fail{0};
        std::atomic<uint32_t> cnt_direct{0}, cnt_finished{0}, cnt_iso{0}, cnt_unsealed{0};
        std::mutex err_mu;
        std::vector<std::string> errors;

        auto bump_status = [&](uint8_t st) {
            if (st == 0u) ++cnt_direct;
            else if (st == 2u) ++cnt_finished;
            else if (st == 1u) ++cnt_iso;
            else ++cnt_unsealed;
        };

        auto worker = [&]() {
            while (true) {
                const uint32_t idx = next_i.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= n_records) break;
                try {
                    if (!is_paired) {
                        const auto& ar = single_recs[idx];
                        bind_arm_receipt(ar, ar.pair_id, 0u, sh_a, params, params.delta_half_a);
                        require(ar.fin_stream_tag == 0u, "single-mode fin_stream_tag != 0");
                        const auto rain = regen_full_prefix_rain(ar.pair_id, params);
                        const auto pref = verify_stage1_prefix(sh_a, params, rain, ar);
                        std::vector<Pose> v_fin_acc;
                        uint32_t v_fin_in_W = 0u;
                        if (ar.status == 0u) {
                            require(ar.fin_ops.empty() && ar.fin_accepted.empty(), "DIRECT_STRICT has finisher data");
                            verify_direct_strict(sh_a, params, pref, ar);
                        } else if (ar.status == 1u || ar.status == 2u) {
                            verify_isolation_certificate(sh_a, params, pref, ar);
                            const bool should_run_fin = (params.enable_finisher != 0u) && (ar.iso_active.size() <= 32768u);
                            if (should_run_fin) {
                                std::vector<VoxelRec> init_C = ar.iso_active;
                                for (auto& v : init_C) v.mask = 1u;
                                const VerifiedShape* shs[2] = {&sh_a, nullptr};
                                const VerifiedPrefix* prefs[2] = {&pref, nullptr};
                                const ArmReceipt* recs[2] = {&ar, nullptr};
                                const auto vf = verify_finisher_replay(ar.pair_id, 0u, params,
                                                                       std::move(init_C), ar.fin_ops, shs, prefs, recs);
                                v_fin_acc  = vf.fin_acc[0];
                                v_fin_in_W = vf.fin_in_W[0];
                            } else {
                                require(ar.status == 1u, "FINISHED_STRICT claimed when finisher disabled or C > cap");
                                require(ar.fin_ops.empty() && ar.fin_accepted.empty(),
                                        "finisher data present when finisher disabled or C > cap");
                            }
                        } else {
                            require(ar.fin_ops.empty() && ar.fin_accepted.empty(), "UNSEALED has finisher data");
                        }
                        verify_arm_bounds(sh_a, params, pref, v_fin_acc, v_fin_in_W, ar);
                        bump_status(ar.status);
                    } else {
                        const auto& pr = pair_recs[idx];
                        require(pr.is_paired == 1u, "paired record has is_paired != 1");
                        require(pr.coupled_finisher <= 1u, "invalid coupled_finisher flag");
                        bind_arm_receipt(pr.arm_a, pr.pair_id, 0u, sh_a, params, params.delta_half_a);
                        bind_arm_receipt(pr.arm_b, pr.pair_id, 1u, sh_b, params, params.delta_half_b);
                        const auto rain = regen_full_prefix_rain(pr.pair_id, params);
                        const auto pref_a = verify_stage1_prefix(sh_a, params, rain, pr.arm_a);
                        const auto pref_b = verify_stage1_prefix(sh_b, params, rain, pr.arm_b);

                        if (pr.arm_a.status == 0u) verify_direct_strict(sh_a, params, pref_a, pr.arm_a);
                        else if (pr.arm_a.status == 1u || pr.arm_a.status == 2u)
                            verify_isolation_certificate(sh_a, params, pref_a, pr.arm_a);

                        if (pr.arm_b.status == 0u) verify_direct_strict(sh_b, params, pref_b, pr.arm_b);
                        else if (pr.arm_b.status == 1u || pr.arm_b.status == 2u)
                            verify_isolation_certificate(sh_b, params, pref_b, pr.arm_b);

                        // Independently derive need_fin, coupled eligibility, stream tags, and canonical exp_C!
                        const bool need_fin_a = (params.enable_finisher != 0u) && (pr.arm_a.status == 1u || pr.arm_a.status == 2u);
                        const bool need_fin_b = (params.enable_finisher != 0u) && (pr.arm_b.status == 1u || pr.arm_b.status == 2u);

                        bool exp_coupled = false;
                        std::vector<VoxelRec> exp_C;
                        if (need_fin_a && need_fin_b && (sh_a.is_disk == sh_b.is_disk)) {
                            const uint8_t dlxy = std::max(pr.arm_a.iso_lxy, pr.arm_b.iso_lxy);
                            const uint8_t dlt  = std::max(pr.arm_a.iso_lt,  pr.arm_b.iso_lt);
                            bool merge_ok = true;
                            auto add_ref = [&](const std::vector<VoxelRec>& src, uint8_t bit, bool disk) {
                                for (const auto& v : src) {
                                    if (!merge_ok) return;
                                    const uint32_t sx = 1u << (dlxy - v.lx);
                                    const uint32_t sy = 1u << (dlxy - v.ly);
                                    const uint32_t st = disk ? 1u : (1u << (dlt - v.lt));
                                    const uint32_t cidx = disk ? 0u : (v.it >> v.lt);
                                    const uint32_t blit = disk ? 0u : ((v.it & ((v.lt == 0u) ? 0u : ((1u << v.lt) - 1u))) << (dlt - v.lt));
                                    for (uint32_t dy = 0; dy < sy && merge_ok; ++dy)
                                        for (uint32_t dx = 0; dx < sx && merge_ok; ++dx)
                                            for (uint32_t dt = 0; dt < st && merge_ok; ++dt) {
                                                VoxelRec nv{(v.ix << (dlxy - v.lx)) | dx,
                                                            (v.iy << (dlxy - v.ly)) | dy,
                                                            disk ? 0u : ((cidx << dlt) | (blit | dt)),
                                                            dlxy, dlxy, disk ? uint8_t(0) : dlt, bit};
                                                bool found = false;
                                                for (auto& e : exp_C) {
                                                    if (e.ix == nv.ix && e.iy == nv.iy && e.it == nv.it &&
                                                        e.lx == nv.lx && e.ly == nv.ly && e.lt == nv.lt) {
                                                        e.mask |= bit; found = true; break;
                                                    }
                                                }
                                                if (!found) {
                                                    if (exp_C.size() >= 32768u) { merge_ok = false; return; }
                                                    exp_C.push_back(nv);
                                                }
                                            }
                                }
                            };
                            add_ref(pr.arm_a.iso_active, 1u, sh_a.is_disk);
                            add_ref(pr.arm_b.iso_active, 2u, sh_b.is_disk);
                            if (merge_ok) {
                                exp_coupled = true;
                                sort_voxels_canonical(exp_C);
                            }
                        }

                        require(pr.coupled_finisher == (exp_coupled ? 1u : 0u),
                                "coupled_finisher flag disagrees with independently derived eligibility!");

                        std::vector<Pose> v_fin_acc_a, v_fin_acc_b;
                        uint32_t v_fin_in_W_a = 0u, v_fin_in_W_b = 0u;
                        if (exp_coupled) {
                            require(pr.arm_a.fin_stream_tag == 0u && pr.arm_b.fin_stream_tag == 0u,
                                    "coupled mode arm fin_stream_tag != 0");
                            require(pr.arm_a.fin_ops.empty() && pr.arm_b.fin_ops.empty(),
                                    "coupled mode has unexpected per-arm fin_ops");
                            require(exp_C.size() == pr.coupled_init_C.size(), "coupled_init_C size mismatch");
                            for (size_t k = 0; k < exp_C.size(); ++k) {
                                const auto& e = exp_C[k]; const auto& g = pr.coupled_init_C[k];
                                require(e.ix==g.ix && e.iy==g.iy && e.it==g.it && e.lx==g.lx && e.ly==g.ly && e.lt==g.lt && e.mask==g.mask,
                                        "coupled_init_C does not match canonical sorted refined union!");
                            }
                            const VerifiedShape* shs[2] = {&sh_a, &sh_b};
                            const VerifiedPrefix* prefs[2] = {&pref_a, &pref_b};
                            const ArmReceipt* recs[2] = {&pr.arm_a, &pr.arm_b};
                            const auto vf = verify_finisher_replay(pr.pair_id, 0u, params, std::move(exp_C),
                                                                   pr.coupled_fin_ops, shs, prefs, recs);
                            v_fin_acc_a = vf.fin_acc[0]; v_fin_in_W_a = vf.fin_in_W[0];
                            v_fin_acc_b = vf.fin_acc[1]; v_fin_in_W_b = vf.fin_in_W[1];
                        } else {
                            require(pr.coupled_init_C.empty() && pr.coupled_fin_ops.empty(),
                                    "uncoupled mode has unexpected coupled finisher data");
                            const bool run_a = need_fin_a && (pr.arm_a.iso_active.size() <= 32768u);
                            const bool run_b = need_fin_b && (pr.arm_b.iso_active.size() <= 32768u);
                            require(pr.arm_a.fin_stream_tag == (run_a ? 1u : 0u),
                                    "uncoupled Arm A fin_stream_tag mismatch!");
                            require(pr.arm_b.fin_stream_tag == (run_b ? 2u : 0u),
                                    "uncoupled Arm B fin_stream_tag mismatch!");
                            if (run_a) {
                                std::vector<VoxelRec> init_C = pr.arm_a.iso_active;
                                for (auto& v : init_C) v.mask = 1u;
                                const VerifiedShape* shs[2] = {&sh_a, nullptr};
                                const VerifiedPrefix* prefs[2] = {&pref_a, nullptr};
                                const ArmReceipt* recs[2] = {&pr.arm_a, nullptr};
                                const auto vf = verify_finisher_replay(pr.pair_id, 1u, params,
                                                                       std::move(init_C), pr.arm_a.fin_ops, shs, prefs, recs);
                                v_fin_acc_a = vf.fin_acc[0]; v_fin_in_W_a = vf.fin_in_W[0];
                            } else {
                                require(pr.arm_a.status != 2u, "Arm A FINISHED_STRICT without eligible finisher");
                                require(pr.arm_a.fin_ops.empty() && pr.arm_a.fin_accepted.empty(),
                                        "Arm A unexpected finisher data");
                            }
                            if (run_b) {
                                std::vector<VoxelRec> init_C = pr.arm_b.iso_active;
                                for (auto& v : init_C) v.mask = 1u;
                                const VerifiedShape* shs[2] = {&sh_b, nullptr};
                                const VerifiedPrefix* prefs[2] = {&pref_b, nullptr};
                                const ArmReceipt* recs[2] = {&pr.arm_b, nullptr};
                                const auto vf = verify_finisher_replay(pr.pair_id, 2u, params,
                                                                       std::move(init_C), pr.arm_b.fin_ops, shs, prefs, recs);
                                v_fin_acc_b = vf.fin_acc[0]; v_fin_in_W_b = vf.fin_in_W[0];
                            } else {
                                require(pr.arm_b.status != 2u, "Arm B FINISHED_STRICT without eligible finisher");
                                require(pr.arm_b.fin_ops.empty() && pr.arm_b.fin_accepted.empty(),
                                        "Arm B unexpected finisher data");
                            }
                        }
                        verify_arm_bounds(sh_a, params, pref_a, v_fin_acc_a, v_fin_in_W_a, pr.arm_a);
                        verify_arm_bounds(sh_b, params, pref_b, v_fin_acc_b, v_fin_in_W_b, pr.arm_b);
                        bump_status(pr.arm_a.status);
                        bump_status(pr.arm_b.status);
                    }
                    ++n_pass;
                } catch (const std::exception& ex) {
                    ++n_fail;
                    std::lock_guard<std::mutex> lk(err_mu);
                    errors.push_back("record[" + std::to_string(idx) + "]: " + ex.what());
                }
            }
        };

        std::vector<std::thread> pool;
        for (int t = 0; t < threads; ++t) pool.emplace_back(worker);
        for (auto& th : pool) th.join();

        const double wall_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();

        std::printf(
            "=== moat_general_cold_verify (FLINT 3.3.1 Arb) ===\n"
            "file=%s | sha256=%s | paired=%u | records=%u | PASS=%u | FAIL=%u | wall_ms=%.2f\n"
            "shape_a=%s | Arb r_max=%.12f r_in=%.12f area=[%.16f, %.16f]\n",
            path.c_str(), calc_sha.c_str(), unsigned(is_paired), n_records,
            n_pass.load(), n_fail.load(), wall_ms,
            sh_a.name.c_str(), sh_a.r_max_arb, sh_a.r_in_arb, sh_a.area_lo_arb, sh_a.area_hi_arb
        );
        if (is_paired) {
            std::printf("shape_b=%s | Arb r_max=%.12f r_in=%.12f area=[%.16f, %.16f]\n",
                        sh_b.name.c_str(), sh_b.r_max_arb, sh_b.r_in_arb, sh_b.area_lo_arb, sh_b.area_hi_arb);
        }
        std::printf("verified_arms: DIRECT_STRICT=%u FINISHED_STRICT=%u ISOLATED_ACTIVE=%u UNSEALED=%u\n",
                    cnt_direct.load(), cnt_finished.load(), cnt_iso.load(), cnt_unsealed.load());

        for (const auto& e : errors) std::fprintf(stderr, "VERIFY_FAIL: %s\n", e.c_str());

        if (!out_json.empty()) {
            std::ofstream ofs(out_json);
            ofs << std::setprecision(17)
                << "{\n"
                << "  \"file\": \"" << path << "\",\n"
                << "  \"sha256\": \"" << calc_sha << "\",\n"
                << "  \"is_paired\": " << unsigned(is_paired) << ",\n"
                << "  \"records\": " << n_records << ",\n"
                << "  \"passed\": " << n_pass.load() << ",\n"
                << "  \"failed\": " << n_fail.load() << ",\n"
                << "  \"wall_ms\": " << wall_ms << ",\n"
                << "  \"shape_a\": \"" << sh_a.name << "\",\n"
                << "  \"shape_a_arb_area_lo\": " << sh_a.area_lo_arb << ",\n"
                << "  \"shape_a_arb_area_hi\": " << sh_a.area_hi_arb << ",\n"
                << "  \"shape_b\": \"" << (is_paired ? sh_b.name : "") << "\",\n"
                << "  \"shape_b_arb_area_lo\": " << (is_paired ? sh_b.area_lo_arb : 0.0) << ",\n"
                << "  \"shape_b_arb_area_hi\": " << (is_paired ? sh_b.area_hi_arb : 0.0) << ",\n"
                << "  \"verified_direct_strict\": " << cnt_direct.load() << ",\n"
                << "  \"verified_finished_strict\": " << cnt_finished.load() << ",\n"
                << "  \"verified_isolated_active\": " << cnt_iso.load() << ",\n"
                << "  \"verified_unsealed\": " << cnt_unsealed.load() << "\n"
                << "}\n";
        }
        return (n_fail.load() == 0u) ? 0 : 1;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "COLD_VERIFY FATAL: %s\n", ex.what());
        return 1;
    }
}
