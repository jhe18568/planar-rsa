#pragma once

#include "strict_barrier/exact_geom.hpp"

#include <atomic>
#include <cstdint>
#include <gmpxx.h>
#include <mpfr.h>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strict_barrier {

enum class Rule : uint8_t { Vertex = 0, Balanced = 1 };

inline Rule parse_rule(const std::string& s) {
    if (s == "vertex") return Rule::Vertex;
    if (s == "balanced") return Rule::Balanced;
    throw std::invalid_argument("invalid rule: " + s);
}

inline const char* rule_name(Rule r) noexcept {
    return r == Rule::Vertex ? "vertex" : "balanced";
}

// Exact integer polynomial c[0] + c[1] t + ... (canonical trimmed trailing zeros)
struct ZPoly {
    std::vector<mpz_class> c;

    void trim() {
        while (!c.empty() && c.back() == 0) c.pop_back();
    }
    bool empty() const noexcept { return c.empty(); }
    int degree() const noexcept { return static_cast<int>(c.size()) - 1; }
    bool operator==(const ZPoly& o) const noexcept { return c == o.c; }

    ZPoly operator+(const ZPoly& o) const;
    ZPoly operator-(const ZPoly& o) const;
    ZPoly operator-() const;
    ZPoly operator*(const ZPoly& o) const;
    ZPoly scale(const mpz_class& k) const;
    ZPoly derivative() const;
    mpq_class eval(const mpq_class& t) const;
    int eval_sgn(const mpz_class& num, const mpz_class& den) const;
    int eval_sgn_mpq(const mpq_class& x) const { return eval_sgn(x.get_num(), x.get_den()); }

    // Divide out positive GCD of coefficients (preserves polynomial sign identically!)
    ZPoly primitive_pos() const;
    // Divide out GCD and force leading coefficient positive
    ZPoly primitive_monic_sign() const;
    static ZPoly pos_rem(ZPoly a, const ZPoly& b);
    static ZPoly exact_div_pos_sign(ZPoly a, const ZPoly& b);
    static ZPoly gcd(ZPoly a, ZPoly b);
    ZPoly square_free_part(bool preserve_sign) const;
};

struct ZPolyHash {
    size_t operator()(const ZPoly& p) const noexcept;
};

// Exact integer scaled representation of a line triple (A, B, C) such that
// common_den * (A_q, B_q, C_q) = (a, b, c) with common_den > 0.
struct LineTriple {
    ZPoly a, b, c;
    mpq_class qa[3], qb[3], qc[3];
    DInterval dqa[3], dqb[3], dqc[3];
    int dir_id = -1;
};

// Exact Minkowski obstacle image in one orientation branch (+1 or -1)
struct ImageObstacle {
    mpq_class bbox[4];
    DInterval dbbox[4];
    std::vector<std::vector<int>> groups;  // indices into BranchWorld::lines
};

struct LineKey {
    mpq_class coeffs[9];  // a[0..2], b[0..2], c[0..2] exact rational for deduplication
    bool operator==(const LineKey& o) const noexcept {
        for (int i = 0; i < 9; ++i) {
            if (coeffs[i] != o.coeffs[i]) return false;
        }
        return true;
    }
};

struct LineKeyHash {
    size_t operator()(const LineKey& k) const noexcept;
};

struct DirKey {
    mpq_class coeffs[6];  // a[0..2], b[0..2] exact rational for balanced direction dedup
    bool operator==(const DirKey& o) const noexcept {
        for (int i = 0; i < 6; ++i) {
            if (coeffs[i] != o.coeffs[i]) return false;
        }
        return true;
    }
};

struct DirKeyHash {
    size_t operator()(const DirKey& k) const noexcept;
};

struct BranchWorld {
    int branch = 1;
    std::vector<LineTriple> lines;
    std::vector<int> line_dir;
    std::vector<ZPoly> dir_a, dir_b;
    std::vector<ImageObstacle> images;
    std::unordered_map<LineKey, int, LineKeyHash> line_map;
    std::unordered_map<DirKey, int, DirKeyHash> dir_map;
};

void add_image_to_world(BranchWorld& w, const Image& img, mpfr_t tmp);
BranchWorld build_branch_world(const std::vector<Image>& images, int branch, mpfr_t tmp);
void build_both_branch_worlds(
    const std::vector<Image>& images,
    BranchWorld& world_pos,
    BranchWorld& world_neg,
    int workers = 0);

// Exact closed/open box & point predicates (shared cleanly with closed_barrier and finishing!)
inline bool aabb_overlaps_box(const ImageObstacle& img, const Box& box) noexcept {
    if (img.dbbox[1].hi < box.d[0].lo || box.d[1].hi < img.dbbox[0].lo ||
        img.dbbox[3].hi < box.d[2].lo || box.d[3].hi < img.dbbox[2].lo) {
        return false;
    }
    if (img.dbbox[0].hi <= box.d[1].lo && box.d[0].hi <= img.dbbox[1].lo &&
        img.dbbox[2].hi <= box.d[3].lo && box.d[2].hi <= img.dbbox[3].lo) {
        return true;
    }
    return img.bbox[0] <= box.q[1] && box.q[0] <= img.bbox[1] &&
           img.bbox[2] <= box.q[3] && box.q[2] <= img.bbox[3];
}

template <bool Closed>
bool line_positive_point(const LineTriple& ln, const mpq_class& x, const mpq_class& y,
                         const mpq_class& t, const DInterval& dx, const DInterval& dy,
                         const DInterval& dt);

template <bool Closed>
bool line_positive_box(const LineTriple& ln, const Box& box);

template <bool Closed>
bool owner_blocks_point(const BranchWorld& world, const ImageObstacle& img,
                        const mpq_class& xc, const mpq_class& yc, const mpq_class& tc,
                        const DInterval& dxc, const DInterval& dyc, const DInterval& dtc);

template <bool Closed>
bool covers_box_owner(const BranchWorld& world, const ImageObstacle& img, const Box& box,
                      std::unordered_map<int, bool>& line_cache,
                      const std::vector<uint8_t>* parent_rows = nullptr,
                      std::vector<uint8_t>* out_rows = nullptr);

// Sturm sequence & sign table cache (thread-local in parallel loops)
struct SturmCache {
    struct EndKey {
        int poly_id = 0;
        mpq_class l, r;
        bool operator==(const EndKey& o) const noexcept {
            return poly_id == o.poly_id && l == o.l && r == o.r;
        }
    };
    struct EndKeyHash {
        size_t operator()(const EndKey& k) const noexcept;
    };
    struct EndData {
        int s_lo = 0, s_hi = 0, s_left = 0, s_right = 0, roots = 0;
    };

    std::vector<ZPoly> polys;
    std::vector<std::vector<DInterval>> dpolys;
    std::vector<std::vector<ZPoly>> sturms;
    std::unordered_map<ZPoly, int, ZPolyHash> poly_ids;
    std::unordered_map<EndKey, EndData, EndKeyHash> end_cache;
    mpfr_t tmp;

    SturmCache();
    ~SturmCache();
    SturmCache(const SturmCache&) = delete;
    SturmCache& operator=(const SturmCache&) = delete;

    int intern(const ZPoly& p);
    const std::vector<ZPoly>& get_sturm(int pid);
    static int side_sign(const ZPoly& p, const mpq_class& x, int direction);
    static int count_roots(const std::vector<ZPoly>& seq, const mpq_class& l, const mpq_class& r);
    int fast_strict_interval(int pid, const DInterval& dt) const noexcept;
    EndData endpoint_data(int pid, const mpq_class& l, const mpq_class& r);
    EndData endpoint_data_fast(int pid, const mpq_class& l, const mpq_class& r, const DInterval& dt);
    int strict_sign(int pid, const mpq_class& l, const mpq_class& r, const DInterval& dt);
};

// Local tile chart matching kernel.chart + kernel.local indexing
struct TileLocalChart {
    struct LocalOwner {
        int global_idx = 0;
        std::vector<std::vector<int>> groups;  // local line indices
    };
    struct LocalDir {
        ZPoly a, b;
    };
    std::vector<LineTriple> lines;
    std::vector<int> line_dir;
    std::vector<LocalDir> dirs;
    std::vector<LocalOwner> owners;
};

TileLocalChart build_tile_chart(const BranchWorld& world, const std::vector<int>& tile_imgs);

struct LeafWitness {
    bool found = false;
    int i = -1;
    int j = -1;
    std::string address;
    std::string label;
};

// Runs open-obstacle finite traces on a leaf box (both prove and verify modes).
void run_leaf_cpp(
    const BranchWorld& world,
    const TileLocalChart& tchart,
    const std::vector<int>& active_owners,
    const Box& box,
    int branch,
    Rule rule,
    SturmCache& sc,
    std::vector<std::string>& out_words,
    LeafWitness& out_bad,
    const std::vector<std::string>* proof_words,
    const char*& err_msg);

// Pair-level OpenMP-task parallel variant (must be called inside an OpenMP parallel region
// when n_threads > 1; falls back cleanly to single-thread execution when n_threads <= 1).
void run_leaf_cpp_tasks(
    const BranchWorld& world,
    const TileLocalChart& tchart,
    const std::vector<int>& active_owners,
    const Box& box,
    int branch,
    Rule rule,
    SturmCache* sc_serial,
    std::vector<std::string>& out_words,
    LeafWitness& out_bad,
    const std::vector<std::string>* proof_words,
    const char*& err_msg,
    int n_threads,
    std::atomic<int>* active_subtasks,
    std::atomic<bool>* abort_flag = nullptr,
    bool collect_words = true);

// Solves full open-obstacle scene to strict-raw-polygons/v1 JSON.
JsonValue solve_open(
    const JsonValue& scene,
    int depth = 42,
    int64_t grid_override = 0,
    Rule rule = Rule::Vertex,
    int workers = 0);

// Independently verifies an INSERTABLE witness matching kernel.negative().
bool verify_negative_witness_z(
    const SceneData& sd,
    const JsonValue& witness,
    int depth,
    const mpz_class& grid_z,
    Rule rule);

bool verify_negative_witness(
    const SceneData& sd,
    const JsonValue& witness,
    int depth,
    int64_t grid,
    Rule rule);

// Verifies a strict-raw-polygons/v1 JSON certificate in parallel. Returns "INSERTABLE" or "SATURATED".
std::string verify_open(
    const JsonValue& scene,
    const JsonValue& cert,
    int workers = 0);

}  // namespace strict_barrier
