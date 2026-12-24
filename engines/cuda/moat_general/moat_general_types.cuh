#pragma once

// ============================================================================
// General-Shape Infinite-Plane Moat Engine
// File 1: Core Types, Constants, Parameters, Records, & Audit Receipt PODs
//
// Dual-target C++20 header:
//   - CPU host: g++ -O3 -frounding-math -fno-fast-math -ffp-contract=off -std=c++20
//   - CUDA GPU: nvcc -O3 -std=c++20 -arch=native --fmad=false
//
// Strictly read-only relative to existing cuda/{include,voxel,moat,tests}.
// ============================================================================

#include <cstdint>
#include <cstring>

#if !defined(__CUDA_ARCH__)
#include <vector>
#endif

#if defined(__CUDACC__)
#define MG_HD __host__ __device__
#define MG_INLINE __forceinline__
#define MG_NOINLINE __noinline__ inline
#else
#define MG_HD
#define MG_INLINE inline
#define MG_NOINLINE __attribute__((noinline)) inline
#endif

namespace moat_gen {

// ============================================================================
// 1. Sealed Status Codes & Diagnostic Failure Flags
// ============================================================================

enum class SealStatus : uint8_t {
    DIRECT_STRICT          = 0, // W x S^1 closed at T_1 using A_T1 blockers only
    ISOLATED_ACTIVE        = 1, // Active component C isolated from U & exterior, not finished
    FINISHED_STRICT        = 2, // Isolated at T_1 AND exact future rain sealed W x S^1
    UNSEALED_SAFE_INTERVAL = 3, // Safe deterministic [L_omega, U_omega] fallback
};

// Bitmask flags for exact per-realization diagnostics (NEVER silently drop a sample!)
constexpr uint32_t FLAG_NONE               = 0u;
constexpr uint32_t FLAG_RNG_OVERFLOW       = 1u << 0;
constexpr uint32_t FLAG_TILE_OVERFLOW      = 1u << 1;
constexpr uint32_t FLAG_SLAB_OVERFLOW      = 1u << 2;
constexpr uint32_t FLAG_SLAB_ARRIVAL_CAP   = 1u << 3;
constexpr uint32_t FLAG_ACC_CAP            = 1u << 4;
constexpr uint32_t FLAG_UNC_CAP            = 1u << 5;
constexpr uint32_t FLAG_COVER_LEAF_CAP     = 1u << 6;
constexpr uint32_t FLAG_COVER_DEPTH_CAP    = 1u << 7;
constexpr uint32_t FLAG_ISO_TILE_CAP       = 1u << 8;
constexpr uint32_t FLAG_ISO_ACTIVE_CAP     = 1u << 9;
constexpr uint32_t FLAG_ISO_CONTAM         = 1u << 10;
constexpr uint32_t FLAG_ISO_U_IN_TARGET    = 1u << 11;
constexpr uint32_t FLAG_FIN_STEP_CAP       = 1u << 12;
constexpr uint32_t FLAG_FIN_VOXEL_CAP      = 1u << 13;
constexpr uint32_t FLAG_FIN_ACC_CAP        = 1u << 14;
constexpr uint32_t FLAG_FIN_WEIGHT_OVERFLOW= 1u << 15;
constexpr uint32_t FLAG_AMBIGUOUS_PRED     = 1u << 16;
constexpr uint32_t FLAG_WINDOW_BDY_AMBIG   = 1u << 17;
constexpr uint32_t FLAG_BAD_PARAMS         = 1u << 18;
constexpr uint32_t FLAG_DIRECT_OPEN_WITNESS= 1u << 19; // Info bit: Stage 2 detected open pose early

// Witness leaf kinds for direct cover & isolation moat certificates
enum class LeafKind : uint8_t {
    OUT_OF_WINDOW      = 0, // Spatial box certified strictly outside closed W = B_{R_W}(0)
    SINGLE_OWNER       = 1, // Single blocker a in A eliminates whole 3D voxel via shape_pd_gt_iv
    FOUR_CORNER_CONVEX = 2, // Single blocker a in A (fixed (pa,pb) for capsules) kills all 4 corners
};

// ============================================================================
// 2. Fixed Static Scratch Limits (Zero malloc inside __device__ / MG_HD code)
// ============================================================================

constexpr int MG_MAX_SLAB_ARRIVALS = 8192;
constexpr int MG_MAX_ACC           = 2048;
constexpr int MG_MAX_UNC           = 24576;
constexpr int MG_MAX_GRID_SIDE     = 64;    // 64 x 64 = 4096 cells
constexpr int MG_MAX_GRID_CELLS    = MG_MAX_GRID_SIDE * MG_MAX_GRID_SIDE;
constexpr int MG_MAX_COVER_STACK   = 160;   // Supports 3D binary split depth up to 64+
constexpr int MG_MAX_ISO_TILES     = 4096;  // Up to 64x64 coarse tiles
constexpr int MG_MAX_ISO_VOXELS    = 49152; // Total surviving fine voxels across expanded tiles
constexpr int MG_MAX_ISO_ACTIVE    = 32768; // Max active voxels in BFS component C
constexpr int MG_MAX_FIN_VOXELS    = 32768; // Max active voxels during adaptive finisher (>= MG_MAX_ISO_ACTIVE!)
constexpr int MG_MAX_FIN_ACC       = 256;   // Max future particles accepted inside isolated C

// Exact pre-registered rational half-angle alignment for F6 w25_e30 (S vs C):
//   delta_half = -340020348 / 2^32 = -0.07916715648025274... (exact binary64!)
//   delta_rad  = 2 * atan(delta_half) = -9.053006337111269 deg
constexpr double F6_W25_E30_DELTA_HALF = -340020348.0 * 0x1.0p-32;

// Default 64-bit Philox key ("RSAGENR2")
constexpr uint64_t MG_DEFAULT_SEED_BASE = 0x52534147454E5232ULL;

// ============================================================================
// 3. Engine Parameters & Certified Shape Auxiliary Metadata
// ============================================================================

struct MoatGenParams {
    uint64_t seed_base       = MG_DEFAULT_SEED_BASE;
    double   R_W             = 1.6;   // Target center window radius W = B_{R_W}(0)
    double   R_out           = 13.6;  // Outer prefix disk radius D = B_{R_out}(0)
    double   T_1             = 12.5;  // Stage 1 prefix horizon time
    double   tile_size       = 2.0;   // Fixed spatial rain tile width (exact binary64!)
    double   slab_dt         = 1.0;   // Fixed temporal rain slab duration (exact binary64!)
    double   B_root          = 32.0;  // Power-of-2 half-width of root dyadic domain [-B_root, B_root]^2
    double   delta_half_a    = 0.0;   // Exact dyadic half-angle rotation shift for arm A
    double   delta_half_b    = 0.0;   // Exact dyadic half-angle rotation shift for arm B

    uint32_t max_cover_leaves = 131072;
    uint8_t  max_cover_depth  = 48;   // Max binary split depth (lx+ly+lt) in Stage 2 direct cover (3D: ~16 per axis!)

    // Stage 3 two-stage isolation grid resolution (dyadic levels on [-B_root, B_root]^2 x [-1, 1])
    uint8_t  iso_lxy_coarse   = 9;    // e.g. B_root=16 => side=32, h = 32/512 = 0.0625
    uint8_t  iso_lt_coarse    = 5;    // 32 half-angle bins per chart (64 over S^1)
    uint8_t  iso_lxy_fine     = 10;   // h = 32/1024 = 0.03125
    uint8_t  iso_lt_fine      = 6;    // 64 half-angle bins per chart (128 over S^1)
    uint8_t  iso_tile_shift   = 3;    // 2^3 = 8 fine cells per lazy BFS tile
    uint8_t  enable_stage3    = 1;    // 1 = run isolate_finish when Stage 2 does not direct-seal
    uint8_t  enable_finisher  = 1;    // 1 = finish isolated component to FINISHED_STRICT

    uint32_t fin_max_steps    = 65536;
    uint8_t  fin_max_depth    = 54;   // Max total level lx+ly+lt in finisher adaptive splitting
    uint8_t  fin_refine_rej   = 8;    // Consecutive geometric rejects before adaptive voxel split
    uint8_t  fin_ang_shift    = 4;    // Deterministic integer angular-to-spatial split level shift (0..12)
    uint8_t  pad1             = 0;
};
static_assert(sizeof(MoatGenParams) == 96);

// Certified shape metadata precomputed on host & copied to GPU __constant__ alongside Shape2D
struct ShapeCertMeta {
    double area_lo;      // Certified lower bound on actual |K|
    double area_hi;      // Certified upper bound on actual |K|
    double r_max_cert;   // Certified upper bound on max_{v in K} |v| relative to rotation center 0
    double r_in_cert;    // Certified lower bound on centered inradius (0 for C-ring!)
    // Precomputed certified Iv enclosures for cos(arc_ang[i]), sin(arc_ang[i]) (zero runtime trig!)
    double arc_ux_lo[65];
    double arc_ux_hi[65];
    double arc_uy_lo[65];
    double arc_uy_hi[65];
    char   canonical_name[64];
    char   shape_sha256[65];
    uint8_t pad[7];
};

// ============================================================================
// 4. Compact 3D Dyadic Voxel & Pose Types
// ============================================================================

struct DyadicVoxel3D {
    uint32_t ix;
    uint32_t iy;
    uint32_t it;      // chart_idx = it >> lt (0 => +1, 1 => -1); local_it = it & ((1u<<lt)-1)
    uint8_t  lx;
    uint8_t  ly;
    uint8_t  lt;
    uint8_t  mask;    // Bitmask in coupled finisher: bit0 = arm A alive, bit1 = arm B alive
};
static_assert(sizeof(DyadicVoxel3D) == 16);

// Rain arrival in immutable shared rain coordinates (before arm-specific delta shift)
struct RainArrival {
    double   time;
    double   x;
    double   y;
    double   t_half;     // Exact 53-bit dyadic in [-1, 1] (0.0 for disk-only optional mode)
    uint32_t tile_id;
    uint32_t slab_obj;   // (slab << 24) | (obj_id & 0xFFFFFFu) for deterministic tie-break
    int8_t   chart_sign; // +1 or -1
    uint8_t  pad[7];
};
static_assert(sizeof(RainArrival) == 48);

// Placed particle stored in A or A_fin (caches exact rain pose + rotated Iv (c,s) bounds)
struct PlacedParticle {
    double   x;
    double   y;
    double   t_half;     // Original rain t_half in [-1, 1]
    double   c_lo;       // Certified outward-rounded cos(phi + delta) lower bound
    double   c_hi;       // Certified outward-rounded cos(phi + delta) upper bound
    double   s_lo;       // Certified outward-rounded sin(phi + delta) lower bound
    double   s_hi;       // Certified outward-rounded sin(phi + delta) upper bound
    int32_t  chart_sign; // Original rain chart_sign (+1 or -1)
    int32_t  next;       // Intrusive spatial grid linked list next index (-1 = end)
};

// Compact uncertain particle stored in U (recomputes Iv (c,s) only on broad-phase hit)
struct UncertainParticle {
    double   x;
    double   y;
    double   t_half;
    int32_t  chart_sign;
    int32_t  next;
};
static_assert(sizeof(UncertainParticle) == 32);

// ============================================================================
// 5. Per-Arm & Per-Pair Output Accounting Records
// ============================================================================

struct MoatGenArmRecord {
    uint64_t   pair_id;
    uint8_t    status;           // SealStatus
    uint8_t    iso_used_fine;    // 0 = coarse iso grid, 1 = fine iso grid
    uint8_t    arm_idx;          // 0 = Arm A, 1 = Arm B
    uint8_t    pad0;
    uint32_t   flags;            // Diagnostic bitmask

    uint64_t   n_arrivals;       // Total Stage-1 rain arrivals in D = B_{R_out} up to T_1
    uint64_t   n_acc_p1;         // |A_{T_1}| in D
    uint64_t   n_rej_p1;         // |R_{T_1}| in D
    uint64_t   n_unc_p1;         // |U_{T_1}| in D
    uint32_t   n_A_in_W;         // |{a in A_{T_1} : center(a) in W}|
    uint32_t   n_U_in_W;         // |{u in U_{T_1} : center(u) in W}|

    uint64_t   n_fin_thin_steps; // Total Haar-thinned draws in Stage-3 finisher
    uint64_t   n_fin_proposals;  // Geometric proposals tested in Stage-3 finisher
    uint32_t   n_fin_acc;        // |A_fin| accepted in isolated C
    uint32_t   n_fin_acc_in_W;   // |{a in A_fin : center(a) in W}|

    uint32_t   L_int;            // Certified deterministic integer lower bound on N_infty(W)
    uint32_t   U_int;            // Certified deterministic integer upper bound on N_infty(W)
    double     X_lo;             // Certified lower bound on X_W = (|K|/|W|) N_infty(W)
    double     X_hi;             // Certified upper bound on X_W = (|K|/|W|) N_infty(W)

    uint32_t   direct_leaves;
    uint32_t   iso_tiles_exp;
    uint32_t   iso_active_init;
    uint32_t   iso_moat_leaves;
    uint32_t   iso_disjoint_surv;
    uint32_t   fin_ops_count;
    uint64_t   witness_digest;   // Deterministic 64-bit FNV-1a digest of all poses, counts & status (GPU==CPU parity!)
};
static_assert(sizeof(MoatGenArmRecord) == 136);

struct MoatGenPairRecord {
    uint64_t        pair_id;
    MoatGenArmRecord arm_a;
    MoatGenArmRecord arm_b;
    double          diff_lo;     // Certified paired interval lower bound: X_A_lo - X_B_hi
    double          diff_hi;     // Certified paired interval upper bound: X_A_hi - X_B_lo
};

// ============================================================================
// 6. Binary Audit Receipt PODs (Exported by CPU/GPU, Cold-Verified by FLINT Arb)
// ============================================================================

struct ReceiptLeaf {
    uint32_t ix;
    uint32_t iy;
    uint32_t it;
    uint8_t  lx;
    uint8_t  ly;
    uint8_t  lt;
    uint8_t  kind;         // LeafKind
    uint8_t  blocker_fin;  // 0 = blocker in A_T1, 1 = blocker in A_fin
    uint8_t  pad0;
    uint16_t pa;           // Primitive index on probe (0xFFFF for ArcSpline/inscribed)
    uint16_t pb;           // Primitive index on blocker (0xFFFF for ArcSpline/inscribed)
    uint32_t blocker_id;   // Index into A_T1 (or A_fin if blocker_fin == 1)
};
static_assert(sizeof(ReceiptLeaf) == 28);

enum class FinOpKind : uint8_t {
    SPLIT          = 0, // Split active voxel `idx` along `axis` (0=x, 1=y, 2=t); child0 at idx, child1 appended
    ELIM_ARM       = 1, // Eliminate active voxel `idx` for `arm_bit` (0 or 1) via blocker (blocker_fin, blocker_id, leaf_kind, pa, pb); if mask==0 swap-remove
    CLEAR_ARM_DONE = 2, // Arm `arm_bit` has sealed W (all remaining voxels with arm_bit are certified OutOfWindow); clear arm_bit across C and compact
    DRAW_STEP      = 3, // Execute one Philox draw at `fin_step` = `blocker_id` on current active list C
};

struct ReceiptFinOp {
    uint8_t  op;           // FinOpKind
    uint8_t  axis_or_arm;  // SPLIT: axis (0=x,1=y,2=t); ELIM/CLEAR: arm_idx (0 or 1)
    uint8_t  leaf_kind;    // ELIM: LeafKind (SINGLE_OWNER or FOUR_CORNER_CONVEX)
    uint8_t  blocker_fin;  // ELIM: 0 = A_T1, 1 = A_fin
    uint16_t idx;          // Voxel index in C
    uint16_t pa;           // ELIM: probe primitive index
    uint16_t pb;           // ELIM: blocker primitive index
    uint16_t pad;
    uint32_t blocker_id;   // ELIM: blocker index; DRAW_STEP: fin_step
};
static_assert(sizeof(ReceiptFinOp) == 16);

struct ReceiptTileCoord {
    uint16_t tx;
    uint16_t ty;
};
static_assert(sizeof(ReceiptTileCoord) == 4);

struct ReceiptFinAccPose {
    double  x;
    double  y;
    double  t_half;
    int32_t chart_sign;
    uint32_t fin_step;
};
static_assert(sizeof(ReceiptFinAccPose) == 32);

#if !defined(__CUDA_ARCH__)

// Host-side dynamic audit receipt collector (passed as nullptr during pure high-speed sweeps!)
struct AuditReceiptArm {
    uint64_t pair_id = 0;
    uint8_t  arm_idx = 0;
    uint8_t  status  = static_cast<uint8_t>(SealStatus::UNSEALED_SAFE_INTERVAL);
    uint8_t  iso_lxy = 0;
    uint8_t  iso_lt  = 0;
    uint8_t  iso_tile_shift = 3;
    uint32_t fin_stream_tag = 0;
    double   delta_half = 0.0;
    char     shape_name[64] = {};

    // Recorded engine 3-state classification on Stage-1 arrivals (0=A, 1=R, 2=U)
    // Used so FLINT Arb verifies soundness of engine's (A, R, U) partition directly!
    std::vector<uint8_t> arrival_states;

    // Stage 2 DIRECT_STRICT cover leaves (if status == DIRECT_STRICT)
    std::vector<ReceiptLeaf> direct_leaves;

    // Stage 3 ISOLATED_ACTIVE / FINISHED_STRICT isolation certificate
    std::vector<ReceiptTileCoord> iso_tiles;
    std::vector<ReceiptLeaf>      iso_moat_leaves;
    std::vector<DyadicVoxel3D>    iso_active;
    std::vector<DyadicVoxel3D>    iso_disjoint_surv;

    // Stage 3 finisher accepted poses & exact op log (for single-arm or arm's own record)
    std::vector<ReceiptFinAccPose> fin_accepted;
    std::vector<ReceiptFinOp>      fin_ops; // Single-arm finisher ops (empty if coupled pair log used)

    MoatGenArmRecord summary{};

    void clear() {
        fin_stream_tag = 0;
        arrival_states.clear();
        direct_leaves.clear();
        iso_tiles.clear();
        iso_moat_leaves.clear();
        iso_active.clear();
        iso_disjoint_surv.clear();
        fin_accepted.clear();
        fin_ops.clear();
        summary = {};
    }
};

struct AuditReceiptPair {
    uint64_t pair_id = 0;
    uint8_t  is_paired = 0;
    uint8_t  coupled_finisher = 0; // 1 if shared C^{AB} finisher ran for both arms together
    AuditReceiptArm arm_a;
    AuditReceiptArm arm_b;
    // Shared coupled finisher initial active list & op log (used when coupled_finisher == 1)
    std::vector<DyadicVoxel3D> coupled_init_C;
    std::vector<ReceiptFinOp>  coupled_fin_ops;
};

// Binary file header magic: "MGCRT001"
constexpr char MG_CERT_MAGIC[8] = {'M', 'G', 'C', 'R', 'T', '0', '0', '1'};

#endif // !defined(__CUDA_ARCH__)

} // namespace moat_gen
