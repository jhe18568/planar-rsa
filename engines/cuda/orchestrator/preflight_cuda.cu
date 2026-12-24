// CUDA directed-rounding, numerical consistency and performance checks.
// Verifies across physical SMs (proved via %smid coverage counter) on each visible GPU:
//   1. CUDA FP64 directed-rounding intrinsics:
//        __dadd_rd/ru, __dsub_rd/ru, __dmul_rd/ru, __ddiv_rd/ru, __dsqrt_rd/ru, __fma_rd/ru
//      including subnormal operands & subnormal outputs against 27 exact IEEE-754 binary64
//      hex-float bit patterns checked with std::bit_cast<uint64_t> (0 discrepancies required).
//   2. Verifies --fmad=false is honored (unfused a*b + c != fused __fma on exact cancellation case).
//   3. Production device smoke test instantiating
//      ../include/iv_math.cuh: exp_iv, atan2_iv, acos_iv, unit_disk_lens_area_iv, half_angle_sincos.
//   4. Verifies exact GPU count (--expect-gpus N) and distinct physical GPU UUIDs (cudaDeviceProp::uuid).
//   5. Benchmarks sustained FP64 FMA TFLOPS and sustained device memory bandwidth (GB/s)
//      simultaneously across all GPUs to expose thermal/PSU throttling before production.
//   6. Emits per-GPU PASS / QUARANTINE verdicts and checked atomic JSON report (--report-out).

#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#if __cplusplus >= 202002L
#include <bit>
#endif

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

#ifndef PREFLIGHT_TEST_IV_MATH
#define PREFLIGHT_TEST_IV_MATH 1
#endif
#if PREFLIGHT_TEST_IV_MATH
#include "../include/iv_math.cuh"
#endif

namespace {

inline uint64_t double_to_bits(double x) noexcept {
#if defined(__cpp_lib_bit_cast) && __cpp_lib_bit_cast >= 201806L
    return std::bit_cast<uint64_t>(x);
#else
    uint64_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
#endif
}

inline double bits_to_double(uint64_t u) noexcept {
#if defined(__cpp_lib_bit_cast) && __cpp_lib_bit_cast >= 201806L
    return std::bit_cast<double>(u);
#else
    double x = 0.0;
    std::memcpy(&x, &u, sizeof(x));
    return x;
#endif
}

enum OpKind : int {
    OP_ADD = 0,
    OP_SUB = 1,
    OP_MUL = 2,
    OP_DIV = 3,
    OP_SQRT = 4,
    OP_FMA = 5,
    OP_UNFUSED_FMAD_CHECK = 6,
};

struct Fp64TestCase {
    const char* name;
    OpKind op;
    uint64_t a_bits;
    uint64_t b_bits;
    uint64_t c_bits;
    uint64_t expected_rd_bits;
    uint64_t expected_ru_bits;
};

struct DeviceTestInput {
    int op;
    double a;
    double b;
    double c;
    uint64_t expected_rd_bits;
    uint64_t expected_ru_bits;
};

struct DeviceTestOutput {
    double actual_rd;
    double actual_ru;
    unsigned long long total_mismatches;
};

// All 27 IEEE-754 binary64 expected bit patterns verified via exact rational
// arithmetic (Python fractions.Fraction) and cross-checked with MPFR & FLINT.
static const Fp64TestCase kTestCases[] = {
    // __dadd_rd / __dadd_ru
    {
        "dadd_1_plus_2m53",
        OP_ADD,
        0x3ff0000000000000ULL,  // 1.0
        0x3ca0000000000000ULL,  // +2^-53
        0ULL,
        0x3ff0000000000000ULL,  // rd: 1.0
        0x3ff0000000000001ULL,  // ru: 1.0 + 2^-52
    },
    {
        "dadd_neg1_minus_2m53",
        OP_ADD,
        0xbff0000000000000ULL,  // -1.0
        0xbca0000000000000ULL,  // -2^-53
        0ULL,
        0xbff0000000000001ULL,  // rd: -(1.0 + 2^-52)
        0xbff0000000000000ULL,  // ru: -1.0
    },
    {
        "dadd_1_minus_2m54",
        OP_ADD,
        0x3ff0000000000000ULL,  // 1.0
        0xbc90000000000000ULL,  // -2^-54
        0ULL,
        0x3fefffffffffffffULL,  // rd: 1.0 - 2^-53
        0x3ff0000000000000ULL,  // ru: 1.0
    },
    {
        "dadd_subnorm_3_plus_1",
        OP_ADD,
        0x0000000000000003ULL,  // 3 * DBL_TRUE_MIN
        0x0000000000000001ULL,  // 1 * DBL_TRUE_MIN
        0ULL,
        0x0000000000000004ULL,  // exact 4 * DBL_TRUE_MIN
        0x0000000000000004ULL,
    },
    // __dsub_rd / __dsub_ru
    {
        "dsub_1_minus_2m53",
        OP_SUB,
        0x3ff0000000000000ULL,  // 1.0
        0x3ca0000000000000ULL,  // 2^-53
        0ULL,
        0x3fefffffffffffffULL,  // exact 1.0 - 2^-53
        0x3fefffffffffffffULL,
    },
    {
        "dsub_1_minus_2m54",
        OP_SUB,
        0x3ff0000000000000ULL,  // 1.0
        0x3c90000000000000ULL,  // 2^-54
        0ULL,
        0x3fefffffffffffffULL,  // rd: 1.0 - 2^-53
        0x3ff0000000000000ULL,  // ru: 1.0
    },
    {
        "dsub_neg1_minus_2m53",
        OP_SUB,
        0xbff0000000000000ULL,  // -1.0
        0x3ca0000000000000ULL,  // +2^-53
        0ULL,
        0xbff0000000000001ULL,  // rd: -(1.0 + 2^-52)
        0xbff0000000000000ULL,  // ru: -1.0
    },
    {
        "dsub_subnorm_min",
        OP_SUB,
        0x0010000000000000ULL,  // 2^-1022 (min normal)
        0x0000000000000001ULL,  // 2^-1074 (DBL_TRUE_MIN)
        0ULL,
        0x000fffffffffffffULL,  // exact max subnormal
        0x000fffffffffffffULL,
    },
    // __dmul_rd / __dmul_ru (including subnormal operands & subnormal outputs)
    {
        "dmul_1p52_sq",
        OP_MUL,
        0x3ff0000000000001ULL,  // 1.0 + 2^-52
        0x3ff0000000000001ULL,  // 1.0 + 2^-52
        0ULL,
        0x3ff0000000000002ULL,  // rd: 1.0 + 2^-51
        0x3ff0000000000003ULL,  // ru: 1.0 + 3*2^-52
    },
    {
        "dmul_neg_1p52_sq",
        OP_MUL,
        0xbff0000000000001ULL,  // -(1.0 + 2^-52)
        0x3ff0000000000001ULL,  // +(1.0 + 2^-52)
        0ULL,
        0xbff0000000000003ULL,  // rd: -(1.0 + 3*2^-52)
        0xbff0000000000002ULL,  // ru: -(1.0 + 2^-51)
    },
    {
        "dmul_subnormal_exact_mid",
        OP_MUL,
        0x0010000000000000ULL,  // 2^-1022 (min normal)
        0x3fe0000000000001ULL,  // 0.5 + 2^-53
        0ULL,
        0x0008000000000000ULL,  // rd: 2^-1023 (subnormal)
        0x0008000000000001ULL,  // ru: 2^-1023 + 2^-1074 (subnormal)
    },
    {
        "dmul_truemin_times_1p5",
        OP_MUL,
        0x0000000000000001ULL,  // +DBL_TRUE_MIN (subnormal operand!)
        0x3ff8000000000000ULL,  // 1.5
        0ULL,
        0x0000000000000001ULL,  // rd: 1 * DBL_TRUE_MIN
        0x0000000000000002ULL,  // ru: 2 * DBL_TRUE_MIN
    },
    {
        "dmul_neg_truemin_1p5",
        OP_MUL,
        0x8000000000000001ULL,  // -DBL_TRUE_MIN (negative subnormal operand!)
        0x3ff8000000000000ULL,  // 1.5
        0ULL,
        0x8000000000000002ULL,  // rd: -2 * DBL_TRUE_MIN
        0x8000000000000001ULL,  // ru: -1 * DBL_TRUE_MIN
    },
    // __ddiv_rd / __ddiv_ru (including subnormal operands & signed zero underflow)
    {
        "ddiv_1_by_3",
        OP_DIV,
        0x3ff0000000000000ULL,  // 1.0
        0x4008000000000000ULL,  // 3.0
        0ULL,
        0x3fd5555555555555ULL,
        0x3fd5555555555556ULL,
    },
    {
        "ddiv_neg1_by_3",
        OP_DIV,
        0xbff0000000000000ULL,  // -1.0
        0x4008000000000000ULL,  // 3.0
        0ULL,
        0xbfd5555555555556ULL,
        0xbfd5555555555555ULL,
    },
    {
        "ddiv_1_by_7",
        OP_DIV,
        0x3ff0000000000000ULL,  // 1.0
        0x401c000000000000ULL,  // 7.0
        0ULL,
        0x3fc2492492492492ULL,
        0x3fc2492492492493ULL,
    },
    {
        "ddiv_truemin_by_3",
        OP_DIV,
        0x0000000000000001ULL,  // +DBL_TRUE_MIN
        0x4008000000000000ULL,  // 3.0
        0ULL,
        0x0000000000000000ULL,  // rd: +0.0
        0x0000000000000001ULL,  // ru: +DBL_TRUE_MIN
    },
    {
        "ddiv_neg_truemin_by_3",
        OP_DIV,
        0x8000000000000001ULL,  // -DBL_TRUE_MIN
        0x4008000000000000ULL,  // 3.0
        0ULL,
        0x8000000000000001ULL,  // rd: -DBL_TRUE_MIN
        0x8000000000000000ULL,  // ru: -0.0 (IEEE-754 signed underflow)
    },
    // __dsqrt_rd / __dsqrt_ru (including subnormal input)
    {
        "dsqrt_2",
        OP_SQRT,
        0x4000000000000000ULL,  // 2.0
        0ULL,
        0ULL,
        0x3ff6a09e667f3bccULL,
        0x3ff6a09e667f3bcdULL,
    },
    {
        "dsqrt_3",
        OP_SQRT,
        0x4008000000000000ULL,  // 3.0
        0ULL,
        0ULL,
        0x3ffbb67ae8584caaULL,
        0x3ffbb67ae8584cabULL,
    },
    {
        "dsqrt_4_exact",
        OP_SQRT,
        0x4010000000000000ULL,  // 4.0
        0ULL,
        0ULL,
        0x4000000000000000ULL,  // 2.0 exact
        0x4000000000000000ULL,
    },
    {
        "dsqrt_truemin",
        OP_SQRT,
        0x0000000000000001ULL,  // 2^-1074 (subnormal operand!)
        0ULL,
        0ULL,
        0x1e60000000000000ULL,  // exact 2^-537 (normal)
        0x1e60000000000000ULL,
    },
    // __fma_rd / __fma_ru
    {
        "dfma_exact_cancel",
        OP_FMA,
        0x3ff0000000000001ULL,  // 1.0 + 2^-52
        0x3feffffffffffffeULL,  // 1.0 - 2^-52
        0xbff0000000000000ULL,  // -1.0
        0xb970000000000000ULL,  // exact -2^-104
        0xb970000000000000ULL,
    },
    {
        "dfma_inexact_pos",
        OP_FMA,
        0x3ff0000000000001ULL,  // 1.0 + 2^-52
        0x3ff0000000000001ULL,  // 1.0 + 2^-52
        0xbff0000000000000ULL,  // -1.0 -> exact 2^-51 + 2^-104
        0x3cc0000000000000ULL,  // rd: 2^-51
        0x3cc0000000000001ULL,  // ru: 2^-51 + 2^-103
    },
    {
        "dfma_inexact_neg",
        OP_FMA,
        0xbff0000000000001ULL,  // -(1.0 + 2^-52)
        0x3ff0000000000001ULL,  // +(1.0 + 2^-52)
        0x3ff0000000000000ULL,  // +1.0 -> exact -(2^-51 + 2^-104)
        0xbcc0000000000001ULL,  // rd: -(2^-51 + 2^-103)
        0xbcc0000000000000ULL,  // ru: -2^-51
    },
    {
        "dfma_tiny_tail",
        OP_FMA,
        0x3ff0000000000001ULL,  // 1.0 + 2^-52
        0x3ff0000000000002ULL,  // 1.0 + 2^-51
        0x3960000000000000ULL,  // 2^-105
        0x3ff0000000000003ULL,
        0x3ff0000000000004ULL,
    },
    // Verify --fmad=false prevents unwanted contraction on standard * and +
    {
        "unfused_fmad_disabled_check",
        OP_UNFUSED_FMAD_CHECK,
        0x3ff0000000000001ULL,  // 1.0 + 2^-52
        0x3feffffffffffffeULL,  // 1.0 - 2^-52
        0xbff0000000000000ULL,  // -1.0
        0x0000000000000000ULL,  // unfused (a*b)+c = 1.0 + (-1.0) = +0.0
        0x0000000000000000ULL,
    },
};

constexpr int kNumTestCases = static_cast<int>(sizeof(kTestCases) / sizeof(kTestCases[0]));

__global__ void verify_fp64_directed_rounding_kernel(
    const DeviceTestInput* __restrict__ inputs,
    DeviceTestOutput* __restrict__ outputs,
    unsigned int* __restrict__ sm_hits,
    unsigned int max_sm_slots,
    int n_cases,
    int repeats
) {
    // Prove actual physical SM residency via %smid
    unsigned int smid = 0u;
#ifdef __CUDA_ARCH__
    asm("mov.u32 %0, %%smid;" : "=r"(smid));
#else
    smid = static_cast<unsigned int>(blockIdx.x);
#endif
    if (threadIdx.x == 0 && smid < max_sm_slots) {
        atomicAdd(&sm_hits[smid], 1u);
    }

    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (int rep = 0; rep < repeats; ++rep) {
        for (int i = 0; i < n_cases; ++i) {
            const DeviceTestInput tc = inputs[i];
            double rd = 0.0;
            double ru = 0.0;
            switch (tc.op) {
                case OP_ADD:
                    rd = __dadd_rd(tc.a, tc.b);
                    ru = __dadd_ru(tc.a, tc.b);
                    break;
                case OP_SUB:
                    rd = __dsub_rd(tc.a, tc.b);
                    ru = __dsub_ru(tc.a, tc.b);
                    break;
                case OP_MUL:
                    rd = __dmul_rd(tc.a, tc.b);
                    ru = __dmul_ru(tc.a, tc.b);
                    break;
                case OP_DIV:
                    rd = __ddiv_rd(tc.a, tc.b);
                    ru = __ddiv_ru(tc.a, tc.b);
                    break;
                case OP_SQRT:
                    rd = __dsqrt_rd(tc.a);
                    ru = __dsqrt_ru(tc.a);
                    break;
                case OP_FMA:
                    rd = __fma_rd(tc.a, tc.b, tc.c);
                    ru = __fma_ru(tc.a, tc.b, tc.c);
                    break;
                case OP_UNFUSED_FMAD_CHECK: {
                    double prod = tc.a * tc.b;
                    double sum = prod + tc.c;
                    rd = sum;
                    ru = sum;
                    break;
                }
                default:
                    break;
            }

            const uint64_t rd_bits = static_cast<uint64_t>(__double_as_longlong(rd));
            const uint64_t ru_bits = static_cast<uint64_t>(__double_as_longlong(ru));
            if (tid == 0 && rep == 0) {
                outputs[i].actual_rd = rd;
                outputs[i].actual_ru = ru;
            }
            if (rd_bits != tc.expected_rd_bits || ru_bits != tc.expected_ru_bits) {
                atomicAdd(&outputs[i].total_mismatches, 1ULL);
            }
        }
    }
}

#if PREFLIGHT_TEST_IV_MATH
// Production iv_math.cuh device smoke test (inputs passed via device memory to prevent host constant folding).
struct IvMathSmokeInput {
    double exp_arg;
    double atan2_y;
    double atan2_x;
    double acos_arg;
    double lens_d;
    double half_angle_t;
};

struct IvMathSmokeCaseOut {
    double lo;
    double hi;
    int is_nan;
};

constexpr int kNumIvMathCases = 6;  // exp, atan2, acos, lens, half_angle_cos, half_angle_sin

__global__ void verify_iv_math_smoke_kernel(
    const IvMathSmokeInput* __restrict__ in,
    IvMathSmokeCaseOut* __restrict__ out
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const IvMathSmokeInput arg = *in;

    const rsa_iv::Iv r_exp = rsa_iv::exp_iv(rsa_iv::Iv(arg.exp_arg));
    const rsa_iv::Iv r_atan2 = rsa_iv::atan2_iv(rsa_iv::Iv(arg.atan2_y), rsa_iv::Iv(arg.atan2_x));
    const rsa_iv::Iv r_acos = rsa_iv::acos_iv(rsa_iv::Iv(arg.acos_arg));
    const rsa_iv::Iv r_lens = rsa_iv::unit_disk_lens_area_iv(rsa_iv::Iv(arg.lens_d));
    const rsa_iv::IvSinCos r_sc = rsa_iv::half_angle_sincos(rsa_iv::Iv(arg.half_angle_t), +1);

    const rsa_iv::Iv results[kNumIvMathCases] = {
        r_exp, r_atan2, r_acos, r_lens, r_sc.c, r_sc.s
    };
    for (int i = 0; i < kNumIvMathCases; ++i) {
        out[i].lo = results[i].lo;
        out[i].hi = results[i].hi;
        out[i].is_nan = results[i].is_nan() ? 1 : 0;
    }
}
#endif

// Sustained FP64 FMA throughput kernel (8 independent accumulators per thread to hide
// FP64 FMA latency; contractive fixed point near 1.0 avoids inf/subnormals).
__global__ void bench_fp64_fma_kernel(
    double* __restrict__ sink,
    int iters
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const double alpha = 1.0 - 9.5367431640625e-7;  // 1 - 2^-20
    const double beta = 9.5367431640625e-7;         // 2^-20
    const double base = 1.0 + 1e-6 * static_cast<double>(tid & 1023);

    double r0 = base + 0.001;
    double r1 = base + 0.002;
    double r2 = base + 0.003;
    double r3 = base + 0.004;
    double r4 = base + 0.005;
    double r5 = base + 0.006;
    double r6 = base + 0.007;
    double r7 = base + 0.008;

    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            r0 = fma(r0, alpha, beta);
            r1 = fma(r1, alpha, beta);
            r2 = fma(r2, alpha, beta);
            r3 = fma(r3, alpha, beta);
            r4 = fma(r4, alpha, beta);
            r5 = fma(r5, alpha, beta);
            r6 = fma(r6, alpha, beta);
            r7 = fma(r7, alpha, beta);
        }
    }

    sink[tid] = (r0 + r1) + (r2 + r3) + (r4 + r5) + (r6 + r7);
}

// Sustained HBM2 vectorized copy kernel (16-byte coalesced double2 loads/stores).
__global__ void bench_hbm2_copy_kernel(
    const double2* __restrict__ src,
    double2* __restrict__ dst,
    size_t n_vec
) {
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < n_vec;
         idx += stride) {
        dst[idx] = src[idx];
    }
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out += c; break;
        }
    }
    return out;
}

std::string format_uuid(const char bytes[16], bool& is_all_zero) {
    is_all_zero = true;
    for (int i = 0; i < 16; ++i) {
        if (bytes[i] != 0) is_all_zero = false;
    }
    char buf[64];
    const auto* b = reinterpret_cast<const unsigned char*>(bytes);
    std::snprintf(
        buf,
        sizeof(buf),
        "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]
    );
    return std::string(buf);
}

bool atomic_write_checked(const std::string& target_path, const std::string& content, std::string& err_out) {
    const std::filesystem::path target(target_path);
    const std::filesystem::path parent =
        target.has_parent_path() ? target.parent_path() : std::filesystem::path(".");
    std::error_code ec;
    if (!parent.empty()) {
        std::filesystem::create_directories(parent, ec);
        if (ec) {
            err_out = "create_directories failed: " + ec.message();
            return false;
        }
    }
    const std::string tmp_path = target_path + ".tmp." + std::to_string(
#if defined(__linux__)
        static_cast<long>(::getpid())
#else
        0L
#endif
    );

#if defined(__linux__)
    const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        err_out = std::string("open tmp failed: ") + std::strerror(errno);
        return false;
    }
    size_t written = 0;
    while (written < content.size()) {
        const ssize_t n = ::write(fd, content.data() + written, content.size() - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            err_out = std::string("write tmp failed: ") + std::strerror(errno);
            (void)::close(fd);
            (void)::unlink(tmp_path.c_str());
            return false;
        }
        written += static_cast<size_t>(n);
    }
    if (::fsync(fd) != 0) {
        err_out = std::string("fsync tmp failed: ") + std::strerror(errno);
        (void)::close(fd);
        (void)::unlink(tmp_path.c_str());
        return false;
    }
    if (::close(fd) != 0) {
        err_out = std::string("close tmp failed: ") + std::strerror(errno);
        (void)::unlink(tmp_path.c_str());
        return false;
    }
    if (std::rename(tmp_path.c_str(), target_path.c_str()) != 0) {
        err_out = std::string("rename tmp -> report failed: ") + std::strerror(errno);
        (void)::unlink(tmp_path.c_str());
        return false;
    }
    const int dir_fd = ::open(parent.c_str(), O_RDONLY | O_DIRECTORY);
    if (dir_fd < 0) {
        err_out = std::string("open parent dir for fsync failed: ") + std::strerror(errno);
        return false;
    }
    const int dfs = ::fsync(dir_fd);
    const int dcl = ::close(dir_fd);
    if (dfs != 0 || dcl != 0) {
        err_out = "parent directory fsync failed";
        return false;
    }
    return true;
#else
    std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
    if (!f.is_open()) {
        err_out = "failed to open temp report file";
        return false;
    }
    f.write(content.data(), static_cast<std::streamsize>(content.size()));
    f.flush();
    if (!f.good()) {
        err_out = "failed to write temp report file";
        return false;
    }
    f.close();
    if (std::rename(tmp_path.c_str(), target_path.c_str()) != 0) {
        err_out = "rename failed";
        return false;
    }
    return true;
#endif
}

struct Thresholds {
    double min_vram_mib = 0.0;
    double min_fp64_tflops = 0.0;
    double min_hbm2_gbs = 0.0;
    int expect_sm = 0;
    bool require_full_sm_coverage = true;
};

struct DeviceResult {
    int device_id = -1;
    std::string name;
    std::string uuid;
    bool uuid_zero = true;
    std::string pci_bus_id;
    int sm_major = 0;
    int sm_minor = 0;
    int sm_count = 0;
    int executed_sm_count = 0;
    uint64_t total_vram_bytes = 0;
    double total_vram_mib = 0.0;
    bool ecc_enabled = false;
    int cases_checked = 0;
    int cases_failed = 0;
    unsigned long long total_thread_discrepancies = 0;
    int verify_threads = 0;
    bool iv_math_tested = false;
    int iv_math_cases_checked = 0;
    int iv_math_cases_failed = 0;
    std::vector<std::string> iv_math_details;
    double fp64_tflops = 0.0;
    double fp64_kernel_ms = 0.0;
    double hbm2_bw_gbs = 0.0;
    double hbm2_kernel_ms = 0.0;
    std::string cuda_error;
    std::vector<std::string> mismatch_details;
    std::vector<std::string> quarantine_reasons;
    bool passed = false;
};

#define CHECK_CUDA_RET(expr, res, label)                                            \
    do {                                                                            \
        cudaError_t _err = (expr);                                                  \
        if (_err != cudaSuccess) {                                                  \
            (res).cuda_error = std::string(label) + ": " + cudaGetErrorString(_err); \
            (res).quarantine_reasons.push_back((res).cuda_error);                   \
            (res).passed = false;                                                   \
            return (res);                                                           \
        }                                                                           \
    } while (0)

DeviceResult run_device_preflight(
    int dev_id,
    int fma_iters,
    int bw_passes,
    const Thresholds& thresh
) {
    DeviceResult res;
    res.device_id = dev_id;

    CHECK_CUDA_RET(cudaSetDevice(dev_id), res, "cudaSetDevice");

    cudaDeviceProp prop{};
    CHECK_CUDA_RET(cudaGetDeviceProperties(&prop, dev_id), res, "cudaGetDeviceProperties");
    res.name = prop.name;
    res.uuid = format_uuid(prop.uuid.bytes, res.uuid_zero);
    char pci_buf[32];
    std::snprintf(
        pci_buf,
        sizeof(pci_buf),
        "%04x:%02x:%02x.0",
        prop.pciDomainID,
        prop.pciBusID,
        prop.pciDeviceID
    );
    res.pci_bus_id = pci_buf;
    res.sm_major = prop.major;
    res.sm_minor = prop.minor;
    res.sm_count = prop.multiProcessorCount;
    res.total_vram_bytes = prop.totalGlobalMem;
    res.total_vram_mib = static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0);
    res.ecc_enabled = (prop.ECCEnabled != 0);

    // ------------------------------------------------------------------
    // 1. IEEE-754 FP64 directed-rounding verification with %smid coverage proof
    // ------------------------------------------------------------------
    std::vector<DeviceTestInput> h_in(kNumTestCases);
    std::vector<DeviceTestOutput> h_out(kNumTestCases);
    for (int i = 0; i < kNumTestCases; ++i) {
        h_in[i].op = static_cast<int>(kTestCases[i].op);
        h_in[i].a = bits_to_double(kTestCases[i].a_bits);
        h_in[i].b = bits_to_double(kTestCases[i].b_bits);
        h_in[i].c = bits_to_double(kTestCases[i].c_bits);
        h_in[i].expected_rd_bits = kTestCases[i].expected_rd_bits;
        h_in[i].expected_ru_bits = kTestCases[i].expected_ru_bits;
        h_out[i].actual_rd = 0.0;
        h_out[i].actual_ru = 0.0;
        h_out[i].total_mismatches = 0ULL;
    }

    const unsigned int max_sm_slots = static_cast<unsigned int>(std::max(256, prop.multiProcessorCount * 2));
    std::vector<unsigned int> h_sm_hits(max_sm_slots, 0u);

    DeviceTestInput* d_in = nullptr;
    DeviceTestOutput* d_out = nullptr;
    unsigned int* d_sm_hits = nullptr;
    CHECK_CUDA_RET(cudaMalloc(&d_in, sizeof(DeviceTestInput) * kNumTestCases), res, "cudaMalloc d_in");
    CHECK_CUDA_RET(cudaMalloc(&d_out, sizeof(DeviceTestOutput) * kNumTestCases), res, "cudaMalloc d_out");
    CHECK_CUDA_RET(cudaMalloc(&d_sm_hits, sizeof(unsigned int) * max_sm_slots), res, "cudaMalloc d_sm_hits");
    CHECK_CUDA_RET(
        cudaMemcpy(d_in, h_in.data(), sizeof(DeviceTestInput) * kNumTestCases, cudaMemcpyHostToDevice),
        res,
        "cudaMemcpy d_in"
    );
    CHECK_CUDA_RET(
        cudaMemcpy(d_out, h_out.data(), sizeof(DeviceTestOutput) * kNumTestCases, cudaMemcpyHostToDevice),
        res,
        "cudaMemcpy d_out"
    );
    CHECK_CUDA_RET(cudaMemset(d_sm_hits, 0, sizeof(unsigned int) * max_sm_slots), res, "cudaMemset d_sm_hits");

    // Launch 16 blocks/SM with 32 repeats so every physical SM executes concurrently.
    const int verify_blocks = prop.multiProcessorCount * 16;
    const int verify_block_threads = 64;
    const int verify_repeats = 32;
    res.verify_threads = verify_blocks * verify_block_threads;

    verify_fp64_directed_rounding_kernel<<<verify_blocks, verify_block_threads>>>(
        d_in, d_out, d_sm_hits, max_sm_slots, kNumTestCases, verify_repeats
    );
    CHECK_CUDA_RET(cudaGetLastError(), res, "verify_fp64 kernel launch");
    CHECK_CUDA_RET(cudaDeviceSynchronize(), res, "verify_fp64 sync");
    CHECK_CUDA_RET(
        cudaMemcpy(h_out.data(), d_out, sizeof(DeviceTestOutput) * kNumTestCases, cudaMemcpyDeviceToHost),
        res,
        "cudaMemcpy d_out"
    );
    CHECK_CUDA_RET(
        cudaMemcpy(h_sm_hits.data(), d_sm_hits, sizeof(unsigned int) * max_sm_slots, cudaMemcpyDeviceToHost),
        res,
        "cudaMemcpy d_sm_hits"
    );
    CHECK_CUDA_RET(cudaFree(d_in), res, "release d_in");
    CHECK_CUDA_RET(cudaFree(d_out), res, "release d_out");
    CHECK_CUDA_RET(cudaFree(d_sm_hits), res, "release d_sm_hits");

    int covered_sms = 0;
    for (unsigned int hits : h_sm_hits) {
        if (hits > 0u) ++covered_sms;
    }
    res.executed_sm_count = covered_sms;

    res.cases_checked = kNumTestCases;
    res.cases_failed = 0;
    res.total_thread_discrepancies = 0ULL;

    for (int i = 0; i < kNumTestCases; ++i) {
        const uint64_t got_rd = double_to_bits(h_out[i].actual_rd);
        const uint64_t got_ru = double_to_bits(h_out[i].actual_ru);
        const bool host_mismatch =
            (got_rd != kTestCases[i].expected_rd_bits) ||
            (got_ru != kTestCases[i].expected_ru_bits);
        res.total_thread_discrepancies += h_out[i].total_mismatches;
        if (host_mismatch || h_out[i].total_mismatches > 0ULL) {
            res.cases_failed += 1;
            char detail[256];
            std::snprintf(
                detail,
                sizeof(detail),
                "%s: rd got=0x%016" PRIx64 " exp=0x%016" PRIx64
                " | ru got=0x%016" PRIx64 " exp=0x%016" PRIx64
                " | thread_mismatches=%llu",
                kTestCases[i].name,
                got_rd,
                kTestCases[i].expected_rd_bits,
                got_ru,
                kTestCases[i].expected_ru_bits,
                h_out[i].total_mismatches
            );
            res.mismatch_details.emplace_back(detail);
        }
    }

    // ------------------------------------------------------------------
    // 1b. Production iv_math.cuh device smoke test (-DPREFLIGHT_TEST_IV_MATH)
    // ------------------------------------------------------------------
#if PREFLIGHT_TEST_IV_MATH
    {
        res.iv_math_tested = true;
        res.iv_math_cases_checked = kNumIvMathCases;
        res.iv_math_cases_failed = 0;

        const IvMathSmokeInput h_iv_in{1.0, 1.0, 1.0, 0.5, 1.0, 0.5};
        IvMathSmokeCaseOut h_iv_out[kNumIvMathCases]{};

        IvMathSmokeInput* d_iv_in = nullptr;
        IvMathSmokeCaseOut* d_iv_out = nullptr;
        CHECK_CUDA_RET(cudaMalloc(&d_iv_in, sizeof(IvMathSmokeInput)), res, "cudaMalloc d_iv_in");
        CHECK_CUDA_RET(cudaMalloc(&d_iv_out, sizeof(IvMathSmokeCaseOut) * kNumIvMathCases), res, "cudaMalloc d_iv_out");
        CHECK_CUDA_RET(cudaMemcpy(d_iv_in, &h_iv_in, sizeof(IvMathSmokeInput), cudaMemcpyHostToDevice), res, "cudaMemcpy d_iv_in");
        CHECK_CUDA_RET(cudaMemset(d_iv_out, 0, sizeof(IvMathSmokeCaseOut) * kNumIvMathCases), res, "cudaMemset d_iv_out");

        verify_iv_math_smoke_kernel<<<1, 1>>>(d_iv_in, d_iv_out);
        CHECK_CUDA_RET(cudaGetLastError(), res, "verify_iv_math_smoke kernel launch");
        CHECK_CUDA_RET(cudaDeviceSynchronize(), res, "verify_iv_math_smoke sync");
        CHECK_CUDA_RET(
            cudaMemcpy(h_iv_out, d_iv_out, sizeof(IvMathSmokeCaseOut) * kNumIvMathCases, cudaMemcpyDeviceToHost),
            res,
            "cudaMemcpy d_iv_out"
        );
        CHECK_CUDA_RET(cudaFree(d_iv_in), res, "release d_iv_in");
        CHECK_CUDA_RET(cudaFree(d_iv_out), res, "release d_iv_out");

        struct IvExpectedBracket {
            const char* name;
            uint64_t exact_lo_bits;  // largest double < true value
            uint64_t exact_hi_bits;  // smallest double > true value
            double max_width;
        };
        static const IvExpectedBracket kIvRef[kNumIvMathCases] = {
            {"exp_iv(1.0)",               0x4005bf0a8b145769ULL, 0x4005bf0a8b14576aULL, 1e-12},
            {"atan2_iv(1.0,1.0)",         0x3fe921fb54442d18ULL, 0x3fe921fb54442d19ULL, 1e-12},
            {"acos_iv(0.5)",              0x3ff0c152382d7365ULL, 0x3ff0c152382d7366ULL, 1e-12},
            {"unit_disk_lens_area_iv(1)", 0x3ff3a766fc2ec075ULL, 0x3ff3a766fc2ec076ULL, 1e-12},
            {"half_angle_sincos(0.5).c",  0x3fe3333333333333ULL, 0x3fe3333333333334ULL, 1e-13},
            {"half_angle_sincos(0.5).s",  0x3fe9999999999999ULL, 0x3fe999999999999aULL, 1e-13},
        };
        for (int i = 0; i < kNumIvMathCases; ++i) {
            const double req_lo = bits_to_double(kIvRef[i].exact_lo_bits);
            const double req_hi = bits_to_double(kIvRef[i].exact_hi_bits);
            const double got_lo = h_iv_out[i].lo;
            const double got_hi = h_iv_out[i].hi;
            const bool ok =
                (h_iv_out[i].is_nan == 0) &&
                std::isfinite(got_lo) && std::isfinite(got_hi) &&
                (got_lo <= req_lo) && (got_hi >= req_hi) &&
                ((got_hi - got_lo) <= kIvRef[i].max_width);
            if (!ok) {
                res.iv_math_cases_failed += 1;
                char msg[256];
                std::snprintf(
                    msg,
                    sizeof(msg),
                    "%s failed enclosure: got=[%.17g, %.17g] req_contains=[%.17g, %.17g] width=%.3e nan=%d",
                    kIvRef[i].name,
                    got_lo,
                    got_hi,
                    req_lo,
                    req_hi,
                    got_hi - got_lo,
                    h_iv_out[i].is_nan
                );
                res.iv_math_details.emplace_back(msg);
            }
        }
    }
#endif

    // ------------------------------------------------------------------
    // 2. Sustained FP64 FMA TFLOPS benchmark
    // ------------------------------------------------------------------
    const int fma_blocks = prop.multiProcessorCount * 4;
    const int fma_threads = 256;
    const size_t total_fma_threads = static_cast<size_t>(fma_blocks) * static_cast<size_t>(fma_threads);
    double* d_sink = nullptr;
    CHECK_CUDA_RET(cudaMalloc(&d_sink, total_fma_threads * sizeof(double)), res, "cudaMalloc d_sink");

    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    CHECK_CUDA_RET(cudaEventCreate(&ev_start), res, "cudaEventCreate start");
    CHECK_CUDA_RET(cudaEventCreate(&ev_stop), res, "cudaEventCreate stop");

    // Warmup
    bench_fp64_fma_kernel<<<fma_blocks, fma_threads>>>(d_sink, 4096);
    CHECK_CUDA_RET(cudaGetLastError(), res, "fma warmup launch");
    CHECK_CUDA_RET(cudaDeviceSynchronize(), res, "fma warmup sync");

    CHECK_CUDA_RET(cudaEventRecord(ev_start), res, "fma start record");
    bench_fp64_fma_kernel<<<fma_blocks, fma_threads>>>(d_sink, fma_iters);
    CHECK_CUDA_RET(cudaGetLastError(), res, "fma benchmark launch");
    CHECK_CUDA_RET(cudaEventRecord(ev_stop), res, "fma stop record");
    CHECK_CUDA_RET(cudaEventSynchronize(ev_stop), res, "fma stop sync");

    float fma_ms = 0.0f;
    CHECK_CUDA_RET(cudaEventElapsedTime(&fma_ms, ev_start, ev_stop), res, "fma elapsed");
    const double total_flops =
        static_cast<double>(total_fma_threads) * static_cast<double>(fma_iters) * 64.0;
    res.fp64_kernel_ms = static_cast<double>(fma_ms);
    res.fp64_tflops = (fma_ms > 0.0f) ? (total_flops / (static_cast<double>(fma_ms) * 1e9)) : 0.0;
    CHECK_CUDA_RET(cudaFree(d_sink), res, "release d_sink");

    // ------------------------------------------------------------------
    // 3. Sustained device memory bandwidth benchmark (256 MiB read + 256 MiB write)
    // ------------------------------------------------------------------
    constexpr size_t kVecCount = 16ULL * 1024ULL * 1024ULL;  // 16M * 16B = 256 MiB per array
    constexpr size_t kArrayBytes = kVecCount * sizeof(double2);
    double2* d_src = nullptr;
    double2* d_dst = nullptr;
    CHECK_CUDA_RET(cudaMalloc(&d_src, kArrayBytes), res, "cudaMalloc d_src");
    CHECK_CUDA_RET(cudaMalloc(&d_dst, kArrayBytes), res, "cudaMalloc d_dst");
    CHECK_CUDA_RET(cudaMemset(d_src, 0x3c, kArrayBytes), res, "cudaMemset d_src");
    CHECK_CUDA_RET(cudaMemset(d_dst, 0x00, kArrayBytes), res, "cudaMemset d_dst");

    const int bw_blocks = prop.multiProcessorCount * 8;
    const int bw_threads = 256;

    for (int w = 0; w < 4; ++w) {
        bench_hbm2_copy_kernel<<<bw_blocks, bw_threads>>>(d_src, d_dst, kVecCount);
        CHECK_CUDA_RET(cudaGetLastError(), res, "hbm2 launch");
    }
    CHECK_CUDA_RET(cudaDeviceSynchronize(), res, "hbm2 warmup sync");

    CHECK_CUDA_RET(cudaEventRecord(ev_start), res, "hbm2 start record");
    for (int p = 0; p < bw_passes; ++p) {
        bench_hbm2_copy_kernel<<<bw_blocks, bw_threads>>>(d_src, d_dst, kVecCount);
        CHECK_CUDA_RET(cudaGetLastError(), res, "hbm2 launch");
    }
    CHECK_CUDA_RET(cudaEventRecord(ev_stop), res, "hbm2 stop record");
    CHECK_CUDA_RET(cudaEventSynchronize(ev_stop), res, "hbm2 stop sync");

    float bw_ms = 0.0f;
    CHECK_CUDA_RET(cudaEventElapsedTime(&bw_ms, ev_start, ev_stop), res, "hbm2 elapsed");
    const double total_bytes = 2.0 * static_cast<double>(kArrayBytes) * static_cast<double>(bw_passes);
    res.hbm2_kernel_ms = static_cast<double>(bw_ms);
    res.hbm2_bw_gbs = (bw_ms > 0.0f) ? (total_bytes / (static_cast<double>(bw_ms) * 1e6)) : 0.0;

    CHECK_CUDA_RET(cudaFree(d_src), res, "release d_src");
    CHECK_CUDA_RET(cudaFree(d_dst), res, "release d_dst");
    CHECK_CUDA_RET(cudaEventDestroy(ev_start), res, "release ev_start");
    CHECK_CUDA_RET(cudaEventDestroy(ev_stop), res, "release ev_stop");

    // ------------------------------------------------------------------
    // 4. Native PASS / QUARANTINE verdict evaluation
    // ------------------------------------------------------------------
    if (res.cases_failed != 0 || res.total_thread_discrepancies != 0ULL) {
        res.quarantine_reasons.push_back("FP64 IEEE-754 directed-rounding discrepancies detected");
    }
    if (thresh.require_full_sm_coverage && res.executed_sm_count < res.sm_count) {
        res.quarantine_reasons.push_back(
            "incomplete physical SM coverage: executed_sm_count=" +
            std::to_string(res.executed_sm_count) + " < sm_count=" + std::to_string(res.sm_count)
        );
    }
    if (res.iv_math_tested && res.iv_math_cases_failed != 0) {
        res.quarantine_reasons.push_back("iv_math.cuh device smoke check failed");
    }
    if (thresh.expect_sm && 10 * res.sm_major + res.sm_minor != thresh.expect_sm) {
        res.quarantine_reasons.push_back(
            "compute capability sm_" + std::to_string(res.sm_major) + std::to_string(res.sm_minor) + " != sm_" + std::to_string(thresh.expect_sm)
        );
    }
    if (res.total_vram_mib < thresh.min_vram_mib) {
        res.quarantine_reasons.push_back("VRAM below threshold");
    }
    if (res.fp64_tflops < thresh.min_fp64_tflops) {
        res.quarantine_reasons.push_back("sustained FP64 TFLOPS below threshold (possible thermal/power throttling)");
    }
    if (res.hbm2_bw_gbs < thresh.min_hbm2_gbs) {
        res.quarantine_reasons.push_back("sustained memory bandwidth below threshold");
    }

    res.passed = res.quarantine_reasons.empty() && res.cuda_error.empty();
    return res;
}

constexpr bool gpu_count_matches(int expected, int visible, int tested) {
    return expected == 0 || (visible == expected && tested == expected);
}
static_assert(gpu_count_matches(1, 1, 1) && gpu_count_matches(8, 8, 8));
static_assert(!gpu_count_matches(1, 8, 1) && !gpu_count_matches(8, 1, 1));

std::string format_json(
    const std::vector<DeviceResult>& results,
    int visible_gpus,
    int expect_gpus,
    bool distinct_uuids_ok,
    bool cluster_ok
) {
    std::ostringstream os;
    std::vector<int> active_ids;
    std::vector<int> quarantined_ids;
    for (const auto& r : results) {
        if (r.passed) active_ids.push_back(r.device_id);
        else quarantined_ids.push_back(r.device_id);
    }

    os << "{\n";
#ifdef __clang__
    os << "  \"cuda_compiler\": \"clang\",\n";
    os << "  \"cuda_compiler_major\": " << __clang_major__ << ",\n";
    os << "  \"cuda_compiler_minor\": " << __clang_minor__ << ",\n";
#else
    os << "  \"cuda_compiler\": \"nvcc\",\n";
    os << "  \"cuda_compiler_major\": " << __CUDACC_VER_MAJOR__ << ",\n";
    os << "  \"cuda_compiler_minor\": " << __CUDACC_VER_MINOR__ << ",\n";
#endif
    os << "  \"expect_gpus\": " << expect_gpus << ",\n";
    os << "  \"detected_gpus\": " << visible_gpus << ",\n";
    os << "  \"distinct_uuids_ok\": " << (distinct_uuids_ok ? "true" : "false") << ",\n";
    os << "  \"cluster_verdict\": \"" << (cluster_ok ? "PASS" : "FAIL") << "\",\n";
    os << "  \"active_gpu_ids\": [";
    for (size_t i = 0; i < active_ids.size(); ++i) os << (i ? ", " : "") << active_ids[i];
    os << "],\n";
    os << "  \"quarantined_gpu_ids\": [";
    for (size_t i = 0; i < quarantined_ids.size(); ++i) os << (i ? ", " : "") << quarantined_ids[i];
    os << "],\n";
    os << "  \"devices\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const DeviceResult& r = results[i];
        char buf[128];
        os << "    {\n";
        os << "      \"device_id\": " << r.device_id << ",\n";
        os << "      \"verdict\": \"" << (r.passed ? "PASS" : "QUARANTINE") << "\",\n";
        os << "      \"name\": \"" << json_escape(r.name) << "\",\n";
        os << "      \"uuid\": \"" << json_escape(r.uuid) << "\",\n";
        os << "      \"pci_bus_id\": \"" << json_escape(r.pci_bus_id) << "\",\n";
        os << "      \"sm_major\": " << r.sm_major << ",\n";
        os << "      \"sm_minor\": " << r.sm_minor << ",\n";
        os << "      \"sm_count\": " << r.sm_count << ",\n";
        os << "      \"executed_sm_count\": " << r.executed_sm_count << ",\n";
        os << "      \"total_vram_bytes\": " << r.total_vram_bytes << ",\n";
        std::snprintf(buf, sizeof(buf), "%.2f", r.total_vram_mib);
        os << "      \"total_vram_mib\": " << buf << ",\n";
        os << "      \"ecc_enabled\": " << (r.ecc_enabled ? "true" : "false") << ",\n";
        os << "      \"fp64_cases_checked\": " << r.cases_checked << ",\n";
        os << "      \"fp64_cases_failed\": " << r.cases_failed << ",\n";
        os << "      \"fp64_thread_discrepancies\": " << r.total_thread_discrepancies << ",\n";
        os << "      \"fp64_verify_threads\": " << r.verify_threads << ",\n";
        os << "      \"iv_math_tested\": " << (r.iv_math_tested ? "true" : "false") << ",\n";
        os << "      \"iv_math_cases_checked\": " << r.iv_math_cases_checked << ",\n";
        os << "      \"iv_math_cases_failed\": " << r.iv_math_cases_failed << ",\n";
        os << "      \"iv_math_details\": [";
        for (size_t j = 0; j < r.iv_math_details.size(); ++j) {
            os << (j == 0 ? "" : ", ") << "\"" << json_escape(r.iv_math_details[j]) << "\"";
        }
        os << "],\n";
        std::snprintf(buf, sizeof(buf), "%.4f", r.fp64_tflops);
        os << "      \"fp64_tflops\": " << buf << ",\n";
        std::snprintf(buf, sizeof(buf), "%.3f", r.fp64_kernel_ms);
        os << "      \"fp64_kernel_ms\": " << buf << ",\n";
        std::snprintf(buf, sizeof(buf), "%.2f", r.hbm2_bw_gbs);
        os << "      \"hbm2_bw_gbs\": " << buf << ",\n";
        std::snprintf(buf, sizeof(buf), "%.3f", r.hbm2_kernel_ms);
        os << "      \"hbm2_kernel_ms\": " << buf << ",\n";
        os << "      \"cuda_error\": \"" << json_escape(r.cuda_error) << "\",\n";
        os << "      \"mismatch_details\": [";
        for (size_t j = 0; j < r.mismatch_details.size(); ++j) {
            os << (j == 0 ? "" : ", ") << "\"" << json_escape(r.mismatch_details[j]) << "\"";
        }
        os << "],\n";
        os << "      \"reasons\": [";
        for (size_t j = 0; j < r.quarantine_reasons.size(); ++j) {
            os << (j == 0 ? "" : ", ") << "\"" << json_escape(r.quarantine_reasons[j]) << "\"";
        }
        os << "],\n";
        os << "      \"passed\": " << (r.passed ? "true" : "false") << "\n";
        os << "    }" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    os << "  ]\n}\n";
    return os.str();
}

void print_human(
    const std::vector<DeviceResult>& results,
    int expect_gpus,
    bool distinct_uuids_ok,
    bool cluster_ok
) {
    for (const DeviceResult& r : results) {
        std::printf(
            "[GPU %d] %s (%s, %s, sm_%d%d, SMs=%d/%d, %.0f MiB, ECC=%s) | "
            "FP64_IEEE754=%d/%d (discrep=%llu) | iv_math=%s(%d/%d) | "
            "FP64=%.3f TFLOPS | HBM2=%.1f GB/s | %s\n",
            r.device_id,
            r.name.c_str(),
            r.uuid.c_str(),
            r.pci_bus_id.c_str(),
            r.sm_major,
            r.sm_minor,
            r.executed_sm_count,
            r.sm_count,
            r.total_vram_mib,
            r.ecc_enabled ? "ON" : "OFF",
            r.cases_checked - r.cases_failed,
            r.cases_checked,
            r.total_thread_discrepancies,
            r.iv_math_tested ? "ON" : "OFF",
            r.iv_math_cases_checked - r.iv_math_cases_failed,
            r.iv_math_cases_checked,
            r.fp64_tflops,
            r.hbm2_bw_gbs,
            r.passed ? "PASS" : "QUARANTINE"
        );
        if (!r.cuda_error.empty()) {
            std::printf("  CUDA ERROR: %s\n", r.cuda_error.c_str());
        }
        for (const std::string& d : r.mismatch_details) {
            std::printf("  MISMATCH: %s\n", d.c_str());
        }
        for (const std::string& d : r.iv_math_details) {
            std::printf("  IV_MATH FAIL: %s\n", d.c_str());
        }
        for (const std::string& reason : r.quarantine_reasons) {
            std::printf("  REASON: %s\n", reason.c_str());
        }
    }
    std::printf(
        "[CLUSTER] detected=%zu expect=%d distinct_uuids=%s verdict=%s\n",
        results.size(),
        expect_gpus,
        distinct_uuids_ok ? "OK" : "FAIL",
        cluster_ok ? "PASS" : "FAIL"
    );
}

}  // namespace

int main(int argc, char** argv) {
    int target_device = -1;
    int expect_gpus = 0;
    int fma_iters = 500000;
    int bw_passes = 400;
    bool json_mode = false;
    bool parallel_mode = true;
    std::string report_out;
    Thresholds thresh{};

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            target_device = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--expect-gpus") == 0 && i + 1 < argc) {
            const char* value = argv[++i];
            const char* end = value + std::strlen(value);
            auto [tail, ec] = std::from_chars(value, end, expect_gpus);
            if (tail != end || ec != std::errc{} || expect_gpus < 0) {
                std::fprintf(stderr, "Invalid --expect-gpus count\n");
                return 2;
            }
        } else if (std::strcmp(argv[i], "--fma-iters") == 0 && i + 1 < argc) {
            fma_iters = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--bw-passes") == 0 && i + 1 < argc) {
            bw_passes = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--min-vram-mib") == 0 && i + 1 < argc) {
            thresh.min_vram_mib = std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--min-fp64-tflops") == 0 && i + 1 < argc) {
            thresh.min_fp64_tflops = std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--min-hbm2-gbs") == 0 && i + 1 < argc) {
            thresh.min_hbm2_gbs = std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--expect-sm") == 0 && i + 1 < argc) {
            const char* value = argv[++i];
            const char* end = value + std::strlen(value);
            auto [tail, ec] = std::from_chars(value, end, thresh.expect_sm);
            if (tail != end || ec != std::errc{} || thresh.expect_sm <= 0) {
                std::fprintf(stderr, "Invalid --expect-sm target\n");
                return 2;
            }
        } else if (std::strcmp(argv[i], "--allow-partial-sm-coverage") == 0) {
            thresh.require_full_sm_coverage = false;
        } else if (std::strcmp(argv[i], "--serial") == 0) {
            parallel_mode = false;
        } else if (std::strcmp(argv[i], "--parallel") == 0) {
            parallel_mode = true;
        } else if (std::strcmp(argv[i], "--report-out") == 0 && i + 1 < argc) {
            report_out = argv[++i];
        } else if (std::strcmp(argv[i], "--json") == 0) {
            json_mode = true;
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            std::printf(
                "Usage: %s [--device ID] [--expect-gpus N] [--parallel|--serial] "
                "[--fma-iters N] [--bw-passes N] [--min-vram-mib M] [--min-fp64-tflops T] "
                "[--min-hbm2-gbs B] [--expect-sm NN] [--allow-partial-sm-coverage] "
                "[--report-out FILE] [--json]\n",
                argv[0]
            );
            return 0;
        } else {
            std::fprintf(stderr, "Unknown or incomplete preflight option: %s\n", argv[i]);
            return 2;
        }
    }

    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess || device_count <= 0) {
        std::fprintf(stderr, "No CUDA devices available: %s\n", cudaGetErrorString(err));
        return 2;
    }

    std::vector<int> dev_ids;
    if (target_device >= 0) {
        if (target_device >= device_count) {
            std::fprintf(stderr, "Requested device %d >= device_count %d\n", target_device, device_count);
            return 2;
        }
        dev_ids.push_back(target_device);
    } else {
        for (int d = 0; d < device_count; ++d) {
            dev_ids.push_back(d);
        }
    }

    std::vector<DeviceResult> results(dev_ids.size());
    if (parallel_mode && dev_ids.size() > 1) {
        std::vector<std::thread> workers;
        workers.reserve(dev_ids.size());
        for (size_t idx = 0; idx < dev_ids.size(); ++idx) {
            workers.emplace_back([&, idx]() {
                results[idx] = run_device_preflight(dev_ids[idx], fma_iters, bw_passes, thresh);
            });
        }
        for (auto& th : workers) {
            if (th.joinable()) th.join();
        }
    } else {
        for (size_t idx = 0; idx < dev_ids.size(); ++idx) {
            results[idx] = run_device_preflight(dev_ids[idx], fma_iters, bw_passes, thresh);
        }
    }

    // Verify distinct physical GPU UUIDs (detects duplicated container/driver bindings)
    bool distinct_uuids_ok = true;
    std::unordered_set<std::string> seen_uuids;
    for (const auto& r : results) {
        if (r.uuid_zero) {
            distinct_uuids_ok = false;
        } else if (!seen_uuids.insert(r.uuid).second) {
            distinct_uuids_ok = false;
        }
    }

    int passed_count = 0;
    for (const auto& r : results) {
        if (r.passed) ++passed_count;
    }

    bool all_devices_ok = (passed_count == static_cast<int>(results.size()));
    const bool count_ok = gpu_count_matches(expect_gpus, device_count, static_cast<int>(results.size()));
    bool cluster_ok = all_devices_ok && distinct_uuids_ok && count_ok;

    const std::string json_str = format_json(results, device_count, expect_gpus, distinct_uuids_ok, cluster_ok);
    if (!report_out.empty()) {
        std::string write_err;
        if (!atomic_write_checked(report_out, json_str, write_err)) {
            std::fprintf(stderr, "FATAL: failed to write preflight report '%s': %s\n",
                         report_out.c_str(), write_err.c_str());
            return 3;
        }
    }

    if (json_mode) {
        std::fwrite(json_str.data(), 1, json_str.size(), stdout);
    } else {
        print_human(results, expect_gpus, distinct_uuids_ok, cluster_ok);
    }
    return cluster_ok ? 0 : 1;
}
