// ============================================================================
// Unit Tests for Exact Dyadic Boundary Inclusion & Edge Predicates
// Explicitly verifies exact (prev(5), prev(12), prev(13)) counterexample
// in BOTH FE_TONEAREST and FE_UPWARD against FLINT fmpq exact rationals!
// ============================================================================

#include "moat_general_rain.cuh"
#include "moat_general_shapes.cuh"

#include <flint/arf.h>
#include <flint/fmpq.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace {

bool fmpq_in_closed_disk(double x, double y, double R) {
    if (R < 0.0) return false;
    arf_t a; arf_init(a);
    fmpq_t qx, qy, qR, lhs, rhs, t1, t2;
    fmpq_init(qx); fmpq_init(qy); fmpq_init(qR);
    fmpq_init(lhs); fmpq_init(rhs); fmpq_init(t1); fmpq_init(t2);
    arf_set_d(a, x); arf_get_fmpq(qx, a);
    arf_set_d(a, y); arf_get_fmpq(qy, a);
    arf_set_d(a, R); arf_get_fmpq(qR, a);
    fmpq_mul(t1, qx, qx);
    fmpq_mul(t2, qy, qy);
    fmpq_add(lhs, t1, t2);
    fmpq_mul(rhs, qR, qR);
    const bool ok = (fmpq_cmp(lhs, rhs) <= 0);
    fmpq_clear(qx); fmpq_clear(qy); fmpq_clear(qR);
    fmpq_clear(lhs); fmpq_clear(rhs); fmpq_clear(t1); fmpq_clear(t2);
    arf_clear(a);
    return ok;
}

void check_case(const char* label, double x, double y, double R, bool expected) {
    const bool q_ans = fmpq_in_closed_disk(x, y, R);
    if (q_ans != expected) {
        std::fprintf(stderr, "[FAIL] %s: fmpq=%d expected=%d\n", label, int(q_ans), int(expected));
        std::exit(1);
    }
    const bool rn_ans = moat_gen::point_in_closed_disk_exact(x, y, R);
    if (rn_ans != expected) {
        std::fprintf(stderr, "[FAIL] %s (FE_TONEAREST): engine=%d expected=%d\n", label, int(rn_ans), int(expected));
        std::exit(1);
    }
    {
        rsa_iv::FpuRoundUpGuard g;
        const bool ru_ans = moat_gen::point_in_closed_disk_exact(x, y, R);
        if (ru_ans != expected) {
            std::fprintf(stderr, "[FAIL] %s (FE_UPWARD): engine=%d expected=%d\n", label, int(ru_ans), int(expected));
            std::exit(1);
        }
    }
}

} // namespace

int main() {
    // 1. EXACT counterexample: (prev(5), prev(12), prev(13))
    const double p5  = std::nextafter(5.0,  0.0);
    const double p12 = std::nextafter(12.0, 0.0);
    const double p13 = std::nextafter(13.0, 0.0);
    // Confirm naive FP64 gets this WRONG (strictly > R^2 even though exact R^2 - x^2 - y^2 > 0!):
    const volatile double naive_lhs = p5 * p5 + p12 * p12;
    const volatile double naive_rhs = p13 * p13;
    if (!(naive_lhs > naive_rhs)) {
        std::fprintf(stderr, "[FAIL] Expected naive FP64 to misclassify (prev(5), prev(12), prev(13))!\n");
        return 1;
    }
    check_case("(prev(5), prev(12), prev(13))", p5, p12, p13, true);
    check_case("Exact Pythagorean (5, 12, 13)", 5.0, 12.0, 13.0, true);
    check_case("Strictly outside (5, 12, prev(13))", 5.0, 12.0, p13, false);
    check_case("Strictly outside (prev(5), prev(12), prev(prev(13)))", p5, p12, std::nextafter(p13, 0.0), false);
    check_case("Negative quadrant (-prev(5), -prev(12), prev(13))", -p5, -p12, p13, true);

    // 2. Sticky-bit extreme exponent separation tests (d_y > 128 while x == R!)
    check_case("Sticky outside (1.0, 2^-100, 1.0)", 1.0, std::ldexp(1.0, -100), 1.0, false);
    check_case("Sticky outside (1.0, 2^-500, 1.0)", 1.0, std::ldexp(1.0, -500), 1.0, false);
    check_case("Sticky inside (prev(1.0), 2^-27, 1.0)", std::nextafter(1.0, 0.0), std::ldexp(1.0, -27), 1.0, true);
    check_case("Subnormal exact (3*2^-1070, 4*2^-1070, 5*2^-1070)",
               std::ldexp(3.0, -1070), std::ldexp(4.0, -1070), std::ldexp(5.0, -1070), true);
    check_case("Zero point (0, 0, 0)", 0.0, 0.0, 0.0, true);

    // 3. Exact 192-bit Haar acceptance test on critical dyadic boundaries
    if (!moat_gen::haar_accept_strict(0.0, std::nextafter(1.0, 0.0))) {
        std::fprintf(stderr, "[FAIL] haar_accept_strict(0, prev(1)) should be true\n");
        return 1;
    }
    if (moat_gen::haar_accept_strict(1.0, 0.5)) {
        std::fprintf(stderr, "[FAIL] haar_accept_strict(1, 0.5) should be false (strict <)\n");
        return 1;
    }
    if (!moat_gen::haar_accept_strict(1.0, std::nextafter(0.5, 0.0))) {
        std::fprintf(stderr, "[FAIL] haar_accept_strict(1, prev(0.5)) should be true\n");
        return 1;
    }

    std::printf("[PASS] test_moat_general_unit: ALL exact dyadic disk (incl. prev(5,12,13)) & Haar unit tests passed!\n");
    return 0;
}
