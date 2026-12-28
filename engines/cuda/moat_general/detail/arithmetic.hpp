#pragma once

#include <flint/arb.h>
#include <flint/arf.h>
#include <flint/fmpq.h>
#include <flint/fmpz.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {

static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);
using Bytes = std::span<const uint8_t>;

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

// ============================================================================
// FLINT Exact Rational (Q) & Adaptive-Precision Arb Ball (B) Wrappers
// ============================================================================

struct Q {
    fmpq_t v;
    Q() { fmpq_init(v); }
    explicit Q(double d) : Q() {
        require(std::isfinite(d), "nonfinite rational input");
        arf_t a; arf_init(a);
        arf_set_d(a, d);
        arf_get_fmpq(v, a);
        arf_clear(a);
    }
    Q(const Q& o) : Q() { fmpq_set(v, o.v); }
    Q(Q&& o) noexcept : Q() { fmpq_swap(v, o.v); }
    Q& operator=(Q o) noexcept { fmpq_swap(v, o.v); return *this; }
    ~Q() { fmpq_clear(v); }
};
Q operator+(const Q& a, const Q& b) { Q r; fmpq_add(r.v, a.v, b.v); return r; }
Q operator-(const Q& a, const Q& b) { Q r; fmpq_sub(r.v, a.v, b.v); return r; }
Q operator*(const Q& a, const Q& b) { Q r; fmpq_mul(r.v, a.v, b.v); return r; }
Q operator/(const Q& a, const Q& b) { require(!fmpq_is_zero(b.v), "zero Q divisor"); Q r; fmpq_div(r.v, a.v, b.v); return r; }
Q operator-(const Q& a) { Q r; fmpq_neg(r.v, a.v); return r; }
bool operator<(const Q& a, const Q& b)  { return fmpq_cmp(a.v, b.v) < 0; }
bool operator>=(const Q& a, const Q& b) { return !(a < b); }
bool operator==(const Q& a, const Q& b) { return fmpq_equal(a.v, b.v); }

thread_local slong g_prec = 128;

struct B {
    arb_t v;
    B() { arb_init(v); }
    explicit B(double d) : B() { arb_set_d(v, d); }
    B(const Q& q, slong p) : B() { arb_set_fmpq(v, q.v, p); }
    B(const B& o) : B() { arb_set(v, o.v); }
    B(B&& o) noexcept : B() { arb_swap(v, o.v); }
    B& operator=(B o) noexcept { arb_swap(v, o.v); return *this; }
    ~B() { arb_clear(v); }
};
B operator+(const B& a, const B& b) { B r; arb_add(r.v, a.v, b.v, g_prec); return r; }
B operator-(const B& a, const B& b) { B r; arb_sub(r.v, a.v, b.v, g_prec); return r; }
B operator*(const B& a, const B& b) { B r; arb_mul(r.v, a.v, b.v, g_prec); return r; }
B operator/(const B& a, const B& b) { B r; arb_div(r.v, a.v, b.v, g_prec); return r; }
B operator-(const B& a) { B r; arb_neg(r.v, a.v); return r; }
B sqrt_b(const B& a) { B r; arb_sqrt(r.v, a.v, g_prec); return r; }
B hypot_b(const B& a, const B& b) { B r; arb_hypot(r.v, a.v, b.v, g_prec); return r; }
B abs_b(const B& a)  { B r; arb_abs(r.v, a.v); return r; }
B max_b(const B& a, const B& b) { B r; arb_max(r.v, a.v, b.v, g_prec); return r; }
B min_b(const B& a, const B& b) { B r; arb_min(r.v, a.v, b.v, g_prec); return r; }
B pi_b() { B r; arb_const_pi(r.v, g_prec); return r; }
bool operator<(const B& a, const B& b)  { return arb_lt(a.v, b.v); }
bool operator>(const B& a, const B& b)  { return arb_gt(a.v, b.v); }
bool operator<=(const B& a, const B& b) { return arb_le(a.v, b.v); }
bool operator>=(const B& a, const B& b) { return arb_ge(a.v, b.v); }

double arb_directed(const B& v, bool upper) {
    arf_t bnd; arf_init(bnd);
    if (upper) arb_get_ubound_arf(bnd, v.v, g_prec);
    else       arb_get_lbound_arf(bnd, v.v, g_prec);
    const double d = arf_get_d(bnd, upper ? ARF_RND_CEIL : ARF_RND_FLOOR);
    arf_clear(bnd);
    return d;
}

double arb_mid_d(const B& v) {
    return arf_get_d(arb_midref(v.v), ARF_RND_NEAR);
}

template <class T> struct V2 { T x, y; };
template <class T> V2<T> operator+(const V2<T>& a, const V2<T>& b) { return {a.x + b.x, a.y + b.y}; }
template <class T> V2<T> operator-(const V2<T>& a, const V2<T>& b) { return {a.x - b.x, a.y - b.y}; }
template <class T> V2<T> operator-(const V2<T>& a) { return {-a.x, -a.y}; }
template <class T> T dot(const V2<T>& a, const V2<T>& b) { return a.x * b.x + a.y * b.y; }
template <class T> T cross(const V2<T>& a, const V2<T>& b) { return a.x * b.y - a.y * b.x; }
template <class T> T norm2(const V2<T>& a) { return dot(a, a); }
B norm_b(const V2<B>& a) { return hypot_b(a.x, a.y); }
template <class T> V2<T> rot(const V2<T>& p, const V2<T>& cs) {
    return {cs.x * p.x - cs.y * p.y, cs.y * p.x + cs.x * p.y};
}
template <class T> V2<T> half_angle_rot(const T& t, int chart) {
    T tt = t * t, den = T(1) + tt;
    V2<T> cs{(T(1) - tt) / den, (t + t) / den};
    return (chart == 1) ? cs : -cs;
}
template <class T> V2<T> compose_rot(const V2<T>& a, const V2<T>& b) {
    return {a.x * b.x - a.y * b.y, a.y * b.x + a.x * b.y};
}
template <class T> V2<T> arm_rot(const T& t, int chart, const T& delta_half) {
    const V2<T> base = half_angle_rot(t, chart);
    if constexpr (std::is_same_v<T, Q>) {
        if (fmpq_is_zero(delta_half.v)) return base;
    }
    return compose_rot(base, half_angle_rot(delta_half, +1));
}

} // namespace
