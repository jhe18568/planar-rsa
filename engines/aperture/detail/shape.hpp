#pragma once

#include "limits.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <stdexcept>
#include <string>

namespace keyhole_rsa {

// ============================================================================
// 2D Geometry Primitives
// ============================================================================

struct Vec2 {
    double x = 0.0;
    double y = 0.0;
};

inline Vec2 operator+(Vec2 a, Vec2 b) noexcept { return {a.x + b.x, a.y + b.y}; }
inline Vec2 operator-(Vec2 a, Vec2 b) noexcept { return {a.x - b.x, a.y - b.y}; }
inline Vec2 operator*(double s, Vec2 a) noexcept { return {s * a.x, s * a.y}; }
inline double dot(Vec2 a, Vec2 b) noexcept { return a.x * b.x + a.y * b.y; }
inline double cross(Vec2 a, Vec2 b) noexcept { return a.x * b.y - a.y * b.x; }
inline double norm2(Vec2 a) noexcept { return a.x * a.x + a.y * a.y; }
inline double norm(Vec2 a) noexcept { return std::hypot(a.x, a.y); }
inline Vec2 rot(Vec2 a, double ct, double st) noexcept { return {a.x * ct - a.y * st, a.x * st + a.y * ct}; }
inline Vec2 rot_inv(Vec2 a, double ct, double st) noexcept { return {a.x * ct + a.y * st, -a.x * st + a.y * ct}; }

// ============================================================================
// Shape Specification: `continuous_c_arc` & `square_c_frame`
// ============================================================================

enum class ShapeKind : uint8_t {
    ContinuousCArc = 0,
    SquareCFrame = 1,
};

struct LocalRect {
    Vec2 c{};       // local center (scaled)
    double hx = 0;  // local half-width along x (scaled)
    double hy = 0;  // local half-height along y (scaled)
    double br = 0;  // bounding radius around c
    double r_core = 0; // max ||v|| over 4 corners
    Vec2 trim0{};   // trimmed centerline endpoint 0 (inward by 0.5*scale)
    Vec2 trim1{};   // trimmed centerline endpoint 1 (inward by 0.5*scale)
};

struct KeyholeShape {
    std::string id;
    ShapeKind kind = ShapeKind::ContinuousCArc;

    // Common normalized parameters (area == 1.0)
    double area_unscaled = 0.0;
    double scale = 1.0;
    double area = 1.0;
    double r_max = 0.0;
    double r_max_safe = 0.0;    // outward-guarded circumradius (strictly >= exact)
    double r_pair_safe = 0.0;   // outward-guarded 2*r_max_safe for fast-reject
    double r_pair_safe2 = 0.0;  // r_pair_safe^2 (use strict > for fast-reject!)
    double r_core_max = 0.0;
    double geom_guard = 0.0;
    double theta_period = TWO_PI;
    bool is_isotropic = false;

    // Continuous C-Arc fields (binary64 + 80-bit long double for exact borderline/near-concentric fallback)
    double rho = 3.5;
    double q = 1.0;
    bool closed = false;
    double alpha = 0.0;
    double cos_alpha = 1.0;
    double sin_alpha = 0.0;
    double r_phys = 0.0;      // = scale
    double R_phys = 0.0;      // = rho * scale
    double two_r = 0.0;
    double four_r2 = 0.0;
    double xm = 0.0;          // R_phys * cos(alpha)
    double e1y = 0.0;         // R_phys * sin(alpha) = (1+q)*r_phys
    long double r_phys_ld = 0.0L;
    long double R_phys_ld = 0.0L;
    long double two_r_ld = 0.0L;
    long double cos_alpha_ld = 1.0L;
    long double xm_ld = 0.0L;
    long double e1y_ld = 0.0L;
    double lens_r_plus = 0.0; // R_phys + 2*r_phys
    double lens_r_minus = 0.0;// R_phys - 2*r_phys
    double lens_rad = 0.0;    // exact radius of coaxial keyhole disk (0 for q <= 1)
    double lens_ox = 0.0;     // = xm
    double lens_oy = 0.0;     // = R_phys * (1 + q) / 2.0 (magnitude of y-coord of O*)
    bool lens_subcritical = false;

    // Square C-Frame fields
    double w = 1.0;
    std::array<LocalRect, 5> rects{};
    double throat_x = 0.0;    // 2.5 * scale
    double throat_half_t = 0.0; // 0.5 * scale
    double throat_half_h = 0.0; // 3.0 * scale

    void finalize() {
        constexpr long double PI_LD = std::numbers::pi_v<long double>;
        if (kind == ShapeKind::ContinuousCArc) {
            if (!(rho > 2.0)) throw std::runtime_error("continuous_c_arc requires rho > 2.0");
            const long double rho_ld = static_cast<long double>(rho);
            if (closed) {
                is_isotropic = true;
                q = 0.0;
                alpha = 0.0;
                cos_alpha = 1.0;
                sin_alpha = 0.0;
                const long double area1_ld = 4.0L * PI_LD * rho_ld;
                const long double scale_ld = 1.0L / std::sqrt(area1_ld);
                area_unscaled = static_cast<double>(area1_ld);
                scale = static_cast<double>(scale_ld);
                r_phys_ld = scale_ld;
                R_phys_ld = rho_ld * scale_ld;
                two_r_ld = 2.0L * scale_ld;
                cos_alpha_ld = 1.0L;
                xm_ld = R_phys_ld;
                e1y_ld = 0.0L;
                r_phys = scale;
                R_phys = static_cast<double>(R_phys_ld);
                two_r = static_cast<double>(two_r_ld);
                four_r2 = two_r * two_r;
                xm = R_phys;
                e1y = 0.0;
                r_max = static_cast<double>((rho_ld + 1.0L) * scale_ld);
                r_core_max = 0.0;
                lens_r_plus = static_cast<double>((rho_ld + 2.0L) * scale_ld);
                lens_r_minus = static_cast<double>((rho_ld - 2.0L) * scale_ld);
                lens_subcritical = true;
                lens_rad = 0.0;
            } else {
                const long double q_ld = static_cast<long double>(q);
                const long double one_plus_q_ld = 1.0L + q_ld;
                if (!(q >= 0.0 && one_plus_q_ld < rho_ld))
                    throw std::runtime_error("continuous_c_arc requires 0 <= q < rho - 1");
                is_isotropic = false;
                const long double sin_a_ld = one_plus_q_ld / rho_ld;
                const long double alpha_ld = std::asin(sin_a_ld);
                const long double cos_a_ld = std::cos(alpha_ld);
                const long double area1_ld = 4.0L * rho_ld * (PI_LD - alpha_ld) + PI_LD;
                const long double scale_ld = 1.0L / std::sqrt(area1_ld);
                const long double r_ld = scale_ld;
                const long double R_ld = rho_ld * scale_ld;

                r_phys_ld = r_ld;
                R_phys_ld = R_ld;
                two_r_ld = 2.0L * r_ld;
                cos_alpha_ld = cos_a_ld;
                xm_ld = R_ld * cos_a_ld;
                e1y_ld = one_plus_q_ld * r_ld;

                sin_alpha = static_cast<double>(sin_a_ld);
                alpha = static_cast<double>(alpha_ld);
                cos_alpha = static_cast<double>(cos_a_ld);
                area_unscaled = static_cast<double>(area1_ld);
                scale = static_cast<double>(scale_ld);
                r_phys = static_cast<double>(r_ld);
                R_phys = static_cast<double>(R_ld);
                two_r = static_cast<double>(two_r_ld);
                four_r2 = two_r * two_r;
                xm = static_cast<double>(xm_ld);
                e1y = static_cast<double>(e1y_ld);
                r_max = static_cast<double>((rho_ld + 1.0L) * r_ld);
                r_core_max = R_phys;
                lens_r_plus = static_cast<double>((rho_ld + 2.0L) * r_ld);
                lens_r_minus = static_cast<double>((rho_ld - 2.0L) * r_ld);
                lens_ox = xm;
                lens_oy = static_cast<double>(0.5L * R_ld * one_plus_q_ld);
                lens_subcritical = (q <= 1.0);
                if (q > 1.0) {
                    // Cancellation-free exact algebraic form:
                    //   R_lens = (r / 2) * sqrt((rho - 2) * (rho + 2) * (q - 1) * (q + 3))
                    // Avoids binary64 rounding of (1 + q) -> 2.0 at q = 1 + 2^-52, plus
                    // outward FP safety cushion so R_lens NEVER underestimates!
                    const long double eps_ld = q_ld - 1.0L;
                    const long double disc_ld = 0.25L * (rho_ld - 2.0L) * (rho_ld + 2.0L) * eps_ld * (4.0L + eps_ld);
                    lens_rad = static_cast<double>(r_ld * std::sqrt(std::max(0.0L, disc_ld))) + roundoff(16.0 * r_max);
                } else {
                    lens_rad = 0.0;
                }
            }
            area = 1.0;
            geom_guard = roundoff(64.0 * r_max);
            r_max_safe = r_max + geom_guard;
            r_pair_safe = 2.0 * r_max_safe + geom_guard;
            r_pair_safe2 = r_pair_safe * r_pair_safe;
        } else {
            if (!(w > 0.0 && w <= 4.0)) throw std::runtime_error("square_c_frame requires 0 < w <= 4");
            is_isotropic = false;
            const long double w_ld = static_cast<long double>(w);
            const long double area1_ld = 20.0L - w_ld;
            const long double s_ld = 1.0L / std::sqrt(area1_ld);
            area_unscaled = static_cast<double>(area1_ld);
            scale = static_cast<double>(s_ld);
            area = 1.0;
            const double s = scale;
            const long double hw_ld = 0.5L * w_ld;
            const double lip_cy_s = static_cast<double>(0.5L * (3.0L + hw_ld) * s_ld);
            const double lip_hy_s = static_cast<double>(0.5L * (3.0L - hw_ld) * s_ld);
            const double trim_lip_s = static_cast<double>((hw_ld + 0.5L) * s_ld);

            // R0: [-3,-2] x [-3,3]
            rects[0] = {{-2.5 * s, 0.0}, 0.5 * s, 3.0 * s, 0.0, 0.0, {-2.5 * s, -2.5 * s}, {-2.5 * s, 2.5 * s}};
            // R1: [-3,3] x [2,3]
            rects[1] = {{0.0, 2.5 * s}, 3.0 * s, 0.5 * s, 0.0, 0.0, {-2.5 * s, 2.5 * s}, {2.5 * s, 2.5 * s}};
            // R2: [-3,3] x [-3,-2]
            rects[2] = {{0.0, -2.5 * s}, 3.0 * s, 0.5 * s, 0.0, 0.0, {-2.5 * s, -2.5 * s}, {2.5 * s, -2.5 * s}};
            // R3: [2,3] x [w/2, 3]
            rects[3] = {{2.5 * s, lip_cy_s}, 0.5 * s, lip_hy_s, 0.0, 0.0, {2.5 * s, trim_lip_s}, {2.5 * s, 2.5 * s}};
            // R4: [2,3] x [-3, -w/2]
            rects[4] = {{2.5 * s, -lip_cy_s}, 0.5 * s, lip_hy_s, 0.0, 0.0, {2.5 * s, -2.5 * s}, {2.5 * s, -trim_lip_s}};

            r_max = 0.0;
            r_core_max = 0.0;
            for (auto& r : rects) {
                r.br = std::hypot(r.hx, r.hy);
                r.r_core = std::hypot(std::abs(r.c.x) + r.hx, std::abs(r.c.y) + r.hy);
                r_max = std::max(r_max, r.r_core);
                r_core_max = std::max(r_core_max, r.r_core);
            }
            throat_x = 2.5 * s;
            throat_half_t = 0.5 * s;
            throat_half_h = 3.0 * s;
            geom_guard = roundoff(64.0 * r_max);
            r_max_safe = r_max + geom_guard;
            r_pair_safe = 2.0 * r_max_safe + geom_guard;
            r_pair_safe2 = r_pair_safe * r_pair_safe;
        }
    }
};

} // namespace keyhole_rsa
