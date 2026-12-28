#pragma once

#include "builders.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rsa_input {

// ---------------------------------------------------------------------------
// Continuous polar Fourier shapes
// ---------------------------------------------------------------------------

inline ParticleGeometry from_polar_fourier_continuous(
    const std::string& id,
    double a0,
    const std::vector<FourierMode>& raw_modes,
    bool normalize_area = true
) {
    if (!std::isfinite(a0) || !(a0 > 0.0)) {
        throw std::invalid_argument("polar_fourier a0 must be positive and finite");
    }
    std::vector<FourierMode> modes;
    for (const auto& m : raw_modes) {
        if (m.k < 1) throw std::invalid_argument("polar_fourier harmonic order k must be >= 1");
        if (!std::isfinite(m.cos_coeff) || !std::isfinite(m.sin_coeff)) {
            throw std::invalid_argument("non-finite Fourier coefficient");
        }
        auto it = std::find_if(modes.begin(), modes.end(), [&](const FourierMode& x) { return x.k == m.k; });
        if (it != modes.end()) {
            it->cos_coeff += m.cos_coeff;
            it->sin_coeff += m.sin_coeff;
        } else {
            modes.push_back(m);
        }
    }
    modes.erase(std::remove_if(modes.begin(), modes.end(), [](const FourierMode& m) {
        return m.cos_coeff == 0.0 && m.sin_coeff == 0.0;
    }), modes.end());
    std::sort(modes.begin(), modes.end(), [](const FourierMode& x, const FourierMode& y) { return x.k < y.k; });

    int k_max = 1;
    int m_cont = 0;
    double sum_amp = 0.0, sum_k_amp = 0.0, sum_k2_amp = 0.0, sum_sq = 0.0;
    for (const auto& m : modes) {
        k_max = std::max(k_max, m.k);
        m_cont = detail::gcd_int(m_cont, m.k);
        const double amp = std::hypot(m.cos_coeff, m.sin_coeff);
        sum_amp += amp;
        sum_k_amp += static_cast<double>(m.k) * amp;
        sum_k2_amp += static_cast<double>(m.k) * static_cast<double>(m.k) * amp;
        sum_sq += m.cos_coeff * m.cos_coeff + m.sin_coeff * m.sin_coeff;
    }

    auto eval = [&](double phi, double& r, double& dr, double& d2r) {
        r = a0; dr = 0.0; d2r = 0.0;
        for (const auto& m : modes) {
            const double ang = m.k * phi;
            const double c = std::cos(ang), s = std::sin(ang);
            const double fk = static_cast<double>(m.k);
            const double term = m.cos_coeff * c + m.sin_coeff * s;
            r += term;
            dr += fk * (-m.cos_coeff * s + m.sin_coeff * c);
            d2r -= fk * fk * term;
        }
    };

    const int n_chk = std::max(256, 64 * k_max);
    const double h_chk = kTwoPi / static_cast<double>(n_chk);
    double r_min_grid = std::numeric_limits<double>::infinity();
    double r_max_grid = 0.0;
    double min_kappa_num = std::numeric_limits<double>::infinity();
    double perim_raw = 0.0;
    double cx_int = 0.0, cy_int = 0.0;
    for (int i = 0; i < n_chk; ++i) {
        const double phi = i * h_chk;
        double r, dr, d2r;
        eval(phi, r, dr, d2r);
        r_min_grid = std::min(r_min_grid, r);
        r_max_grid = std::max(r_max_grid, r);
        min_kappa_num = std::min(min_kappa_num, r * r + 2.0 * dr * dr - r * d2r);
        perim_raw += std::hypot(r, dr) * h_chk;
        const double r3 = r * r * r;
        cx_int += r3 * std::cos(phi) * h_chk;
        cy_int += r3 * std::sin(phi) * h_chk;
    }
    if (!(r_min_grid > 0.0) || (a0 <= sum_amp && (r_min_grid - 0.5 * h_chk * sum_k_amp) <= 0.0)) {
        const int n_fine = std::max(4096, 256 * k_max);
        const double h_fine = kTwoPi / static_cast<double>(n_fine);
        double r_min_fine = std::numeric_limits<double>::infinity();
        for (int i = 0; i < n_fine; ++i) {
            double r, dr, d2r;
            eval(i * h_fine, r, dr, d2r);
            r_min_fine = std::min(r_min_fine, r);
        }
        if (!(r_min_fine - (h_fine * h_fine / 8.0) * sum_k2_amp > 0.0)) {
            throw std::invalid_argument("polar_fourier r(phi) is not strictly positive everywhere");
        }
    }

    const double A_ex = kPi * (a0 * a0 + 0.5 * sum_sq);
    const double sc = normalize_area ? (1.0 / std::sqrt(A_ex)) : 1.0;

    ParticleGeometry g;
    g.id = id.empty() ? "polar_fourier" : id;
    g.kind = GeometryKind::PolarFourier;
    g.fourier_a0 = a0;
    g.fourier_modes = std::move(modes);
    g.fourier_normalize_area = normalize_area;
    g.is_convex = (min_kappa_num > 1e-12);
    g.verified_continuous_symmetry = m_cont;
    g.verified_dyadic_symmetry = (m_cont == 0) ? 0 : ((m_cont % 4 == 0) ? 4 : ((m_cont % 2 == 0) ? 2 : 1));
    g.raw_area = A_ex;
    g.raw_centroid = (m_cont == 0 || m_cont >= 2) ? Vec2{0.0, 0.0} : Vec2{cx_int / (3.0 * A_ex), cy_int / (3.0 * A_ex)};
    g.norm_perimeter = perim_raw * sc;
    g.norm_r_max = (r_max_grid + (h_chk * h_chk / 8.0) * sum_k2_amp) * sc;
    g.report.exact_input = true;
    g.report.has_certified_bound = true;
    g.report.method = "exact_continuous_polar_fourier";
    g.report.ref_area = A_ex;
    g.report.raw_area = A_ex;
    g.report.area_rel_diff = 0.0;
    g.report.perimeter_rel_diff = 0.0;
    g.report.hausdorff_raw = 0.0;
    g.report.hausdorff_norm = 0.0;
    g.report.hausdorff_raw_bound = 0.0;
    g.report.hausdorff_norm_bound = 0.0;
    g.report.note = "Exact continuous polar Fourier curve (zero polygon discretization; CPU continuous engine).";
    return g;
}

// ---------------------------------------------------------------------------
// Polygon and biarc approximations of finite polar Fourier series
// ---------------------------------------------------------------------------

inline ParticleGeometry from_polar_fourier(
    const std::string& id,
    double r0,
    const std::vector<FourierMode>& raw_modes,
    int n_samples,
    CurveTarget target = CurveTarget::Polygon
) {
    if (!std::isfinite(r0) || !(r0 > 0.0)) throw std::invalid_argument("polar_fourier r0 must be > 0");
    if (n_samples < 3) throw std::invalid_argument("n_samples must be >= 3");

    // Merge duplicate harmonic orders k and drop exact zeros before Parseval / symmetry checks
    std::vector<FourierMode> modes;
    for (const auto& m : raw_modes) {
        if (m.k < 1) throw std::invalid_argument("polar_fourier harmonic order k must be >= 1");
        if (!std::isfinite(m.cos_coeff) || !std::isfinite(m.sin_coeff)) {
            throw std::invalid_argument("non-finite Fourier coefficient");
        }
        auto it = std::find_if(modes.begin(), modes.end(), [&](const FourierMode& x) { return x.k == m.k; });
        if (it != modes.end()) {
            it->cos_coeff += m.cos_coeff;
            it->sin_coeff += m.sin_coeff;
        } else {
            modes.push_back(m);
        }
    }
    modes.erase(
        std::remove_if(modes.begin(), modes.end(),
                       [](const FourierMode& m) { return m.cos_coeff == 0.0 && m.sin_coeff == 0.0; }),
        modes.end());

    int max_k = 0;
    double sum_a2_b2 = 0.0;
    double r_lip = 0.0;
    double r_hi = r0, dr_hi = 0.0, d2r_hi = 0.0, d3r_hi = 0.0;
    for (const auto& m : modes) {
        max_k = std::max(max_k, m.k);
        const double c = std::hypot(m.cos_coeff, m.sin_coeff);
        sum_a2_b2 += m.cos_coeff * m.cos_coeff + m.sin_coeff * m.sin_coeff;
        r_lip += m.k * c;
        r_hi += c;
        dr_hi += m.k * c;
        d2r_hi += static_cast<double>(m.k) * m.k * c;
        d3r_hi += static_cast<double>(m.k) * m.k * m.k * c;
    }

    auto eval = [&](double phi, double& r, double& dr, double& d2r) noexcept {
        r = r0; dr = 0.0; d2r = 0.0;
        for (const auto& m : modes) {
            const double ck = std::cos(m.k * phi);
            const double sk = std::sin(m.k * phi);
            const double v = m.cos_coeff * ck + m.sin_coeff * sk;
            r += v;
            dr += m.k * (-m.cos_coeff * sk + m.sin_coeff * ck);
            d2r -= static_cast<double>(m.k) * m.k * v;
        }
    };

    // Certified positivity & curvature scan
    const int grid_n = std::max(2048, 64 * std::max(1, max_k));
    double r_min = std::numeric_limits<double>::infinity();
    double n_min = std::numeric_limits<double>::infinity();
    double g2_max = 0.0;
    double perim_ex = 0.0;
    for (int j = 0; j < grid_n; ++j) {
        const double phi = kTwoPi * j / grid_n;
        double r, dr, d2r;
        eval(phi, r, dr, d2r);
        r_min = std::min(r_min, r);
        n_min = std::min(n_min, r * r + 2.0 * dr * dr - r * d2r);
        g2_max = std::max(g2_max, std::hypot(d2r - r, 2.0 * dr));
        perim_ex += std::hypot(r, dr);
    }
    perim_ex *= kTwoPi / grid_n;
    const double r_min_cert = r_min - (kPi / grid_n) * r_lip;
    if (r_min <= 1e-12 * r0 || (r_min_cert <= 0.0 && r_min <= 1e-9 * r0)) {
        throw std::invalid_argument("polar_fourier radius becomes non-positive; not a simple star-shaped curve");
    }

    // Exact Parseval area & exact trig-polynomial centroid
    const double A_ex = kPi * (r0 * r0 + 0.5 * sum_a2_b2);
    const int mq = std::max(64, 4 * (3 * max_k + 2));
    double mx = 0.0, my = 0.0;
    for (int j = 0; j < mq; ++j) {
        const double phi = kTwoPi * j / mq;
        double r, dr, d2r;
        eval(phi, r, dr, d2r);
        const double r3 = r * r * r;
        mx += r3 * std::cos(phi);
        my += r3 * std::sin(phi);
    }
    Vec2 C_ex{(mx * kTwoPi / mq) / (3.0 * A_ex), (my * kTwoPi / mq) / (3.0 * A_ex)};
    if (std::abs(C_ex.x) < 1e-14) C_ex.x = 0.0;
    if (std::abs(C_ex.y) < 1e-14) C_ex.y = 0.0;
    const double sc_ex = 1.0 / std::sqrt(A_ex);
    const double p_norm_ex = perim_ex * sc_ex;

    const double m2_spec = std::hypot(r_hi + d2r_hi, 2.0 * dr_hi);
    const double m3_spec = std::hypot(d3r_hi + 3.0 * dr_hi, r_hi + 3.0 * d2r_hi);
    const double m2_cert = std::min(m2_spec, g2_max + (kPi / grid_n) * m3_spec);

    const double n_scale = r0 * r0 + (d2r_hi + r_hi) * r0;
    const bool analytic_convex = (n_min >= -1e-10 * n_scale);

    if (target == CurveTarget::ArcSpline) {
        if (!analytic_convex) {
            throw std::invalid_argument(
                "polar_fourier with CurveTarget::ArcSpline requires a convex curve; "
                "use CurveTarget::Polygon for exact nonconvex decomposition (never hulled)");
        }
        if (n_samples < 8 || (n_samples % 2) != 0) {
            throw std::invalid_argument("CurveTarget::ArcSpline biarc requires an even n_samples >= 8 (number of arcs)");
        }
        const int n_panels = n_samples / 2;
        // Align phi0 to outward normal theta = 0 so 0 arcs straddle 0/2pi
        double phi0 = 0.0;
        {
            const int scan_m = std::max(256, 32 * std::max(1, max_k));
            for (int j = 0; j < scan_m; ++j) {
                const double p0 = kTwoPi * j / scan_m;
                const double p1 = kTwoPi * (j + 1) / scan_m;
                double r0v, dr0, d20, r1v, dr1, d21;
                eval(p0, r0v, dr0, d20);
                eval(p1, r1v, dr1, d21);
                const double tx0 = dr0 * std::cos(p0) - r0v * std::sin(p0);
                const double ty0 = dr0 * std::sin(p0) + r0v * std::cos(p0);
                const double tx1 = dr1 * std::cos(p1) - r1v * std::sin(p1);
                const double ty1 = dr1 * std::sin(p1) + r1v * std::cos(p1);
                if (ty0 > 0.0 && ty1 > 0.0 && tx0 >= 0.0 && tx1 <= 0.0) {
                    double lo = p0, hi = p1;
                    for (int it = 0; it < 60; ++it) {
                        const double mid = 0.5 * (lo + hi);
                        double rm, drm, d2m;
                        eval(mid, rm, drm, d2m);
                        if (drm * std::cos(mid) - rm * std::sin(mid) > 0.0) lo = mid;
                        else hi = mid;
                    }
                    phi0 = detail::wrap_0_2pi(0.5 * (lo + hi));
                    break;
                }
            }
        }
        std::vector<Vec2> pts;
        std::vector<double> ths;
        pts.reserve(static_cast<size_t>(n_panels));
        ths.reserve(static_cast<size_t>(n_panels));
        const double dphi = kTwoPi / n_panels;
        for (int j = 0; j < n_panels; ++j) {
            const double phi = phi0 + j * dphi;
            double r, dr, d2r;
            eval(phi, r, dr, d2r);
            const double cp = std::cos(phi), sp = std::sin(phi);
            const double tx = dr * cp - r * sp, ty = dr * sp + r * cp;
            const double tn = std::hypot(tx, ty);
            pts.push_back({r * cp, r * sp});
            ths.push_back(detail::wrap_0_2pi(std::atan2(-tx / tn, ty / tn)));
        }
        const auto raw_arcs = detail::build_convex_biarcs(pts, ths);
        detail::ArcMoments m_arc{};
        double p_norm = 0.0, rmax_norm = 0.0;
        const auto comp_norm = detail::compile_arcs_gauss_map(raw_arcs, true, &m_arc, &p_norm, &rmax_norm);
        const auto comp_raw = detail::compile_arcs_gauss_map(raw_arcs, false);

        // Provable panelwise min(h_tri, ODE O(M^-3)) bound
        const double n_lip = 2.0 * r_hi * dr_hi + 3.0 * dr_hi * d2r_hi + r_hi * d3r_hi;
        const double sp_lip = std::hypot(dr_hi, d2r_hi);
        double raw_bnd = 0.0;
        for (int j = 0; j < n_panels; ++j) {
            const Arc& a1 = raw_arcs[static_cast<size_t>(2 * j)];
            const Arc& a2 = raw_arcs[static_cast<size_t>(2 * j + 1)];
            const double al1 = a1.a1 - a1.a0;
            const double al2 = a2.a1 - a2.a0;
            const Vec2 p0 = pts[static_cast<size_t>(j)];
            const Vec2 p1 = pts[static_cast<size_t>((j + 1) % n_panels)];
            const double L = std::hypot(p1.x - p0.x, p1.y - p0.y);
            const double h_tri = L * std::sin(al1) * std::sin(al2) / std::sin(al1 + al2);
            const int S = 16;
            const double st = dphi / S;
            double nlo = 1e300, nhi = -1e300, splo = 1e300, sphi = -1e300;
            for (int s = 0; s <= S; ++s) {
                double r, dr, d2r;
                eval(phi0 + j * dphi + s * st, r, dr, d2r);
                const double nv = r * r + 2.0 * dr * dr - r * d2r;
                const double spv = std::hypot(r, dr);
                nlo = std::min(nlo, nv); nhi = std::max(nhi, nv);
                splo = std::min(splo, spv); sphi = std::max(sphi, spv);
            }
            const double n_min_c = nlo - 0.5 * st * n_lip;
            const double n_max_c = nhi + 0.5 * st * n_lip;
            const double sp_min_c = std::max(0.0, splo - 0.5 * st * sp_lip);
            const double sp_max_c = sphi + 0.5 * st * sp_lip;
            double pbnd = h_tri;
            if (n_min_c > 1e-9) {
                const double rho_lo = (sp_min_c * sp_min_c * sp_min_c) / n_max_c;
                const double rho_hi = (sp_max_c * sp_max_c * sp_max_c) / n_min_c;
                const double b1 = (1.0 - std::cos(al1)) * std::max(std::abs(a1.r - rho_lo), std::abs(a1.r - rho_hi));
                const double b2 = (1.0 - std::cos(al2)) * std::max(std::abs(a2.r - rho_lo), std::abs(a2.r - rho_hi));
                pbnd = std::min(h_tri, std::max(b1, b2));
            }
            raw_bnd = std::max(raw_bnd, pbnd);
        }
        raw_bnd += 1e-14;

        double r_max_raw = 0.0;
        for (const auto& a : raw_arcs) {
            r_max_raw = std::max(r_max_raw, std::hypot(a.cx - m_arc.centroid.x, a.cy - m_arc.centroid.y) + a.r);
        }
        const double sc_arc = 1.0 / std::sqrt(m_arc.area);
        const double c_shift = std::hypot(m_arc.centroid.x - C_ex.x, m_arc.centroid.y - C_ex.y);
        const double norm_bnd = raw_bnd * sc_ex + std::abs(sc_arc - sc_ex) * r_max_raw + c_shift * sc_ex + 1e-14;

        // Exact support-function Hausdorff measurement (both bodies convex)
        double dH_raw = 0.0, dH_norm = 0.0;
        const int nsamp = std::max(512, 16 * n_panels);
        for (int k = 0; k < nsamp; ++k) {
            const double phi = phi0 + kTwoPi * k / nsamp;
            double r, dr, d2r;
            eval(phi, r, dr, d2r);
            const double cp = std::cos(phi), sp = std::sin(phi);
            const double px = r * cp, py = r * sp;
            const double tx = dr * cp - r * sp, ty = dr * sp + r * cp;
            const double tn = std::hypot(tx, ty);
            const double ux = ty / tn, uy = -tx / tn;
            const double th = detail::wrap_0_2pi(std::atan2(uy, ux));
            const double h_ex_raw = px * ux + py * uy;
            const double h_a_raw = detail::eval_compiled_arc_support(comp_raw, th);
            dH_raw = std::max(dH_raw, std::abs(h_a_raw - h_ex_raw));
            const double h_ex_n = ((px - C_ex.x) * ux + (py - C_ex.y) * uy) * sc_ex;
            const double h_a_n = detail::eval_compiled_arc_support(comp_norm, th);
            dH_norm = std::max(dH_norm, std::abs(h_a_n - h_ex_n));
        }

        ParticleGeometry g;
        g.id = id.empty() ? "polar_fourier" : id;
        g.kind = GeometryKind::ArcSpline;
        g.is_convex = true;
        g.arcs = comp_norm;
        g.raw_area = m_arc.area;
        g.raw_centroid = m_arc.centroid;
        g.norm_perimeter = p_norm;
        g.norm_r_max = rmax_norm;
        g.report.exact_input = false;
        g.report.has_certified_bound = true;
        g.report.method = "polar_fourier_biarc";
        g.report.n_samples = n_samples;
        g.report.n_raw_arcs = static_cast<int>(raw_arcs.size());
        g.report.n_compiled_arcs = static_cast<int>(comp_norm.size());
        g.report.ref_area = A_ex;
        g.report.raw_area = m_arc.area;
        g.report.area_rel_diff = std::abs(m_arc.area - A_ex) / A_ex;
        g.report.perimeter_rel_diff = std::abs(p_norm - p_norm_ex) / p_norm_ex;
        g.report.hausdorff_raw = dH_raw;
        g.report.hausdorff_norm = dH_norm;
        g.report.hausdorff_raw_bound = raw_bnd;
        g.report.hausdorff_norm_bound = norm_bnd;
        g.report.note = "Certified geometric bound for exact real arithmetic; does not replace RSA saturation error.";
        int m_cont_arc = 0;
        for (const auto& m : modes) m_cont_arc = detail::gcd_int(m_cont_arc, m.k);
        g.verified_continuous_symmetry = m_cont_arc;
        return g;
    }

    // Exact algebraic rotational symmetry of the continuous finite polar Fourier series (0 = disk SO(2))
    int m_cont = 0;
    for (const auto& m : modes) m_cont = detail::gcd_int(m_cont, m.k);

    // Inscribed N-gon with certified linear-interpolation + triangle-inequality bound.
    // When exact C4 or C2 continuous symmetry holds and divides n_samples, generate the
    // fundamental sector and replicate by exact signed-swap (-y, x) or negation (-x, -y)
    // so there is zero trig phase drift across quadrants and Atlas accepts exact theta_period.
    const double h = kTwoPi / static_cast<double>(n_samples);
    std::vector<Vec2> raw;
    raw.reserve(static_cast<size_t>(n_samples));
    if ((m_cont == 0 || m_cont % 4 == 0) && (n_samples % 4 == 0)) {
        const int q = n_samples / 4;
        for (int j = 0; j < n_samples; ++j) {
            const double phi = (j % q) * h;
            double r, dr, d2r;
            eval(phi, r, dr, d2r);
            Vec2 v{r * std::cos(phi), r * std::sin(phi)};
            for (int rot = 0; rot < j / q; ++rot) v = {-v.y, v.x};
            raw.push_back(v);
        }
    } else if ((m_cont == 0 || m_cont % 2 == 0) && (n_samples % 2 == 0)) {
        const int half = n_samples / 2;
        for (int j = 0; j < n_samples; ++j) {
            const double phi = (j % half) * h;
            double r, dr, d2r;
            eval(phi, r, dr, d2r);
            Vec2 v{r * std::cos(phi), r * std::sin(phi)};
            if (j >= half) v = {-v.x, -v.y};
            raw.push_back(v);
        }
    } else {
        for (int j = 0; j < n_samples; ++j) {
            const double phi = j * h;
            double r, dr, d2r;
            eval(phi, r, dr, d2r);
            raw.push_back({r * std::cos(phi), r * std::sin(phi)});
        }
    }
    raw = detail::clean_simple_polygon(std::move(raw));
    const auto m_N = detail::compute_poly_moments(raw);
    const auto norm_N = detail::normalize_poly(raw, m_N.signed_area, m_N.centroid);
    const double sc_N = 1.0 / std::sqrt(m_N.signed_area);
    double r_max_raw = 0.0;
    for (const auto& p : raw) r_max_raw = std::max(r_max_raw, std::hypot(p.x - m_N.centroid.x, p.y - m_N.centroid.y));

    const double dH_raw_bnd = (h * h / 8.0) * m2_cert + 1e-14;
    const double c_shift = std::hypot(m_N.centroid.x - C_ex.x, m_N.centroid.y - C_ex.y);
    const double dH_norm_bnd = dH_raw_bnd * sc_ex + std::abs(sc_N - sc_ex) * r_max_raw + c_shift * sc_ex + 1e-14;

    // Fine reference measurement (16x)
    const int sub = 16;
    std::vector<Vec2> ref_raw, ref_norm;
    ref_raw.reserve(static_cast<size_t>(n_samples * sub));
    ref_norm.reserve(static_cast<size_t>(n_samples * sub));
    const double hr = h / sub;
    for (int k = 0; k < n_samples * sub; ++k) {
        const double phi = k * hr;
        double r, dr, d2r;
        eval(phi, r, dr, d2r);
        const Vec2 p{r * std::cos(phi), r * std::sin(phi)};
        ref_raw.push_back(p);
        ref_norm.push_back({(p.x - C_ex.x) * sc_ex, (p.y - C_ex.y) * sc_ex});
    }

    ApproxReport rep;
    rep.exact_input = false;
    rep.has_certified_bound = true;
    rep.method = "polar_fourier_polygon";
    rep.n_samples = n_samples;
    rep.ref_area = A_ex;
    rep.raw_area = m_N.signed_area;
    rep.area_rel_diff = std::abs(m_N.signed_area - A_ex) / A_ex;
    rep.perimeter_rel_diff = std::abs(m_N.perimeter * sc_N - p_norm_ex) / p_norm_ex;
    const int sub_used = (raw.size() == static_cast<size_t>(n_samples)) ? sub : 0;
    rep.hausdorff_raw = detail::hausdorff_polygon_vs_reference_pts(raw, ref_raw, sub_used);
    rep.hausdorff_norm = detail::hausdorff_polygon_vs_reference_pts(norm_N, ref_norm, sub_used);
    rep.hausdorff_raw_bound = dH_raw_bnd;
    rep.hausdorff_norm_bound = dH_norm_bnd;
    rep.note = "Certified geometric bound for exact real arithmetic; does not replace RSA saturation error.";
    ParticleGeometry g = detail::finalize_polygon_or_union(id, raw, std::move(rep));
    g.verified_continuous_symmetry = m_cont;
    return g;
}

} // namespace rsa_input
