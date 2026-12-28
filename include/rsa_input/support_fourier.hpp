#pragma once

// Construct shapes from Fourier series for support or curvature radius.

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

inline ParticleGeometry from_support_fourier(
    const std::string& id,
    double h0,
    const std::vector<FourierMode>& raw_modes,
    int n_samples,
    CurveTarget target = CurveTarget::Polygon
) {
    if (!std::isfinite(h0) || !(h0 > 0.0)) throw std::invalid_argument("support_fourier h0 must be > 0");
    if (n_samples < 3) throw std::invalid_argument("n_samples must be >= 3");

    std::vector<FourierMode> modes;
    for (const auto& m : raw_modes) {
        if (!std::isfinite(m.cos_coeff) || !std::isfinite(m.sin_coeff)) {
            throw std::invalid_argument("non-finite Fourier coefficient");
        }
        if (m.k < 1) throw std::invalid_argument("support_fourier harmonic order k must be >= 2");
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
    double blaschke_sum = 0.0;
    double rho_spec_max = h0;
    double rho_lip = 0.0;
    for (const auto& m : modes) {
        if (m.k == 1) {
            throw std::invalid_argument("support_fourier k=1 is pure translation; use harmonics k >= 2");
        }
        max_k = std::max(max_k, m.k);
        const double c = std::hypot(m.cos_coeff, m.sin_coeff);
        const double k2m1 = static_cast<double>(m.k) * m.k - 1.0;
        blaschke_sum += k2m1 * (m.cos_coeff * m.cos_coeff + m.sin_coeff * m.sin_coeff);
        rho_spec_max += k2m1 * c;
        rho_lip += m.k * k2m1 * c;
    }

    auto eval = [&](double th, double& h, double& hp, double& rho) noexcept {
        h = h0; hp = 0.0; rho = h0;
        for (const auto& m : modes) {
            if (m.k < 2) continue;
            const double ck = std::cos(m.k * th);
            const double sk = std::sin(m.k * th);
            const double v = m.cos_coeff * ck + m.sin_coeff * sk;
            h += v;
            hp += m.k * (-m.cos_coeff * sk + m.sin_coeff * ck);
            rho -= (static_cast<double>(m.k) * m.k - 1.0) * v;
        }
    };
    auto point = [&](double th) noexcept -> Vec2 {
        double h, hp, rho;
        eval(th, h, hp, rho);
        const double c = std::cos(th), s = std::sin(th);
        return {h * c - hp * s, h * s + hp * c};
    };

    const int grid_n = std::max(2048, 64 * std::max(1, max_k));
    double rho_min = std::numeric_limits<double>::infinity();
    double rho_max = -std::numeric_limits<double>::infinity();
    for (int j = 0; j < grid_n; ++j) {
        double h, hp, rho;
        eval(kTwoPi * j / grid_n, h, hp, rho);
        rho_min = std::min(rho_min, rho);
        rho_max = std::max(rho_max, rho);
    }
    if (rho_min < -1e-10 * h0) {
        throw std::invalid_argument(
            "support_fourier violates convexity (min rho = h + h'' = " + std::to_string(rho_min) +
            " < 0); never silently hulled");
    }
    const double rho_max_cert = std::min(rho_spec_max, rho_max + (kPi / grid_n) * rho_lip);
    const double A_ex = kPi * (h0 * h0 - 0.5 * blaschke_sum);
    if (!(A_ex > 1e-14)) throw std::invalid_argument("support_fourier has non-positive area");
    const double P_ex = kTwoPi * h0;

    // Exact centroid via Green's theorem (trig polynomial of degree <= 3K + 1)
    const int mq = std::max(64, 4 * (3 * max_k + 2));
    double mx = 0.0, my = 0.0;
    for (int j = 0; j < mq; ++j) {
        const double th = kTwoPi * j / mq;
        const Vec2 p = point(th);
        double h, hp, rho;
        eval(th, h, hp, rho);
        mx += p.x * p.x * rho * std::cos(th);
        my += p.y * p.y * rho * std::sin(th);
    }
    Vec2 C_ex{0.5 * (mx * kTwoPi / mq) / A_ex, 0.5 * (my * kTwoPi / mq) / A_ex};
    if (std::abs(C_ex.x) < 1e-14) C_ex.x = 0.0;
    if (std::abs(C_ex.y) < 1e-14) C_ex.y = 0.0;
    const double sc_ex = 1.0 / std::sqrt(A_ex);
    const double p_norm_ex = P_ex * sc_ex;

    if (target == CurveTarget::ArcSpline) {
        if (n_samples < 8 || (n_samples % 2) != 0) {
            throw std::invalid_argument("CurveTarget::ArcSpline biarc requires an even n_samples >= 8");
        }
        const int n_panels = n_samples / 2;
        std::vector<Vec2> pts;
        std::vector<double> ths;
        pts.reserve(static_cast<size_t>(n_panels));
        ths.reserve(static_cast<size_t>(n_panels));
        for (int j = 0; j < n_panels; ++j) {
            const double th = kTwoPi * j / n_panels;
            pts.push_back(point(th));
            ths.push_back(th);
        }
        const auto raw_arcs = detail::build_convex_biarcs(pts, ths);
        detail::ArcMoments m_arc{};
        double p_norm = 0.0, rmax_norm = 0.0;
        const auto comp_norm = detail::compile_arcs_gauss_map(raw_arcs, true, &m_arc, &p_norm, &rmax_norm);
        const auto comp_raw = detail::compile_arcs_gauss_map(raw_arcs, false);

        double raw_bnd = 0.0;
        const int S = 12;
        for (int j = 0; j < n_panels; ++j) {
            const Arc& a1 = raw_arcs[static_cast<size_t>(2 * j)];
            const Arc& a2 = raw_arcs[static_cast<size_t>(2 * j + 1)];
            const double al1 = a1.a1 - a1.a0;
            const double al2 = a2.a1 - a2.a0;
            const Vec2 p0 = pts[static_cast<size_t>(j)];
            const Vec2 p1 = pts[static_cast<size_t>((j + 1) % n_panels)];
            const double L = std::hypot(p1.x - p0.x, p1.y - p0.y);
            const double h_tri = L * std::sin(al1) * std::sin(al2) / std::sin(al1 + al2);
            auto sub_ode = [&](double t0, double t1, double R_arc) {
                const double span = t1 - t0;
                const double st = span / S;
                double rlo = 1e300, rhi = -1e300;
                for (int s = 0; s <= S; ++s) {
                    double h, hp, rho;
                    eval(t0 + s * st, h, hp, rho);
                    rlo = std::min(rlo, rho);
                    rhi = std::max(rhi, rho);
                }
                const double pad = 0.5 * st * rho_lip;
                return (1.0 - std::cos(span)) *
                       std::max(std::abs(R_arc - (rlo - pad)), std::abs(R_arc - (rhi + pad)));
            };
            const double ode_b = std::max(sub_ode(a1.a0, a1.a1, a1.r), sub_ode(a2.a0, a2.a1, a2.r));
            raw_bnd = std::max(raw_bnd, std::min(h_tri, ode_b));
        }
        raw_bnd += 1e-14;

        double r_max_raw = 0.0;
        for (const auto& a : raw_arcs) {
            r_max_raw = std::max(r_max_raw, std::hypot(a.cx - m_arc.centroid.x, a.cy - m_arc.centroid.y) + a.r);
        }
        const double sc_arc = 1.0 / std::sqrt(m_arc.area);
        const double c_shift = std::hypot(m_arc.centroid.x - C_ex.x, m_arc.centroid.y - C_ex.y);
        const double norm_bnd = raw_bnd * sc_ex + std::abs(sc_arc - sc_ex) * r_max_raw + c_shift * sc_ex + 1e-14;

        double dH_raw = 0.0, dH_norm = 0.0;
        const int nsamp = std::max(512, 16 * n_panels);
        for (int k = 0; k < nsamp; ++k) {
            const double th = kTwoPi * k / nsamp;
            double h, hp, rho;
            eval(th, h, hp, rho);
            dH_raw = std::max(dH_raw, std::abs(detail::eval_compiled_arc_support(comp_raw, th) - h));
            const double h_ex_n = (h - C_ex.x * std::cos(th) - C_ex.y * std::sin(th)) * sc_ex;
            dH_norm = std::max(dH_norm, std::abs(detail::eval_compiled_arc_support(comp_norm, th) - h_ex_n));
        }

        ParticleGeometry g;
        g.id = id.empty() ? "support_fourier" : id;
        g.kind = GeometryKind::ArcSpline;
        g.is_convex = true;
        g.arcs = comp_norm;
        g.raw_area = m_arc.area;
        g.raw_centroid = m_arc.centroid;
        g.norm_perimeter = p_norm;
        g.norm_r_max = rmax_norm;
        g.report.exact_input = false;
        g.report.has_certified_bound = true;
        g.report.method = "support_fourier_biarc";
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
        return g;
    }

    // Circumscribed N-gon Q_N with exact Helmholtz Green's-function bound
    const double d = kTwoPi / static_cast<double>(n_samples);
    const double sin_d = std::sin(d);
    std::vector<double> hs(static_cast<size_t>(n_samples));
    std::vector<double> cs(static_cast<size_t>(n_samples));
    std::vector<double> ss(static_cast<size_t>(n_samples));
    for (int j = 0; j < n_samples; ++j) {
        double h, hp, rho;
        eval(j * d, h, hp, rho);
        hs[static_cast<size_t>(j)] = h;
        cs[static_cast<size_t>(j)] = std::cos(j * d);
        ss[static_cast<size_t>(j)] = std::sin(j * d);
    }
    std::vector<Vec2> raw;
    raw.reserve(static_cast<size_t>(n_samples));
    int m_cont = 0;
    for (const auto& m : modes) {
        if (m.k >= 2 && (m.cos_coeff != 0.0 || m.sin_coeff != 0.0)) m_cont = detail::gcd_int(m_cont, m.k);
    }
    if ((m_cont == 0 || m_cont % 4 == 0) && (n_samples % 4 == 0)) {
        const int q = n_samples / 4;
        for (int j = 0; j < n_samples; ++j) {
            const size_t i = static_cast<size_t>(j % q);
            const size_t in = static_cast<size_t>((j % q + 1) % n_samples);
            Vec2 v{
                (hs[i] * ss[in] - ss[i] * hs[in]) / sin_d,
                (cs[i] * hs[in] - hs[i] * cs[in]) / sin_d,
            };
            for (int rot = 0; rot < j / q; ++rot) v = {-v.y, v.x};
            raw.push_back(v);
        }
    } else if ((m_cont == 0 || m_cont % 2 == 0) && (n_samples % 2 == 0)) {
        const int half = n_samples / 2;
        for (int j = 0; j < n_samples; ++j) {
            const size_t i = static_cast<size_t>(j % half);
            const size_t in = static_cast<size_t>((j % half + 1) % n_samples);
            Vec2 v{
                (hs[i] * ss[in] - ss[i] * hs[in]) / sin_d,
                (cs[i] * hs[in] - hs[i] * cs[in]) / sin_d,
            };
            if (j >= half) v = {-v.x, -v.y};
            raw.push_back(v);
        }
    } else {
        for (int j = 0; j < n_samples; ++j) {
            const size_t i = static_cast<size_t>(j);
            const size_t in = static_cast<size_t>((j + 1) % n_samples);
            raw.push_back({
                (hs[i] * ss[in] - ss[i] * hs[in]) / sin_d,
                (cs[i] * hs[in] - hs[i] * cs[in]) / sin_d,
            });
        }
    }
    if (!detail::is_strictly_convex_ccw(raw)) {
        throw std::invalid_argument("circumscribed support polygon is not strictly convex at this n_samples");
    }
    const auto m_N = detail::compute_poly_moments(raw);
    const auto norm_N = detail::normalize_poly(raw, m_N.signed_area, m_N.centroid);
    const double sc_N = 1.0 / std::sqrt(m_N.signed_area);
    double r_max_raw = 0.0;
    for (const auto& p : raw) r_max_raw = std::max(r_max_raw, std::hypot(p.x - m_N.centroid.x, p.y - m_N.centroid.y));

    const double dH_raw_bnd = rho_max_cert * (1.0 / std::cos(kPi / static_cast<double>(n_samples)) - 1.0) + 1e-14;
    const double c_shift = std::hypot(m_N.centroid.x - C_ex.x, m_N.centroid.y - C_ex.y);
    const double dH_norm_bnd = dH_raw_bnd * sc_ex + std::abs(sc_N - sc_ex) * r_max_raw + c_shift * sc_ex + 1e-14;

    double dH_raw = 0.0, dH_norm = 0.0;
    const int nsamp = std::max(512, 16 * n_samples);
    for (int k = 0; k < nsamp; ++k) {
        const double th = kTwoPi * k / nsamp;
        const double ux = std::cos(th), uy = std::sin(th);
        double h, hp, rho;
        eval(th, h, hp, rho);
        double h_q = -1e300, h_qn = -1e300;
        for (const auto& p : raw) h_q = std::max(h_q, p.x * ux + p.y * uy);
        for (const auto& p : norm_N) h_qn = std::max(h_qn, p.x * ux + p.y * uy);
        dH_raw = std::max(dH_raw, std::abs(h_q - h));
        const double h_ex_n = (h - C_ex.x * ux - C_ex.y * uy) * sc_ex;
        dH_norm = std::max(dH_norm, std::abs(h_qn - h_ex_n));
    }

    ApproxReport rep;
    rep.exact_input = false;
    rep.has_certified_bound = true;
    rep.method = "support_fourier_polygon";
    rep.n_samples = n_samples;
    rep.ref_area = A_ex;
    rep.raw_area = m_N.signed_area;
    rep.area_rel_diff = std::abs(m_N.signed_area - A_ex) / A_ex;
    rep.perimeter_rel_diff = std::abs(m_N.perimeter * sc_N - p_norm_ex) / p_norm_ex;
    rep.hausdorff_raw = dH_raw;
    rep.hausdorff_norm = dH_norm;
    rep.hausdorff_raw_bound = dH_raw_bnd;
    rep.hausdorff_norm_bound = dH_norm_bnd;
    rep.note = "Certified geometric bound (Helmholtz Green's function); does not replace RSA saturation error.";
    ParticleGeometry g = detail::finalize_polygon_or_union(id, raw, std::move(rep));
    g.verified_continuous_symmetry = m_cont;
    return g;
}

inline ParticleGeometry from_curvature_fourier(
    const std::string& id,
    double rho0,
    const std::vector<FourierMode>& modes,
    int n_samples,
    CurveTarget target = CurveTarget::ArcSpline
) {
    if (!std::isfinite(rho0) || !(rho0 > 0.0)) throw std::invalid_argument("curvature_fourier rho0 must be > 0");
    std::vector<FourierMode> h_modes;
    h_modes.reserve(modes.size());
    for (const auto& m : modes) {
        if (!std::isfinite(m.cos_coeff) || !std::isfinite(m.sin_coeff)) {
            throw std::invalid_argument("non-finite Fourier coefficient");
        }
        if (m.k == 1) {
            if (m.cos_coeff != 0.0 || m.sin_coeff != 0.0) {
                throw std::invalid_argument(
                    "curvature_fourier k=1 violates closed-curve closure (integral of rho(theta) e^{i theta} = 0)");
            }
            continue;
        }
        if (m.k < 2) throw std::invalid_argument("curvature_fourier harmonic order k must be >= 2");
        const double denom = static_cast<double>(m.k) * m.k - 1.0;
        h_modes.push_back({m.k, -m.cos_coeff / denom, -m.sin_coeff / denom});
    }
    ParticleGeometry g = from_support_fourier(
        id.empty() ? "curvature_fourier" : id, rho0, h_modes, n_samples, target);
    g.report.method = (target == CurveTarget::ArcSpline) ? "curvature_fourier_biarc" : "curvature_fourier_polygon";
    return g;
}

} // namespace rsa_input
