#pragma once

// Sample polar or parametric callables and compare with a finer grid.

#include "builders.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace rsa_input {

template <class Fn>
inline ParticleGeometry from_polar(
    const std::string& id,
    Fn&& r_of_phi,
    int n_samples,
    double phi0 = 0.0,
    int check_subdiv = 16
) {
    if (n_samples < 3) throw std::invalid_argument("from_polar requires n_samples >= 3");
    if (!std::isfinite(phi0)) throw std::invalid_argument("phi0 must be finite");
    if (check_subdiv < 2) check_subdiv = 2;

    std::vector<Vec2> raw;
    raw.reserve(static_cast<size_t>(n_samples));
    const double h = kTwoPi / static_cast<double>(n_samples);
    for (int j = 0; j < n_samples; ++j) {
        const double phi = phi0 + j * h;
        const double r = static_cast<double>(r_of_phi(phi));
        if (!std::isfinite(r) || !(r > 0.0)) {
            throw std::invalid_argument(
                "from_polar: r(phi) must be strictly positive and finite (got " + std::to_string(r) + ")");
        }
        raw.push_back({r * std::cos(phi), r * std::sin(phi)});
    }
    raw = detail::clean_simple_polygon(std::move(raw));

    // Finer-grid empirical diagnostic (explicitly NOT a formal bound for an arbitrary callable)
    const int n_ref = n_samples * check_subdiv;
    std::vector<Vec2> ref_raw;
    ref_raw.reserve(static_cast<size_t>(n_ref));
    const double h_ref = kTwoPi / static_cast<double>(n_ref);
    for (int k = 0; k < n_ref; ++k) {
        const double phi = phi0 + k * h_ref;
        const double r = static_cast<double>(r_of_phi(phi));
        if (!std::isfinite(r) || !(r > 0.0)) {
            throw std::invalid_argument(
                "from_polar: r(phi) becomes non-positive on finer reference grid (" + std::to_string(r) + ")");
        }
        ref_raw.push_back({r * std::cos(phi), r * std::sin(phi)});
    }

    const auto m_raw = detail::compute_poly_moments(raw);
    const auto m_ref = detail::compute_poly_moments(ref_raw);
    const auto norm_poly = detail::normalize_poly(raw, m_raw.signed_area, m_raw.centroid);
    const auto norm_ref = detail::normalize_poly(ref_raw, m_ref.signed_area, m_ref.centroid);

    ApproxReport rep;
    rep.exact_input = false;
    rep.has_certified_bound = false;
    rep.method = "polar_callable_polygon";
    rep.n_samples = n_samples;
    rep.ref_area = m_ref.signed_area;
    rep.raw_area = m_raw.signed_area;
    rep.area_rel_diff = std::abs(m_raw.signed_area - m_ref.signed_area) / m_ref.signed_area;
    const double p_norm_raw = m_raw.perimeter / std::sqrt(m_raw.signed_area);
    const double p_norm_ref = m_ref.perimeter / std::sqrt(m_ref.signed_area);
    rep.perimeter_rel_diff = std::abs(p_norm_raw - p_norm_ref) / p_norm_ref;
    const int sub_used = (raw.size() == static_cast<size_t>(n_samples)) ? check_subdiv : 0;
    rep.hausdorff_raw = detail::hausdorff_polygon_vs_reference_pts(raw, ref_raw, sub_used);
    rep.hausdorff_norm = detail::hausdorff_polygon_vs_reference_pts(norm_poly, norm_ref, sub_used);
    rep.note = "Empirical check against " + std::to_string(check_subdiv) +
               "x finer grid; no formal error bound exists for an arbitrary callable.";
    return detail::finalize_polygon_or_union(id, raw, std::move(rep));
}

template <class Fn>
inline ParticleGeometry from_parametric(
    const std::string& id,
    Fn&& xy_of_t,
    int n_samples,
    double t0 = 0.0,
    int check_subdiv = 16
) {
    if (n_samples < 3) throw std::invalid_argument("from_parametric requires n_samples >= 3");
    if (!std::isfinite(t0)) throw std::invalid_argument("t0 must be finite");
    if (check_subdiv < 2) check_subdiv = 2;

    auto to_vec2 = [](auto&& pt) -> Vec2 {
        if constexpr (std::is_same_v<std::decay_t<decltype(pt)>, Vec2>) {
            return pt;
        } else {
            return Vec2{static_cast<double>(pt.first), static_cast<double>(pt.second)};
        }
    };

    std::vector<Vec2> raw;
    raw.reserve(static_cast<size_t>(n_samples));
    const double h = kTwoPi / static_cast<double>(n_samples);
    for (int j = 0; j < n_samples; ++j) raw.push_back(to_vec2(xy_of_t(t0 + j * h)));
    raw = detail::clean_simple_polygon(std::move(raw));

    const int n_ref = n_samples * check_subdiv;
    std::vector<Vec2> ref_raw;
    ref_raw.reserve(static_cast<size_t>(n_ref));
    const double h_ref = kTwoPi / static_cast<double>(n_ref);
    for (int k = 0; k < n_ref; ++k) ref_raw.push_back(to_vec2(xy_of_t(t0 + k * h_ref)));
    const auto m_raw = detail::compute_poly_moments(raw);
    auto m_ref = detail::compute_poly_moments(ref_raw);
    if (m_ref.signed_area < 0.0) {
        std::reverse(ref_raw.begin(), ref_raw.end());
        m_ref = detail::compute_poly_moments(ref_raw);
    }
    const auto norm_poly = detail::normalize_poly(raw, m_raw.signed_area, m_raw.centroid);
    const auto norm_ref = detail::normalize_poly(ref_raw, m_ref.signed_area, m_ref.centroid);

    ApproxReport rep;
    rep.exact_input = false;
    rep.has_certified_bound = false;
    rep.method = "parametric_callable_polygon";
    rep.n_samples = n_samples;
    rep.ref_area = m_ref.signed_area;
    rep.raw_area = m_raw.signed_area;
    rep.area_rel_diff = std::abs(m_raw.signed_area - m_ref.signed_area) / m_ref.signed_area;
    const double p_norm_raw = m_raw.perimeter / std::sqrt(m_raw.signed_area);
    const double p_norm_ref = m_ref.perimeter / std::sqrt(m_ref.signed_area);
    rep.perimeter_rel_diff = std::abs(p_norm_raw - p_norm_ref) / p_norm_ref;
    rep.hausdorff_raw = detail::hausdorff_polygon_vs_reference_pts(raw, ref_raw, 0);
    rep.hausdorff_norm = detail::hausdorff_polygon_vs_reference_pts(norm_poly, norm_ref, 0);
    rep.note = "Empirical check against " + std::to_string(check_subdiv) +
               "x finer grid; no formal error bound exists for an arbitrary callable.";
    return detail::finalize_polygon_or_union(id, raw, std::move(rep));
}

} // namespace rsa_input
