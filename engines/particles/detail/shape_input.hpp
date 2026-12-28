#pragma once

#include "json.hpp"
#include "shape_builders.hpp"

#include <array>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sphero_rsa {

inline ShapeDef parse_shape(const JsonValue& j) {
    std::string id = j.at("id").as_string();
    std::string kind = j.at("kind").as_string();
    double req_period = TWO_PI;
    if (const auto* pp = j.find("theta_period")) req_period = pp->as_double();

    if (kind == "spheropolygon") {
        double r = j.at("radius").as_double();
        std::vector<std::array<double, 3>> disks;
        for (const auto& vp : j.at("vertices").as_array()) {
            const auto& arr = vp.as_array();
            disks.push_back({arr[0].as_double(), arr[1].as_double(), r});
        }
        return build_disk_hull_shape(id, disks, req_period);
    }
    if (kind == "polygon") {
        std::vector<std::array<double, 3>> disks;
        for (const auto& vp : j.at("vertices").as_array()) {
            const auto& arr = vp.as_array();
            disks.push_back({arr[0].as_double(), arr[1].as_double(), 0.0});
        }
        return build_disk_hull_shape(id, disks, req_period);
    }
    if (kind == "disk_hull") {
        std::vector<std::array<double, 3>> disks;
        for (const auto& dp : j.at("disks").as_array()) {
            const auto& arr = dp.as_array();
            disks.push_back({arr[0].as_double(), arr[1].as_double(), arr[2].as_double()});
        }
        return build_disk_hull_shape(id, disks, req_period);
    }
    if (kind == "arc_spline") {
        std::vector<RawArc> raw;
        for (const auto& ap : j.at("arcs").as_array()) {
            const auto& arr = ap.as_array();
            raw.push_back({
                arr[0].as_double(), arr[1].as_double(), arr[2].as_double(),
                arr[3].as_double(), arr[4].as_double()
            });
        }
        return finalize_arc_body(id, std::move(raw), req_period);
    }
    if (kind == "ellipse") {
        std::optional<double> ell_req = std::nullopt;
        if (const auto* pp = j.find("theta_period")) ell_req = pp->as_double();
        return build_ellipse_shape(id, j.at("ar").as_double(), ell_req);
    }
    throw std::runtime_error("Unknown shape kind: " + kind);
}

} // namespace sphero_rsa
