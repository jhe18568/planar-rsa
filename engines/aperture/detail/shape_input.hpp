#pragma once

#include "json.hpp"
#include "shape.hpp"

#include <stdexcept>
#include <string>

namespace keyhole_rsa {

static KeyholeShape parse_shape(const JsonValue& sj) {
    KeyholeShape sh;
    sh.id = sj.at("id").as_string();
    const std::string kind_str = sj.at("kind").as_string();
    if (kind_str == "continuous_c_arc") {
        sh.kind = ShapeKind::ContinuousCArc;
        sh.rho = sj.at("rho").as_double();
        sh.closed = sj.find("closed") ? sj.at("closed").as_bool() : false;
        sh.q = sj.find("q") ? sj.at("q").as_double() : 0.0;
    } else if (kind_str == "square_c_frame") {
        sh.kind = ShapeKind::SquareCFrame;
        sh.w = sj.at("w").as_double();
    } else {
        throw std::runtime_error("unsupported shape kind: " + kind_str);
    }
    sh.finalize();
    return sh;
}

} // namespace keyhole_rsa
