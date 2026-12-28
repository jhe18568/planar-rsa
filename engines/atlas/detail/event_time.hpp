#pragma once

#include <cmath>

namespace nonconvex_rsa {

// Commit only strictly advancing, finite arrivals. A failed draw must stop
// this box before reading a pose, without resampling or changing the rate.
inline bool advance_event_time(double& time, double u, double rate) noexcept {
    if (!(u > 0.0 && u < 1.0 && rate > 0.0 && std::isfinite(rate) && time >= 0.0))
        return false;
    const double next = time + (-std::log(1.0 - u)) / rate;
    if (!(next > time && std::isfinite(next))) return false;
    time = next;
    return true;
}

} // namespace nonconvex_rsa
