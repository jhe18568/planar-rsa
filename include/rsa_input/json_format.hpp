#pragma once

#include <charconv>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>
#include <system_error>

namespace rsa_input {

namespace detail {

inline void append_double_json(double v, std::string& out) {
    if (!std::isfinite(v)) {
        out += "null";
        return;
    }
    if (v == 0.0) v = 0.0;
    char buf[64];
    auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
    if (ec == std::errc()) {
        out.append(buf, ptr);
    } else {
        std::ostringstream oss;
        oss << std::setprecision(17) << v;
        out += oss.str();
    }
}

inline void append_escaped_string(const std::string& s, std::string& out) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\t': out += "\\t"; break;
            case '\r': out += "\\r"; break;
            default: out.push_back(static_cast<char>(c)); break;
        }
    }
    out.push_back('"');
}

} // namespace detail

} // namespace rsa_input
