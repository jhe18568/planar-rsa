// Time one collision search on a fixed proposal stream. The caller compares
// every decision between processes, outside the timed interval.
#include "tests/reference/atlas_replay.hpp"

#include <chrono>
#include <iostream>
#include <string>

using namespace naive_rsa;

int main(int argc, char** argv) try {
    if (argc != 6) {
        std::cerr << "usage: replay serial|eager|atlas disk|arrow L proposals seed\n";
        return 2;
    }
    const std::string method(argv[1]), shape(argv[2]);
    const int side = std::stoi(argv[3]), n = std::stoi(argv[4]);
    if (side < 5 || n <= 0 || (shape != "disk" && shape != "arrow"))
        throw std::invalid_argument("invalid replay fixture");
    const auto raw = shape == "disk" ? make_unit_disk() : make_nonconvex_arrow();
    const auto compiled = replay::compile_shape_from_naive(raw);
    const auto reference = replay::sync_naive_to_atlas(raw, compiled);
    const auto tape = generate_uniform_tape(side, static_cast<double>(reference.theta_period),
                                            n, std::stoull(argv[5]), true);
    std::vector<DecisionRecord> decisions;
    using Clock = std::chrono::steady_clock;
    if (method != "serial" && method != "eager" && method != "atlas")
        throw std::invalid_argument("unknown method");
    // Average very short runs over repeated fresh insertions on the same tape.
    const int rounds = method == "serial" ? 1 : 128;
    const auto start = Clock::now();
    for (int i = 0; i < rounds; ++i) {
        if (method == "serial")
            decisions = run_naive_serial_rsa(reference, side, tape).decisions;
        else
            decisions = replay::atlas(compiled, side, tape, method == "atlas");
    }
    const auto dt = std::chrono::duration<double>(Clock::now() - start).count() / rounds;
    if (decisions.size() != tape.size()) throw std::runtime_error("short replay");
    std::cout << dt << '\n';
    for (size_t i = 0; i < decisions.size(); ++i) {
        if (decisions[i].idx != tape[i].idx || decisions[i].decision == Decision::UNDECIDED)
            throw std::runtime_error("invalid decision at index " + std::to_string(i));
        std::cout << (decisions[i].decision == Decision::ACCEPT ? '1' : '0');
    }
    std::cout << '\n';
} catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}
