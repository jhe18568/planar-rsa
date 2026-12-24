#include "../../include/rsa_particles.hpp"

int main(int argc, char** argv) {
    try {
        if (argc < 4) {
            std::cerr << "Usage:\n"
                      << "  spheropolygon_rsa run-batch <cfg.json> <out.json> [--workers N]\n"
                      << "  spheropolygon_rsa inspect-shapes <cfg.json> <out.json>\n"
                      << "  spheropolygon_rsa test-pairs <cfg.json> <out.json>\n";
            return 1;
        }
        std::string cmd = argv[1];
        std::string cfg = argv[2];
        std::string out = argv[3];
        int workers = sphero_rsa::MAX_WORKERS_HARD_CAP;
        for (int i = 4; i < argc; ++i) {
            if (std::string(argv[i]) == "--workers" && i + 1 < argc) {
                workers = std::stoi(argv[++i]);
            }
        }
        if (cmd == "run-batch") return rsa_input::cmd_particles_run_batch(cfg, out, workers);
        if (cmd == "inspect-shapes") return rsa_input::cmd_particles_inspect_shapes(cfg, out);
        if (cmd == "test-pairs") return rsa_input::cmd_particles_test_pairs(cfg, out);
        std::cerr << "Unknown command: " << cmd << "\n";
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 2;
    }
}
