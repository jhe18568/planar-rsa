#include "atlas.hpp"

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            std::cerr << "Usage:\n"
                      << "  atlas inspect-shapes <cfg.json> <out.json>\n"
                      << "  atlas test-voxels <cfg.json> <out.json>\n"
                      << "  atlas test-pairs <cfg.json> <out.json>\n"
                      << "  atlas run-batch <cfg.json> <out.json> [--workers N] [--strategy standard|global|indexed|single_owner]\n"
                      << "  atlas run-racemic-batch <cfg.json> <out.json> [--workers N]\n"
                      << "  atlas verify-poses <cfg.json> <out.json> [--workers N]\n"
                      << "  atlas compute-virial <cfg.json> <out.json> [--workers N]\n";
            return 2;
        }
        std::string cmd = argv[1];
        if (cmd == "inspect-shapes") {
            if (argc < 4) throw std::runtime_error("inspect-shapes requires <cfg.json> <out.json>");
            return nonconvex_rsa::cmd_inspect_shapes(argv[2], argv[3]);
        } else if (cmd == "test-voxels") {
            if (argc < 4) throw std::runtime_error("test-voxels requires <cfg.json> <out.json>");
            return nonconvex_rsa::cmd_test_voxels(argv[2],argv[3]);
        } else if (cmd == "test-pairs") {
            if (argc < 4) throw std::runtime_error("test-pairs requires <cfg.json> <out.json>");
            return nonconvex_rsa::cmd_test_pairs(argv[2], argv[3]);
        } else if (cmd == "run-batch") {
            if (argc < 4) throw std::runtime_error("run-batch requires <cfg.json> <out.json>");
            int workers = nonconvex_rsa::MAX_WORKERS_HARD_CAP;
            std::string strategy_override;
            for (int i = 4; i < argc; ++i) {
                std::string arg = argv[i];
                if (arg == "--workers" && i + 1 < argc) {
                    workers = std::stoi(argv[++i]);
                } else if (arg == "--strategy" && i + 1 < argc) {
                    strategy_override = argv[++i];
                } else {
                    throw std::runtime_error("Unknown run-batch option: " + arg);
                }
            }
            return nonconvex_rsa::cmd_run_batch(argv[2], argv[3], workers, strategy_override);
        } else if (cmd == "run-racemic-batch") {
            if (argc < 4) throw std::runtime_error("run-racemic-batch requires <cfg.json> <out.json>");
            int workers = nonconvex_rsa::MAX_WORKERS_HARD_CAP;
            for (int i = 4; i < argc; ++i) {
                std::string arg = argv[i];
                if (arg == "--workers" && i + 1 < argc) {
                    workers = std::stoi(argv[++i]);
                }
            }
            return nonconvex_rsa::cmd_run_racemic_batch(argv[2], argv[3], workers);
        } else if (cmd == "verify-poses") {
            if (argc < 4) throw std::runtime_error("verify-poses requires <cfg.json> <out.json>");
            int workers = nonconvex_rsa::MAX_WORKERS_HARD_CAP;
            for (int i = 4; i < argc; ++i) {
                std::string arg = argv[i];
                if (arg == "--workers" && i + 1 < argc) {
                    workers = std::stoi(argv[++i]);
                }
            }
            return nonconvex_rsa::cmd_verify_poses(argv[2], argv[3], workers);
        } else if (cmd == "compute-virial") {
            if (argc < 4) throw std::runtime_error("compute-virial requires <cfg.json> <out.json>");
            int workers = nonconvex_rsa::MAX_WORKERS_HARD_CAP;
            for (int i = 4; i < argc; ++i) {
                std::string arg = argv[i];
                if (arg == "--workers" && i + 1 < argc) {
                    workers = std::stoi(argv[++i]);
                }
            }
            return nonconvex_rsa::cmd_compute_virial(argv[2], argv[3], workers);
        } else {
            throw std::runtime_error("Unknown command: " + cmd);
        }
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
