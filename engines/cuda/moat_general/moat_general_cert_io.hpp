#pragma once

// ============================================================================
// General-Shape Infinite-Plane Moat Engine
// Binary Audit Receipt Writer ("MGCRT001") with SHA-256 Footer
//
// Host-only helper used by moat_general_cpu and moat_general_gpu to export
// compact self-contained binary certificates for independent FLINT 3.3.1 Arb
// cold verification (moat_general_cold_verify.cpp has ZERO shared code).
// Guarded with !defined(__CUDA_ARCH__) so the device pass stays clean!
// ============================================================================

#if !defined(__CUDA_ARCH__)

#include "moat_general_types.cuh"
#include "moat_general_shapes.cuh"

#include <cstddef>
#include <type_traits>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace moat_gen {

struct CertFileWriter {
    std::vector<uint8_t> buf;

    template <typename T>
    void write_pod(const T& v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        buf.insert(buf.end(), p, p + sizeof(T));
    }

    template <typename T>
    void write_vec(const std::vector<T>& vec) {
        const uint32_t n = static_cast<uint32_t>(vec.size());
        write_pod(n);
        if (n > 0u) {
            const auto* p = reinterpret_cast<const uint8_t*>(vec.data());
            const size_t start = buf.size();
            buf.insert(buf.end(), p, p + static_cast<size_t>(n) * sizeof(T));
            if constexpr (std::is_same_v<T, ReceiptLeaf>) {
                // Two implicit padding bytes between pb and blocker_id.
                constexpr size_t gap = offsetof(ReceiptLeaf, pb) + sizeof(uint16_t);
                static_assert(gap + 2 == offsetof(ReceiptLeaf, blocker_id));
                for (size_t i = start + gap; i < buf.size(); i += sizeof(T))
                    buf[i] = buf[i + 1] = 0;
            }
        }
    }

    void write_header(
        const MoatGenParams& params,
        uint8_t is_paired,
        uint32_t n_records,
        const rsa_voxel::Shape2D& sh_a,
        const ShapeCertMeta& meta_a,
        const rsa_voxel::Shape2D* sh_b = nullptr,
        const ShapeCertMeta* meta_b = nullptr
    ) {
        buf.clear();
        buf.insert(buf.end(), MG_CERT_MAGIC, MG_CERT_MAGIC + 8);
        const uint32_t version = 1u;
        const uint32_t shape_bytes = static_cast<uint32_t>(sizeof(rsa_voxel::Shape2D));
        const uint32_t params_bytes = static_cast<uint32_t>(sizeof(MoatGenParams));
        const uint32_t meta_bytes = static_cast<uint32_t>(sizeof(ShapeCertMeta));
        write_pod(version);
        write_pod(is_paired);
        const uint8_t pad[3] = {0u, 0u, 0u};
        buf.insert(buf.end(), pad, pad + 3);
        write_pod(n_records);
        write_pod(params_bytes);
        write_pod(shape_bytes);
        write_pod(meta_bytes);
        // MGCRT001 fixes the native layout. Canonicalize its four trailing
        // alignment bytes without changing any parameter or record offset.
        static_assert(offsetof(MoatGenParams, pad1) + 5 == sizeof(MoatGenParams));
        write_pod(params);
        std::memset(buf.data() + buf.size() - 4, 0, 4);
        write_pod(sh_a);
        write_pod(meta_a);
        if (is_paired) {
            if (!sh_b || !meta_b) throw std::runtime_error("Missing arm B shape/meta for paired cert");
            write_pod(*sh_b);
            write_pod(*meta_b);
        }
    }

    void write_arm(const AuditReceiptArm& arm) {
        write_pod(arm.pair_id);
        write_pod(arm.arm_idx);
        write_pod(arm.status);
        write_pod(arm.iso_lxy);
        write_pod(arm.iso_lt);
        write_pod(arm.iso_tile_shift);
        const uint8_t pad[3] = {0u, 0u, 0u};
        buf.insert(buf.end(), pad, pad + 3);
        write_pod(arm.fin_stream_tag);
        write_pod(arm.delta_half);
        buf.insert(buf.end(),
                   reinterpret_cast<const uint8_t*>(arm.shape_name),
                   reinterpret_cast<const uint8_t*>(arm.shape_name) + 64);
        write_pod(arm.summary);
        write_vec(arm.arrival_states);
        write_vec(arm.direct_leaves);
        write_vec(arm.iso_tiles);
        write_vec(arm.iso_moat_leaves);
        write_vec(arm.iso_active);
        write_vec(arm.iso_disjoint_surv);
        write_vec(arm.fin_accepted);
        write_vec(arm.fin_ops);
    }

    void write_pair(const AuditReceiptPair& p) {
        write_pod(p.pair_id);
        write_pod(p.is_paired);
        write_pod(p.coupled_finisher);
        const uint8_t pad[6] = {0u, 0u, 0u, 0u, 0u, 0u};
        buf.insert(buf.end(), pad, pad + 6);
        write_arm(p.arm_a);
        write_arm(p.arm_b);
        write_vec(p.coupled_init_C);
        write_vec(p.coupled_fin_ops);
    }

    std::string flush_to_file(const std::string& path) {
        const std::string sha = host_shapes::sha256_hex_bytes(buf.data(), buf.size());
        // Append 64 ASCII hex SHA-256 footer of the entire preceding body!
        buf.insert(buf.end(), sha.begin(), sha.end());
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open cert file for writing: " + path);
        ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        if (!ofs) throw std::runtime_error("Failed writing cert file: " + path);
        return sha;
    }
};

} // namespace moat_gen

#endif // !defined(__CUDA_ARCH__)
