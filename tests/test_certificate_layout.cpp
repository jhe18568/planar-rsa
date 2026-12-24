// MGCRT001 must not depend on the previous contents of padding bytes.
#include "engines/cuda/moat_general/moat_general_cert_io.hpp"

using namespace moat_gen;

static std::vector<uint8_t> receipt(uint8_t fill, uint32_t blocker) {
    MoatGenParams params{};
    rsa_voxel::Shape2D shape{};
    ShapeCertMeta meta{};
    std::memset(reinterpret_cast<unsigned char*>(&params) + offsetof(MoatGenParams, pad1) + 1,
                fill, 4);
    std::vector<ReceiptLeaf> leaves(2);
    for (auto& leaf : leaves) {
        leaf.blocker_id = blocker;
        std::memset(reinterpret_cast<unsigned char*>(&leaf) + offsetof(ReceiptLeaf, pb) + 2,
                    fill, 2);
    }
    CertFileWriter writer;
    writer.write_header(params, 0, 1, shape, meta);
    writer.write_vec(leaves);
    return writer.buf;
}

int main() {
    const auto original = receipt(0, 7);
    if (original != receipt(0xff, 7)) return 1;
    if (original == receipt(0xff, 8)) return 2;
    return 0;
}
