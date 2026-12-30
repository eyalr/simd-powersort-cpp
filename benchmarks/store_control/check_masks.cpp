// Compare the unsigned-key store with scalar packing, including untouched
// words on both sides. Run this on the temporary variant before timing.
#include "../intel.hpp"
#include <array>
#include <cstdio>

int main() {
    using Word = std::uint32_t;
    alignas(64) std::array<Word, 16> lanes;
    for (unsigned i = 0; i < lanes.size(); ++i) lanes[i] = 0xf0000000u + i;
    const auto input = _mm512_load_si512(lanes.data());
    for (unsigned mask = 0; mask < 65536; ++mask) {
        for (unsigned offset = 1; offset <= 16; ++offset) {
            alignas(64) std::array<Word, 48> actual{}, expected{};
            auto end = offset;
            for (unsigned i = 0; i < lanes.size(); ++i)
                if (mask & (1u << i)) expected[end++] = lanes[i];
            zmm_vector<Word>::mask_compressstoreu(actual.data() + offset, mask, input);
            if (actual != expected) {
                std::fprintf(stderr, "store mismatch at mask %u, offset %u\n", mask, offset);
                return 1;
            }
        }
    }
    std::puts("All 65,536 masks passed at 16 word offsets.");
}
