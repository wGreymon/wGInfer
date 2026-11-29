#include "utils/types.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

static void checkDecoding(unsigned bits, uint32_t expected) {
    const auto input = wginfer::bf16_t{static_cast<uint16_t>(bits)};
    const float decoded = wginfer::utils::cast<float>(input);
    uint32_t actual;
    std::memcpy(&actual, &decoded, sizeof(actual));
    if (actual != expected) {
        std::fprintf(stderr, "%04x decoded as %08x, expected %08x\n", bits, actual, expected);
        std::exit(EXIT_FAILURE);
    }
}

static void checkEncoding(uint32_t bits, unsigned expected) {
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    const unsigned actual = wginfer::utils::cast<wginfer::bf16_t>(value)._v;
    const unsigned out_of_line = wginfer::utils::_f32_to_bf16(value)._v;
    if (actual != expected || out_of_line != expected) {
        std::fprintf(stderr, "%08x encoded as %04x (library %04x), expected %04x\n",
                     bits, actual, out_of_line, expected);
        std::exit(EXIT_FAILURE);
    }
}

int main() {
    for (const unsigned sign : {0u, 0x8000u}) {
        for (unsigned magnitude = 0; magnitude <= 0x7fff; ++magnitude) {
            const unsigned upper = sign | magnitude;
            const uint32_t base = uint32_t(upper) << 16;
            checkDecoding(upper, base);
            if (magnitude < 0x7f80) {
                checkEncoding(base, upper);
                checkEncoding(base | 0x7fff, upper);
                checkEncoding(base | 0x8000, upper + (upper & 1));
                checkEncoding(base | 0x8001, upper + 1);
            } else {
                for (unsigned tail : {0u, 1u, 0x7fffu, 0x8000u, 0xffffu}) {
                    const bool infinity = magnitude == 0x7f80 && tail == 0;
                    checkEncoding(base | tail, infinity ? upper : upper | 0x40);
                }
            }
        }
    }
}
