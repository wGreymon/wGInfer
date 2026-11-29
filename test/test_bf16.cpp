#include "utils/types.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

static void checkEncoding(uint32_t bits, unsigned expected) {
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    const unsigned actual = wginfer::utils::cast<wginfer::bf16_t>(value)._v;
    if (actual != expected) {
        std::fprintf(stderr, "%08x encoded as %04x, expected %04x\n", bits, actual, expected);
        std::exit(EXIT_FAILURE);
    }
}

int main() {
    for (const unsigned sign : {0u, 0x8000u}) {
        for (unsigned magnitude = 0; magnitude <= 0x7fff; ++magnitude) {
            const unsigned upper = sign | magnitude;
            const uint32_t base = uint32_t(upper) << 16;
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
