#include "utils/types.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

using wginfer::fp16_t;
using wginfer::utils::cast;

static float finiteMagnitude(unsigned bits) {
    const int exponent = bits >> 10;
    const int fraction = bits & 0x3ff;
    return exponent == 0 ? std::ldexp(float(fraction), -24)
                         : std::ldexp(float(1024 + fraction), exponent - 25);
}

static void checkEncoding(float value, unsigned expected) {
    const unsigned actual = cast<fp16_t>(value)._v;
    if (actual != expected) {
        std::fprintf(stderr, "%a encoded as %04x, expected %04x\n", value, actual, expected);
        std::exit(EXIT_FAILURE);
    }
}

int main() {
    const float infinity = std::numeric_limits<float>::infinity();
    for (const unsigned sign : {0u, 0x8000u}) {
        const float direction = sign ? -1.0f : 1.0f;
        for (unsigned bits = 0; bits < 0x7c00; ++bits) {
            const float lower = finiteMagnitude(bits);
            const float upper = finiteMagnitude(bits + 1); // 65536 for the overflow midpoint
            const float midpoint = (lower + upper) * 0.5f;
            const float decoded = cast<float>(fp16_t{static_cast<uint16_t>(bits | sign)});
            if (decoded != direction * lower || std::signbit(decoded) != bool(sign)) {
                std::fprintf(stderr, "Incorrect FP16 decode for %04x\n", bits | sign);
                return EXIT_FAILURE;
            }
            checkEncoding(decoded, bits | sign);
            checkEncoding(direction * std::nextafter(midpoint, lower), bits | sign);
            checkEncoding(direction * midpoint, (bits + (bits & 1)) | sign);
            checkEncoding(direction * std::nextafter(midpoint, upper), (bits + 1) | sign);
        }
        checkEncoding(direction * std::numeric_limits<float>::denorm_min(), sign);
        checkEncoding(direction * std::numeric_limits<float>::max(), 0x7c00 | sign);
        checkEncoding(direction * infinity, 0x7c00 | sign);
        for (unsigned bits = 0x7c00; bits <= 0x7fff; ++bits) {
            const float decoded = cast<float>(fp16_t{static_cast<uint16_t>(bits | sign)});
            if ((bits == 0x7c00 ? !std::isinf(decoded) : !std::isnan(decoded)) ||
                std::signbit(decoded) != bool(sign)) {
                std::fprintf(stderr, "Incorrect non-finite FP16 decode for %04x\n", bits | sign);
                return EXIT_FAILURE;
            }
            checkEncoding(decoded, (bits == 0x7c00 ? 0x7c00u : 0x7e00u) | sign);
        }
    }
}
