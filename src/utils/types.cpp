#include "types.hpp"

#include <cstring>

namespace wginfer::utils {
float _f16_to_f32(fp16_t val) {
    uint16_t h = val._v;
    uint32_t sign = (h & 0x8000) << 16;
    int32_t exponent = (h >> 10) & 0x1F;
    uint32_t mantissa = h & 0x3FF;

    uint32_t f32;
    if (exponent == 31) {
        if (mantissa != 0) {
            f32 = sign | 0x7F800000 | (mantissa << 13);
        } else {
            f32 = sign | 0x7F800000;
        }
    } else if (exponent == 0) {
        if (mantissa == 0) {
            f32 = sign;
        } else {
            exponent = -14;
            while ((mantissa & 0x400) == 0) {
                mantissa <<= 1;
                exponent--;
            }
            mantissa &= 0x3FF;
            f32 = sign | ((exponent + 127) << 23) | (mantissa << 13);
        }
    } else {
        f32 = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
    }

    float result;
    memcpy(&result, &f32, sizeof(result));
    return result;
}

fp16_t _f32_to_f16(float val) {
    uint32_t bits;
    std::memcpy(&bits, &val, sizeof(bits));
    const uint16_t sign = (bits >> 16) & 0x8000;
    const int exponent = static_cast<int>((bits >> 23) & 0xff) - 127;
    const uint32_t fraction = bits & 0x7fffff;

    if (exponent > 15) {
        const bool is_nan = exponent == 128 && fraction != 0;
        return fp16_t{static_cast<uint16_t>(sign | (is_nan ? 0x7e00 : 0x7c00))};
    }
    if (exponent < -25) {
        return fp16_t{sign};
    }

    // For subnormals, shift the implicit leading one into the fraction before rounding.
    uint32_t significand = fraction;
    unsigned shift = 13;
    uint32_t encoded_exponent = 0;
    if (exponent < -14) {
        significand |= 1u << 23;
        shift += -14 - exponent;
    } else {
        encoded_exponent = static_cast<uint32_t>(exponent + 15) << 10;
    }
    // Half an ULP minus one rounds up above the midpoint. At a tie the low bit picks even.
    const uint32_t bias = ((1u << (shift - 1)) - 1) + ((significand >> shift) & 1);
    const uint32_t rounded = (significand + bias) >> shift;
    return fp16_t{static_cast<uint16_t>(sign | (encoded_exponent + rounded))};
}

float _bf16_to_f32(bf16_t val) {
    uint32_t bits32 = static_cast<uint32_t>(val._v) << 16;

    float out;
    std::memcpy(&out, &bits32, sizeof(out));
    return out;
}

bf16_t _f32_to_bf16(float val) {
    uint32_t bits32;
    std::memcpy(&bits32, &val, sizeof(bits32));

    if ((bits32 & 0x7fffffff) > 0x7f800000) {
        // Keep the sign and available payload bits, including when the payload was all low bits.
        return bf16_t{static_cast<uint16_t>((bits32 >> 16) | 0x40)};
    }
    const uint32_t rounding_bias = 0x00007FFF + // 0111 1111 1111 1111
                                   ((bits32 >> 16) & 1);

    uint16_t bf16_bits = static_cast<uint16_t>((bits32 + rounding_bias) >> 16);

    return bf16_t{bf16_bits};
}
} // namespace wginfer::utils
