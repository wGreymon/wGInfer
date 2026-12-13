#pragma once

#include "wginfer.h"

#include <cstring>
#include <iostream>
#include <stdexcept>

namespace wginfer {
struct CustomFloat16 {
    uint16_t _v;
};
typedef struct CustomFloat16 fp16_t;

struct CustomBFloat16 {
    uint16_t _v;
};
typedef struct CustomBFloat16 bf16_t;

namespace utils {
inline size_t dsize(wginferDataType_t dtype) {
    switch (dtype) {
    case WGINFER_DTYPE_BYTE:
        return sizeof(char);
    case WGINFER_DTYPE_BOOL:
        return sizeof(char);
    case WGINFER_DTYPE_I8:
        return sizeof(int8_t);
    case WGINFER_DTYPE_I16:
        return sizeof(int16_t);
    case WGINFER_DTYPE_I32:
        return sizeof(int32_t);
    case WGINFER_DTYPE_I64:
        return sizeof(int64_t);
    case WGINFER_DTYPE_U8:
        return sizeof(uint8_t);
    case WGINFER_DTYPE_U16:
        return sizeof(uint16_t);
    case WGINFER_DTYPE_U32:
        return sizeof(uint32_t);
    case WGINFER_DTYPE_U64:
        return sizeof(uint64_t);
    case WGINFER_DTYPE_F8:
        return 1; // usually 8-bit float (custom)
    case WGINFER_DTYPE_F16:
        return 2; // 16-bit float
    case WGINFER_DTYPE_BF16:
        return 2; // bfloat16
    case WGINFER_DTYPE_F32:
        return sizeof(float);
    case WGINFER_DTYPE_F64:
        return sizeof(double);
    case WGINFER_DTYPE_INVALID:
    default:
        throw std::invalid_argument("Unsupported or invalid data type.");
    }
}

inline const char *dtype_to_str(wginferDataType_t dtype) {
    switch (dtype) {
    case WGINFER_DTYPE_BYTE:
        return "byte";
    case WGINFER_DTYPE_BOOL:
        return "bool";
    case WGINFER_DTYPE_I8:
        return "int8";
    case WGINFER_DTYPE_I16:
        return "int16";
    case WGINFER_DTYPE_I32:
        return "int32";
    case WGINFER_DTYPE_I64:
        return "int64";
    case WGINFER_DTYPE_U8:
        return "uint8";
    case WGINFER_DTYPE_U16:
        return "uint16";
    case WGINFER_DTYPE_U32:
        return "uint32";
    case WGINFER_DTYPE_U64:
        return "uint64";
    case WGINFER_DTYPE_F8:
        return "float8";
    case WGINFER_DTYPE_F16:
        return "float16";
    case WGINFER_DTYPE_BF16:
        return "bfloat16";
    case WGINFER_DTYPE_F32:
        return "float32";
    case WGINFER_DTYPE_F64:
        return "float64";
    case WGINFER_DTYPE_INVALID:
    default:
        throw std::invalid_argument("Unsupported or invalid data type.");
    }
}

float _f16_to_f32(fp16_t val);
fp16_t _f32_to_f16(float val);

float _bf16_to_f32(bf16_t val);
bf16_t _f32_to_bf16(float val);

inline float bf16_to_f32(bf16_t val) {
    const uint32_t bits = static_cast<uint32_t>(val._v) << 16;
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

inline bf16_t f32_to_bf16(float val) {
    uint32_t bits;
    std::memcpy(&bits, &val, sizeof(bits));
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        // Set the quiet bit even when the payload is entirely in the discarded half.
        bits |= 0x00400000u;
    } else {
        // At a midpoint, increment only if the retained low bit is odd.
        bits += 0x7fffu + ((bits >> 16) & 1u);
    }
    return bf16_t{static_cast<uint16_t>(bits >> 16)};
}

template <typename TypeTo, typename TypeFrom>
TypeTo cast(TypeFrom val) {
    if constexpr (std::is_same<TypeTo, TypeFrom>::value) {
        return val;
    } else if constexpr (std::is_same<TypeTo, fp16_t>::value && std::is_same<TypeFrom, float>::value) {
        return _f32_to_f16(val);
    } else if constexpr (std::is_same<TypeTo, fp16_t>::value && !std::is_same<TypeFrom, float>::value) {
        return _f32_to_f16(static_cast<float>(val));
    } else if constexpr (std::is_same<TypeFrom, fp16_t>::value && std::is_same<TypeTo, float>::value) {
        return _f16_to_f32(val);
    } else if constexpr (std::is_same<TypeFrom, fp16_t>::value && !std::is_same<TypeTo, float>::value) {
        return static_cast<TypeTo>(_f16_to_f32(val));
    } else if constexpr (std::is_same<TypeTo, bf16_t>::value) {
        return f32_to_bf16(static_cast<float>(val));
    } else if constexpr (std::is_same<TypeFrom, bf16_t>::value) {
        return static_cast<TypeTo>(bf16_to_f32(val));
    } else {
        return static_cast<TypeTo>(val);
    }
}

} // namespace utils
} // namespace wginfer
