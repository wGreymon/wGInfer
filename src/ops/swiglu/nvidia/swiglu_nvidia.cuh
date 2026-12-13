#pragma once
#include "wginfer.h"
#include <cstddef>

namespace wginfer::ops::nvidia {
void swiglu(std::byte *out, const std::byte *gate, const std::byte *up,
            wginferDataType_t type, size_t numel, wginferStream_t stream = nullptr);

void swiglu_packed(std::byte *out, const std::byte *gate_up,
                   wginferDataType_t type, size_t rows, size_t di,
                   wginferStream_t stream = nullptr);
}
