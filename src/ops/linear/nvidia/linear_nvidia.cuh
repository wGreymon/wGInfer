#pragma once

#include "wginfer.h"

namespace wginfer::ops::nvidia {
void linear(std::byte *out, const std::byte *in, const std::byte *weight,
            const std::byte *bias, wginferDataType_t type, size_t M, size_t N,
            size_t K, int device_id, wginferStream_t stream);
}
