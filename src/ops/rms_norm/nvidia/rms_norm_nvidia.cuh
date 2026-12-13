#pragma once

#include "wginfer.h"
#include <cstddef>

namespace wginfer::ops::nvidia {
void rms_norm(std::byte *out, const std::byte *in, const std::byte *weight,
              wginferDataType_t type, size_t M, size_t N, float eps,
              wginferStream_t stream = nullptr);

void fused_add_rms_norm(std::byte *out, std::byte *residual, const std::byte *addend,
                        const std::byte *weight, wginferDataType_t type,
                        size_t M, size_t N, float eps,
                        wginferStream_t stream = nullptr);
}
