#pragma once

#include "wginfer.h"

#include <cstddef>
#include <cstdint>

namespace wginfer::ops::nvidia {

size_t argmax_workspace_bytes(size_t numel);

void argmax(int64_t *max_idx,
            std::byte *max_val,
            const std::byte *vals,
            wginferDataType_t type,
            size_t numel,
            wginferStream_t stream = nullptr,
            std::byte *workspace = nullptr);

} // namespace wginfer::ops::nvidia
