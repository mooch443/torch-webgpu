#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>

namespace torch_webgpu::ops
{
    struct FallbackStats
    {
        uint64_t calls = 0;
        uint64_t uploaded = 0;
        uint64_t downloaded = 0;
        double milliseconds = 0;
    };

    std::unordered_map<std::string, FallbackStats> fallback_stats();
}
