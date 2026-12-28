#pragma once
#include <cstdint>

namespace scale_bench {
enum Path : uint32_t { Direct, Self, Helper, Sender };
enum Variant : uint32_t { Original, Scalar16, Pair32, Pair16, Flat, Quad, Shuffle, FlatScalar };
constexpr uint32_t kChannels = 32;
constexpr uint32_t kGuard = 32;  // words
constexpr uint32_t kCoreWords = 16;  // one 128-byte line per AIV

// Plain by-value launch ABI. Only the first fields come from the Python driver.
struct Input {
    uint32_t variant, path, cores, world, peers, workers;
    uint32_t tokens, cols, src_offset, token_stride, scale_stride;
    uint32_t plan_stride, slots, inner, warmup, iterations;
};
static_assert(sizeof(Input) == 16 * sizeof(uint32_t));

struct Tiling {
    Input c;
    uint32_t src_pitch, dst_pitch;
};
}  // namespace scale_bench

extern "C" void launch_gather(void* stream, scale_bench::Tiling tiling, uint8_t* src, uint8_t* dst,
                              uint8_t* plan, uint8_t* prefixes, uint8_t* ticks);
