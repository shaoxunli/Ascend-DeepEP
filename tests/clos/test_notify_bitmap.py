"""Run the device bitmap VFs as sequential lanes against an independent token scan."""

from pathlib import Path
import shutil
import subprocess

import pytest

from tests.utils.cpp import cpp_functions


def test_bitmap_plan_ordinals_and_tail(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("a C++17 compiler is required")
    source = Path(__file__).resolve().parents[2] / "csrc/direct/kernels/notify/notify_dispatch_plan.h"
    functions = cpp_functions(
        source.read_text(), "PackDispatchBitmapVf", "PrefixDispatchBitmapVf", "ScatterDispatchBitmapVf"
    )
    harness = (
        r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <vector>
#define __simt_vf__
#define __launch_bounds__(...)
#define __gm__
#define __ubuf__
struct { uint32_t x; } threadIdx;
inline void asc_threadfence() {}
inline int __ffs(int x) { return __builtin_ffs(x); }
constexpr uint32_t kPlanChunkTokens = 8;
"""
        + functions
        + r"""
int main() {
    constexpr uint32_t channels = 3, channel = 1;
    for (uint32_t world : {64U, 96U, 128U, 256U, 512U}) {
        const uint32_t tile = 32768 / world / 8 * 8;
        for (uint32_t length : {8U, 9U, tile - 1, tile, tile + 1, tile * 2 + 7}) {
            const uint32_t stride = (length + 7) / 8 * 8, begin = length * channel;
            std::vector<uint32_t> words(length * world / 4);
            auto* routes = reinterpret_cast<uint8_t*>(words.data());
            // Empty and dense peers, sparse hits, and all byte representations of true.
            for (uint32_t i = 0; i < length * world; ++i) {
                const uint32_t p = i % world, t = i / world;
                routes[i] = p == 0 ? 0 : p == 1 ? 255 : ((t + p) % 5 == 0 ? (t * 71 + p) % 256 : 0);
            }
            std::vector<int32_t> expected(world * channels * stride, -7), head(length * world, -1), total(world);
            for (uint32_t t = 0; t < length; ++t)
                for (uint32_t p = 0; p < world; ++p)
                    if (routes[t * world + p]) {
                        head[t * world + p] = total[p];
                        expected[(p * channels + channel) * stride + total[p]++] = begin + t;
                    }
            for (bool write_head : {true, false}) {
                std::vector<int32_t> plan(expected.size(), -7), counts(world), out(length * world, -1);
                for (uint32_t start = 0; start < length; start += tile) {
                    const uint32_t rows = std::min(tile, length - start), chunks = (rows + 7) / 8;
                    std::vector<uint32_t> packed(chunks * world);
                    for (threadIdx.x = 0; threadIdx.x < 128; ++threadIdx.x)
                        PackDispatchBitmapVf(words.data() + start * world / 4, packed.data(), world, rows, chunks);
                    for (threadIdx.x = 0; threadIdx.x < 128; ++threadIdx.x)
                        PrefixDispatchBitmapVf(packed.data(), counts.data(), world, chunks);
                    // Reverse scatter order to exercise independent prefix reservations.
                    for (int lane = 127; lane >= 0; --lane) {
                        threadIdx.x = lane;
                        ScatterDispatchBitmapVf(packed.data(), plan.data(), write_head ? out.data() + start * world : nullptr,
                                                world, channels, channel, stride, begin + start, chunks);
                    }
                }
                assert(counts == total && plan == expected);
                if (write_head) assert(out == head);
            }
        }
    }
}
"""
    )
    src, exe = tmp_path / "bitmap.cpp", tmp_path / "bitmap"
    src.write_text(harness)
    subprocess.run([compiler, "-std=c++17", "-O2", str(src), "-o", str(exe)], check=True, timeout=60)
    try:
        subprocess.run([str(exe)], check=True, timeout=30)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 4551:
            pytest.skip("compiled, but Windows application control blocked execution (4551)")
        raise
