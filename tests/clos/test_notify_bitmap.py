"""Check Notify's SIMT plan and prefix functions against serial CPU references."""

from pathlib import Path
import shutil
import subprocess

import pytest

from tests.utils.cpp import cpp_functions


def _run_cpp(tmp_path, harness):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("a C++17 compiler is required")
    src, exe = tmp_path / "notify.cpp", tmp_path / "notify"
    src.write_text(harness)
    subprocess.run([compiler, "-std=c++17", "-O2", str(src), "-o", str(exe)], check=True, timeout=60)
    try:
        subprocess.run([str(exe)], check=True, timeout=30)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 4551:
            pytest.skip("compiled, but Windows application control blocked execution (4551)")
        raise


def test_bitmap_plan_ordinals_and_tail(tmp_path):
    source = Path(__file__).resolve().parents[2] / "csrc/direct/kernels/notify/notify_dispatch_plan.h"
    functions = cpp_functions(
        source.read_text(), "PackDispatchBitmapVf", "PrefixDispatchBitmapVf", "ScatterDispatchBitmapVf",
        "MergeDispatchBitmapVf",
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
inline int __popc(unsigned x) { return __builtin_popcount(x); }
inline void asc_syncthreads() {}
constexpr uint32_t kPlanCountBytes = 4096;
constexpr uint32_t kPlanChunkTokens = 8;
constexpr uint32_t kBitmapRouteBytes = 32768;
"""
        + functions
        + r"""
template<uint32_t world>
void check() {
    constexpr uint32_t channels = 3, channel = 1;
    for (bool specialize : {false, true}) {
        constexpr uint32_t tile = world == 64 ? 256 : kBitmapRouteBytes / world / 8 * 8;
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
                std::vector<int32_t> plan(expected.size(), -7), counts(kPlanCountBytes / 4), out(length * world, -1);
                for (uint32_t start = 0; start < length; start += tile) {
                    const uint32_t rows = std::min(tile, length - start), chunks = (rows + 7) / 8;
                    std::vector<uint32_t> packed(chunks * world);
                    if constexpr (world != 96) {
                        if (specialize && rows == tile) {
                            for (threadIdx.x = 0; threadIdx.x < 128; ++threadIdx.x)
                                PackDispatchBitmapVf<world>(words.data() + start * world / 4, packed.data(),
                                                            world, rows, chunks);
                            // Earlier segments must publish lengths before later ones read them.
                            for (int lane = 0; lane < 512; ++lane) {
                                threadIdx.x = lane;
                                MergeDispatchBitmapVf<world,tile>(
                                    packed.data(), counts.data(), plan.data(),
                                    write_head ? out.data() + start * world : nullptr, channels,
                                    channel, stride, begin + start);
                            }
                            continue;
                        }
                    }
                    for (threadIdx.x = 0; threadIdx.x < 128; ++threadIdx.x)
                        PackDispatchBitmapVf<0>(words.data() + start * world / 4, packed.data(), world, rows, chunks);
                    for (threadIdx.x = 0; threadIdx.x < 128; ++threadIdx.x)
                        PrefixDispatchBitmapVf(packed.data(), counts.data(), world, chunks);
                    // Reverse scatter order to exercise independent prefix reservations.
                    for (int lane = 127; lane >= 0; --lane) {
                        threadIdx.x = lane;
                        ScatterDispatchBitmapVf(packed.data(), plan.data(), write_head ? out.data() + start * world : nullptr,
                                                world, channels, channel, stride, begin + start, chunks);
                    }
                }
                assert(std::equal(total.begin(), total.end(), counts.begin()) && plan == expected);
                if (write_head) assert(out == head);
            }
        }
    }
}
int main() {
    check<64>(); check<96>(); check<128>(); check<256>(); check<512>();
}
"""
    )
    _run_cpp(tmp_path, harness)


def test_segmented_prefix_and_expert_tails(tmp_path):
    source = Path(__file__).resolve().parents[2] / "csrc/direct/kernels/notify/notify_dispatch.cpp"
    functions = cpp_functions(source.read_text(), "PrefixNotifySegmentsVf", "ReduceNotifySegmentsVf")
    _run_cpp(tmp_path, r"""
#include <cassert>
#include <cstdint>
#include <vector>
#define __simt_vf__
#define __launch_bounds__(...)
#define __gm__
#define __ubuf__
struct { uint32_t x; } threadIdx;
void asc_threadfence() {}
// Replay the pure stages up to each join. Earlier writes are idempotent
// and target distinct scratch slots. Device tests cover real synchronization.
static int phase, join;
#define asc_syncthreads() do { if (++join > phase) return; } while (0)
""" + functions + r"""
int main() {
    for (unsigned n : {64, 96, 128, 256, 384, 512}) {
        std::vector<int> tile(n * 32), sums(n + 1, -1);
        std::vector<int> expected(n*n+1, -1), matrix(expected), published(expected);
        for (unsigned begin = 0; begin < n; begin += 32) {
            for (unsigned j = 0; j < 32; ++j) {
                int sum = 0;
                for (unsigned i = 0; i < n; ++i) {
                    const int value = j ? (i * 19 + j + begin) % 123 : 0;
                    tile[i*32+j] = value;
                    sum += value;
                    expected[i*n+begin+j] = sum;
                }
            }
            for (phase = 0; phase <= 1; ++phase)
                for (threadIdx.x = 0; threadIdx.x < n; ++threadIdx.x) {
                    join = 0;
                    PrefixNotifySegmentsVf(tile.data(), sums.data(), matrix.data(), published.data(), n, begin);
                }
        }
        assert(matrix == expected && published == expected && sums.back() == -1);
        for (unsigned cols = 1; cols <= 16; ++cols) {
            const unsigned stride = (cols + 7) / 8 * 8;
            std::vector<int> data(n*stride, -111), scratch(145, -1), out(cols+1, -1), oracle(cols+1);
            oracle.back() = -1;
            for (unsigned i = 0; i < n; ++i)
                for (unsigned j = 0; j < cols; ++j) {
                    data[i*stride+j] = (i*31 + j*17) % 65536;
                    oracle[j] += data[i*stride+j];
                }
            for (phase = 0; phase <= 2; ++phase)
                for (threadIdx.x = 0; threadIdx.x < 128; ++threadIdx.x) {
                    join = 0;
                    ReduceNotifySegmentsVf(data.data(), scratch.data(), out.data(), n, cols, stride);
                }
            assert(out == oracle && scratch.back() == -1);
        }
    }
}
""")
