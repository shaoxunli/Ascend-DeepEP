#pragma once

#include "case.h"
#include "kernel_operator.h"
#include "simt_api/common_functions.h"
#include "simt_api/device_functions.h"
#include "simt_api/device_warp_functions.h"
#include "simt_api/vector_functions.h"
#include "kernels/dispatch/dispatch_scale_pack.h"

namespace scale_bench {
constexpr uint32_t kThreads = ascend_deepep::kDispatchScalePackThreads;

// The host checks both pointers, pitches, row strides and widths before selecting a vector VF.
template <int V>
__simt_callee__ inline void Rows(const __gm__ uint32_t* src, __gm__ uint32_t* dst,
    const __gm__ int32_t* ids, uint32_t count, uint32_t tokens, uint32_t cols,
    uint64_t token_stride, uint64_t scale_stride)
{
    if constexpr (V == Flat || V == FlatScalar) {
        const uint32_t units = V == Flat ? cols / 2 : cols;
        for (uint32_t i = threadIdx.x; i < count * units; i += kThreads) {
            const uint32_t row = i / units;
            const uint32_t token = uint32_t(ids[row]);
            if (token >= tokens) {
                __asc_simt_vf::__trap();
                return;
            }
            const uint32_t col = i % units;
            if constexpr (V == FlatScalar)
                dst[i] = src[uint64_t(token) * token_stride + uint64_t(col) * scale_stride];
            else
                reinterpret_cast<__gm__ uint2*>(dst)[i] =
                    reinterpret_cast<const __gm__ uint2*>(src)[token * (token_stride / 2) + col];
        }
    } else {
        constexpr uint32_t words = V == Scalar16 ? 1U : V == Quad ? 4U : 2U;
        const uint32_t lanes = V == Pair32 ? 32U : V == Quad && cols <= 32 ? 8U : 16U;
        const uint32_t lane = threadIdx.x % lanes;
        for (uint32_t row = threadIdx.x / lanes; row < count; row += kThreads / lanes) {
            uint32_t token;
            if constexpr (V == Shuffle) {
                // Lane 0 of each active half-warp is always present, including the last odd row.
                const uint32_t leader = lane == 0 ? uint32_t(ids[row]) : 0U;
                token = asc_shfl(leader, 0, 16);
            } else {
                token = uint32_t(ids[row]);
            }
            if (token >= tokens) {
                __asc_simt_vf::__trap();
                return;
            }
            const auto* input = src + uint64_t(token) * token_stride;
            auto* output = dst + uint64_t(row) * cols;
            for (uint32_t i = lane; i < cols / words; i += lanes) {
                if constexpr (V == Scalar16)
                    output[i] = input[uint64_t(i) * scale_stride];
                else if constexpr (V == Quad)
                    reinterpret_cast<__gm__ uint4*>(output)[i] = reinterpret_cast<const __gm__ uint4*>(input)[i];
                else
                    reinterpret_cast<__gm__ uint2*>(output)[i] = reinterpret_cast<const __gm__ uint2*>(input)[i];
            }
        }
    }
}

template <int V>
__simt_vf__ __launch_bounds__(kThreads) inline void CopyVf(const __gm__ uint32_t* src, __gm__ uint32_t* dst,
    const __gm__ int32_t* plan, uint32_t count, uint32_t tokens, uint32_t cols,
    uint64_t token_stride, uint64_t scale_stride)
{
    Rows<V>(src, dst, plan, count, tokens, cols, token_stride, scale_stride);
    asc_threadfence();
}

// Preserve the production VF boundaries and prefix traversal. Only the row gather varies.
template <int V>
__simt_callee__ inline void Channel(const __gm__ uint32_t* src, __gm__ uint32_t* dst,
    const __gm__ int32_t* plan, uint32_t peer, uint32_t task, uint32_t stride, uint32_t tokens,
    uint32_t cols, uint64_t ts, uint64_t cs, uint32_t begin, uint32_t end)
{
    if (end < begin || end > tokens) {
        __asc_simt_vf::__trap();
        return;
    }
    if (begin != end)
        Rows<V>(src, dst + (uint64_t(peer) * tokens + begin) * cols, plan + uint64_t(task) * stride,
                end - begin, tokens, cols, ts, cs);
}

template <int V>
__simt_vf__ __launch_bounds__(kThreads) inline void HelperVf(const __gm__ uint32_t* src, __gm__ uint32_t* dst,
    const __gm__ int32_t* plan, const __gm__ int32_t* prefix, uint32_t rank, uint32_t channels,
    uint32_t stride, uint32_t tokens, uint32_t cols, uint64_t ts, uint64_t cs,
    uint32_t first, uint32_t limit, uint32_t step)
{
    for (uint32_t task = first; task < limit; task += step) {
        const uint32_t peer = task / channels;
        if (peer == rank) continue;
        Channel<V>(src, dst, plan, peer, task, stride, tokens, cols, ts, cs,
                   task % channels ? prefix[task - 1] : 0, prefix[task]);
    }
    asc_threadfence();
}

template <int V>
__simt_vf__ __launch_bounds__(kThreads) inline void SenderVf(const __gm__ uint32_t* src, __gm__ uint32_t* dst,
    const __gm__ int32_t* plan, const __ubuf__ int32_t* prefix, const __ubuf__ uint32_t* batch, uint32_t count,
    uint32_t rank, uint32_t channels, uint32_t stride, uint32_t tokens, uint32_t cols,
    uint64_t ts, uint64_t cs, uint32_t first, uint32_t limit)
{
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t peer = batch[2 * i], offset = batch[2 * i + 1];
        uint32_t prev = first ? prefix[offset + first - 1] : 0;
        for (uint32_t ch = first; ch < limit; ++ch) {
            const uint32_t last = prefix[offset + ch];
            Channel<V>(src, dst, plan, peer, peer * channels + ch, stride, tokens, cols, ts, cs, prev, last);
            prev = last;
        }
    }
    asc_threadfence();
}
}  // namespace scale_bench
