#pragma once

#include "common/platform.h"
#include "common/types.h"
#include "simt_api/device_functions.h"
#include "simt_api/device_sync_functions.h"

namespace ascend_deepep {
constexpr uint32_t kPlanCountBytes = 4096;
constexpr uint32_t kPlanRouteBytes = 65536;
constexpr uint32_t kPlanChunkTokens = 8;
constexpr uint32_t kPlanChunksOffset = kPlanCountBytes + kPlanRouteBytes;
constexpr uint32_t kPlanMaxChunks = kPlanRouteBytes / kPlanChunkTokens + kPlanCountBytes / sizeof(int32_t);
static_assert(kPlanChunksOffset + kPlanMaxChunks * sizeof(int32_t) <= platform::kKernelUbBytes);

// Bitmap path overlays the same UB arena: 4 KiB counts, 32 KiB routes,
// 16 KiB packed chunks and 128 KiB of contiguous int32 send_head rows.
constexpr uint32_t kBitmapRouteBytes = 32U * 1024U;
constexpr uint32_t kBitmapChunksOffset = kPlanCountBytes + kBitmapRouteBytes;
constexpr uint32_t kBitmapHeadOffset = kBitmapChunksOffset + kBitmapRouteBytes / kPlanChunkTokens * sizeof(uint32_t);
static_assert(kPlanChunkTokens == 8);
static_assert(kBitmapHeadOffset + kBitmapRouteBytes * sizeof(int32_t) <= platform::kKernelUbBytes);

#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
// Small independent token chunks expose parallelism even for EP2/4/8. Three
// ordered VFs preserve the original stable token order without atomic append.
__simt_vf__ __launch_bounds__(128) inline void CountDispatchChunksVf(
    const __ubuf__ uint8_t* routes, __ubuf__ int32_t* chunks, uint32_t world, uint32_t tokens, uint32_t per_peer)
{
    // Adjacent lanes read adjacent destinations in a token row. Preserve
    // the peer-major chunk storage used by the stable per-peer prefix.
    for (uint32_t task = threadIdx.x; task < world * per_peer; task += 128) {
        const uint32_t peer = task % world;
        const uint32_t chunk = task / world;
        const uint32_t begin = chunk * kPlanChunkTokens;
        int32_t count = 0;
        for (uint32_t t = begin; t < tokens && t < begin + kPlanChunkTokens; ++t)
            count += routes[t * world + peer] != 0;
        chunks[peer * per_peer + chunk] = count;
    }
}

__simt_vf__ __launch_bounds__(128) inline void PrefixDispatchChunksVf(
    __ubuf__ int32_t* chunks, __ubuf__ int32_t* counts, uint32_t world, uint32_t per_peer)
{
    for (uint32_t peer = threadIdx.x; peer < world; peer += 128) {
        int32_t count = counts[peer];
        for (uint32_t c = 0; c < per_peer; ++c) {
            const uint32_t i = peer * per_peer + c;
            const int32_t n = chunks[i];
            chunks[i] = count;
            count += n;
        }
        counts[peer] = count;
    }
}

__simt_vf__ __launch_bounds__(128) inline void ScatterDispatchPlanVf(
    const __ubuf__ uint8_t* routes, const __ubuf__ int32_t* chunks, __gm__ int32_t* plan, __gm__ int32_t* head,
    uint32_t world, uint32_t channels, uint32_t channel, uint32_t stride, uint32_t begin, uint32_t tokens,
    uint32_t per_peer)
{
    for (uint32_t task = threadIdx.x; task < world * per_peer; task += 128) {
        const uint32_t peer = task % world;
        const uint32_t chunk = task / world;
        const uint32_t first = chunk * kPlanChunkTokens;
        int32_t count = chunks[peer * per_peer + chunk];
        const uint64_t base = (uint64_t(peer) * channels + channel) * stride;
        for (uint32_t t = first; t < tokens && t < first + kPlanChunkTokens; ++t) {
            const uint64_t index = uint64_t(begin + t) * world + peer;
            if (routes[t * world + peer]) {
                if (head != nullptr)
                    head[index] = count;
                plan[base + count++] = static_cast<int32_t>(begin + t);
            } else if (head != nullptr) {
                head[index] = -1;
            }
        }
    }
    asc_threadfence();
}

// One thread packs eight consecutive rows for four adjacent peers. Preserve
// the byte != 0 contract even for masks whose true byte is not exactly one.
template <uint32_t FullWorld>
__simt_vf__ __launch_bounds__(128) inline void PackDispatchBitmapVf(
    const __ubuf__ uint32_t* routes, __ubuf__ uint32_t* chunks, uint32_t ranks, uint32_t tokens, uint32_t num_chunks)
{
    const uint32_t world = FullWorld ? FullWorld : ranks;
    const uint32_t groups = world / 4U;
    for (uint32_t task = threadIdx.x; task < num_chunks * groups; task += 128) {
        const uint32_t first = (task / groups) * kPlanChunkTokens;
        const uint32_t group = task % groups;
        uint32_t bits = 0, counts = 0;
#pragma unroll
        for (uint32_t j = 0; j < kPlanChunkTokens; ++j) {
            const uint32_t x = (FullWorld || first + j < tokens) ? routes[(first + j) * groups + group] : 0;
            // Set each byte's high bit iff nonzero. Neither addition carries across bytes.
            const uint32_t high = ((x & 0x7f7f7f7fU) + 0x7f7f7f7fU) | x;
            const uint32_t hits = (high >> 7) & 0x01010101U;
            bits |= hits << j;
            if constexpr (!FullWorld) counts += hits;
        }
#pragma unroll
        for (uint32_t p = 0; p < 4; ++p) {
            const uint32_t shift = p * 8;
            chunks[task * 4 + p] = ((counts >> shift) & 255U) << 8 | ((bits >> shift) & 255U);
        }
    }
}

// Split long columns into ordered 32/64-row segments. All 512 lanes work
// even at EP64, where a single hot peer can receive the whole 256-row tile.
template <uint32_t World, uint32_t Rows>
__simt_vf__ __launch_bounds__(512) inline void MergeDispatchBitmapVf(
    const __ubuf__ uint32_t* chunks, __ubuf__ int32_t* counts, __gm__ int32_t* plan, __ubuf__ int32_t* head,
    uint32_t channels, uint32_t channel, uint32_t stride, uint32_t begin)
{
    constexpr uint32_t parts = 512 / World;
    constexpr uint32_t rows = Rows / parts;
    static_assert(parts * World == 512 && (rows == 32 || rows == 64));
    static_assert(Rows * World <= kBitmapRouteBytes && (World + 512) * sizeof(int32_t) <= kPlanCountBytes);
    const uint32_t peer = threadIdx.x % World, part = threadIdx.x / World;
    const uint32_t first = part * rows;
    const uint64_t base = (uint64_t(peer) * channels + channel) * stride;
    uint32_t words[rows / 32] = {};
#pragma unroll
    for (uint32_t j = 0; j < rows / kPlanChunkTokens; ++j)
        words[j / 4] |= chunks[(first / kPlanChunkTokens + j) * World + peer] << ((j % 4) * 8);
    uint32_t offset = part == 0 ? counts[peer] : 0;
    if constexpr (parts > 1) {
        auto* lengths = counts + World;
        uint32_t length = offset + __popc(words[0]);
        if constexpr (rows == 64) length += __popc(words[1]);
        lengths[threadIdx.x] = static_cast<int32_t>(length);
        asc_syncthreads();
#pragma unroll
        for (uint32_t i = 0; i < parts - 1; ++i)
            if (i < part) offset += lengths[i * World + peer];
    }
#pragma unroll
    for (uint32_t i = 0; i < rows / 32; ++i) {
        uint32_t bits = words[i];
        while (bits) {
            const uint32_t t = first + i * 32 + __ffs(static_cast<int>(bits)) - 1U;
            bits &= bits - 1U;
            if (head != nullptr) head[t * World + peer] = static_cast<int32_t>(offset);
            plan[base + offset++] = static_cast<int32_t>(begin + t);
        }
    }
    if (part == parts - 1) counts[peer] = static_cast<int32_t>(offset);
    asc_threadfence();
}

template <uint32_t World>
__aicore__ inline void DispatchFullBitmapTile(
    const __ubuf__ uint32_t* routes, __ubuf__ uint32_t* chunks, __ubuf__ int32_t* counts, __gm__ int32_t* plan,
    __ubuf__ int32_t* head, uint32_t channels, uint32_t channel, uint32_t stride, uint32_t begin)
{
    constexpr uint32_t rows = World == 64 ? 256 : kBitmapRouteBytes / World;
    asc_vf_call<PackDispatchBitmapVf<World>>(dim3(128), routes, chunks, World, rows, rows / kPlanChunkTokens);
    AscendC::PipeBarrier<PIPE_V>();
    asc_vf_call<MergeDispatchBitmapVf<World, rows>>(
        dim3(512), chunks, counts, plan, head, channels, channel, stride, begin);
}

__simt_vf__ __launch_bounds__(128) inline void PrefixDispatchBitmapVf(
    __ubuf__ uint32_t* chunks, __ubuf__ int32_t* counts, uint32_t world, uint32_t num_chunks)
{
    for (uint32_t peer = threadIdx.x; peer < world; peer += 128) {
        // Carry counts across tiles. Keep the low eight membership bits intact.
        uint32_t offset = counts[peer];
        for (uint32_t c = 0; c < num_chunks; ++c) {
            const uint32_t i = c * world + peer;
            const uint32_t packed = chunks[i];
            chunks[i] = (offset << 8) | (packed & 255U);
            offset += packed >> 8;
        }
        counts[peer] = static_cast<int32_t>(offset);
    }
}

__simt_vf__ __launch_bounds__(128) inline void ScatterDispatchBitmapVf(
    const __ubuf__ uint32_t* chunks, __gm__ int32_t* plan, __ubuf__ int32_t* head, uint32_t world,
    uint32_t channels, uint32_t channel, uint32_t stride, uint32_t begin, uint32_t num_chunks)
{
    for (uint32_t task = threadIdx.x; task < num_chunks * world; task += 128) {
        const uint32_t packed = chunks[task];
        uint32_t bits = packed & 255U;
        if (!bits) continue;
        const uint32_t peer = task % world;
        const uint32_t first = (task / world) * kPlanChunkTokens;
        const uint64_t base = (uint64_t(peer) * channels + channel) * stride;
        uint32_t offset = packed >> 8;
        // Disjoint prefix ranges and lowest-bit-first enumeration preserve token order.
        while (bits) {
            const uint32_t t = first + __ffs(static_cast<int>(bits)) - 1U;
            bits &= bits - 1U;
            if (head != nullptr) head[t * world + peer] = static_cast<int32_t>(offset);
            plan[base + offset++] = static_cast<int32_t>(begin + t);
        }
    }
    asc_threadfence();
}

template <class Resource>
__aicore__ inline void BuildBitmapDispatchPlan(
    Resource& resource, GM_ADDR routes, GM_ADDR plan, GM_ADDR head, const DispatchTilingData& td, uint32_t channel,
    uint32_t begin, uint32_t end, uint32_t stride)
{
    const uint32_t world = td.world_size;
    // Rounding down to a whole chunk keeps even the padded final chunk in bounds.
    // Cap EP64 at one 256-token tile for a typical 8192-token, 32-channel launch.
    const uint32_t tile_tokens = world == 64 ? 256 : kBitmapRouteBytes / world / kPlanChunkTokens * kPlanChunkTokens;
    auto counts = resource.template GetBufferByByte<int32_t>(0);
    auto tile = resource.template GetBufferByByte<uint8_t>(kPlanCountBytes);
    auto chunks = resource.template GetBufferByByte<uint32_t>(kBitmapChunksOffset);
    auto local_head = resource.template GetBufferByByte<int32_t>(kBitmapHeadOffset);
    auto* packed = reinterpret_cast<__ubuf__ uint32_t*>(chunks.GetPhyAddr());
    auto* ordinals = head != nullptr ? reinterpret_cast<__ubuf__ int32_t*>(local_head.GetPhyAddr()) : nullptr;
    AscendC::GlobalTensor<uint8_t> input;
    AscendC::GlobalTensor<int32_t> output;
    input.SetGlobalBuffer(routes);
    if (head != nullptr) output.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(head));
    AscendC::Duplicate(counts, int32_t(0), td.rank_stride);
    AscendC::PipeBarrier<PIPE_V>();
    for (uint32_t start = begin; start < end; start += tile_tokens) {
        const uint32_t size = end - start < tile_tokens ? end - start : tile_tokens;
        const uint32_t elems = size * world;
        const uint32_t num_chunks = (size + kPlanChunkTokens - 1) / kPlanChunkTokens;
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::DataCopy(tile, input[uint64_t(start) * world], elems);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        if (head != nullptr) {
            if (start != begin) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            constexpr uint32_t kFillElems = 8192;
            for (uint32_t i = 0; i < elems; i += kFillElems) {
                const uint32_t n = elems - i < kFillElems ? elems - i : kFillElems;
                AscendC::Duplicate(local_head[i], int32_t(-1), static_cast<int32_t>(n));
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        auto* mask = reinterpret_cast<const __ubuf__ uint32_t*>(tile.GetPhyAddr());
        auto* totals = reinterpret_cast<__ubuf__ int32_t*>(counts.GetPhyAddr());
        auto* list = reinterpret_cast<__gm__ int32_t*>(plan);
        // Segmented tiles reuse the space immediately after the live counts.
        switch (size == tile_tokens && td.rank_stride == world ? world : 0) {
            case 64:
                DispatchFullBitmapTile<64>(mask, packed, totals, list, ordinals, td.num_channels, channel, stride, start);
                break;
            case 128:
                DispatchFullBitmapTile<128>(mask, packed, totals, list, ordinals, td.num_channels, channel, stride, start);
                break;
            case 256:
                DispatchFullBitmapTile<256>(mask, packed, totals, list, ordinals, td.num_channels, channel, stride, start);
                break;
            case 512:
                DispatchFullBitmapTile<512>(mask, packed, totals, list, ordinals, td.num_channels, channel, stride, start);
                break;
            default:
                asc_vf_call<PackDispatchBitmapVf<0>>(dim3(128), mask, packed, world, size, num_chunks);
                AscendC::PipeBarrier<PIPE_V>();
                asc_vf_call<PrefixDispatchBitmapVf>(dim3(128), packed, totals, world, num_chunks);
                AscendC::PipeBarrier<PIPE_V>();
                asc_vf_call<ScatterDispatchBitmapVf>(
                    dim3(128), packed, list, ordinals, world, td.num_channels, channel, stride, start, num_chunks);
                break;
        }
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        if (head != nullptr) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::DataCopy(output[uint64_t(start) * world], local_head, elems);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        }
    }
    if (head != nullptr && begin < end) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
}

// One thread owns one complete destination row, including its padded tail.
// The input is the batched [channel, rank_stride] UB tile; publish directly
// instead of storing it to GM and reading every element back through scalar.
__simt_vf__ __launch_bounds__(128) inline void PrefixAndPublishChannelsVf(const __ubuf__ int32_t* values,
                                                                          __gm__ int32_t* channels_out,
                                                                          __gm__ int32_t* published, uint32_t world,
                                                                          uint32_t rank_stride, uint32_t channels,
                                                                          uint32_t channel_stride)
{
    for (uint32_t rank = threadIdx.x; rank < world; rank += 128) {
        int32_t sum = 0;
        for (uint32_t channel = 0; channel < channels; ++channel) {
            sum += values[channel * rank_stride + rank];
            channels_out[uint64_t(rank) * channels + channel] = sum;
            published[uint64_t(rank) * channel_stride + channel] = sum;
        }
        for (uint32_t channel = channels; channel < channel_stride; ++channel)
            published[uint64_t(rank) * channel_stride + channel] = 0;
    }
    asc_threadfence();
}

// On return counts at UB offset 0 are ready for the existing notify count
// publication. This phase overlays UB that notify later uses for prefixes.
template <class Resource>
__aicore__ inline void BuildDispatchPlan(
    Resource& resource, GM_ADDR routes, GM_ADDR plan, GM_ADDR head, const DispatchTilingData& td, uint32_t channel)
{
    const uint32_t length = (td.num_tokens + td.num_channels - 1) / td.num_channels;
    const uint32_t stride = (length + 7U) / 8U * 8U;
    const uint32_t begin = channel * length < td.num_tokens ? channel * length : td.num_tokens;
    const uint32_t end = begin + length < td.num_tokens ? begin + length : td.num_tokens;
    // Bitmap offsets use 24 bits. Aligned rows make both DMA lengths exact,
    // including tails. Keep the generic path for small EP and sub-chunk channels.
    if (td.world_size >= 64 && td.world_size % 32 == 0 && td.rank_stride <= kPlanCountBytes / sizeof(int32_t) &&
        length >= kPlanChunkTokens && length <= (1U << 24)) {
        BuildBitmapDispatchPlan(resource, routes, plan, head, td, channel, begin, end, stride);
        return;
    }
    auto counts = resource.template GetBufferByByte<int32_t>(0);
    auto tile = resource.template GetBufferByByte<uint8_t>(kPlanCountBytes);
    auto chunks = resource.template GetBufferByByte<int32_t>(kPlanChunksOffset);
    AscendC::GlobalTensor<uint8_t> input;
    input.SetGlobalBuffer(routes);
    const uint32_t tile_tokens = kPlanRouteBytes / td.world_size;
    AscendC::Duplicate(counts, int32_t(0), td.rank_stride);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    for (uint32_t start = begin; start < end; start += tile_tokens) {
        const uint32_t size = end - start < tile_tokens ? end - start : tile_tokens;
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::DataCopyExtParams copy{1, size * td.world_size, 0, 0, 0};
        AscendC::DataCopyPad(
            tile, input[uint64_t(start) * td.world_size], copy, AscendC::DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        const uint32_t per_peer = (size + kPlanChunkTokens - 1) / kPlanChunkTokens;
        asc_vf_call<CountDispatchChunksVf>(
            dim3(128), reinterpret_cast<__ubuf__ uint8_t*>(tile.GetPhyAddr()),
            reinterpret_cast<__ubuf__ int32_t*>(chunks.GetPhyAddr()), td.world_size, size, per_peer);
        AscendC::PipeBarrier<PIPE_V>();
        asc_vf_call<PrefixDispatchChunksVf>(
            dim3(128), reinterpret_cast<__ubuf__ int32_t*>(chunks.GetPhyAddr()),
            reinterpret_cast<__ubuf__ int32_t*>(counts.GetPhyAddr()), td.world_size, per_peer);
        AscendC::PipeBarrier<PIPE_V>();
        asc_vf_call<ScatterDispatchPlanVf>(
            dim3(128), reinterpret_cast<__ubuf__ uint8_t*>(tile.GetPhyAddr()),
            reinterpret_cast<__ubuf__ int32_t*>(chunks.GetPhyAddr()), reinterpret_cast<__gm__ int32_t*>(plan),
            reinterpret_cast<__gm__ int32_t*>(head), td.world_size, td.num_channels, channel, stride, start, size,
            per_peer);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    }
}
#endif
} // namespace ascend_deepep
