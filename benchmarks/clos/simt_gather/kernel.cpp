#include "rows.h"
#include "kernels/common/kernel_trace.h"
#define ASCEND_DEEPEP_DEVICE_SCHEDULE
#include "common/dispatch_channel_metadata.h"
#undef ASCEND_DEEPEP_DEVICE_SCHEDULE

namespace scale_bench {
using namespace AscendC;
namespace schedule = ascend_deepep::udma;
constexpr uint32_t kPrefixBytes = schedule::kMaxRankPeers * kChannels * sizeof(int32_t);
constexpr uint32_t kTraceOffset = kPrefixBytes + schedule::kMaxRankPeers * 2 * sizeof(uint32_t);
constexpr uint32_t kUbBytes = kTraceOffset + 32;

// A uses the production VFs directly, with exactly the same arguments as the candidates.
#define CALL_GATHER(original, candidate, ...)                                                   \
    do {                                                                                         \
        if constexpr (V == Original) {                                                           \
            asc_vf_call<ascend_deepep::original>(dim3(kThreads), __VA_ARGS__);                    \
        } else {                                                                                 \
            asc_vf_call<candidate<V>>(dim3(kThreads), __VA_ARGS__);                               \
        }                                                                                        \
    } while (0)

__aicore__ inline void Drain()
{
    SetFlag<HardEvent::V_S>(EVENT_ID5);
    WaitFlag<HardEvent::V_S>(EVENT_ID5);
}

template <int V>
__aicore__ inline void Run(Tiling t, GM_ADDR input, GM_ADDR output, GM_ADDR indices, GM_ADDR prefixes, GM_ADDR ticks)
{
    const auto& c = t.c;
    const uint32_t core = get_block_idx() * get_subblockdim() + get_subblockid();
    if (core >= c.cores) return;
    const auto* plan = reinterpret_cast<const __gm__ int32_t*>(indices);
    const auto* prefix = reinterpret_cast<const __gm__ int32_t*>(prefixes);
    const uint64_t ts = c.token_stride, cs = c.scale_stride;
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, kUbBytes);
    auto bytes = storage.Get<uint8_t>();
    auto local = bytes.ReinterpretCast<int32_t>();
    auto desc = bytes[kPrefixBytes].ReinterpretCast<uint32_t>();
    const auto range = ascend_deepep::DispatchWorkerChannels(kChannels, c.workers, core);
    GlobalTensor<int32_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(prefixes));
    uint32_t active = 0, direct_begin = 0, direct_count = 0;
    if (c.path == Direct) {
        // Keep the synthetic plan partition outside the inner gather measurement.
        direct_begin = core ? gm.GetValue(core - 1) : 0;
        direct_count = gm.GetValue(core) - direct_begin;
    }
    if (c.path == Sender) {
        // Cache the real sender's prefix rows before the timed loop.
        const uint32_t owner = core / c.workers;
        const uint32_t count = schedule::WorkerCount(0, c.world, owner, c.peers);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t peer = schedule::WorkerPeer(0, c.world, owner, c.peers, i,
                                                       schedule::kXorRankOrder, 0, c.workers);
            DataCopy(local[i * kChannels], gm[peer * kChannels], kChannels);
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t offset = i * kChannels;
            const int32_t begin = range.begin ? local.GetValue(offset + range.begin - 1) : 0;
            if (begin == local.GetValue(offset + range.end - 1)) continue;
            desc.SetValue(2 * active, schedule::WorkerPeer(0, c.world, owner, c.peers, i,
                                                          schedule::kXorRankOrder, 0, c.workers));
            desc.SetValue(2 * active + 1, offset);
            ++active;
        }
        SetFlag<HardEvent::S_V>(EVENT_ID5);
        WaitFlag<HardEvent::S_V>(EVENT_ID5);
    }
    const uint64_t start = GetSystemCycle();
    for (uint32_t repeat = 0; repeat < c.inner; ++repeat) {
        const uint32_t slot = repeat & (c.slots - 1);
        const auto* src = reinterpret_cast<const __gm__ uint32_t*>(input) + uint64_t(slot) * t.src_pitch + c.src_offset;
        auto* dst = reinterpret_cast<__gm__ uint32_t*>(output) + uint64_t(slot) * t.dst_pitch + kGuard;
        if (c.path == Direct) {
            CALL_GATHER(CopyDispatchSelfScalesVf, CopyVf, src, dst + uint64_t(direct_begin) * c.cols,
                        plan + uint64_t(core) * c.plan_stride, direct_count, c.tokens, c.cols, ts, cs);
            Drain();
        } else if (c.path == Self) {
            for (uint32_t ch = core; ch < kChannels; ch += c.cores) {
                const uint32_t first = ch ? gm.GetValue(ch - 1) : 0;
                const uint32_t end = gm.GetValue(ch);
                if (first == end) continue;
                CALL_GATHER(CopyDispatchSelfScalesVf, CopyVf, src, dst + uint64_t(first) * c.cols,
                            plan + uint64_t(ch) * c.plan_stride, end - first, c.tokens, c.cols, ts, cs);
                Drain();
            }
        } else if (c.path == Helper) {
            CALL_GATHER(PackDispatchPeerScalesVf, HelperVf, src, dst, plan, prefix, 0U, kChannels, c.plan_stride,
                        c.tokens, c.cols, ts, cs, core, c.world * kChannels, c.cores);
            Drain();
        } else if (active) {
            CALL_GATHER(PackDispatchScaleBatchVf, SenderVf, src, dst, plan,
                        reinterpret_cast<const __ubuf__ int32_t*>(local.GetPhyAddr()),
                        reinterpret_cast<const __ubuf__ uint32_t*>(desc.GetPhyAddr()), active,
                        0U, kChannels, c.plan_stride, c.tokens, c.cols, ts, cs, range.begin, range.end);
            Drain();
        }
    }
    const uint64_t end = GetSystemCycle();
    ascend_deepep::trace::PublishTraceTick(reinterpret_cast<uint64_t>(ticks) + core * kCoreWords * sizeof(uint64_t),
                                           bytes[kTraceOffset].ReinterpretCast<uint64_t>(), start, end);
}
#undef CALL_GATHER
}  // namespace scale_bench

// Distinct kernel symbols keep register pressure and profiler attribution independent.
#define DEFINE_GATHER(name)                                                                                 \
    extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void gather_##name(                       \
        scale_bench::Tiling t, GM_ADDR src, GM_ADDR dst, GM_ADDR plan, GM_ADDR prefixes, GM_ADDR ticks)        \
    {                                                                                                        \
        scale_bench::Run<scale_bench::name>(t, src, dst, plan, prefixes, ticks);                              \
    }
DEFINE_GATHER(Original)
DEFINE_GATHER(Scalar16)
DEFINE_GATHER(Pair32)
DEFINE_GATHER(Pair16)
DEFINE_GATHER(Flat)
DEFINE_GATHER(Quad)
DEFINE_GATHER(Shuffle)
DEFINE_GATHER(FlatScalar)

extern "C" void launch_gather(void* stream, scale_bench::Tiling t, uint8_t* src, uint8_t* dst,
                              uint8_t* plan, uint8_t* prefixes, uint8_t* ticks)
{
#define LAUNCH(name) case scale_bench::name: \
    gather_##name<<<t.c.cores, scale_bench::kUbBytes, stream>>>(t, src, dst, plan, prefixes, ticks); break
    switch (t.c.variant) {
        LAUNCH(Original);
        LAUNCH(Scalar16);
        LAUNCH(Pair32);
        LAUNCH(Pair16);
        LAUNCH(Flat);
        LAUNCH(Quad);
        LAUNCH(Shuffle);
        LAUNCH(FlatScalar);
    }
#undef LAUNCH
}
