#include "kernel_operator.h"
#include "simt_api/common_functions.h"
#include "simt_api/device_functions.h"
#include "simt_api/device_warp_functions.h"
#include "common/platform.h"
#include "planner_vf.h"
#include "statistics.h"

namespace lb {
using namespace AscendC;
constexpr int kBytes = Words * sizeof(int);
static_assert(kBytes <= ascend_deepep::platform::kKernelUbBytes && kBytes % 32 == 0);

template <int EP, bool Gate>
__simt_vf__ __launch_bounds__(32) inline void PlanVf(__ubuf__ int* w, int bp)
{
    Initialize<EP, Gate>(w, bp);
    if constexpr (Gate) {
        if (!w[Header + 3]) {
            for (int r = threadIdx.x; r < EP; r += kLanes) {
                w[Order - 2 * EP + r] = -1;
                w[Order - EP + r] = 0;
            }
            return;
        }
    }
    BuildIndex<EP>(w);
    Search<EP, false>(w);
    Commit<EP, false>(w);
}

template <int EP>
__simt_vf__ __launch_bounds__(32) inline void InitVf(__ubuf__ int* w, int bp) { Initialize<EP>(w, bp); }
template <int EP>
__simt_vf__ __launch_bounds__(32) inline void IndexVf(__ubuf__ int* w) { BuildIndex<EP>(w); }
template <int EP>
__simt_vf__ __launch_bounds__(32) inline void SearchVf(__ubuf__ int* w) { Search<EP, true>(w); }
template <int EP>
__simt_vf__ __launch_bounds__(32) inline void CommitVf(__ubuf__ int* w) { Commit<EP, true>(w); }

template <HardEvent Event>
__aicore__ inline void Fence()
{
    SetFlag<Event>(EVENT_ID0);
    WaitFlag<Event>(EVENT_ID0);
}

__aicore__ inline void ClearIndex(LocalTensor<int32_t> local)
{
    // Two disjoint, aligned regions, each below 255 vector repeats.
    constexpr int half_words = (kRows * kLanes) / 2;
    Duplicate(local[Masks], int32_t(0), half_words);
    Duplicate(local[Masks + half_words], int32_t(0), half_words);
    PipeBarrier<PIPE_V>();
}

template <int EP, bool Trace, bool Gate = false>
__aicore__ inline void Run(int bp, GM_ADDR input, GM_ADDR output)
{
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, kBytes);
    auto local = storage.Get<int32_t>();
    auto* w = reinterpret_cast<__ubuf__ int*>(local.GetPhyAddr());
    GlobalTensor<int32_t> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(input));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(output));
    if constexpr (!Trace) {
        DataCopy(local, src, kExperts);
        ClearIndex(local);
        Fence<HardEvent::MTE2_V>();
        asc_vf_call<PlanVf<EP, Gate>>(dim3(kLanes), w, bp);
        Fence<HardEvent::V_MTE3>();
        DataCopy(dst, local[Order - 2 * EP], 2 * EP);
        if constexpr (Gate) DataCopy(dst[2 * EP], local[Header], kStatus);
        Fence<HardEvent::MTE3_S>();
    } else {
        // Isolate diagnostic fences, counters and trial output from the timed symbol.
        const uint64_t t0 = GetSystemCycle();
        Fence<HardEvent::S_MTE2>();
        DataCopy(local, src, kExperts);
        Fence<HardEvent::MTE2_S>();
        const uint64_t t1 = GetSystemCycle();
        Fence<HardEvent::S_V>();
        asc_vf_call<InitVf<EP>>(dim3(kLanes), w, bp);
        Fence<HardEvent::V_S>();
        const uint64_t t2 = GetSystemCycle();
        Fence<HardEvent::S_V>();
        ClearIndex(local);
        asc_vf_call<IndexVf<EP>>(dim3(kLanes), w);
        Fence<HardEvent::V_S>();
        const uint64_t t3 = GetSystemCycle();
        Fence<HardEvent::S_V>();
        asc_vf_call<SearchVf<EP>>(dim3(kLanes), w);
        Fence<HardEvent::V_S>();
        const uint64_t t4 = GetSystemCycle();
        Fence<HardEvent::S_V>();
        asc_vf_call<CommitVf<EP>>(dim3(kLanes), w);
        Fence<HardEvent::V_S>();
        const uint64_t t5 = GetSystemCycle();
        Fence<HardEvent::S_MTE3>();
        DataCopy(dst, local[Order - 2 * EP], 2 * EP);
        Fence<HardEvent::MTE3_S>();
        const uint64_t t6 = GetSystemCycle();
        auto clock = local[Clock].ReinterpretCast<uint64_t>();
        clock.SetValue(0, t0);
        clock.SetValue(1, t1);
        clock.SetValue(2, t2);
        clock.SetValue(3, t3);
        clock.SetValue(4, t4);
        clock.SetValue(5, t5);
        clock.SetValue(6, t6);
        clock.SetValue(7, 0);
        Fence<HardEvent::S_MTE3>();
        DataCopy(dst[2 * EP], local[Order], kTraceWords);
        Fence<HardEvent::MTE3_S>();
    }
}
}  // namespace lb

#define DEFINE_PLAN(EP)                                                                               \
    extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void clos_lb_plan_##EP(              \
        int bp, GM_ADDR input, GM_ADDR output)                                                         \
    {                                                                                                 \
        lb::Run<EP, false>(bp, input, output);                                                         \
    }                                                                                                 \
    extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void clos_lb_gated_##EP(             \
        int bp, GM_ADDR input, GM_ADDR output)                                                         \
    {                                                                                                 \
        lb::Run<EP, false, true>(bp, input, output);                                                    \
    }                                                                                                 \
    extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void clos_lb_trace_##EP(             \
        int bp, GM_ADDR input, GM_ADDR output)                                                         \
    {                                                                                                 \
        lb::Run<EP, true>(bp, input, output);                                                          \
    }

DEFINE_PLAN(64)
DEFINE_PLAN(128)
DEFINE_PLAN(256)
DEFINE_PLAN(512)
#undef DEFINE_PLAN

extern "C" void launch_lb(void* stream, lb::Config config, uint8_t* input, uint8_t* output, bool trace)
{
#define LAUNCH(EP)                                                                                  \
    case EP:                                                                                        \
        if (trace) clos_lb_trace_##EP<<<1, lb::kBytes, stream>>>(config.bp, input, output);           \
        else clos_lb_plan_##EP<<<1, lb::kBytes, stream>>>(config.bp, input, output);                  \
        break
    switch (config.ep) {
        LAUNCH(64);
        LAUNCH(128);
        LAUNCH(256);
        LAUNCH(512);
    }
#undef LAUNCH
}

void lb::launch_global_plan(void* stream, Config cfg, int rank, int32_t* gathered, int32_t* workspace, int32_t* output)
{
    launch_global(stream, gathered, workspace, cfg.ep, rank);
    auto* counts = reinterpret_cast<uint8_t*>(workspace + kGlobal);
    auto* plan = reinterpret_cast<uint8_t*>(output);
#define GATED(EP) case EP: clos_lb_gated_##EP<<<1, kBytes, stream>>>(cfg.bp, counts, plan); break
    switch (cfg.ep) {
        GATED(64);
        GATED(128);
        GATED(256);
        GATED(512);
    }
#undef GATED
}
