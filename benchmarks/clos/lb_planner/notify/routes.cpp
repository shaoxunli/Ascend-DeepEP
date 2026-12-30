#include "kernel_operator.h"
#include "simt_api/common_functions.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/device_functions.h"
#include "simt_api/device_sync_functions.h"
#include "kernels/common/ub_workspace.h"
#include "notify.h"

namespace lb {
using namespace AscendC;
namespace {
constexpr unsigned kSlots = kMaxRoutes / kCores;
constexpr unsigned kStripes = 32;
constexpr unsigned kWidth = kSlots / kStripes;
constexpr unsigned kGroups = kRanks / 32;
constexpr unsigned kIdsBytes = kSlots * sizeof(int64_t);
constexpr unsigned kMaskBytes = kMaxTokens / kCores * kRanks;

// All offsets below in int32 words after the 16 KiB of input IDs.
enum : int {
    Block = 0, Next = Block + kExperts, Source = Next + kExperts, Global = Source + kExperts,
    Plan = Global + kExperts, Moved = Plan + 2*kRanks + kStatus,
    Bits = Moved + kExperts, Fixed = Bits + kGroups*kExperts,
    Split = Fixed + kExperts, Stripes = Split + 8,
    End = Stripes + kStripes*kExperts/2
};
static_assert(kIdsBytes + End*4 <= ascend_deepep::platform::kKernelUbBytes);
static_assert(kMaskBytes <= End*4 && kWidth*kStripes == kSlots && kSlots < 32768);

// Each destination has one replica. Set bits, not atomic ticket values, encode
// replica order. Therefore the same expert is split identically on all sources.
__simt_callee__ inline int Owner(const __ubuf__ int32_t* w, int e, int ordinal, int ep, int home)
{
    const int primary = e + e / home;
    if (ordinal >= w[Moved + e]) return primary;
    for (int g = 0; g < ep / 32; ++g) {
        uint32_t word = uint32_t(w[Bits + g*kExperts + e]);
        while (word) {
            int dst = 32*g + __ffs(int(word)) - 1;
            ordinal -= w[Plan + ep + dst] * kAlign;
            if (ordinal < 0) return dst * (home + 1) + home;
            word &= word - 1;
        }
    }
    __asc_simt_vf::__trap();
    return -1;
}

__simt_vf__ __launch_bounds__(256) void MapVf(
    __ubuf__ int64_t* ids, __ubuf__ int32_t* w, __gm__ Notify* result,
    int slots, int ep, int rank, int core)
{
    const int tid = threadIdx.x;
    const int home = kExperts / ep;
    const bool active = w[Plan + 2*ep + 3] != 0;
    auto* counts = reinterpret_cast<__ubuf__ int16_t*>(w + Stripes);
    if (active) {
        // Zeroed by SIMD. Each replica is unique, including bit 31.
        for (int d = tid; d < ep; d += 256) {
            const int e = w[Plan + d];
            if (e >= 0) {
                asc_atomic_add(w + Moved + e, w[Plan + ep + d] * kAlign);
                asc_atomic_or(reinterpret_cast<__ubuf__ uint32_t*>(w + Bits + (d/32)*kExperts + e),
                              1U << (d % 32));
            }
        }
        asc_syncthreads();
        // Every owner occurs in just one contiguous interval for an expert.
        // Equal endpoint owners imply all hits in this AIV have that owner.
        for (int e = tid; e < kExperts; e += 256) {
            const int first = w[Source + e] + w[Block + e];
            const int end = w[Source + e] + w[Next + e];
            int slot = e + e / home;
            if (first < end && first < w[Moved + e]) {
                slot = Owner(w,e,first,ep,home);
                if (first/kAlign != (end-1)/kAlign && slot != Owner(w,e,end-1,ep,home)) {
                    slot = -1;
                    asc_atomic_add(w + Split, 1);
                }
            }
            w[Fixed + e] = slot;
        }
        asc_syncthreads();
        if (!w[Split]) {
            for (int i = tid; i < slots; i += 256) {
                const int e = int(ids[i]);
                if (e >= 0) ids[i] = w[Fixed + e];
            }
        } else {
            if (tid < kStripes) {
                for (int i = tid*kWidth; i < (tid+1)*kWidth && i < slots; ++i) {
                    const int e = int(ids[i]);
                    if (e >= 0 && w[Fixed + e] < 0) ++counts[tid*kExperts + e];
                }
            }
            asc_syncthreads();
            for (int e = tid; e < kExperts; e += 256) {
                if (w[Fixed + e] >= 0) continue;
                int sum = 0;
                for (int stripe = 0; stripe < kStripes; ++stripe) {
                    auto& n = counts[stripe*kExperts + e];
                    const int old = n;
                    n = int16_t(sum);
                    sum += old;
                }
            }
            asc_syncthreads();
            if (tid < kStripes) {
                for (int i = tid*kWidth; i < (tid+1)*kWidth && i < slots; ++i) {
                    const int e = int(ids[i]);
                    if (e < 0) continue;
                    int slot = w[Fixed + e];
                    if (slot < 0) {
                        const int pos = w[Source + e] + w[Block + e] + counts[tid*kExperts + e]++;
                        slot = Owner(w, e, pos, ep, home);
                    }
                    ids[i] = slot;
                }
            }
        }
    } else {
        for (int i = tid; i < slots; i += 256) {
            int e = int(ids[i]);
            if (e >= 0) ids[i] = e + e / home;
        }
    }
    if (core == 0 && tid == 0) {
        int prefix = 0;
        for (int j = 0; j <= home; ++j) {
            int n = 0;
            if (j < home) {
                int e = rank * home + j;
                n = w[Global + e] - (active ? w[Moved + e] : 0);
            } else if (active && w[Plan + rank] >= 0) {
                int e = w[Plan + rank], left = w[Global + e];
                for (int r = 0; r < rank; ++r)
                    if (w[Plan + r] == e) left -= w[Plan + ep + r] * kAlign;
                int capacity = w[Plan + ep + rank] * kAlign;
                n = left < capacity ? left : capacity;
            }
            if (n < 0) n = 0;
            result->experts[j] = n;
            prefix += (n + kAlign - 1) / kAlign * kAlign;
            result->aligned[j] = prefix;
        }
        asc_threadfence();
    }
}

__simt_vf__ __launch_bounds__(256) void MaskVf(const __ubuf__ int64_t* ids, __ubuf__ uint8_t* mask,
                                               int tokens, int ep)
{
    const int tid = threadIdx.x;
    auto* words = reinterpret_cast<__ubuf__ uint32_t*>(mask);
    for (int j = tid; j < tokens*ep/4; j += 256) words[j] = 0;
    asc_syncthreads();
    if (tid < tokens) {
        for (int i = 0; i < kTopK; ++i) {
            int slot = int(ids[tid*kTopK + i]);
            if (slot >= 0) mask[tid*ep + slot/(kExperts/ep + 1)] = 1;
        }
    }
}

template<HardEvent E>
__aicore__ inline void Edge()
{
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}
} // namespace

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void clos_lb_routes(
    GM_ADDR topk, GM_ADDR work, Params p)
{
    auto* a = reinterpret_cast<__gm__ Work*>(work);
    const int core = GetBlockIdx();
    const int begin = core * p.tokens / kCores;
    const int tokens = (core+1) * p.tokens / kCores - begin;
    ascend_deepep::UbWorkspace resource;
    auto ids = resource.GetBufferByByte<int64_t>(0);
    auto w = resource.GetBufferByByte<int32_t>(kIdsBytes);
    GlobalTensor<int64_t> logical, physical;
    GlobalTensor<int32_t> stats, plan;
    GlobalTensor<uint8_t> mask;
    logical.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(topk));
    physical.SetGlobalBuffer(a->physical);
    mask.SetGlobalBuffer(a->mask);
    stats.SetGlobalBuffer(a->stats);
    plan.SetGlobalBuffer(a->plan);
    if (tokens) DataCopy(ids, logical[begin*kTopK], tokens*kTopK);
    DataCopy(w[Block], stats[core*kExperts], kExperts);
    if (core+1 < kCores) {
        DataCopy(w[Next], stats[(core+1)*kExperts], kExperts);
    } else {
        GlobalTensor<int32_t> local;
        local.SetGlobalBuffer(a->gathered + p.rank*kExperts);
        DataCopy(w[Next], local, kExperts);
    }
    DataCopy(w[Source], stats[kSource], kExperts);
    DataCopy(w[Global], stats[kGlobal], kExperts);
    DataCopy(w[Plan], plan, 2*p.ep+kStatus);
    // Up to 255 vector repeats per operation. No overlap with the DMA loads.
    for (int i = Moved; i < End; i += 8192)
        Duplicate(w[i], int32_t(0), End-i < 8192 ? End-i : 8192);
    PipeBarrier<PIPE_V>();
    Edge<HardEvent::MTE2_V>();
    auto* x = reinterpret_cast<__ubuf__ int64_t*>(ids.GetPhyAddr());
    auto* scratch = reinterpret_cast<__ubuf__ int32_t*>(w.GetPhyAddr());
    asc_vf_call<MapVf>(dim3(256), x, scratch, &a->result, tokens*kTopK, p.ep, p.rank, core);
    if (tokens) {
        PipeBarrier<PIPE_V>();
        asc_vf_call<MaskVf>(dim3(256), x, reinterpret_cast<__ubuf__ uint8_t*>(scratch), tokens, p.ep);
        Edge<HardEvent::V_MTE3>();
        DataCopy(physical[begin*kTopK], ids, tokens*kTopK);
        DataCopy(mask[begin*p.ep], w.ReinterpretCast<uint8_t>(), tokens*p.ep);
        Edge<HardEvent::MTE3_S>();
    } else {
        Edge<HardEvent::V_S>();
    }
}

void launch_routes(void* stream, const int64_t* ids, Work* work, Params p)
{
    clos_lb_routes<<<kCores, ascend_deepep::platform::kKernelUbBytes, stream>>>(
        reinterpret_cast<uint8_t*>(const_cast<int64_t*>(ids)), reinterpret_cast<uint8_t*>(work), p);
}
} // namespace lb
