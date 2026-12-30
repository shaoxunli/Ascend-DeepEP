#include "kernel_operator.h"
#include "simt_api/common_functions.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/device_functions.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/device_warp_functions.h"
#include "kernels/common/ub_workspace.h"
#include "notify.h"

namespace lb {
using namespace AscendC;
namespace {
constexpr unsigned kSlots = kMaxRoutes / kCores;
constexpr unsigned kRouteGroups = kSlots / kLanes;
constexpr unsigned kInverseUnit = 1U << 16;
constexpr unsigned kGroups = kRanks / 32;
constexpr unsigned kIdsBytes = 2 * kSlots * sizeof(int64_t);
constexpr unsigned kMaskBytes = kMaxTokens / kCores * kRanks;

// All offsets below in int32 words after the 32 KiB of input IDs.
enum : int {
    Block = 0, Next = Block + kExperts, Source = Next + kExperts, Global = Source + kExperts,
    Plan = Global + kExperts, Moved = Plan + 2*kRanks + kStatus,
    Bits = Moved + kExperts, Fixed = Bits + kGroups*kExperts,
    Split = Fixed + kExperts, GroupCounts = Split + 8,
    // Each split expert needs at least one replica, at most one per rank.
    // Store two uint16_t group counts per word, one row per split expert.
    End = GroupCounts + kRanks*kRouteGroups/2
};
static_assert(kIdsBytes + End*4 <= ascend_deepep::platform::kKernelUbBytes);
static_assert(kMaskBytes <= End*4 && kSlots < 65536);
static_assert(kExperts + kRanks < 32768);  // Two nonnegative slots per signed word.

// Each destination has one replica. Set bits, not atomic ticket values, encode
// replica order. Therefore the same expert is split identically on all sources.
__simt_callee__ inline int Owner(const __ubuf__ int32_t* w, int e, int ordinal, int ep, int home)
{
    const int primary = e + e / home;
    if (ordinal >= w[Moved + e]) return primary;
    for (int g = 0; g < (ep + 31) / 32; ++g) {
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

// Form one same-expert lane set per position from the bit planes of the split tag.
// Only the first lane of an (expert, group) pair writes its local population.
template <int TileSlots>
__simt_callee__ inline void MapSplits(__ubuf__ int64_t* ids, __ubuf__ int32_t* w,
                                    int slots, int ep, int home, int splits)
{
    constexpr int threads = 256, groups = TileSlots / kLanes;
    constexpr int perLane = groups / kLanes;
    static_assert(TileSlots % threads == 0 && groups % kLanes == 0);
    static_assert(kLanes == 32 && TileSlots == groups * kLanes);
    const int tid = threadIdx.x, lane = tid % kLanes;
    auto* counts = reinterpret_cast<__ubuf__ uint16_t*>(w + GroupCounts);
    for (int i = tid; i < TileSlots; i += threads) {
        const int e = i < slots ? int(ids[i]) : -1;
        const int tag = e < 0 ? 0 : w[Fixed + e];
        uint32_t peers = asc_ballot(tag < 0);
        if (!peers) continue;
        // Every lane in this warp participates. The initial mask excludes
        // padding and fixed slots, irrespective of their low bits.
        const int row = ~tag;
        for (int bit = 1; bit < splits; bit *= 2) {
            const uint32_t ones = asc_ballot((row & bit) != 0);
            peers &= (row & bit) ? ones : ~ones;
        }
        if (tag < 0) {
            const int local = __popc(peers & ((1U << lane) - 1));
            if (!local) counts[row * groups + i / kLanes] = __popc(peers);
            // Only the UB copy is packed. Preserve the low 16 bits for the ID.
            ids[i] = e | (local << 16);
        }
    }
    asc_syncthreads();
    // One warp scans all groups of a row. Empty groups were zeroed by SIMD.
    for (int row = tid / kLanes; row < splits; row += threads / kLanes) {
        const int idx = row * groups + perLane * lane;
        int prefix[perLane], local = 0;
#pragma unroll
        for (int j = 0; j < perLane; ++j) {
            prefix[j] = local;
            local += counts[idx + j];
        }
        int sum = local;
#pragma unroll
        for (int step = 1; step < kLanes; step *= 2) {
            const int extra = asc_shfl_up(sum, step, kLanes);
            if (lane >= step) sum += extra;
        }
#pragma unroll
        for (int j = 0; j < perLane; ++j) counts[idx + j] = sum - local + prefix[j];
    }
    asc_syncthreads();
    for (int i = tid; i < slots; i += threads) {
        const int code = int(ids[i]);
        if (code < 0) continue;
        const int e = code & 65535;
        int slot = w[Fixed + e];
        if (slot < 0) {
            const int pos = counts[(~slot) * groups + i / kLanes] + (code >> 16);
            // Quotas are block aligned. A tile with unique experts per token
            // intersects at most three aligned blocks per expert.
            const int start = w[Block + e];
            const int block = (start % kAlign + pos) / kAlign;
            if (block < 2) {
                slot = (w[Next + e] >> (16 * block)) & 65535;
            } else {
                slot = w[Source + e];
                if (slot < 0) slot = Owner(w, e, start + pos, ep, home);
            }
        }
        ids[i] = slot;
    }
}

__simt_vf__ __launch_bounds__(256) void MapVf(
    __ubuf__ int64_t* ids, __ubuf__ int32_t* w, __gm__ int32_t* experts,
    int slots, int ep, int rank, int core)
{
    const int tid = threadIdx.x;
    const int home = ep == 8 ? 8 : kExperts / ep;
    const bool active = w[Plan + 2*ep + 3] != 0;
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
                slot = Owner(w, e, first, ep, home);
                const int span = (end - 1) / kAlign - first / kAlign;
                const int last = span ? Owner(w, e, end - 1, ep, home) : slot;
                if (slot != last) {
                    // Reuse the three input words after consuming this expert's
                    // bounds. More than three blocks can occur with duplicate IDs.
                    const int second = span == 1 ? last :
                        Owner(w, e, (first / kAlign + 1) * kAlign, ep, home);
                    w[Block + e] = first;
                    w[Next + e] = slot | (second << 16);
                    w[Source + e] = span <= 2 ? last : -1;
                    slot = ~asc_atomic_add(w + Split, 1);
                }
            }
            w[Fixed + e] = slot;
        }
        asc_syncthreads();
        const int splits = w[Split];
        if (!splits) {
            for (int i = tid; i < slots; i += 256) {
                const int e = int(ids[i]);
                if (e >= 0) ids[i] = w[Fixed + e];
            }
        } else {
            // At most ep experts can split. Only EP8 permits 16 routes.
            if (slots > int(kSlots))
                MapSplits<2 * kSlots>(ids, w, slots, ep, home, splits);
            else
                MapSplits<kSlots>(ids, w, slots, ep, home, splits);
        }
    } else {
        for (int i = tid; i < slots; i += 256) {
            int e = int(ids[i]);
            if (e >= 0) ids[i] = e + e / home;
        }
    }
    // All lanes of warp 0 contribute, including those past the last full
    // group. Replica intervals follow destination rank, not selection order.
    int previous_blocks = 0;
    if (core == 0 && tid < kLanes && active && w[Plan + rank] >= 0) {
        const int expert = w[Plan + rank];
        for (int r = tid; r < rank; r += kLanes)
            if (w[Plan + r] == expert) previous_blocks += w[Plan + ep + r];
        previous_blocks = asc_reduce_add(previous_blocks);
    }
    if (core == 0 && tid == 0) {
        for (int j = 0; j <= home; ++j) {
            int n = 0;
            if (j < home) {
                int e = rank * home + j;
                n = w[Global + e] - (active ? w[Moved + e] : 0);
            } else if (active && w[Plan + rank] >= 0) {
                const int e = w[Plan + rank];
                const int left = w[Global + e] - previous_blocks * kAlign;
                int capacity = w[Plan + ep + rank] * kAlign;
                n = left < capacity ? left : capacity;
            }
            if (n < 0) n = 0;
            experts[j] = n;
        }
        asc_threadfence();
    }
}

__simt_vf__ __launch_bounds__(256) void MaskVf(const __ubuf__ int64_t* ids, __ubuf__ uint8_t* mask,
                                               int tokens, int ep, unsigned inverse, int width)
{
    // For all supported shapes, (stride - 1) * max_slot < 2^16.
    // floor(slot * ceil(2^16 / stride) / 2^16) is exact on this interval.
    static_assert((kMaxLocal - 1) * (kExperts + kRanks - 1) < kInverseUnit);
    const int tid = threadIdx.x;
    if (tid < tokens) {
#pragma unroll
        for (int i = 0; i < width; ++i) {
            const int slot = int(ids[tid*width + i]);
            if (slot >= 0) mask[tid*ep + ((unsigned(slot) * inverse) >> 16)] = 1;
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
    GM_ADDR topk, RouteBuffers b, Params p)
{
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
    physical.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(b.physical));
    mask.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(b.mask));
    stats.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(b.stats));
    plan.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(b.plan));
    const unsigned inverse = (kInverseUnit - 1) / ((p.ep == 8 ? 8 : kExperts / p.ep) + 1) + 1;
    if (tokens) DataCopy(ids, logical[begin*p.topk], tokens*p.topk);
    DataCopy(w[Block], stats[core*kExperts], kExperts);
    if (core+1 < kCores) {
        DataCopy(w[Next], stats[(core+1)*kExperts], kExperts);
    } else {
        GlobalTensor<int32_t> local;
        local.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(b.gathered) + p.rank*kExperts);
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
    asc_vf_call<MapVf>(dim3(256), x, scratch, reinterpret_cast<__gm__ int32_t*>(b.experts), tokens*p.topk, p.ep, p.rank, core);
    if (tokens) {
        PipeBarrier<PIPE_V>();
        // MapVf is done with scratch. Clear just the rank mask, in chunks
        // of at most 128 vector repeats, before its per-token SIMT scatter.
        const int words = tokens * p.ep / sizeof(int32_t);
        for (int i = 0; i < words; i += 8192)
            Duplicate(w[i], int32_t(0), words - i < 8192 ? words - i : 8192);
        PipeBarrier<PIPE_V>();
        asc_vf_call<MaskVf>(dim3(256), x, reinterpret_cast<__ubuf__ uint8_t*>(scratch), tokens, p.ep, inverse, p.topk);
        Edge<HardEvent::V_MTE3>();
        DataCopy(physical[begin*p.topk], ids, tokens*p.topk);
        DataCopyPad(mask[begin*p.ep], w.ReinterpretCast<uint8_t>(),
                    DataCopyExtParams{1, uint32_t(tokens*p.ep), 0, 0, 0});
        Edge<HardEvent::MTE3_S>();
    } else {
        Edge<HardEvent::V_S>();
    }
}

void launch_routes(void* stream, const int64_t* ids, RouteBuffers b, Params p)
{
    clos_lb_routes<<<kCores, ascend_deepep::platform::kKernelUbBytes, stream>>>(
        reinterpret_cast<uint8_t*>(const_cast<int64_t*>(ids)), b, p);
}
} // namespace lb
