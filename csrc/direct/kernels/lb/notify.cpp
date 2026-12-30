#include "kernel_operator.h"
#include "simt_api/common_functions.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/device_functions.h"
#include "simt_api/device_warp_functions.h"
#include "shmem.h"
#include "kernels/common/ub_workspace.h"
#include "kernels/notify/notify_dispatch_plan.h"
#include "notify.h"

namespace lb {
using namespace AscendC;
void launch_routes(void*, const int64_t*, RouteBuffers, Params);

namespace {
template<HardEvent E>
__aicore__ inline void FenceNotify()
{
    SetFlag<E>(EVENT_ID1);
    WaitFlag<E>(EVENT_ID1);
}

__simt_vf__ __launch_bounds__(128) inline void PublishVf(
    const __ubuf__ int32_t* values, __gm__ int32_t* publish, __gm__ int32_t* send, __gm__ int32_t* totals, int first, int width)
{
    const int t = threadIdx.x;
    if (t >= width) return;
    const int dst = first + t;
    int n = 0;
    for (int c = 0; c < kCores; ++c) {
        n += values[c*width+t];
        publish[dst*kCores+c] = n;
        send[dst*kCores+c] = n;
    }
    if (totals) totals[dst] = n;
    asc_threadfence();
}

// Keep the last inclusive value in the padding block after the 32 starts.
constexpr int kReceiveStride = kCores + 8;
static_assert(kCores == 32 && kRanks / kCores * kExperts * sizeof(int32_t) <= 65536);
__simt_vf__ __launch_bounds__(32) inline void ReceiveTotalsVf(
    const __ubuf__ int32_t* tile, __gm__ int32_t* incoming, int rows)
{
    const int t = threadIdx.x;
    if (t < rows) incoming[t] = tile[t*kReceiveStride + kCores];
    asc_threadfence();
}

__simt_vf__ __launch_bounds__(32) inline void FinishVf(
    __ubuf__ int32_t* rows, __ubuf__ int32_t* packed, int ep,
    __gm__ int32_t* starts, __gm__ int32_t* inclusive, __gm__ int32_t* total,
    const __gm__ int32_t* experts, __gm__ int32_t* raw_counts,
    __gm__ int32_t* rank_prefix, __gm__ int32_t* expert_prefix, int alignment)
{
    const int t = threadIdx.x, width = (ep + 31)/32;
    int local = 0;
    for (int j = 0; j < width; ++j) if (t*width+j < ep) local += rows[t*width+j];
    // The whole scan fits in one warp. Every lane executes each shuffle.
    int sum = local;
#pragma unroll
    for (int gap = 1; gap < 32; gap *= 2) {
        const int extra = asc_shfl_up(sum, gap, 32);
        if (t >= gap) sum += extra;
    }
    int base = sum - local;
    for (int j = 0; j < width; ++j) {
        int src = t*width+j;
        if (src >= ep) break;
        if (starts) starts[src] = base;
        base += rows[src];
        inclusive[src] = base;
        if (rank_prefix) rank_prefix[src] = base;
    }
    if (t == 31) {
        total[0] = sum;
        packed[0] = sum + 1;
    }
    const int home = ep == 8 ? 8 : kExperts / ep;
    if (t <= home) {
        const int n = experts[t];
        if (raw_counts) raw_counts[t] = n;
        packed[t+1] = n + 1;
    }
    if (expert_prefix && t == 0) {
        int end = 0;
        for (int j = 0; j <= home; ++j) {
            end += (experts[j] + alignment - 1) / alignment * alignment;
            expert_prefix[j] = end;
        }
    }
    asc_threadfence();
}
} // namespace

extern "C" [[bisheng::core_ratio(0, 1)]] __schedmode__(1) __global__ __aicore__
void clos_lb_collect(GM_ADDR sym, GM_ADDR gathered, Params p)
{
    aclshmemx_instance_ctx_set(p.instance);
    util_set_ffts_config(p.ffts);
    const int rank = p.rank, core = GetBlockIdx();
    ascend_deepep::UbWorkspace resource;
    auto row = resource.GetBufferByByte<int32_t>(0);
    GlobalTensor<int32_t> dst;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(gathered));
    // LB barrier. local() published into the dedicated symmetric histogram.
    aclshmemx_sync_vec_all();
    const int rows = (p.ep + kCores - 1) / kCores, first = core * rows;
    if (first >= p.ep) return;  // all AIVs already participated
    for (int i = 0; i < rows; ++i) {
        GlobalTensor<int32_t> remote;
        remote.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(aclshmem_ptr(sym, first+i)));
        DataCopy(row[i*kExperts], remote, kExperts);
    }
    FenceNotify<HardEvent::MTE2_MTE3>();
    DataCopy(dst[first*kExperts], row, rows*kExperts);
    FenceNotify<HardEvent::MTE3_S>();
}

extern "C" [[bisheng::core_ratio(0, 1)]] __schedmode__(1) __global__ __aicore__
void clos_lb_notify(GM_ADDR sym, NotifyBuffers b, GM_ADDR host,
                    ascend_deepep::DispatchTilingData td, uint64_t ffts)
{
    aclshmemx_instance_ctx_set(td.instance_id);
    util_set_ffts_config(ffts);
    const int core = GetBlockIdx(), ep = td.world_size, rank = td.rank;
    ascend_deepep::UbWorkspace res;
    auto counts = res.GetBufferByByte<int32_t>(0);
    auto tile = res.GetBufferByByte<int32_t>(65536);
    auto* raw = reinterpret_cast<__ubuf__ int32_t*>(tile.GetPhyAddr());
    // No entry barrier. No payload storage is touched before this call.
    ascend_deepep::BuildDispatchPlan(res, reinterpret_cast<GM_ADDR>(b.mask), reinterpret_cast<GM_ADDR>(b.list),
        reinterpret_cast<GM_ADDR>(b.head), td, core);
    GlobalTensor<int32_t> partial;
    partial.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(b.partial));
    FenceNotify<HardEvent::V_MTE3>();
    DataCopy(partial[core*ep], counts, ep);
    FenceNotify<HardEvent::MTE3_S>();
    SyncAll<true>();

    const int width = ((ep + kCores*8 - 1)/(kCores*8))*8;
    const int first = core*width;
    if (first < ep) {
        DataCopy(tile, partial[first], DataCopyParams{kCores, uint16_t(width/8), uint16_t((ep-width)/8), 0});
        FenceNotify<HardEvent::MTE2_V>();
        auto* pub = reinterpret_cast<__gm__ Publication*>(sym);
        asc_vf_call<PublishVf>(dim3(128), raw, pub->channels, reinterpret_cast<__gm__ int32_t*>(b.send),
                                reinterpret_cast<__gm__ int32_t*>(b.send_counts), first, width);
        FenceNotify<HardEvent::V_S>();
    }
    // All 32 AIVs participate, including those without destinations.
    aclshmemx_sync_vec_all();
    if (first < ep) {
        GlobalTensor<int32_t> remote;
        for (int i = 0; i < width; ++i) {
            auto* pub = reinterpret_cast<__gm__ Publication*>(aclshmem_ptr(sym, first+i));
            remote.SetGlobalBuffer(pub->channels + rank*kCores);
            DataCopyPad(tile[i*kReceiveStride], remote, DataCopyExtParams{1, kCores*4, 0, 0, 0},
                        DataCopyPadExtParams<int32_t>{true, 1, 7, 0});
        }
        FenceNotify<HardEvent::MTE2_V>();
        asc_vf_call<ReceiveTotalsVf>(dim3(32), raw, reinterpret_cast<__gm__ int32_t*>(b.incoming) + first, width);
        FenceNotify<HardEvent::V_MTE3>();
        GlobalTensor<int32_t> recv;
        recv.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(b.recv));
        DataCopy(recv[first*kCores], tile, DataCopyParams{uint16_t(width), kCores/8, 1, 0});
        FenceNotify<HardEvent::MTE3_S>();
    }
    SyncAll<true>();
    if (core == 0) {
        GlobalTensor<int32_t> input, output;
        input.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(b.incoming));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(host));
        DataCopy(tile, input, ep);
        FenceNotify<HardEvent::MTE2_V>();
        asc_vf_call<FinishVf>(dim3(32), raw, reinterpret_cast<__ubuf__ int32_t*>(counts.GetPhyAddr()),
                              ep, reinterpret_cast<__gm__ int32_t*>(b.starts),
                              reinterpret_cast<__gm__ int32_t*>(b.inclusive),
                              reinterpret_cast<__gm__ int32_t*>(b.total),
                              reinterpret_cast<__gm__ int32_t*>(b.experts),
                              reinterpret_cast<__gm__ int32_t*>(b.raw),
                              reinterpret_cast<__gm__ int32_t*>(b.public_ranks),
                              reinterpret_cast<__gm__ int32_t*>(b.public_experts), b.alignment);
        FenceNotify<HardEvent::V_MTE3>();
        if (host) {
            const int home = ep == 8 ? 8 : kExperts / ep;
            DataCopyPad(output, counts, DataCopyExtParams{1, uint32_t((2+home)*4), 0, 0, 0});
        }
        FenceNotify<HardEvent::MTE3_S>();
    }
}


void prepare(void* stream, Params p, const int64_t* topk, Publication* sym, RouteBuffers b)
{
    auto* stats = reinterpret_cast<int32_t*>(b.stats);
    auto* gathered = reinterpret_cast<int32_t*>(b.gathered);
    auto* pub = reinterpret_cast<uint8_t*>(sym);
    constexpr int ub = ascend_deepep::platform::kKernelUbBytes;
    launch_local(stream, topk, p.tokens, stats, sym->logical, p.topk, p.ep == 8 ? 64 : kExperts);
    clos_lb_collect<<<kCores, ub, stream>>>(pub, reinterpret_cast<uint8_t*>(gathered), p);
    launch_global_plan(stream, {p.ep, p.bp}, p.rank, gathered, stats, reinterpret_cast<int32_t*>(b.plan));
    launch_routes(stream, topk, b, p);
}

void notify(void* stream, Params p, Publication* sym, NotifyBuffers b, int32_t* mapped)
{
    constexpr int ub = ascend_deepep::platform::kKernelUbBytes;
    ascend_deepep::DispatchTilingData td{};
    td.world_size = p.ep;
    td.rank = p.rank;
    td.num_tokens = p.tokens;
    td.num_topk = p.topk;
    td.num_channels = td.block_dim = kCores;
    td.rank_stride = p.ep;
    td.instance_id = p.instance;
    clos_lb_notify<<<kCores, ub, stream>>>(reinterpret_cast<uint8_t*>(sym), b,
        reinterpret_cast<uint8_t*>(mapped), td, p.ffts);
}
} // namespace lb
