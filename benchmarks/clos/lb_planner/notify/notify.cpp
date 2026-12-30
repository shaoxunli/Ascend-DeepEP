#include "kernel_operator.h"
#include "simt_api/common_functions.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/device_functions.h"
#include "shmem.h"
#include "kernels/common/ub_workspace.h"
#include "kernels/notify/notify_dispatch_plan.h"
#include "notify.h"

namespace lb {
using namespace AscendC;
void launch_routes(void*, const int64_t*, Work*, Params);

namespace {
template<HardEvent E>
__aicore__ inline void FenceNotify()
{
    SetFlag<E>(EVENT_ID1);
    WaitFlag<E>(EVENT_ID1);
}

__simt_vf__ __launch_bounds__(128) inline void PublishVf(
    const __ubuf__ int32_t* values, __gm__ int32_t* publish, __gm__ Notify* result, int first, int width)
{
    const int t = threadIdx.x;
    if (t >= width) return;
    const int dst = first + t;
    int n = 0;
    for (int c = 0; c < kCores; ++c) {
        n += values[c*width+t];
        publish[dst*kCores+c] = n;
        result->send[dst*kCores+c] = n;
    }
    result->send_counts[dst] = n;
    asc_threadfence();
}

__simt_vf__ __launch_bounds__(256) inline void ReceiveVf(
    const __ubuf__ int32_t* tile, __gm__ Work* work, int first, int rows)
{
    for (int i = threadIdx.x; i < rows*kCores; i += 256) {
        // Save each inclusive last element before converting to exclusive starts.
        if (i % kCores == kCores-1) work->incoming[first + i/kCores] = tile[i];
        work->result.recv[first*kCores+i] = i % kCores ? tile[i-1] : 0;
    }
    asc_threadfence();
}

__simt_vf__ __launch_bounds__(32) inline void FinishVf(
    __ubuf__ int32_t* rows, __ubuf__ int32_t* packed, __gm__ Notify* out, int ep)
{
    const int t = threadIdx.x, width = ep/32;
    auto* partial = rows + ep;
    int sum = 0;
    for (int j = 0; j < width; ++j) sum += rows[t*width+j];
    partial[t] = sum;
    asc_syncthreads();
    for (int gap = 1; gap < 32; gap *= 2) {
        int extra = t >= gap ? partial[t-gap] : 0;
        asc_syncthreads();
        sum += extra;
        partial[t] = sum;
        asc_syncthreads();
    }
    int base = t ? partial[t-1] : 0;
    for (int j = 0; j < width; ++j) {
        int src = t*width+j;
        out->starts[src] = base;
        base += rows[src];
        out->inclusive[src] = base;
    }
    if (!t) {
        out->total[0] = partial[31];
        packed[0] = partial[31] + 1;
    }
    if (t <= kExperts/ep) packed[t+1] = out->experts[t] + 1;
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
    for (int s = core; s < p.ep; s += kCores) {
        GlobalTensor<int32_t> remote;
        remote.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(aclshmem_ptr(sym, s)));
        DataCopy(row, remote, kExperts);
        FenceNotify<HardEvent::MTE2_MTE3>();
        DataCopy(dst[s*kExperts], row, kExperts);
        FenceNotify<HardEvent::MTE3_MTE2>();
    }
    FenceNotify<HardEvent::MTE3_S>();
}

extern "C" [[bisheng::core_ratio(0, 1)]] __schedmode__(1) __global__ __aicore__
void clos_lb_notify(GM_ADDR sym, GM_ADDR work, GM_ADDR host,
                    ascend_deepep::DispatchTilingData td, uint64_t ffts)
{
    aclshmemx_instance_ctx_set(td.instance_id);
    util_set_ffts_config(ffts);
    auto* a = reinterpret_cast<__gm__ Work*>(work);
    const int core = GetBlockIdx(), ep = td.world_size, rank = td.rank;
    ascend_deepep::UbWorkspace res;
    auto counts = res.GetBufferByByte<int32_t>(0);
    auto tile = res.GetBufferByByte<int32_t>(65536);
    auto* raw = reinterpret_cast<__ubuf__ int32_t*>(tile.GetPhyAddr());
    // No entry barrier. No payload storage is touched before this call.
    ascend_deepep::BuildDispatchPlan(res, a->mask, reinterpret_cast<GM_ADDR>(a->result.list),
        reinterpret_cast<GM_ADDR>(a->result.head), td, core);
    GlobalTensor<int32_t> partial;
    partial.SetGlobalBuffer(a->partial);
    FenceNotify<HardEvent::V_MTE3>();
    DataCopy(partial[core*ep], counts, ep);
    FenceNotify<HardEvent::MTE3_S>();
    SyncAll<true>();

    const int width = ((ep/kCores+7)/8)*8;
    const int first = core*width;
    if (first < ep) {
        DataCopy(tile, partial[first], DataCopyParams{kCores, uint16_t(width/8), uint16_t((ep-width)/8), 0});
        FenceNotify<HardEvent::MTE2_V>();
        auto* pub = reinterpret_cast<__gm__ Publication*>(sym);
        asc_vf_call<PublishVf>(dim3(128), raw, pub->channels, &a->result, first, width);
        FenceNotify<HardEvent::V_S>();
    }
    // All 32 AIVs participate, including those without destinations.
    aclshmemx_sync_vec_all();
    if (first < ep) {
        GlobalTensor<int32_t> remote;
        for (int i = 0; i < width; ++i) {
            auto* pub = reinterpret_cast<__gm__ Publication*>(aclshmem_ptr(sym, first+i));
            remote.SetGlobalBuffer(pub->channels + rank*kCores);
            DataCopy(tile[i*kCores], remote, kCores);
        }
        FenceNotify<HardEvent::MTE2_V>();
        asc_vf_call<ReceiveVf>(dim3(256), raw, a, first, width);
        FenceNotify<HardEvent::V_S>();
    }
    SyncAll<true>();
    if (core == 0) {
        GlobalTensor<int32_t> input, output;
        input.SetGlobalBuffer(a->incoming);
        output.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(host));
        DataCopy(tile, input, ep);
        FenceNotify<HardEvent::MTE2_V>();
        asc_vf_call<FinishVf>(dim3(32), raw, reinterpret_cast<__ubuf__ int32_t*>(counts.GetPhyAddr()),
                              &a->result, ep);
        FenceNotify<HardEvent::V_MTE3>();
        DataCopyPad(output, counts, DataCopyExtParams{1, uint32_t((2+kExperts/ep)*4), 0, 0, 0});
        FenceNotify<HardEvent::MTE3_S>();
    }
}

extern "C" int lb_prepare_enqueue(void* stream, Params p, const int64_t* topk, Work* w, Publication* sym)
{
    if (!valid(p) || !stream || !topk || !w || !sym || (uintptr_t(sym) % 512) ||
        (uintptr_t(w) % 512) || (uintptr_t(topk) % 32)) return -1;
    auto* pub = reinterpret_cast<uint8_t*>(sym);
    constexpr int ub = ascend_deepep::platform::kKernelUbBytes;
    launch_local(stream, topk, p.tokens, w->stats, sym->logical);
    clos_lb_collect<<<kCores, ub, stream>>>(pub, reinterpret_cast<uint8_t*>(w->gathered), p);
    launch_global_plan(stream, {p.ep, p.bp}, p.rank, w->gathered, w->stats, w->plan);
    launch_routes(stream, topk, w, p);
    return 0;
}

extern "C" int lb_notify_from_plan_enqueue(void* stream, Params p, Work* w, Publication* sym, int32_t* host_counts)
{
    if (!valid(p) || !stream || !w || !sym || (uintptr_t(sym) % 512) ||
        (uintptr_t(w) % 512) || (uintptr_t(host_counts) % 32)) return -1;
    auto* pub = reinterpret_cast<uint8_t*>(sym);
    constexpr int ub = ascend_deepep::platform::kKernelUbBytes;
    ascend_deepep::DispatchTilingData td{};
    td.world_size = p.ep;
    td.rank = p.rank;
    td.num_tokens = p.tokens;
    td.num_topk = kTopK;
    td.num_channels = td.block_dim = kCores;
    td.rank_stride = p.ep;
    td.instance_id = p.instance;
    clos_lb_notify<<<kCores, ub, stream>>>(pub, reinterpret_cast<uint8_t*>(w),
        reinterpret_cast<uint8_t*>(host_counts ? host_counts : w->result.packed), td, p.ffts);
    return 0;
}

extern "C" int lb_notify_enqueue(void* stream, Params p, const int64_t* topk, Work* w,
                                 Publication* sym, int32_t* host_counts)
{
    if (uintptr_t(host_counts) % 32) return -1;
    int status = lb_prepare_enqueue(stream,p,topk,w,sym);
    if (status) return status;
    return lb_notify_from_plan_enqueue(stream,p,w,sym,host_counts);
}
} // namespace lb
