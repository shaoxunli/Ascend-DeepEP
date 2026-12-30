#include "kernel_operator.h"
#include "simt_api/common_functions.h"
#include "simt_api/device_functions.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/device_warp_functions.h"
#include "common/platform.h"
#include "statistics.h"

namespace lb {
using namespace AscendC;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / kCols;
constexpr int kPerCore = kMaxRoutes / kCores;
constexpr int kLocalBytes = kExperts * 4 + kPerCore * 16;
constexpr int kGlobalBytes = (kRanks + 2 * kWarps) * kCols * 4;
static_assert(kLocalBytes <= ascend_deepep::platform::kKernelUbBytes && kLocalBytes % 32 == 0);
static_assert(kGlobalBytes <= ascend_deepep::platform::kKernelUbBytes && kGlobalBytes % 32 == 0);
static_assert(kCols == kLanes && kMaxTokens % kCores == 0 && kExperts <= 255 * 64);
static_assert((kCores + 1) * kCols * 4 <= kLocalBytes);

__simt_callee__ inline void CountOne(__ubuf__ int32_t* hist, int64_t expert, int experts)
{
    if (uint64_t(expert) < uint64_t(experts)) {
        // Only the count is shared. Token order comes from the exclusive block scan.
        asc_atomic_add(hist + uint32_t(expert), 1);
    } else if (expert != -1) {
        __asc_simt_vf::__trap();
    }
}

__simt_vf__ __launch_bounds__(256) inline void CountVf(const __ubuf__ int64_t* ids,
                                                      __ubuf__ int32_t* hist, int slots, int experts)
{
    if (slots == kPerCore) {
        static_assert(kPerCore % kThreads == 0);
#pragma unroll
        for (int j = 0; j < kPerCore / kThreads; ++j)
            CountOne(hist, ids[threadIdx.x + j * kThreads], experts);
    } else {
        for (int i = threadIdx.x; i < slots; i += kThreads) CountOne(hist, ids[i], experts);
    }
}

__simt_vf__ __launch_bounds__(32) inline void ScanLocalVf(__ubuf__ int32_t* tile)
{
    int sum = 0;
#pragma unroll
    for (int row = 0; row < kCores; ++row) {
        auto& value = tile[row * kCols + threadIdx.x];
        const int next = sum + value;
        value = sum;
        sum = next;
    }
    tile[kCores * kCols + threadIdx.x] = sum;
}

// Consecutive lanes own consecutive experts. Warp w sums source rows w, w+8, ...
__simt_vf__ __launch_bounds__(256) inline void ReduceGlobalVf(__ubuf__ int32_t* tile, int rows, int rank)
{
    const int warp = threadIdx.x / kCols, col = threadIdx.x % kCols;
    auto* scratch = tile + rows * kCols;
    int sum = 0, offset = 0;
#pragma unroll 4
    for (int row = warp; row < rows; row += kWarps) {
        const int value = tile[row * kCols + col];
        sum += value;
        if (row < rank) offset += value;
    }
    scratch[threadIdx.x] = sum;
    scratch[kThreads + threadIdx.x] = offset;
    asc_syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int w = 1; w < kWarps; ++w) {
            sum += scratch[w * kCols + col];
            offset += scratch[kThreads + w * kCols + col];
        }
        scratch[col] = sum;
        scratch[kCols + col] = offset;
    }
}

template <HardEvent E>
__aicore__ inline void SyncPipe()
{
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}

template <bool Local>
__aicore__ inline void Scan(LocalTensor<int32_t> tile, GlobalTensor<int32_t> rows,
                           GlobalTensor<int32_t> output, int core, int count, int rank)
{
    const int col = core * kCols;
    constexpr uint16_t stride = (kExperts - kCols) / 8;
    DataCopy(tile, rows[col], DataCopyParams{uint16_t(count), kCols / 8, stride, 0});
    SyncPipe<HardEvent::MTE2_V>();
    auto* ptr = reinterpret_cast<__ubuf__ int32_t*>(tile.GetPhyAddr());
    if constexpr (Local)
        asc_vf_call<ScanLocalVf>(dim3(kCols), ptr);
    else
        asc_vf_call<ReduceGlobalVf>(dim3(kThreads), ptr, count, rank);
    SyncPipe<HardEvent::V_MTE3>();
    if constexpr (Local)
        DataCopy(rows[col], tile, DataCopyParams{uint16_t(count), kCols / 8, 0, stride});
    else
        DataCopy(output[kExperts + col], tile[(count + 1) * kCols], kCols);
    DataCopy(output[col], tile[count * kCols], kCols);
    SyncPipe<HardEvent::MTE3_S>();
}

extern "C" [[bisheng::core_ratio(0, 1)]] __schedmode__(1) __global__ __aicore__
void clos_lb_local(GM_ADDR topk, int tokens, GM_ADDR workspace, GM_ADDR local, int topk_width, int experts)
{
    const int core = GetBlockIdx();
    const int first = core * tokens / kCores;
    const int slots = ((core + 1) * tokens / kCores - first) * topk_width;
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, kLocalBytes);
    auto hist = storage.Get<int32_t>();
    auto ids = hist[kExperts].ReinterpretCast<int64_t>();
    GlobalTensor<int64_t> input;
    GlobalTensor<int32_t> blocks, counts;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(topk));
    blocks.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace));
    counts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(local));
    if (slots) DataCopy(ids, input[first * topk_width], slots);
    Duplicate(hist, int32_t(0), kExperts);
    if (slots) {
        PipeBarrier<PIPE_V>();
        SyncPipe<HardEvent::MTE2_V>();
        asc_vf_call<CountVf>(dim3(kThreads), reinterpret_cast<__ubuf__ int64_t*>(ids.GetPhyAddr()),
                             reinterpret_cast<__ubuf__ int32_t*>(hist.GetPhyAddr()), slots, experts);
    }
    SyncPipe<HardEvent::V_MTE3>();
    DataCopy(blocks[core * kExperts], hist, kExperts);
    SyncPipe<HardEvent::MTE3_MTE2>();
    SyncPipe<HardEvent::MTE3_S>();
    // Including empty blocks. dav-3510 has no host FFTS address.
    SyncAll<true>();
    Scan<true>(hist, blocks, counts, core, kCores, 0);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void clos_lb_global(GM_ADDR gathered, GM_ADDR workspace, int ep, int rank)
{
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, kGlobalBytes);
    GlobalTensor<int32_t> rows, output;
    rows.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(gathered));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace) + kGlobal);
    Scan<false>(storage.Get<int32_t>(), rows, output, GetBlockIdx(), ep, rank);
}

void launch_local(void* stream, const int64_t* topk, int tokens, int32_t* workspace, int32_t* local, int topk_width, int experts)
{
    clos_lb_local<<<kCores, kLocalBytes, stream>>>(reinterpret_cast<uint8_t*>(const_cast<int64_t*>(topk)), tokens,
        reinterpret_cast<uint8_t*>(workspace), reinterpret_cast<uint8_t*>(local), topk_width, experts);
}

void launch_global(void* stream, int32_t* gathered, int32_t* workspace, int ep, int rank)
{
    clos_lb_global<<<kCores, kGlobalBytes, stream>>>(reinterpret_cast<uint8_t*>(gathered),
        reinterpret_cast<uint8_t*>(workspace), ep, rank);
}
}  // namespace lb
