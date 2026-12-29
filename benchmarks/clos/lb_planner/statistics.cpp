#include "kernel_operator.h"
#include "simt_api/common_functions.h"
#include "simt_api/device_functions.h"
#include "simt_api/device_warp_functions.h"
#include "common/platform.h"
#include "statistics.h"

namespace lb {
using namespace AscendC;
constexpr int kStride = kExperts + 8;  // pad private histograms to stagger UB banks
constexpr int kPerCore = kMaxRoutes / kCores;
constexpr int kHistWords = kLanes * kStride;
constexpr int kLocalBytes = (kHistWords + kExperts) * 4 + kPerCore * 8;
constexpr int kGlobalBytes = (kRanks + 2) * kCols * 4;
static_assert(kLocalBytes <= ascend_deepep::platform::kKernelUbBytes && kLocalBytes % 32 == 0);
static_assert(kGlobalBytes <= ascend_deepep::platform::kKernelUbBytes && kGlobalBytes % 32 == 0);
static_assert(kHistWords % 4 == 0 && kHistWords / 4 <= 255 * 64);
static_assert((kCores + 1) * kCols * 4 <= kLocalBytes);

__simt_vf__ __launch_bounds__(32) inline void CountVf(const __ubuf__ int64_t* ids,
                                                       __ubuf__ int32_t* hist, int slots)
{
    auto* mine = hist + threadIdx.x * kStride;
    for (int i = threadIdx.x; i < slots; i += kLanes) {
        const auto expert = ids[i];
        if (expert == -1) continue;
        if (uint64_t(expert) >= kExperts) {
            __asc_simt_vf::__trap();
            return;
        }
        ++mine[uint32_t(expert)];
    }
}

__simt_vf__ __launch_bounds__(128) inline void MergeVf(const __ubuf__ int32_t* hist, __ubuf__ int32_t* dst)
{
    for (int e = threadIdx.x; e < kExperts; e += 128) {
        int sum = 0;
        for (int lane = 0; lane < kLanes; ++lane) sum += hist[lane * kStride + e];
        dst[e] = sum;
    }
}

// Each column belongs to one thread. No atomics and no nondeterministic ordinals.
template <bool Local>
__simt_vf__ __launch_bounds__(32) inline void ScanVf(__ubuf__ int32_t* tile, int rows, int rank)
{
    const int col = threadIdx.x;
    int sum = 0, offset = 0;
    for (int row = 0; row < rows; ++row) {
        const int value = tile[row * kCols + col];
        if constexpr (Local) tile[row * kCols + col] = sum;
        else if (row == rank) offset = sum;
        sum += value;
    }
    tile[rows * kCols + col] = sum;
    if constexpr (!Local) tile[(rows + 1) * kCols + col] = offset;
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
    asc_vf_call<ScanVf<Local>>(dim3(kCols), reinterpret_cast<__ubuf__ int32_t*>(tile.GetPhyAddr()), count, rank);
    SyncPipe<HardEvent::V_MTE3>();
    if constexpr (Local)
        DataCopy(rows[col], tile, DataCopyParams{uint16_t(count), kCols / 8, 0, stride});
    else
        DataCopy(output[kExperts + col], tile[(count + 1) * kCols], kCols);
    DataCopy(output[col], tile[count * kCols], kCols);
    SyncPipe<HardEvent::MTE3_S>();
}

extern "C" [[bisheng::core_ratio(0, 1)]] __schedmode__(1) __global__ __aicore__
void clos_lb_local(GM_ADDR topk, int tokens, GM_ADDR workspace, GM_ADDR local)
{
    const int core = GetBlockIdx();
    const int first = core * tokens / kCores;
    const int slots = ((core + 1) * tokens / kCores - first) * kTopK;
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, kLocalBytes);
    auto hist = storage.Get<int32_t>();
    auto ids = hist[kHistWords].ReinterpretCast<int64_t>();
    auto partial = hist[kHistWords + 2 * kPerCore];
    GlobalTensor<int64_t> input;
    GlobalTensor<int32_t> blocks, counts;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(topk));
    blocks.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace));
    counts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(local));
    if (slots) DataCopy(ids, input[first * kTopK], slots);
    for (int i = 0; i < 4; ++i)
        Duplicate(hist[i * (kHistWords / 4)], int32_t(0), kHistWords / 4);
    PipeBarrier<PIPE_V>();
    auto* h = reinterpret_cast<__ubuf__ int32_t*>(hist.GetPhyAddr());
    if (slots) {
        SyncPipe<HardEvent::MTE2_V>();
        asc_vf_call<CountVf>(dim3(kLanes), reinterpret_cast<__ubuf__ int64_t*>(ids.GetPhyAddr()), h, slots);
        PipeBarrier<PIPE_V>();
    }
    asc_vf_call<MergeVf>(dim3(128), h, reinterpret_cast<__ubuf__ int32_t*>(partial.GetPhyAddr()));
    SyncPipe<HardEvent::V_MTE3>();
    DataCopy(blocks[core * kExperts], partial, kExperts);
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

void launch_local(void* stream, const int64_t* topk, int tokens, int32_t* workspace, int32_t* local)
{
    clos_lb_local<<<kCores, kLocalBytes, stream>>>(reinterpret_cast<uint8_t*>(const_cast<int64_t*>(topk)), tokens,
        reinterpret_cast<uint8_t*>(workspace), reinterpret_cast<uint8_t*>(local));
}

void launch_global(void* stream, int32_t* gathered, int32_t* workspace, int ep, int rank)
{
    clos_lb_global<<<kCores, kGlobalBytes, stream>>>(reinterpret_cast<uint8_t*>(gathered),
        reinterpret_cast<uint8_t*>(workspace), ep, rank);
}
}  // namespace lb
