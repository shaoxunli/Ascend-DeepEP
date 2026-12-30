// Only in the single-device replay binary. Never write a row of the DUT rank.
#include "kernel_operator.h"
#include "simt_api/common_functions.h"
#include "simt_api/device_functions.h"
#include "simt_api/device_sync_functions.h"
#include "notify.h"
#include "peer_stride.h"

namespace lb {
__simt_vf__ __launch_bounds__(256) void SeedVf(__gm__ int32_t* remote, const __gm__ int32_t* seed,
                                              int ep, int rank, int core, int original)
{
    for (int s = core; s < ep; s += kCores) {
        if (s == rank) continue;
        auto* row = remote + int64_t(s) * (kReplayPeerBytes / 4);
        const auto* input = seed + s*kPeerRow;
        auto* ch = original ? row + ep*ep : row + kExperts;
        auto* ranks = ch + ep*kCores;
        auto* experts = original ? ranks + ep : row;
        const int t = threadIdx.x;
        for (int i = t; i < kExperts; i += 256) experts[i] = input[i];
        if (original) {
            for (int i = t; i < ep; i += 256) ranks[i] = input[kExperts+i];
        }
        if (t < kCores) ch[rank*kCores+t] = input[kExperts+kRanks+t];
    }
    asc_threadfence();
}
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void clos_lb_seed(
    GM_ADDR all, GM_ADDR seed, Params p, int original)
{
    asc_vf_call<SeedVf>(dim3(256), reinterpret_cast<__gm__ int32_t*>(all),
        reinterpret_cast<__gm__ int32_t*>(seed), p.ep, p.rank, int(AscendC::GetBlockIdx()), original);
}
void seed_peers(void* stream, uint8_t* peers, int32_t* seed, Params p, int original)
{
    clos_lb_seed<<<kCores, 0, stream>>>(peers, reinterpret_cast<uint8_t*>(seed), p, original);
}
} // namespace lb
