#pragma once
#include <stddef.h>
#include "statistics.h"

namespace lb {
constexpr int kMaxLocal = kExperts / 64 + 1;
constexpr int kMaxPlan = kRanks * kMaxTokens;
constexpr int kPeerRow = kExperts + kRanks + kCores;

struct alignas(512) Publication {
    int32_t logical[kExperts];
    int32_t channels[kRanks * kCores];
};
static_assert(offsetof(Publication, channels) == 4096);

struct alignas(512) Notify {
    // Only filled positions of the per-(peer,channel) token lists are valid.
    int32_t list[kMaxPlan];
    int32_t head[kMaxPlan];
    int32_t send[kRanks * kCores];
    int32_t recv[kRanks * kCores];
    int32_t inclusive[kRanks];
    int32_t starts[kRanks];
    int32_t send_counts[kRanks];
    int32_t experts[32];
    int32_t aligned[32];
    int32_t packed[32];
    int32_t total[8];
};

struct alignas(512) Work {
    int32_t stats[kWorkspace];
    int32_t gathered[kRanks * kExperts];
    int32_t plan[2 * kRanks + kStatus];
    int32_t partial[kCores * kRanks];
    int32_t incoming[kRanks];
    int64_t physical[kMaxRoutes];
    uint8_t mask[kMaxPlan];
    Notify result;
};
static_assert(sizeof(Work) < (1U << 27) && offsetof(Work, physical) % 32 == 0);
static_assert(kMaxTokens % (kCores * 8) == 0 && kMaxLocal + 1 <= 32);

struct Params {
    int ep, rank, tokens, bp;
    uint32_t instance;
    uint64_t ffts;
    int topk = kTopK;
};

inline bool valid(Params p) {
    return (p.topk == 8 || (p.ep == 8 && p.topk == 16)) &&
        (p.ep == 8 || p.ep == 64 || p.ep == 128 || p.ep == 256 || p.ep == 512) &&
        p.rank >= 0 && p.rank < p.ep && p.tokens >= 0 && p.tokens <= kMaxTokens &&
        p.bp >= 0 && p.bp <= 10000;
}
// Keep returned tensors independent of temporary scratch and SHMEM.
struct RouteBuffers {
    uint64_t stats, gathered, plan, physical, mask, experts;
};
struct NotifyBuffers {
    uint64_t mask, experts, partial, incoming, list, head, send, recv, inclusive, total, raw;
    uint64_t public_ranks, public_experts;
    uint32_t alignment;
    // Optional diagnostics used only by the original replay harness.
    uint64_t starts, send_counts;
};
void prepare(void* stream, Params p, const int64_t* topk, Publication* sym, RouteBuffers b);
void notify(void* stream, Params p, Publication* sym, NotifyBuffers b, int32_t* mapped);
} // namespace lb

// Asynchronous, one ordered stream per rank. Caller owns device and SHMEM buffers.
// Use these two entry points in order, or the paired lb_notify_enqueue below.
extern "C" int lb_prepare_enqueue(void* stream, lb::Params p, const int64_t* topk, lb::Work* work,
                                  lb::Publication* symmetric);
extern "C" int lb_notify_from_plan_enqueue(void* stream, lb::Params p, lb::Work* work,
                                           lb::Publication* symmetric, int32_t* host_counts);
// host_counts, if supplied, is the device alias of a mapped buffer of >=32 int32.
// Read after completion. Its first 2 + 1024/ep words use count+1 as in Notify.
extern "C" int lb_notify_enqueue(void* stream, lb::Params p, const int64_t* topk, lb::Work* work,
                                 lb::Publication* symmetric, int32_t* host_counts);
