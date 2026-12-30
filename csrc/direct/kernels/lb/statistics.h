#pragma once
#include "planner.h"

namespace lb {
constexpr int kCores = 32;
constexpr int kCols = kExperts / kCores;
constexpr int kTopK = 8;
constexpr int kMaxTokens = 8192;
constexpr int kMaxRoutes = kMaxTokens * kTopK;
constexpr int kLocal = kCores * kExperts;
constexpr int kGlobal = kLocal + kExperts;
constexpr int kSource = kGlobal + kExperts;
constexpr int kWorkspace = kSource + kExperts;
constexpr int kStatus = 8;
static_assert(kCores * kCols == kExperts && kCols % 8 == 0);
static_assert((int64_t(kRanks) * kMaxRoutes / kAlign + kExperts) < (1 << 20));

void launch_local(void* stream, const int64_t* topk, int tokens, int32_t* workspace, int32_t* local,
                  int topk_width = kTopK, int experts = kExperts);
void launch_global(void* stream, int32_t* gathered, int32_t* workspace, int ep, int rank);
void launch_global_plan(void* stream, Config cfg, int rank, int32_t* gathered, int32_t* workspace, int32_t* output);
}  // namespace lb
