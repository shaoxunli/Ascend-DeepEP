#pragma once
#include "statistics.h"

namespace lb {
// Original rank prefix, send/receive scratch, rank + expert counts and padding.
constexpr int kReplayPeerBytes = 4 * (kRanks*kRanks + 2*kRanks*kCores + kRanks + kExperts + 128);
static_assert(kReplayPeerBytes % 512 == 0);
}
