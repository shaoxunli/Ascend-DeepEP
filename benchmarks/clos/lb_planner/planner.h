#pragma once

#include <stdint.h>

namespace lb {
constexpr int kExperts = 1024;
constexpr int kRanks = 512;
constexpr int kAlign = 128;
constexpr int kLanes = 32;
constexpr int kRows = 544;
constexpr int kStatsWords = 16;
constexpr int kClockWords = 16;  // eight uint64_t values
constexpr int kTraceWords = 4 * kRanks + kStatsWords + kClockWords;

struct Config {
    int ep;
    int bp;  // initial tolerance in units of 1/10000
};
}  // namespace lb

extern "C" void launch_lb(void* stream, lb::Config config, uint8_t* input, uint8_t* output, bool trace);
