#pragma once

#include "planner.h"

namespace lb {
// UB offsets in int32 words. The last 2*ep words preceding Order are the
// committed mapping and quota. The four trial columns are indexed by receiver.
enum Offset : int {
    Counts = 0, Load = Counts + kExperts, Capacity = Load + kRanks,
    Expert = Capacity + kRanks, GroupMin = Expert + kRanks,
    GroupMax = GroupMin + kLanes, Header = GroupMax + kLanes,
    Masks = Header + 8, Output = Masks + kRows * kLanes,
    Order = Output + 2 * kRanks, Before = Order + kRanks,
    TrialId = Before + kRanks, TrialTake = TrialId + kRanks,
    Stats = TrialTake + kRanks, Clock = Stats + kStatsWords, Words = Clock + kClockWords
};
constexpr int kInf = 0x7fffffff;
constexpr int kExact = 1 << 29;
constexpr int kRankMask = kRanks - 1;

__simt_callee__ inline int Min(int a, int b) { return a < b ? a : b; }
__simt_callee__ inline int Max(int a, int b) { return a > b ? a : b; }
__simt_callee__ inline int Light(int load, int r) { return load * kRanks + r; }
__simt_callee__ inline int Heavy(int load, int r) { return load * kRanks + kRankMask - r; }
__simt_callee__ inline int RankOf(int key) { return kRankMask - (key & kRankMask); }

// Nonzero 16-bit mask. Decode the lowest set bit without a divergent scan.
__simt_callee__ inline int First(int mask)
{
    const int bit = mask & -mask;
    return (bit & 0xaaaa ? 1 : 0) + (bit & 0xcccc ? 2 : 0) +
           (bit & 0xf0f0 ? 4 : 0) + (bit & 0xff00 ? 8 : 0);
}

template <int EP>
__simt_callee__ inline void RefreshExpert(__ubuf__ int* w, int r)
{
    constexpr int home = kExperts / EP;
    int best = r * home;
    int cap = w[Counts + best];
    for (int j = 1; j < home; ++j) {
        const int e = r * home + j;
        const int n = w[Counts + e];
        if (n > cap) {
            cap = n;
            best = e;
        }
    }
    w[Capacity + r] = cap;
    w[Expert + r] = best;
}

template <int EP, bool Gate = false>
__simt_callee__ inline void Initialize(__ubuf__ int* w, int bp)
{
    constexpr int size = EP / kLanes, home = kExperts / EP;
    const int lane = threadIdx.x;
    int sum = 0, lo = kInf, hi = -1;
    for (int j = 0; j < size; ++j) {
        const int r = lane * size + j;
        int load = 0;
        for (int k = 0; k < home; ++k) {
            const int e = r * home + k;
            const int blocks = (w[Counts + e] + kAlign - 1) / kAlign;
            w[Counts + e] = blocks;
            load += blocks;
        }
        if constexpr (!Gate) RefreshExpert<EP>(w, r);
        w[Load + r] = load;
        sum += load;
        lo = Min(lo, Light(load, r));
        hi = Max(hi, Heavy(load, r));
    }
    const int total = asc_reduce_add(sum);
    const int peak = asc_reduce_max(hi) / kRanks;
    const int lower = (total + EP - 1) / EP;
    const int initial = lower + (lower * bp) / 10000;
    if (lane == 0) {
        w[Header] = initial;
        w[Header + 1] = total;
        w[Header + 2] = peak;
    }
    if constexpr (Gate) {
        if (lane >= 3 && lane < 8) w[Header + lane] = lane == 3 && peak > initial;
        asc_syncthreads();
        if (peak <= initial) return;
        for (int j = 0; j < size; ++j) RefreshExpert<EP>(w, lane * size + j);
    }
    for (int r = lane; r < kRanks; r += kLanes) {
        w[Order + r] = 0;
        w[Before + r] = 0;
        w[TrialId + r] = -1;
        w[TrialTake + r] = 0;
    }
    w[GroupMin + lane] = lo;
    w[GroupMax + lane] = hi;
    if (lane < kStatsWords) w[Stats + lane] = 0;
    asc_syncthreads();
}

// One writer per group column. Rows refer to absolute loads throughout the call.
template <int EP>
__simt_callee__ inline void Mark(__ubuf__ int* w, int r, int load, int initial, bool add)
{
    constexpr int size = EP / kLanes;
    const int row = load - initial - 1;
    if (row < 0 || row >= kRows) return;
    const int offset = Masks + row * kLanes + r / size;
    const int bit = 1 << (r % size);
    w[offset] = add ? w[offset] | bit : w[offset] & ~bit;
}

template <int EP>
__simt_callee__ inline void BuildIndex(__ubuf__ int* w)
{
    constexpr int size = EP / kLanes;
    const int lane = threadIdx.x, initial = w[Header];
    if (w[Header + 2] <= initial) return;
    for (int j = 0; j < size; ++j) {
        const int r = lane * size + j;
        Mark<EP>(w, r, w[Load + r], initial, true);
    }
}

struct Candidate {
    int priority;  // 2 * take + exact. In capacity order this is 2 * capacity.
    int tie;       // load descending, rank ascending
};

__simt_callee__ inline Candidate ScoreRank(const __ubuf__ int* w, int r, int target, int gap, bool capacity_order)
{
    const int load = w[Load + r];
    if (load <= target) return {0, -1};
    const int cap = w[Capacity + r];
    const int take = capacity_order ? cap : Min(cap, gap);
    const int key = 2 * take + int(!capacity_order && take == gap && load - target == gap);
    return {key, Heavy(load, r)};
}

template <int EP>
__simt_callee__ inline Candidate CompareGroup(const __ubuf__ int* w, int target, int gap)
{
    constexpr int size = EP / kLanes;
    Candidate best{0, -1};
    for (int j = 0; j < size; ++j) {
        const int r = int(threadIdx.x) * size + j;
        const Candidate cur = ScoreRank(w, r, target, gap, false);
        if (cur.priority > best.priority || (cur.priority == best.priority && cur.tie > best.tie)) best = cur;
    }
    return best;
}

__simt_callee__ inline Candidate ReduceCandidate(Candidate candidate)
{
    const int key = asc_reduce_max(candidate.priority);
    const int tie = asc_reduce_max(candidate.priority == key ? candidate.tie : -1);
    return {key, tie};
}

__simt_callee__ inline int Winner(Candidate candidate)
{
    const int tie = ReduceCandidate(candidate).tie;
    return tie < 0 ? -1 : RankOf(tie);
}

// Each rank of the changed group gets one lane. All 32 lanes participate in
// both reductions, even for EP64 where only the first two read UB.
template <int EP>
__simt_callee__ inline Candidate RescoreGroup(const __ubuf__ int* w, int group, int target, int gap, bool partial)
{
    constexpr int size = EP / kLanes;
    const int lane = threadIdx.x;
    Candidate local{0, -1};
    if (lane < size) local = ScoreRank(w, group * size + lane, target, gap, partial);
    return ReduceCandidate(local);
}

template <int EP>
__simt_callee__ inline int IndexedKey(const __ubuf__ int* w, int row, int gap, int heaviest)
{
    constexpr int size = EP / kLanes;
    const int lane = threadIdx.x;
    int mask = w[Masks + row * kLanes + lane];
    // For two home experts, max(a,b) >= ceil((target + gap)/2) >= gap.
    // For more experts verify the actual capacity of every possible exact hit.
    while (mask != 0) {
        const int r = lane * size + First(mask);
        if (EP == kRanks || w[Capacity + r] >= gap) return kExact + kRankMask - r;
        mask &= mask - 1;
    }
    return heaviest;
}

// Only two groups change. Each half-warp rebuilds one extremum. A retired
// receiver's old heavy key is below target and can never win over a donor.
template <int EP>
__simt_callee__ inline void RefreshGroups(__ubuf__ int* w, int dst, int donor, int remaining,
                                         int& lo, int& hi)
{
    constexpr int size = EP / kLanes;
    const int lane = threadIdx.x;
    const int g0 = dst / size, g1 = donor / size;
    const int r = (lane < 16 ? g0 : g1) * size + lane % 16;
    const int load = lane % 16 < size ? w[Load + r] : -1;
    const int new_min = asc_reduce_min(lane < 16 && load >= 0 ? Light(load, r) : kInf);
    const int new_max = asc_reduce_max(lane >= 16 && load >= 0 ? Heavy(load, r) : -1);
    if (lane == g0) lo = new_min;
    if (lane == g1) {
        lo = Min(lo, Light(remaining, donor));
        hi = new_max;
    }
}

template <int EP, bool Trace>
__simt_callee__ inline void Search(__ubuf__ int* w)
{
    constexpr int size = EP / kLanes;
    const int lane = threadIdx.x, initial = w[Header];
    int target = initial, slack = target * EP - w[Header + 1];
    int lo = w[GroupMin + lane], hi = w[GroupMax + lane];
    int left = EP, queries = 0, exact = 0, direct = 0, hits = 0, short_hits = 0, scans = 0, raises = 0;
    int dirty = -1, last_target = -1, last_gap = -1;
    bool partial = false;
    Candidate saved{0, -1};
    if (w[Header + 2] > initial) {
        while (left > 1) {
            ++queries;
            const int light = asc_reduce_min(lo);
            const int dst = light & kRankMask;
            const int gap = target - light / kRanks;
            if (gap <= 0) break;

            int donor = -1;
            bool cache_valid = false;
            if (dirty >= 0 && (partial || (last_target == target && last_gap == gap))) {
                // With a partial winner every previous candidate was too small.
                // Old, now ineligible heads are upper bounds. Accept the winner
                // only if it remains eligible and nobody can now fill the gap.
                const Candidate replacement = RescoreGroup<EP>(w, dirty, target, gap, partial);
                if (lane == dirty) saved = replacement;
                const int best = Winner(saved);
                if (best >= 0 && w[Load + best] > target && (!partial || w[Capacity + best] < gap)) {
                    donor = best;
                    cache_valid = true;
                    if (partial) ++short_hits;
                    else ++hits;
                }
            }

            const int row = target + gap - initial - 1;
            if (donor < 0 && row >= 0 && row < kRows) {
                const int key = asc_reduce_max(IndexedKey<EP>(w, row, gap, hi));
                if (key < kExact && (key < 0 || key / kRanks <= target)) break;
                const int best = RankOf(key);
                if (key >= kExact) {
                    donor = best;
                    ++exact;
                } else if (w[Capacity + best] >= gap) {
                    donor = best;
                    ++direct;
                }
            }
            if (donor < 0) {
                saved = CompareGroup<EP>(w, target, gap);
                donor = Winner(saved);
                if (donor < 0) break;
                ++scans;
                cache_valid = true;
            }

            const int before = w[Load + donor];
            const int cap = w[Capacity + donor];
            const int take = Min(cap, gap);
            const int remaining = before - take;
            const int received = target - gap + take;
            const int e = w[Expert + donor];
            dirty = cache_valid ? donor / size : -1;
            partial = cache_valid && take < gap;
            last_gap = gap;
            last_target = target;
            --left;
            slack -= gap - take;
            if (slack < 0) {
                const int delta = (-slack + left - 1) / left;
                target += delta;
                slack += delta * left;
                ++raises;
            }
            // Finish all cross-lane reads before updating shared UB state.
            asc_syncthreads();
            if (lane == donor / size) {
                Mark<EP>(w, donor, before, initial, false);
                w[Load + donor] = remaining;
                // The target never decreases. A donor at or below it can
                // still receive later, but its expert state is never used again.
                if (remaining > target) {
                    if constexpr (kExperts / EP == 2) {
                        // The other expert owns the entire complement. Counts
                        // is no longer needed after Initialize for this shape.
                        const int other = before - cap;
                        const int updated = cap - take;
                        const bool swap = other > updated || (other == updated && (e & 1));
                        w[Capacity + donor] = Max(updated, other);
                        w[Expert + donor] = e ^ int(swap);
                    } else {
                        w[Counts + e] = cap - take;
                        RefreshExpert<EP>(w, donor);
                    }
                    Mark<EP>(w, donor, remaining, initial, true);
                }
            }
            if (lane == dst / size) {
                // Negative encoding retains the final load but removes this
                // receiver from every future election, even for an empty rank.
                w[Load + dst] = ~received;
                w[Order + dst] = EP - left;
                w[Before + dst] = before;
                w[TrialId + dst] = e;
                w[TrialTake + dst] = take;
            }
            asc_syncthreads();
            RefreshGroups<EP>(w, dst, donor, remaining, lo, hi);
        }
    }
    if constexpr (Trace) {
        if (lane == 0) {
            w[Stats] = EP - left;
            w[Stats + 1] = queries;
            w[Stats + 2] = exact;
            w[Stats + 3] = direct;
            w[Stats + 4] = hits;
            w[Stats + 5] = short_hits;
            w[Stats + 6] = scans;
            w[Stats + 7] = raises;
            w[Stats + 8] = initial;
            w[Stats + 9] = target;
        }
    }
}

template <int EP, bool Trace>
__simt_callee__ inline void Commit(__ubuf__ int* w)
{
    const int lane = threadIdx.x;
    int peak = 0, cut = 0;
    for (int r = lane; r < EP; r += kLanes) {
        const int value = w[Load + r];
        peak = Max(peak, value < 0 ? ~value : value);
    }
    peak = asc_reduce_max(peak);
    // Earliest prefix attaining the final peak. All later transfers are discarded.
    for (int r = lane; r < EP; r += kLanes)
        if (w[Before + r] > peak) cut = Max(cut, w[Order + r]);
    cut = asc_reduce_max(cut);
    for (int r = lane; r < EP; r += kLanes) {
        const int order = w[Order + r];
        const bool keep = order > 0 && order <= cut;
        w[Order - 2 * EP + r] = keep ? w[TrialId + r] : -1;
        w[Order - EP + r] = keep ? w[TrialTake + r] : 0;
    }
    if constexpr (Trace) {
        if (lane == 0) {
            w[Stats + 10] = peak;
            w[Stats + 11] = cut;
            w[Stats + 12] = w[Header + 2];
        }
    }
}
}  // namespace lb
