#pragma once

#include "planner.h"

namespace lb {
// UB offsets in int32 words. The last 2*ep words preceding Order are the
// committed mapping and quota. The four trial columns are indexed by receiver.
enum Offset : int {
    Counts = 0, Load = Counts + kExperts, Header = Load + kRanks,
    Output = Header + 8, Order = Output + 2 * kRanks,
    Before = Order + kRanks, TrialId = Before + kRanks, TrialTake = TrialId + kRanks,
    Stats = TrialTake + kRanks, Clock = Stats + kStatsWords, Words = Clock + kClockWords
};

// A validated histogram has fewer than 2^20 blocks. Nine low bits break rank
// ties, bit 29 gives a full, exact match priority over any other full match.
constexpr int kRankBits = 9;
constexpr int kRankMask = kRanks - 1;
constexpr int kExact = 1 << (20 + kRankBits);
constexpr int kBias = 1 << 30;
static_assert(kRanks == (1 << kRankBits));

__simt_callee__ inline int Min(int a, int b) { return a < b ? a : b; }
__simt_callee__ inline int Max(int a, int b) { return a > b ? a : b; }
__simt_callee__ inline int Heavy(int load, int r) { return load * kRanks + kRankMask - r; }

// Donors have positive keys, potential receivers negative keys, retired ranks
// zero. Flip the rank bits and subtract the bias when a donor becomes light.
__simt_callee__ inline int Light(int heavy) { return (heavy ^ kRankMask) - kBias; }

template <int EP, bool Gate = false>
__simt_callee__ inline void Initialize(__ubuf__ int* w, int bp)
{
    constexpr int home = EP == 8 ? 8 : kExperts / EP;
    const int lane = threadIdx.x;
    int sum = 0, high = 0;
    for (int r = lane; r < EP; r += kLanes) {
        int load = 0;
        for (int k = 0; k < home; ++k) {
            const int e = r * home + k;
            const int blocks = (w[Counts + e] + kAlign - 1) / kAlign;
            w[Counts + e] = blocks;
            load += blocks;
        }
        w[Load + r] = load;
        sum += load;
        high = Max(high, load);
    }
    const int total = asc_reduce_add(sum);
    const int peak = asc_reduce_max(high);
    const int lower = (total + EP - 1) / EP;
    const int initial = lower + lower * bp / 10000;
    if (lane == 0) {
        w[Header] = initial;
        w[Header + 1] = total;
        w[Header + 2] = peak;
    }
    if constexpr (Gate) {
        if (lane >= 3 && lane < 8) w[Header + lane] = lane == 3 && peak > initial;
        asc_syncthreads();
        if (peak <= initial) return;
    }
    for (int r = lane; r < kRanks; r += kLanes) {
        w[Order + r] = 0;
        w[Before + r] = 0;
        w[TrialId + r] = -1;
        w[TrialTake + r] = 0;
    }
    if (lane < kStatsWords) w[Stats + lane] = 0;
    asc_syncthreads();
}

// Only the lane owning this rank ever reads or updates its expert counts.
// The low four bits favor the lowest local expert on a tie (at most 16).
template <int Home>
__simt_callee__ inline int LargestExpert(const __ubuf__ int* w, int rank)
{
    static_assert(Home <= 16);
    const int base = rank * Home;
    int best = 0;
#pragma unroll
    for (int j = 0; j < Home; ++j)
        best = Max(best, (w[Counts + base + j] << 4) | (15 - j));
    return best;
}

// A full transfer always wins. Among full transfers prefer exact surplus,
// then load and rank. Only if nobody fills the gap do we rank by capacity.
template <int Size>
__simt_callee__ inline int SelectDonor(const int (&state)[Size], const int (&capacity)[Size],
                                      int need, int& take)
{
    int full = 0;
#pragma unroll
    for (int i = 0; i < Size; ++i) {
        const int key = state[i];
        const int cap = capacity[i] >> 4;
        const int priority = key | ((key >> kRankBits) == need ? kExact : 0);
        full = Max(full, cap >= take ? priority : 0);
    }
    const int winner = asc_reduce_max(full);
    if (winner) return winner & (kExact - 1);

    int best = 0;
#pragma unroll
    for (int i = 0; i < Size; ++i) best = Max(best, capacity[i] >> 4);
    take = asc_reduce_max(best);
    int tie = 0;
#pragma unroll
    for (int i = 0; i < Size; ++i)
        tie = Max(tie, (capacity[i] >> 4) == take ? state[i] : 0);
    return asc_reduce_max(tie);
}

// With two experts, load >= 2*gap-1 implies enough capacity. In particular,
// an exact match (load == target+gap) can always fill the gap.
template <int Size>
__simt_callee__ inline int SelectTwoExpertDonor(__ubuf__ int* w, const int (&state)[Size], int (&scores)[Size],
                                     int heavy, int need, int gap, int previous_gap, int& bound, int& take)
{
    const int top = heavy >> kRankBits;
    const bool reuse = bound > 0 && previous_gap == gap;
    const int previous = bound;
    bound = 0;
    if (top >= 2 * gap - 1) {
        if (top <= need) return heavy;
        int match = 0;
#pragma unroll
        for (int i = Size - 1; i >= 0; --i)
            if ((state[i] >> kRankBits) == need) match = state[i];
        const int hit = asc_reduce_max(match);
        return hit ? hit : heavy;
    }

    // Here every winner stops being a donor: remaining <= floor(top/2)
    // or remaining == load-gap < gap. With unchanged gap and target, reuse
    // all scores below the last winner. The key includes a unique rank.
    int best = 0;
    if (gap <= 1024) {
        // load < 2048, so load and rank together fit in 20 bits.
        if (reuse) {
#pragma unroll
            for (int i = 0; i < Size; ++i)
                best = Max(best, scores[i] < previous ? scores[i] : 0);
        } else {
#pragma unroll
            for (int i = 0; i < Size; ++i) {
                const int first = w[Counts + 2 * (i * kLanes + threadIdx.x)];
                const int cap = Max(first, (state[i] >> kRankBits) - first);
                scores[i] = state[i] > 0 ? (Min(cap, gap) << 20) | state[i] : 0;
                best = Max(best, scores[i]);
            }
        }
        bound = asc_reduce_max(best);
        take = bound >> 20;
        return bound & ((1 << 20) - 1);
    }

    // Wide gaps cannot use the packed score. Reduce the two fields separately.
    int tie = 0;
#pragma unroll
    for (int i = 0; i < Size; ++i) {
        const int first = w[Counts + 2 * (i * kLanes + threadIdx.x)];
        const int cap = Max(first, (state[i] >> kRankBits) - first);
        const int amount = state[i] > 0 ? Min(cap, gap) : 0;
        if (amount > best || (amount == best && state[i] > tie)) tie = state[i];
        best = Max(best, amount);
    }
    take = asc_reduce_max(best);
    return asc_reduce_max(best == take ? tie : 0);
}

template <int EP, bool Trace>
__simt_callee__ inline void Search(__ubuf__ int* w)
{
    constexpr int size = (EP + kLanes - 1) / kLanes, home = EP == 8 ? 8 : kExperts / EP;
    static_assert((EP == 8 || EP % kLanes == 0) && kExperts % EP == 0);
    const int lane = threadIdx.x, initial = w[Header];
    int target = initial, slack = initial * EP - w[Header + 1];
    int left = EP, previous_gap = -1, bound = 0;
    int queries = 0, exact = 0, direct = 0, hits = 0, raises = 0;
    // Lane i owns ranks i, i+32, ... throughout. With >2 experts, capacity
    // stores (blocks, local expert) and is zero for all non-donors. With
    // two experts the counts are complementary and the array caches scores.
    int state[size], capacity[size] = {};
#pragma unroll
    for (int i = 0; i < size; ++i) {
        const int r = i * kLanes + lane;
        if (r >= EP) { state[i] = 0; continue; }
        const int load = w[Load + r];
        const int key = Heavy(load, r);
        state[i] = load > target ? key : Light(key);
        if constexpr (home > 2) capacity[i] = load > target ? LargestExpert<home>(w, r) : 0;
    }
    // A donor's lane may now write the final load of a different lane's receiver.
    asc_syncthreads();
#pragma unroll 1
    while (left > 1) {
        ++queries;
        int low = 0, high = 0;
#pragma unroll
        for (int i = 0; i < size; ++i) {
            low = Min(low, state[i]);
            if constexpr (home == 2 || Trace) high = Max(high, state[i]);
        }
        const int light = asc_reduce_min(low);
        // With more than two experts the full-match reduction elects the
        // donor directly. Only the diagnostic classification needs 'heavy'.
        const int heavy = (home == 2 || Trace) ? asc_reduce_max(high) : 0;
        const int gap = target - ((light + kBias) >> kRankBits);
        if (gap <= 0 || (home == 2 && !heavy)) break;
        const int dst = light & kRankMask;
        const int need = target + gap;
        int take = gap, key;
        if constexpr (home == 2) {
            if constexpr (Trace) hits += bound > 0 && previous_gap == gap;
            key = SelectTwoExpertDonor(w, state, capacity, heavy, need, gap, previous_gap, bound, take);
            previous_gap = gap;
        } else {
            key = SelectDonor(state, capacity, need, take);
            if (!take) break;
        }
        const int donor = kRankMask - (key & kRankMask);
        const int before = key >> kRankBits;
        const int remaining = before - take;
        const int received = target - gap + take;
        if constexpr (Trace) {
            const bool match = before == need && take == gap;
            exact += match;
            direct += !match && key == heavy && take == gap && !(home == 2 && before < 2 * gap - 1);
        }

        --left;
        int updated = 0;
        if (donor % kLanes == lane) {
            int expert;
            if constexpr (home == 2) {
                // Store only the first count. The second is its complement.
                const int first = w[Counts + 2 * donor];
                const bool choose_first = 2 * first >= before;
                expert = 2 * donor + int(!choose_first);
                w[Counts + 2 * donor] = choose_first ? first - take : first;
            } else {
                int choice = 0;
#pragma unroll
                for (int i = 0; i < size; ++i)
                    if (state[i] == key) choice = capacity[i];
                expert = donor * home + 15 - (choice & 15);
                if (remaining > target) {
                    w[Counts + expert] -= take;
                    updated = LargestExpert<home>(w, donor);
                }
            }
            w[Load + dst] = ~received;
            w[Order + dst] = EP - left;
            w[Before + dst] = before;
            w[TrialId + dst] = expert;
            w[TrialTake + dst] = take;
        }

        const int raw = key - (take << kRankBits);
        const int next = remaining > target ? raw : Light(raw);
#pragma unroll
        for (int i = 0; i < size; ++i) {
            const int old = state[i];
            if constexpr (home > 2) {
                if (old == key) capacity[i] = updated;
            }
            state[i] = old == light ? 0 : (old == key ? next : old);
        }
        slack -= gap - take;
        if (slack < 0) {
            const int delta = (-slack + left - 1) / left;
            target += delta;
            slack += delta * left;
            bound = 0;
            ++raises;
#pragma unroll
            for (int i = 0; i < size; ++i)
                if (state[i] > 0 && (state[i] >> kRankBits) <= target) {
                    state[i] = Light(state[i]);
                    if constexpr (home > 2) capacity[i] = 0;
                }
        }
    }

#pragma unroll
    for (int i = 0; i < size; ++i) {
        const int key = state[i];
        if (key) w[Load + i * kLanes + lane] = (key < 0 ? key + kBias : key) >> kRankBits;
    }
    if constexpr (Trace) {
        if (lane == 0) {
            w[Stats] = EP - left;
            w[Stats + 1] = queries;
            w[Stats + 2] = exact;
            w[Stats + 3] = direct;
            w[Stats + 4] = hits;
            w[Stats + 6] = EP - left - exact - direct - hits;
            w[Stats + 7] = raises;
            w[Stats + 8] = initial;
            w[Stats + 9] = target;
        }
    }
    asc_syncthreads();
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
