"""Deterministic expert histograms and an independent, exhaustive donor comparator."""

import math
from dataclasses import dataclass

EXPERTS = 1024
ALIGN = 128
DISTRIBUTIONS = ("mild", "heavy", "rank_hot", "mixed")
EPS = (64, 128, 256, 512)


def validate(counts, experts=EXPERTS):
    if len(counts) != experts or any(type(x) is not int or x < 0 for x in counts):
        raise ValueError(f"expected {experts} nonnegative integer global expert counts")
    if sum((x + ALIGN - 1) // ALIGN for x in counts) >= 1 << 20:
        raise ValueError("the total number of aligned blocks must be below 2^20")


def synthetic(ep, kind, cases):
    """Match the existing global_clos 8192-token, top-8, largest-remainder workload."""
    state = 20261222 + ep * 1000 + 37 * kind
    home = EXPERTS // ep

    def rand():
        nonlocal state
        state ^= (state << 13) & 0xffffffff
        state ^= state >> 17
        state ^= (state << 5) & 0xffffffff
        return state / 4294967296

    def gaussian():
        return math.sqrt(-2 * math.log(rand())) * math.cos(2 * math.pi * rand())

    for i in range(cases):
        ranks = list(range(ep))
        if kind == 3:
            for j in range(ep - 1, 0, -1):
                k = int(rand() * (j + 1))
                ranks[j], ranks[k] = ranks[k], ranks[j]
        weights = []
        for r in range(ep):
            bias = 0.9 * gaussian() if kind == 2 else 0
            for j in range(home):
                z = gaussian()
                if kind < 2:
                    v = math.exp(z * (0.35 if kind == 0 else 1))
                elif kind == 2:
                    v = math.exp(bias + 0.18 * z)
                else:
                    mix = (1.8 / home, 1 if j == 0 else 0.6 / (home - 1), 0.6 / home, 0)
                    v = mix[ranks[r] % 4] * math.exp(0.08 * z)
                weights.append(v)
        total = ep * 8192 * 8
        denom = sum(weights)
        raw = [v / denom * total for v in weights]
        counts = [int(v) for v in raw]
        for e in sorted(range(EXPERTS), key=lambda e: counts[e] - raw[e])[:total - sum(counts)]:
            counts[e] += 1
        yield DISTRIBUTIONS[kind], i, counts


def edges(ep):
    home = EXPERTS // ep
    yield "empty", 0, [0] * EXPERTS
    yield "balanced", 0, [ep * 64] * EXPERTS
    yield "single_hot", 0, [ep * 65536 - 1] + [0] * (EXPERTS - 1)
    yield "tails", 0, [0, 1, 127, 128, 129, 255, 256, 257] * 128
    # A partial transfer cannot lower the peak. The committed prefix must be empty.
    blocks = ([2, 2] + [0] * (home - 2)) * (3 * ep // 4) + [0] * (EXPERTS // 4)
    yield "rollback", 0, [b * ALIGN for b in blocks]
    # Two partial transfers from the last five ranks. The target rises to 11
    # and both former donors become receivers while the other donors stay live.
    ranks = [[0, 0]] * 2 + [[5, 5]] * (ep - 7) + [[7, 7]] * 5
    yield "donor_to_receiver", 0, [b * ALIGN for r in ranks for b in r + [0] * (home - 2)]
    if home > 2:
        # R0's surplus matches the ten-block gap exactly. Its largest expert
        # can only contribute five. R1 either fills the gap or wins on capacity.
        for name, donor in (("capacity_full", [10, 3, 3, 2]), ("capacity_partial", [9, 3, 3, 3])):
            ranks = [[5, 5, 5, 5], donor, [0], [2]] + [[10]] * (ep - 4)
            yield name, 0, [b * ALIGN for r in ranks for b in r + [0] * (home - len(r))]
    if ep == 512:
        # The first transfer changes (9, 17) to (9, 9). Pick expert 0 on the
        # tie, then switch back to expert 1 when the next five blocks leave.
        blocks = [9, 17, 7, 0, 5, 0, 2, 0] + [5, 5] * (ep - 4)
        yield "expert_tie", 0, [b * ALIGN for b in blocks]
        blocks = [510, 510] * 256 + [2, 2] * 256
        yield "repeat_gap", 0, [b * ALIGN for b in blocks]
        blocks = [v for r in range(160) for v in (r + 1, 0)] + [355, 355] * 352
        yield "partial", 0, [b * ALIGN for b in blocks]
        blocks = [810, 810] * 256 + [0, 0] * 256
        yield "wide_gap", 0, [b * ALIGN for b in blocks]


@dataclass
class Plan:
    output: list
    records: list
    peak: int
    cut: int
    initial_peak: int
    initial_target: int
    target: int
    raises: int


def reference(counts, ep, bp):
    """Full scan of eligible donors. No masks, cached keys or final-peak reconstruction."""
    experts = 64 if ep == 8 else EXPERTS
    validate(counts, experts)
    if ep not in (8, *EPS) or not 0 <= bp <= 10000:
        raise ValueError("invalid EP or tolerance")
    home = experts // ep
    blocks = [(x + ALIGN - 1) // ALIGN for x in counts]
    loads = [sum(blocks[i:i + home]) for i in range(0, experts, home)]

    def largest(r):
        return max(range(r * home, (r + 1) * home), key=blocks.__getitem__)

    choices = [largest(r) for r in range(ep)]
    remaining = sum(loads)
    lower = (remaining + ep - 1) // ep
    initial_target = target = lower + lower * bp // 10000
    initial_peak = peak = max(loads)
    live = list(range(ep))
    records = []
    cut = raises = 0
    while len(live) > 1 and peak > target:
        dst = min(live, key=loads.__getitem__)
        gap = target - loads[dst]
        if gap <= 0:
            break
        winner = None
        for r in live:
            surplus = loads[r] - target
            if surplus <= 0:
                continue
            take = min(gap, blocks[choices[r]])
            key = (take, take == gap == surplus, surplus, -r)
            if winner is None or key > winner:
                winner = key
        if winner is None:
            break
        donor = -winner[3]
        take = winner[0]
        e = choices[donor]
        records.append((dst, loads[donor], e, take))
        blocks[e] -= take
        choices[donor] = largest(donor)
        loads[donor] -= take
        loads[dst] += take
        live.remove(dst)
        remaining -= loads[dst]
        new_target = (remaining + len(live) - 1) // len(live)
        if new_target > target:
            target = new_target
            raises += 1
        current_peak = max(loads)
        if current_peak < peak:
            peak = current_peak
            cut = len(records)

    output = [-1] * ep + [0] * ep
    for dst, _, e, take in records[:cut]:
        output[dst] = e
        output[ep + dst] = take
    return Plan(output, records, peak, cut, initial_peak, initial_target, target, raises)
