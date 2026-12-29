"""Replay one real source TopK and the peer rows of an AllGather on one NPU."""

import ctypes as ct
import math
import statistics

import numpy as np

from workloads import ALIGN, DISTRIBUTIONS, EXPERTS, edges, synthetic

CORES, TOKENS, K = 32, 8192, 8
CONTROL = ("balanced", "at_limit", "over_limit")
STATUS = 8


def controls(ep, cases):
    """Fixed-size inputs around the 512 + floor(1% * 512) = 517 block boundary."""
    for i in range(cases):
        for name, blocks in zip(CONTROL, (0, 5, 6)):
            counts = [ep * 64] * EXPERTS
            hot = (37 * i) % EXPERTS
            cold = (hot + EXPERTS // 2) % EXPERTS
            counts[hot] += blocks * ALIGN
            counts[cold] -= blocks * ALIGN
            yield name, i, counts


def inputs(args, ep):
    if args.workload == "edge":
        yield from controls(ep, 1)
        for name, i, counts in edges(ep):
            # Some planner-only stress cases exceed the number of unique routes
            # representable by ep sources with 8192 tokens and eight slots each.
            if name != "balanced" and max(counts) <= ep * TOKENS and sum(counts) <= ep * TOKENS * K:
                yield name, i, counts
        for tokens in (1, 31, 33, 129, 8191):
            # Use a real sparse TopK with only one valid unique expert per token.
            yield "masked", tokens, [tokens * ep] + [0] * (EXPERTS - 1)
        # Concentrate every token on the same eight experts. Check all eight
        # possible source cut positions in a group, including the last source.
        hot = [0] * EXPERTS
        for expert in (0, 1, 255, 256, 511, 512, 1022, 1023):
            hot[expert] = TOKENS * ep
        for rank in range(ep - 8, ep):
            yield "hot_topk", rank, hot.copy()
    elif args.workload == "all":
        # Interleave modes to catch stale mappings across successive batches.
        series = [synthetic(ep, k, args.cases) for k in range(len(DISTRIBUTIONS))]
        control = (x for x in controls(ep, args.cases) if x[0] != "over_limit")
        for _ in range(args.cases):
            yield next(control)
            yield next(series[0])
            yield next(control)
            for stream in series[1:]:
                yield next(stream)
    elif args.workload in CONTROL:
        yield from (x for x in controls(ep, args.cases) if x[0] == args.workload)
    else:
        yield from synthetic(ep, DISTRIBUTIONS.index(args.workload), args.cases)


def make_batch(ep, name, index, counts):
    """Decompose the old global oracle into valid rank histograms without changing it."""
    rank = index if name == "hot_topk" else (0, ep - 1, ep // 2)[index % 3]
    rng = np.random.default_rng(7831 + index + 99991 * ep)
    values = np.asarray(counts, dtype=np.int64)
    # Round-robin across ranks, continuing at the previous expert's remainder.
    start = (np.cumsum(values) - values) % ep
    dist = (np.arange(ep)[:, None] - start) % ep
    table = np.ascontiguousarray(values // ep + (dist < values % ep), dtype=np.int32)
    if not np.array_equal(table.sum(axis=0), values):
        raise ValueError("invalid simulated AllGather")
    if np.max(table) > TOKENS or np.max(table.sum(axis=1)) > TOKENS * K:
        raise ValueError("impossible source histogram for unique TopK")
    local = table[rank]
    tokens = 0 if name == "empty" else index if name == "masked" else TOKENS
    # A run of at most 'tokens' equal IDs touches each token at most once.
    routes = np.full(tokens * K, -1, dtype=np.int64)
    experts = rng.permutation(EXPERTS)
    routes[:int(local.sum())] = np.repeat(experts, local[experts])
    topk = routes.reshape(K, tokens).T.copy()
    rng.shuffle(topk, axis=0)
    topk = rng.permuted(topk, axis=1)
    if not np.array_equal(np.bincount(topk[topk >= 0], minlength=EXPERTS), local):
        raise ValueError("incorrect local TopK")
    return rank, np.ascontiguousarray(topk), table


def golden(topk, table, rank):
    # Independent CPU reconstruction from token order, not the device's lane order.
    expected = np.zeros((CORES + 3, EXPERTS), dtype=np.int32)
    for b in range(CORES):
        first, last = (b * len(topk)) // CORES, ((b + 1) * len(topk)) // CORES
        ids = topk[first:last]
        expected[b + 1] = expected[b] + np.bincount(ids[ids >= 0], minlength=EXPERTS)
    if not np.array_equal(expected[CORES], table[rank]):
        raise ValueError("routed input and local source row disagree")
    expected[CORES + 1] = table.sum(axis=0)
    expected[CORES + 2] = table[:rank].sum(axis=0)
    return expected


def verify(field, actual, expected):
    bad = np.flatnonzero(actual.ravel() != expected.ravel())
    if len(bad):
        i = int(bad[0])
        raise ValueError(f"{field}: {len(bad)} mismatches, first {np.unravel_index(i, actual.shape)} "
                         f"got {actual.flat[i]}, expected {expected.flat[i]}")


def run_case(device, args, row, counts, plan):
    ep, bp = row["ep"], row["tolerance_bp"]
    rank, topk, peers = make_batch(ep, row["workload"], row["case"], counts)
    expected = golden(topk, peers, rank)
    blocks = sum((n + ALIGN - 1) // ALIGN for n in counts)
    triggered = plan.initial_peak > plan.initial_target
    status = [plan.initial_target, blocks, plan.initial_peak, int(triggered), 0, 0, 0, 0]
    row.update(rank=rank, tokens=len(topk), triggered=int(triggered), replay="single_device_no_collective")
    if device is None:
        return
    lib, ctx = device
    lib.planner_pipeline.argtypes = [ct.c_void_p] + [ct.c_int] * 4 + [ct.c_void_p] * 2 + [ct.c_int] * 3 + [ct.c_void_p] * 3
    lib.planner_pipeline.restype = ct.c_int
    peers[rank].fill(-1)
    times = np.empty(args.samples, dtype=np.float32)
    actual = np.empty((args.samples, 2 * ep + STATUS), dtype=np.int32)
    stats = np.empty((args.samples, *expected.shape), dtype=np.int32)
    if lib.planner_pipeline(ctx, ep, bp, rank, len(topk), topk.ctypes.data, peers.ctypes.data,
                            args.warmup, args.iterations, args.samples, times.ctypes.data,
                            actual.ctypes.data, stats.ctypes.data):
        raise RuntimeError("ACL statistics/planner benchmark failed")
    for i in range(args.samples):
        verify(f"interval {i} block prefixes/local/global/source offset", stats[i], expected)
        verify(f"interval {i} gate", actual[i, 2 * ep:], np.asarray(status))
        verify(f"interval {i} mapping and quotas", actual[i, :2 * ep], np.asarray(plan.output))
    if any(not math.isfinite(v) or v <= 0 for v in times):
        raise RuntimeError("invalid pipeline event time")
    row["event_us"] = statistics.median(times.tolist())
    row["event_samples_us"] = " ".join(f"{t:.5f}" for t in times)
