"""CPU setup for an isolated source rank. Neither torch nor deep_ep is imported."""

import sys
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from route_workloads import generate  # noqa: E402

CHANNELS = 32
GUARD = 32
VARIANTS = (
    "A_original", "B_scalar16", "C_uint2_32", "D_uint2_16", "E_flat_uint2", "F_uint4", "G_shuffle", "H_flat_scalar",
)
PATHS = ("direct", "self", "helper", "sender")
# Snapshot of the FP8 dispatch P/W profiles at ae5af94 for the shapes exercised below.
PROFILES = {
    4: ((1, 1), (1, 2)),
    8: ((2, 2), (1, 1)),
    16: ((2, 1), (4, 2)),
    32: ((4, 1), (4, 1)),
    256: ((32, 1), (8, 1)),
    512: ((64, 1), (16, 1)),
}


@dataclass(frozen=True)
class Case:
    tokens: int
    hidden: int
    aiv: int
    pattern: str
    ep: int = 1
    path: str = "direct"
    layout: str = "row"
    slots: int = 1

    @property
    def cols(self):
        return self.hidden // 128

    @property
    def profile(self):
        if self.path == "direct":
            return 1, 1, self.aiv
        p, w = PROFILES[self.ep][int(self.aiv == 32)]
        if self.hidden <= 2048 and self.aiv == 32:
            if self.ep == 8:
                w = 2
            if self.ep == 16:
                p = 2
        senders = ((self.ep - 2) // p + 1) * w
        helpers = self.aiv - senders
        if self.path == "self":
            return p, w, helpers if helpers > 2 else self.aiv
        return p, w, helpers or senders

    @property
    def experts(self):
        return min(1024, self.ep * 32) if self.ep > 1 else 0

    def implementation(self, variant):
        width = (1, 1, 2, 2, 2, 4, 2, 1)[variant]
        if width > 1 and (self.layout != "row" or self.cols % width):
            return 0
        return variant


def routed_cases(ep, aiv, hidden, slots, layout="row"):
    case = Case(16384 if ep >= 256 else 4096, hidden, aiv, "top8", ep, "self", layout, slots)
    yield case
    p, w, _ = case.profile
    helpers = aiv - ((ep - 2) // p + 1) * w
    yield replace(case, path="helper" if helpers else "sender")


def scalar_cases(slots):
    # Isolate one restriction at a time. Odd widths use ordinary contiguous rows.
    views = (("column", 2816), ("column", 7168), ("row", 2944), ("row", 7040), ("offset", 2816), ("offset", 7168))
    for aiv in (8, 32):
        for tokens in (4096, 16384):
            for layout, hidden in views:
                yield Case(tokens, hidden, aiv, "random", layout=layout, slots=slots)
        for ep in PROFILES:
            for layout, hidden in views:
                yield from routed_cases(ep, aiv, hidden, slots, layout)


def matrix(suite, cache):
    # Exercise tail rows and fallback separately from the performance ranking.
    for layout in ("column", "offset", "broadcast"):
        yield Case(131, 2816, 8, "random", layout=layout)
    yield Case(131, 2944, 8, "sorted")  # 23 words
    for slots in {"both": (1, 4), "fixed": (1,), "rotate": (4,)}[cache]:
        if suite == "scalar":
            yield from scalar_cases(slots)
            continue
        if suite == "smoke":
            yield Case(4096, 2816, 1, "random", slots=slots)
            yield Case(4096, 7168, 8, "sorted", slots=slots)
            shapes, route_hidden = [(4, 8), (8, 8)], (7168,)
        else:
            full = suite == "full"
            hidden = (1536, 2048, 2816, 4096, 6144, 7168, 8192) if full else (2816, 7168)
            for tokens in (4096, 16384) if full else (4096,):
                for h in hidden:
                    for aiv in (1, 8, 32):
                        for pattern in ("contiguous", "random", "sorted"):
                            yield Case(tokens, h, aiv, pattern, slots=slots)
            shapes = (
                [(ep, a) for ep in PROFILES for a in (8, 32)]
                if full
                else [(4, 8), (8, 8), (16, 32), (32, 8), (256, 32), (512, 32)]
            )
            route_hidden = (2816, 6144, 7168) if full else (2816, 7168)
        for ep, aiv in shapes:
            for h in route_hidden:
                yield from routed_cases(ep, aiv, h, slots)


@lru_cache(maxsize=1)
def routes(ep, tokens, experts, seed):
    # Deduplicate each (peer, token) pair, sort by source token within the peer.
    k = 8
    per_rank = experts // ep
    topk = np.asarray(generate(0, tokens, ep, per_rank, k, seed), dtype=np.int32)
    keys = np.unique((topk // per_rank) * tokens + np.arange(tokens, dtype=np.int32)[:, None])
    return np.split(keys % tokens, np.searchsorted(keys, np.arange(1, ep) * tokens))


def routing(case, seed):
    if case.path == "direct":
        n = (case.tokens + 1) // 2
        ids = np.arange(n, dtype=np.int32)
        if case.pattern != "contiguous":
            ids = np.random.default_rng(seed).permutation(case.tokens)[:n].astype(np.int32)
            if case.pattern == "sorted":
                ids.sort()
        groups = np.array_split(ids, case.aiv)
        stride = (len(groups[0]) + 7) // 8 * 8
        plan = np.full((1, CHANNELS, stride), -1, np.int32)
        counts = np.zeros((1, CHANNELS), np.int32)
        for ch, segment in enumerate(groups):
            plan[0, ch, : len(segment)] = segment
            counts[0, ch] = len(segment)
        return plan, counts.cumsum(axis=1, dtype=np.int32), [ids]

    by_peer = routes(case.ep, case.tokens, case.experts, seed)
    peers = by_peer[:1] if case.path == "self" else by_peer
    length = (case.tokens + CHANNELS - 1) // CHANNELS
    plan = np.full((len(peers), CHANNELS, (length + 7) // 8 * 8), -1, np.int32)
    prefix = np.empty((len(peers), CHANNELS), np.int32)
    for peer, ids in enumerate(peers):
        ends = np.searchsorted(ids, np.arange(1, CHANNELS + 1) * length)
        prefix[peer] = ends
        start = 0
        for ch, end in enumerate(ends):
            plan[peer, ch, : end - start] = ids[start:end]
            start = end
    return plan, prefix, peers if case.path == "self" else peers[1:]


def prepare(case, seed):
    plan, prefix, ids = routing(case, seed)
    offset = int(case.layout == "offset")
    words = case.tokens * case.cols
    pitch = (words + offset + 31) // 32 * 32
    # Independent data for every slot, including special FP32 encodings.
    src = np.random.default_rng(seed + 1).integers(0, 2**32, (case.slots, pitch), dtype=np.uint32)
    data = src[:, offset : offset + words]
    data[:, :4] = [0x80000000, 0x7FC01234, 0x7F800000, 0xFFFFFFFF]
    if case.layout == "column":
        view = data.reshape(case.slots, case.cols, case.tokens).transpose(0, 2, 1)
        ts, cs = 1, case.tokens
    else:
        view = data.reshape(case.slots, case.tokens, case.cols)
        ts, cs = case.cols, 1
        if case.layout == "broadcast":
            view = np.broadcast_to(view[:, :1, :], view.shape)
            ts = 0
    rows = sum(map(len, ids))
    golden = np.full((case.slots, rows * case.cols + 2 * GUARD * len(ids)), 0xA5A5A5A5, np.uint32)
    pos = 0
    for selected in ids:
        size = len(selected) * case.cols
        golden[:, pos + GUARD : pos + GUARD + size] = view[:, selected, :].reshape(case.slots, size)
        pos += size + 2 * GUARD
    p, w, cores = case.profile
    config = (
        PATHS.index(case.path),
        cores,
        plan.shape[0],
        p,
        w,
        case.tokens,
        case.cols,
        offset,
        ts,
        cs,
        plan.shape[-1],
        case.slots,
    )
    return config, src, plan, prefix, golden, rows
