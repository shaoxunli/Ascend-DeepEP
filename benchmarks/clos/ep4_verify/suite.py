"""Shared EP4 contract. Runs on the control host without torch."""

import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "shared"))
WORLD = 4
REVS = {"A": "1926aa05376da3b4125e863965e260bb09f0dc62", "B": "3bfc03608e29551d50ef7d4756700dad19c36ad1"}
PINS = {"A": "5dd4c3710b5a272f97ca18240472e1fe50635c7a", "B": "ea8f263a524a8307641b3cb00ae26dab9e92981a"}
OPS = {
    "fresh": "dispatch",
    "fresh_w": "dispatch",
    "cached": "cached-dispatch",
    "cached_w": "cached-dispatch-weighted",
    "combine": "combine_unweighted",
    "combine_w": "combine_weighted",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp." + str(os.getpid()))
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read(path):
    return Path(path).read_text(encoding="utf-8-sig")


def load(path):
    return json.loads(read(path))


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as fp:
        for block in iter(lambda: fp.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def harness_hash():
    return digest(
        {str(p.relative_to(HERE)): file_sha(p) for pat in ("*.py", "shared/*.py") for p in HERE.glob(pat)}
    )


def supported(c, arm, op):
    return not (arm == "A" and c["api"] == "v1" and (op == "cached_w" or c["num_channels"] != c["num_aiv"]))


def case(
    api,
    t,
    h,
    k,
    d,
    n,
    expand=0,
    dtype="bf16",
    route="uniform",
    experts=256,
    operations=None,
    copy=True,
    allocation_stream=False,
    stress=0,
    seed=20260823,
    combine_notify=True,
):
    require(api in ("v1", "v2") and dtype in ("bf16", "fp8"), "invalid api or dtype")
    require(route in ("uniform", "hot", "masked", "opposite", "local", "zero_recv", "group"), "unknown route")
    require(
        t > 0 and h > 0 and h % 128 == 0 and experts > 0 and experts % 4 == 0 and 1 <= k <= min(128, experts),
        "invalid T/H/K/E",
    )
    require(all(8 <= a <= 64 and a % 2 == 0 for a in (n, d)), "invalid AIV count")
    require(api != "v1" or copy, "V1 does not have the V2 snapshot override")
    require(all(type(flag) is bool for flag in (copy, allocation_stream, combine_notify)), "invalid boolean")
    require(expand in (0, 1) and stress >= 0, "invalid expand or stress")
    if route in ("opposite", "local", "zero_recv"):
        require(k <= experts // WORLD, "single destination route requires K <= E/4")
    ops = list(OPS if operations is None else operations)
    require(len(set(ops)) == len(ops) and set(ops) <= OPS.keys(), "bad operations")
    tag = f"{api}_t{t}_h{h}_k{k}_e{experts}_d{d}_n{n}_x{int(expand)}_{dtype}_{route}"
    if not copy:
        tag += "_borrow"
    if allocation_stream:
        tag += "_commalloc"
    if not combine_notify:
        tag += "_defaultcombine"
    return dict(
        id=tag,
        api=api,
        num_tokens=t,
        hidden=h,
        num_topk=k,
        num_aiv=d,
        num_channels=n,
        expand=bool(expand),
        dtype=dtype,
        route=route,
        experts_per_rank=experts // 4,
        seed=seed,
        ep_size=WORLD,
        expert_alignment=1,
        operations=ops,
        copy=copy,
        allocation_stream=allocation_stream,
        stress=stress,
        combine_notify=combine_notify,
    )


def matrix(suite, limit):
    items = {}

    def add(*args, **kw):
        c = case(*args, **kw)
        if c["id"] in items:
            old = items[c["id"]]
            old["operations"] = list(dict.fromkeys(old["operations"] + c["operations"]))
            old["stress"] = max(old["stress"], c["stress"])
        else:
            items[c["id"]] = c

    if suite == "smoke":
        for api in ("v1", "v2"):
            add(api, 129, 2816, 2, 8, 8 if api == "v1" else 32, int(api == "v2"))
        return list(items.values())
    for api in ("v1", "v2"):
        for x in (0, 1):
            add(api, 129, 2816, 2, 8, 8, x)
            add(api, 4096, 2816, 8, 8, 8, x)
            add(api, 4096, 2816, 8, 8, 8, x, combine_notify=False, operations=["combine", "combine_w"])
            add(api, 8192, 6144, 8, 32, 32, x)
        add(api, 129, 6144, 8, 32, 32, 1, "fp8")
        add(api, 129, 2816, 8, 8, 8, route="opposite", operations=[], stress=8)
        add(api, 257, 2816, 1, 32, 32, route="masked", operations=[])
        add(api, 17, 2816, 4, 8, 8, 1, route="zero_recv", operations=[])
        add(api, 255, 2816, 8, 8, 8, 1, route="hot", operations=[], allocation_stream=True)
    for n in (8, 16, 32, 64):
        if n <= limit:
            add("v2", 4096, 2816, 8, 8, n, operations=["fresh", "fresh_w"])
    add("v2", 4096, 2816, 8, 8, 32, operations=["fresh_w"], copy=False)
    add("v1", 4096, 2816, 8, 8, 32, operations=["fresh", "fresh_w"])
    if suite == "full":
        for api in ("v1", "v2"):
            for d in (8, 32):
                for x in (0, 1):
                    for t in (4096, 8192, 16384):
                        for h in (2816, 6144, 7168):
                            add(api, t, h, 8, d, d, x)
                    for t, h in ((4096, 2816), (8192, 6144)):
                        add(api, t, h, 8, d, d, x, "fp8")
            for k in (1, 2, 4):
                add(api, 8192, 6144, k, 8, 8, operations=["fresh_w", "combine", "combine_w"])
            for t, k, route in (
                (1, 1, "local"),
                (127, 8, "opposite"),
                (128, 16, "group"),
                (256, 8, "masked"),
                (257, 2, "hot"),
            ):
                add(
                    api,
                    t,
                    2816,
                    k,
                    32,
                    32,
                    1,
                    route=route,
                    operations=[],
                    stress=1000 if route == "opposite" else 0,
                )
        for n in (8, 16, 32, 64):
            if n <= limit:
                for t in (129, 8192):
                    add("v2", t, 2816, 8, 8, n, operations=["fresh_w"])
        for e in (128, 256, 1024):
            for route in ("uniform", "hot"):
                add("v2", 8192, 2816, 8, 8, 32, experts=e, route=route, operations=["fresh_w"])
        add("v2", 8192, 2816, 2, 8, 32, operations=["fresh_w"])
        for x in (0, 1):
            for t, h, k, d in ((129, 2816, 2, 8), (4096, 2816, 8, 8), (8192, 6144, 8, 32)):
                add("v2", t, h, k, d, d, x, copy=False, operations=["fresh", "fresh_w"])
    return list(items.values())


def schedule(aa, blocks):
    require(aa >= 0 and blocks >= 1, "invalid A/A or ABBA count")
    return [dict(name=f"aa{i + 1:02}_A", arm="A", block=0, slot=i + 1) for i in range(aa)] + [
        dict(name=f"b{b:02}_{i}{a}", arm=a, block=b, slot=i)
        for b in range(1, blocks + 1)
        for i, a in enumerate("ABBA", 1)
    ]
