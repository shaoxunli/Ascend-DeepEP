"""Synthetic fixtures are confined to temporary directories. No NPU results are simulated in a real run."""

import contextlib
import csv
import io
import tempfile
from pathlib import Path

from suite import digest, require, save, load, supported, OPS, WORLD
from aggregate import HOST_FIELDS, compare
from tensor_probe import parse_events
from workload import routes_for, ledger
from stage_metrics import _validate_block, STAGES
from report import generate


def profile(c, arm, op, rank, n):
    fresh, combine = op.startswith("fresh"), op.startswith("combine")
    old = c["api"] == "v1" and arm == "A"
    names = []
    if combine:
        if c["expand"]:
            names += ["unpermute_kernel"]
        if c["combine_notify"]:
            names += ["cached_notify_combine_kernel"]
        names += (
            ["direct_combine_udma_kernel"]
            if old
            else ["direct_combine_udma_comm_kernel", "direct_combine_udma_reduce_kernel"]
        )
    else:
        if fresh:
            names += [
                "dispatch_layout_kernel" if old else "dispatch_layout_simt_kernel",
                "notify_dispatch_kernel",
            ]
        else:
            names += ["cached_notify_dispatch_kernel"]
        names += ["direct_dispatch_udma_kernel"]
        if c["expand"]:
            names += ["permute_kernel"]
    rows = []
    for i in range(n):
        for j, name in enumerate(names):
            aiv = (
                64
                if STAGES[name] in ("permute", "unpermute")
                else c["num_channels"]
                if name == "notify_dispatch_kernel"
                else c["num_aiv"]
            )
            duration = (10 + rank + i) * (2 if arm == "A" else 1)
            rows.append(
                {
                    "Name": name,
                    "Duration(us)": str(duration),
                    "Start Time(us)": str(1000 * i + j * 40 + 1),
                    "Block Num": str(aiv),
                    "Device_id": str(rank),
                    "Step Id": "1",
                }
            )
    return _validate_block(
        "fixture",
        OPS[op],
        c["expand"],
        n,
        rank,
        c["num_aiv"],
        c["api"],
        c["num_channels"],
        64,
        64,
        None if old else c["num_aiv"],
        None,
        rows,
        [],
        [(i * 1000, i * 1000 + 990) for i in range(n)],
        [],
        [],
        0,
        True,
        c["combine_notify"],
    )


def fixture(root):
    from run import build_plan, arguments

    cfg = build_plan(
        arguments(["--suite", "smoke", "--samples", "2", "--diagnostic-samples", "1", "--aa-runs", "1"])
    )
    for c in cfg["cases"]:
        c["num_tokens"] = 5
    cfg["identities"] = {arm: {"idx_bytes": 8, "fixture": arm} for arm in "AB"}
    cfg["plan_hash"] = digest(cfg)
    save(root / "plan.json", cfg)
    for run in cfg["runs"]:
        arm = run["arm"]
        work = root / run["name"]
        save(work / "exit.json", dict(code=0))
        for rank in range(WORLD):
            save(
                work / f"identity{rank}.json",
                dict(
                    rank=rank,
                    device=rank,
                    model="SELFTEST",
                    selected="global_clos",
                    worker=cfg["identities"][arm],
                    plan_hash=cfg["plan_hash"],
                    libraries={"libshmem.so": arm, "libdeepep_clos_kernels.so": arm},
                ),
            )
            for c in cfg["cases"]:
                prefix = work / c["id"] / f"rank{rank}"
                routes = routes_for(c)
                save(
                    prefix / "identity.json",
                    dict(
                        rank=rank,
                        device=rank,
                        case=c,
                        arm=arm,
                        local_aiv=64,
                        device_aiv=64,
                        hint=123,
                        harness=cfg["harness"],
                        route=digest(routes),
                        plan_hash=cfg["plan_hash"],
                    ),
                )
                save(prefix / "input_routes.json", routes[rank])
                ops = [o for o in OPS if supported(c, arm, o)]
                extra = ["snapshot"] if c["api"] == "v2" else []
                save(
                    prefix / "precision.json",
                    dict(passed=True, checks=ops + extra + ["retained"], reuse_iterations=0),
                )
                save(prefix / "complete.json", dict(ok=True))
                for op in ops:
                    data = dict(
                        bytes=ledger(c, op, routes, rank, 8),
                        profile=profile(c, arm, op, rank, 2),
                        clean=[
                            dict(api_wall_us=45 + rank + i, caller_us=40 + i, submit_us=11 + i)
                            for i in range(2)
                        ],
                        allocation=dict(
                            timer="fixture",
                            samples=[
                                dict(
                                    alloc_requests=9 if arm == "A" else 6,
                                    aten_alloc_calls=6,
                                    alloc_bytes=4096,
                                    tensor_host_us=12,
                                )
                            ],
                            warnings=[],
                        ),
                    )
                    if op.startswith("fresh") and c["api"] == "v2":
                        data["host_diag"] = [dict(mapped_counts=1, **{k: 1 for k in HOST_FIELDS})]
                    if op.startswith("fresh") or op == "cached_w":
                        data["metadata_pack_storage"] = "shmem" if arm == "B" or op == "cached_w" else "tensor"
                    save(prefix / op / "result.json", data)
    return cfg


def test():
    from run import build_plan, arguments

    for suite in ("smoke", "standard", "full"):
        cfg = build_plan(arguments(["--suite", suite]))
        print(f"{suite}: {len(cfg['cases'])} cases, {len(cfg['runs'])} launches")
    events = [
        ("ep4_alloc/-1", 1, 0, 3),
        ("aten::empty", 1, 1, 2),
        ("ep4_alloc/0", 1, 10, 22),
        ("aten::empty_like", 1, 11, 15),
        ("aten::empty_strided", 1, 12, 14),
        ("aten::empty", 1, 17, 19),
        ("aten::empty", 2, 10, 20),
    ]
    row = parse_events(events, 1)[0]
    require(row["aten_alloc_calls"] == 2 and row["tensor_host_us"] == 6, "nested factory double-count")
    for c in cfg["cases"]:
        if not c["combine_notify"]:
            for arm in "AB":
                d = profile(c, arm, "combine", 0, 2)
                require("cached_notify_combine_kernel" not in d["kernel_sequence"], "embedded Notify")
    with tempfile.TemporaryDirectory(prefix="ep4_synthetic_") as tmp:
        root = Path(tmp)
        cfg = fixture(root)
        with contextlib.redirect_stdout(io.StringIO()):
            require(generate(root) == 0, f"unexpected incomplete report {load(root / 'summary.json')}")
        with (root / "comparison.csv").open(encoding="utf-8-sig") as fp:
            rows = {(r["case"][:2], r["op"], r["metric"]): r for r in csv.DictReader(fp)}
        notify = rows["v2", "fresh", "notify_us_p50"]
        require(float(notify["A"]) == 27 and float(notify["delta_pct"]) == -50, "worst-rank P50")
        require(rows["v1", "combine", "logical_GBps_rank"]["state"] == "仅 PR", "fused bandwidth")
        require(rows["v1", "combine", "combine_total_us_p50"]["delta_pct"] == "0.0", "matched scope")
        require(not rows["v1", "cached_w", "api_wall_us_p50"]["A"], "unsupported metric")
        require(float(rows["v2", "fresh", "logical_GBps_rank"]["delta_pct"]) == 100, "bandwidth rate")
        require(float(rows["v2", "fresh", "alloc_requests"]["abs_delta"]) == -3, "allocator count")
        require(float(rows["v1", "fresh", "api_wall_us_p95"]["A"]) == 48.95, "API timing")
        require(load(root / "summary.json")["golden_pass"] == 40, "precision count")
        require("SELFTEST" in (root / "report.html").read_text(encoding="utf-8"), "HTML report")
        prefix = root / "b01_2B" / cfg["cases"][1]["id"] / "rank3"

        def broken(path, corrupt):
            original = load(path)
            obj = load(path)
            corrupt(obj)
            save(path, obj)
            with contextlib.redirect_stdout(io.StringIO()):
                require(generate(root) != 0, f"bad fixture went through {path}")
            save(path, original)

        broken(prefix / "input_routes.json", lambda x: x.pop())
        broken(prefix / "precision.json", lambda x: x.update(passed=False))
        broken(prefix / "identity.json", lambda x: x.update(rank=1))
        broken(prefix / "fresh/result.json", lambda x: x["clean"].pop())
        broken(prefix / "fresh/result.json", lambda x: x["bytes"].update(logical=0))
        broken(prefix / "fresh/result.json", lambda x: x["allocation"]["samples"][0].pop("tensor_host_us"))
        (prefix / "complete.json").unlink()
        with contextlib.redirect_stdout(io.StringIO()):
            require(generate(root) != 0, "missing rank accepted")
        series = {r["name"]: v for r, v in zip(cfg["runs"], [10.0, 10.0, 9.0, 9.0, 13.0])}
        require(compare(series, cfg["runs"], "notify_us_p50")["state"] == "待定", "drift not respected")
    print(
        "PASS: shared matrix, profiler stages, A/A and ABBA, offline HTML/CSV, nested tensor scopes,"
        " missing rank, precision, routing, byte and sample checks. No NPU was used."
    )
