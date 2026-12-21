"""Single-node worker. One identical copy is launched by torchrun for either installation."""

import argparse
import datetime
import gc
import hashlib
import os
import platform
import shutil
import tempfile
import time
import traceback
from pathlib import Path

from suite import HERE, WORLD, OPS, file_sha, harness_hash, load, require, save, supported
from workload import Workload, make_buffer
from tensor_probe import diagnose, lifetime, fallback


def machine_identity(arm, expected_root=None):
    import deep_ep
    import torch
    import torch_npu
    from deep_ep.backends.direct import topk_idx_t
    from deep_ep.backends.direct.config import _CATLASS_ARCH, _MAX_NUM_AIV

    package = Path(deep_ep.__file__).resolve().parent
    if expected_root:
        require(package == Path(expected_root).resolve() / "deep_ep", f"wrong wheel loaded from {package}")
    expected = load(HERE / "sources.json")[arm]
    observed = {
        k: hashlib.sha256((package / k).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for k in expected
    }
    require(
        observed == expected,
        f"source fingerprint mismatch for {arm}: {package}. Check installed wheel/PYTHONPATH",
    )
    cfg = package / "backends/direct/lib/platform_config.txt"
    return dict(
        path=str(package),
        sources=observed,
        harness=harness_hash(),
        machine=platform.node(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        torch_npu=str(torch_npu.__version__),
        idx_bytes=torch.empty((), dtype=topk_idx_t).element_size(),
        platform_cfg=cfg.read_text().strip() if cfg.exists() else None,
        arch=_CATLASS_ARCH,
        build_aiv_limit=_MAX_NUM_AIV,
        settings={
            k: v
            for k, v in os.environ.items()
            if k.startswith("DEEPEP_CLOS_")
            or k
            in (
                "PYTORCH_NPU_ALLOC_CONF",
                "ASCEND_LAUNCH_BLOCKING",
                "ASCEND_SLOG_PRINT_TO_STDOUT",
                "TASK_QUEUE_ENABLE",
            )
        },
        jit=(package / "jit/direct/common/types.h").exists(),
        visible=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        device_count=torch.npu.device_count(),
    )


def libraries():
    libs = {}
    for row in Path("/proc/self/maps").read_text().splitlines():
        parts = row.split(maxsplit=5)
        if len(parts) != 6:
            continue
        p = Path(parts[-1])
        if ".so" in p.name and any(
            k in str(p).lower() for k in ("deep_ep", "deepep", "libshmem", "libascendcl", "libhcomm", "libhccl")
        ):
            if p.is_file() and str(p) not in libs:
                libs[str(p)] = file_sha(p)
    require(
        any("shmem" in Path(p).name for p in libs) and any("kernel" in Path(p).name for p in libs),
        "could not identify active SHMEM and kernel binaries",
    )
    return libs


def host_diag(torch, fn, wait, align, n):
    from deep_ep.backends.direct._native import load_native_module

    native = load_native_module()
    native.take_dispatch_host_timings()
    fields = native.dispatch_host_timing_fields
    env = "DEEPEP_CLOS_DISPATCH_HOST_TIMING"
    old = os.environ.get(env)
    os.environ[env] = "1"
    try:
        for _ in range(n):
            align()
            result = fn()
            wait(result)
            torch.npu.synchronize()
            native.complete_dispatch_host_timing()
            del result
        values = native.take_dispatch_host_timings()
    finally:
        if old is None:
            os.environ.pop(env, None)
        else:
            os.environ[env] = old
    require(len(values) == n, "incomplete V2 host timing")
    result = []
    for raw in values:
        r = dict(zip(fields, raw))
        out = {"mapped_counts": int(r["mapped_counts"])}
        for key, start, end in (
            ("api_to_notify_us", "api_entry", "notify_submitted"),
            ("wait_total_us", "count_wait_begin", "total_observed"),
            ("wait_experts_us", "total_observed", "counts_observed"),
            ("notify_to_counts_us", "notify_submitted", "counts_observed"),
            ("counts_to_outputs_us", "counts_observed", "output_ready"),
        ):
            require(0 < r[start] <= r[end], f"invalid {key} timing")
            out[key] = (r[end] - r[start]) / 1000.0
        result.append(out)
    return result


def run_op(torch, dist, w, op, directory, cfg, device, align):
    import profiling
    from stage_metrics import ProfileSamples, PROFILE_GUARD_ITERS, parse_profile
    from deep_ep.backends.direct._native import load_native_module

    fn, wait = w.functions()[op], profiling._consume_profile_result
    a = w.a
    # Warm-up does not enter any profiler or the clean elapsed-time arrays.
    dist.barrier()
    for _ in range(cfg["warmup"]):
        align()
        result = fn()
        wait(result)
        torch.npu.synchronize()
        del result
    clean = []
    for _ in range(cfg["samples"]):
        start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        align()
        start.record()
        t0 = time.perf_counter_ns()
        result = fn()
        t1 = time.perf_counter_ns()
        wait(result)
        end.record()
        end.synchronize()
        t2 = time.perf_counter_ns()
        elapsed = float(start.elapsed_time(end)) * 1000
        require(elapsed > 0 and 0 < t0 <= t1 <= t2, "invalid caller timing")
        clean.append(dict(caller_us=elapsed, submit_us=(t1 - t0) / 1e3, api_wall_us=(t2 - t0) / 1e3))
        del result

    info = {"bytes": w.ledgers[op], "clean": clean}
    if op in ("fresh", "fresh_w", "cached_w"):
        native = load_native_module()
        channel = bool(native.last_dispatch_channel_metadata())
        opts = (
            int(native.last_dispatch_metadata_options())
            if hasattr(native, "last_dispatch_metadata_options")
            else None
        )
        pack = "off"
        if channel:
            if op == "cached_w":
                pack = "shmem" if opts is not None and opts & 1 else "unknown"
            else:
                pack = "shmem" if w.arm == "B" and opts is not None and opts & 8 else "tensor"
        info.update(metadata_pack_storage=pack, channel_metadata=channel, pack_flags=opts)
    # Calibration and creation timing do not run under the device profiler.
    diag = cfg["diagnostic_samples"]
    info["allocation"] = diagnose(torch, fn, wait, align, diag)
    needs_fallback = [None] * WORLD
    dist.all_gather_object(
        needs_fallback, any("tensor_host_us" not in sample for sample in info["allocation"]["samples"])
    )
    if any(needs_fallback):
        fallback(torch, fn, wait, align, info["allocation"], directory)
    info["lifetime"] = lifetime(torch, fn, wait, align, a.api, op, a.expand)
    if a.api == "v2" and op in ("fresh", "fresh_w"):
        info["host_diag"] = host_diag(torch, fn, wait, align, diag)
    save(directory / "pending.json", info)
    dist.barrier()
    a.profile_warmup, a.profile_iters = cfg["warmup"], cfg["samples"]
    a.profile_dir = tempfile.mkdtemp(prefix="profile_", dir=directory)
    try:
        profiling._profile_operator(
            w.rank,
            a,
            OPS[op],
            fn,
            sample_callback=ProfileSamples(torch),
            guard_iters=PROFILE_GUARD_ITERS,
            synchronize_each_iteration=True,
            before_iteration=align,
        )
    except profiling._ProfileComplete:
        pass
    # All runs align before every marker, including legacy V1. None denotes its fused ABI.
    prof = parse_profile(
        a.profile_dir,
        OPS[op],
        a.expand,
        cfg["samples"],
        device,
        a.num_aiv,
        api=a.api,
        flush_l2_cache=cfg["flush_l2"],
        sample_markers=True,
        all_rank_sync_each_iteration=True,
        notify_aiv=a.num_channels,
        permute_aiv=w.local_sms,
        unpermute_aiv=w.local_sms,
        combine_aiv=None if w.v1 and w.arm == "A" else a.num_aiv,
        separate_notify=a.combine_notify,
    )
    info["profile"] = prof
    prof["retained_export"] = cfg["keep_traces"]
    save(directory / "result.json", info)
    (directory / "pending.json").unlink()
    # Only this call's private temporary export, and only after parsing and saving.
    if not cfg["keep_traces"]:
        capture = Path(a.profile_dir)
        require(
            capture.resolve().parent == directory.resolve() and not capture.is_symlink(),
            "profiler output escaped operation directory",
        )
        shutil.rmtree(capture)
    dist.barrier()


def run_case(torch, dist, c, cfg, arm, rank, device, folder, identity):
    from stage_metrics import L2CacheFlush

    b, hint = make_buffer(c, cfg["huge_pages"])
    require(b.transport == "udma" and getattr(b, "_udma_schedule", "peer") == "peer", "expected UDMA peer")
    w = Workload(c, arm, rank, b)
    prefix = folder / c["id"] / f"rank{rank}"
    save(prefix / "route_load.json", w.stats)
    save(prefix / "input_routes.json", w.a.routes_cpu[rank].tolist())
    save(
        prefix / "identity.json",
        dict(
            arm=arm,
            rank=rank,
            device=device,
            case=c,
            hint=hint,
            local_aiv=w.local_sms,
            device_aiv=int(b._native.num_device_aiv()),
            harness=cfg["harness"],
            route=w.stats["route_sha256"],
            plan_hash=cfg["plan_hash"],
        ),
    )

    def progress(name, passed):
        save(prefix / "precision.json", dict(passed=False, stage=name, checks=passed))

    checks = w.validate(progress)
    if "libraries" not in identity:
        identity["libraries"] = libraries()
        save(folder / f"identity{rank}.json", identity)
    dist.barrier()
    save(prefix / "precision.json", dict(passed=True, checks=checks, reuse_iterations=c["stress"]))
    if not rank:
        print("GOLDEN PASS", c["id"], checks, flush=True)
    flush = L2CacheFlush(torch, b, cfg["flush_l2"])

    def align():
        flush()
        # Both versions expose the same underlying native elastic_barrier. The
        # legacy V1 public barrier instead creates a stream per call.
        torch.npu.synchronize()
        with torch.npu.stream(b.get_comm_stream()):
            b._native.elastic_barrier(1)
        torch.npu.synchronize()

    for op in c["operations"]:
        if not supported(c, arm, op):
            save(prefix / op / "unsupported.json", {"reason": "A/V1 has no weighted Cached Dispatch"})
            continue
        if not rank:
            print("MEASURE", c["id"], op, flush=True)
        run_op(torch, dist, w, op, prefix / op, cfg, device, align)
    torch.npu.synchronize()
    dist.barrier()
    del w, align
    flush = None
    b.destroy()
    b = None
    gc.collect()
    torch.npu.empty_cache()
    dist.barrier()
    save(prefix / "complete.json", {"ok": True})


def execute(args):
    import torch
    import torch_npu  # noqa: F401
    import torch.distributed as dist
    from deep_ep._machine import select

    cfg = load(args.plan)
    arm = args.arm
    rank = int(os.environ["RANK"])
    folder = Path(args.folder)
    require(
        int(os.environ["WORLD_SIZE"]) == WORLD and rank == int(os.environ["LOCAL_RANK"]), "EP4 single node only"
    )
    require(cfg["harness"] == harness_hash(), "test script changed mid-run")
    device = cfg["first_device"] + rank
    torch.set_num_threads(1)
    torch.npu.set_device(device)
    who = machine_identity(arm, os.environ.get("EP4_PACKAGE_ROOT"))
    require(who == cfg["identities"][arm], "worker version changed after preflight")
    dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=cfg["timeout"]))
    selected = select("global_clos" if cfg["explicit"] else "auto", group=dist.group.WORLD)
    require(selected["machine_type"] == "global_clos", f"machine is {selected}; expected global_clos")
    identity = dict(
        worker=who,
        model=torch.npu.get_device_name(device),
        rank=rank,
        device=device,
        selected=selected["machine_type"],
        selection=selected.get("source"),
        plan_hash=cfg["plan_hash"],
    )
    for i, c in enumerate(cfg["cases"]):
        if not supported(c, arm, "fresh"):
            continue
        save(folder / f"state{rank}.json", dict(index=i, case=c["id"], started=time.time()))
        run_case(torch, dist, c, cfg, arm, rank, device, folder, identity)
        save(folder / f"state{rank}.json", dict(index=i, case=c["id"], done=time.time()))
    dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--probe")
    p.add_argument("--arm", choices=("A", "B"), required=True)
    p.add_argument("--plan")
    p.add_argument("--folder")
    args = p.parse_args()
    if args.probe:
        save(args.probe, machine_identity(args.arm, os.environ.get("EP4_PACKAGE_ROOT")))
    else:
        try:
            execute(args)
        except BaseException:
            save(
                Path(args.folder) / f"failure{os.environ.get('RANK', 'unknown')}.json",
                {"traceback": traceback.format_exc()},
            )
            raise
