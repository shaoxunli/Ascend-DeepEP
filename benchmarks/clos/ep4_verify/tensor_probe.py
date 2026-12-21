"""Count NPU allocator requests and time ATen tensor creation in a diagnostic pass.
No patches to torch.empty: tensor factories in libtorch must also be observed.
"""

from collections import Counter
from contextlib import nullcontext
import math

from suite import require

MARK = "ep4_alloc/"
FACTORIES = {
    "aten::empty",
    "aten::empty_strided",
    "aten::empty_with_format",
    "aten::empty_with_format_npu",
    "npu::empty_with_format",
    "npu::empty_strided",
    "aten::empty_permuted",
    "aten::empty_like",
    "aten::new_empty",
    "aten::new_empty_strided",
    "aten::_empty_affine_quantized",
    "aten::_empty_per_channel_affine_quantized",
}


def parse_events(events, samples):
    """Count outermost allocation scopes on the API thread; do not double-count nested factories."""
    markers, calls = {}, []
    for name, thread, start, end in events:
        if name.startswith(MARK):
            i = int(name[len(MARK) :])
            require(i not in markers and end > start, "invalid/duplicate CPU allocation marker")
            markers[i] = (thread, start, end)
        elif name.split(".")[0] in FACTORIES and end > start:
            calls.append((thread, start, end, name))
    require(set(markers) == set(range(-1, samples)), "CPU profiler lost allocation marker(s)")
    output = []
    for index in range(-1, samples):
        thread, lo, hi = markers[index]
        ranges = sorted(((a, -b, name) for tid, a, b, name in calls if tid == thread and lo <= a < b <= hi))
        counted, total, right = Counter(), 0.0, lo
        for start, neg_end, name in ranges:
            end = -neg_end
            if end <= right:
                continue
            counted[name] += 1
            total += end - max(start, right)
            right = end
        require(math.isfinite(total), "invalid allocation time")
        if index < 0:
            require(total > 0 and sum(counted.values()) == 1, "one-tensor CPU profiler calibration failed")
        else:
            output.append(
                dict(aten_alloc_calls=sum(counted.values()), tensor_host_us=total, factories=dict(counted))
            )
    return output


def cpu_events(prof):
    for e in prof.function_events:
        yield e.name, e.thread, float(e.time_range.start), float(e.time_range.end)


def memory(torch):
    fn = getattr(torch.npu, "memory_stats", None)
    if not fn:
        return {}
    try:
        stats = fn()
    except (RuntimeError, NotImplementedError):
        return {}
    return {
        k: int(stats[k])
        for k in (
            "allocation.all.allocated",
            "allocated_bytes.all.allocated",
            "requested_bytes.all.allocated",
            "allocated_bytes.all.current",
            "allocated_bytes.all.peak",
        )
        if k in stats
    }


def storage_inventory(torch, obj):
    """Visit returned tensors and handle fields, excluding the Buffer and events."""
    tensors, storages, seen = [], {}, set()

    def visit(x):
        if id(x) in seen or x is None:
            return
        seen.add(id(x))
        if isinstance(x, torch.Tensor):
            if x.device.type not in ("npu", "privateuseone") or x.numel() == 0:
                return
            st = x.untyped_storage()
            storages[st.data_ptr()] = st.nbytes()
            tensors.append(x.numel() * x.element_size())
        elif isinstance(x, (tuple, list)):
            for child in x:
                visit(child)
        elif isinstance(x, dict):
            for child in x.values():
                visit(child)
        if type(x).__name__ in ("_V1Handle", "EPHandle", "PermuteHandle"):
            for name, value in getattr(x, "__dict__", {}).items():
                if name not in ("_buffer_owner", "_buffer_token", "_udma_policy"):
                    visit(value)

    visit(obj)
    return dict(tensors=len(tensors), storages=len(storages), storage_bytes=sum(storages.values()))


def lifetime(torch, fn, wait, align, api, op, expand):
    """Separate from the latency pass. Retain only the new route handles during the middle reading."""
    align()
    can_peak = callable(getattr(torch.npu, "reset_peak_memory_stats", None))
    before = memory(torch)
    if can_peak:
        try:
            torch.npu.reset_peak_memory_stats()
        except (AttributeError, RuntimeError, TypeError):
            can_peak = False
    result = fn()
    wait(result)
    torch.npu.synchronize()
    live = memory(torch)
    out = {}
    try:
        inventory = storage_inventory(torch, result)
        out.update(
            output_tensors=inventory["tensors"],
            output_storages=inventory["storages"],
            output_storage_bytes=inventory["storage_bytes"],
        )
    except Exception as exc:
        out["storage_note"] = str(exc)
    key = "allocated_bytes.all.current"
    if key in before and key in live:
        out["live_bytes"] = live[key] - before[key]
        if can_peak and "allocated_bytes.all.peak" in live:
            out["peak_bytes"] = live["allocated_bytes.all.peak"] - before[key]
    handle = None
    if op.startswith("fresh"):
        handle = result[3] if api == "v2" else (result[0][4], result[1][2] if expand else None)
    del result
    torch.npu.synchronize()
    if handle is not None and key in before:
        out["handle_bytes"] = memory(torch)[key] - before[key]
    del handle
    torch.npu.synchronize()
    if key in before:
        out["after_release_bytes"] = memory(torch)[key] - before[key]
    return out


def delta(before, after):
    out = {}
    for key, metric in (
        ("allocation.all.allocated", "alloc_requests"),
        ("allocated_bytes.all.allocated", "alloc_bytes"),
        ("requested_bytes.all.allocated", "requested_bytes"),
    ):
        if key in before and key in after:
            value = after[key] - before[key]
            require(value >= 0, "allocator reset during measurement")
            out[metric] = value
    return out


def diagnose(torch, fn, wait, align, n):
    """Counters and CPU ranges cover the identical public call. No timing includes a stream wait."""
    stats, warnings = [], []
    try:
        before = memory(torch)
        probe = torch.empty(1024, device="npu")
        calib = delta(before, memory(torch))
        del probe
        stats_ok = calib.get("alloc_requests") == 1
    except Exception as exc:
        warnings.append(f"memory_stats: {exc}")
        stats_ok, calib = False, {}
    if not stats_ok:
        warnings.append("NPU allocator counter did not observe exactly one request; no allocator counts")

    # Probe the legacy CPU recorder before entering any collective. Even without
    # it every rank must issue exactly n real calls, in the same order.
    def recorder():
        return torch.autograd.profiler.profile(
            use_cpu=True, use_kineto=False, record_shapes=False, profile_memory=False
        )

    marker = torch.autograd.profiler.record_function
    try:
        with recorder() as check:
            with marker(MARK + "-1"):
                probe = torch.empty(1024, device="npu")
        del probe
        parse_events(cpu_events(check), 0)
        ctx = recorder()
    except Exception as exc:
        warnings.append(f"ATen allocation timing unavailable: {exc}")
        ctx = nullcontext()
    with ctx as prof:
        with marker(MARK + "-1"):
            probe = torch.empty(1024, device="npu")
        del probe
        for i in range(n):
            align()
            before = memory(torch) if stats_ok else {}
            with marker(MARK + str(i)):
                result = fn()
            after = memory(torch) if stats_ok else {}
            wait(result)
            torch.npu.synchronize()
            stats.append(delta(before, after))
            del result
    if prof is not None:
        try:
            times = parse_events(cpu_events(prof), n)
            for row, event in zip(stats, times):
                if not event["aten_alloc_calls"] and row.get("alloc_requests", 1) > 0:
                    warnings.append("positive or unknown allocation count with no ATen factory scope")
                    continue
                row.update(event)
        except Exception as exc:
            warnings.append(f"CPU allocation trace rejected: {exc}")
    return {"samples": stats, "calibration": calib, "warnings": sorted(set(warnings)), "timer": "autograd_cpu"}


def fallback(torch, fn, wait, align, data, directory):
    """Try torch_npu CPU-only ranges if the legacy recorder did not capture ATen.

    All ranks enter the same diagnostic loop, even if a local recorder cannot start.
    Device kernel and clean API profiles never contain these annotations.
    """
    import torch_npu
    from stage_metrics import _profile_events

    profiler = None
    why = []
    destination = directory / "allocation_trace"
    destination.mkdir(parents=True, exist_ok=True)
    try:
        backend = torch_npu.profiler
        trace = backend.profile(
            activities=[backend.ProfilerActivity.CPU],
            on_trace_ready=backend.tensorboard_trace_handler(str(destination)),
            record_shapes=False,
            profile_memory=False,
            with_stack=False,
        )
        trace.start()
        profiler = trace
    except Exception as exc:
        why.append(f"CPU fallback start: {exc}")
    marker = torch.autograd.profiler.record_function
    with marker(MARK + "-1"):
        probe = torch.empty(1024, device="npu")
    del probe
    for i in range(len(data["samples"])):
        align()
        with marker(MARK + str(i)):
            result = fn()
        wait(result)
        torch.npu.synchronize()
        del result
    if profiler is not None:
        try:
            profiler.stop()
            paths = list(destination.rglob("trace_view.json"))
            require(len(paths) == 1, "missing or ambiguous CPU trace")
            events = [
                (e["name"], (e.get("pid"), e.get("tid")), float(e["ts"]), float(e["ts"] + e["dur"]))
                for e in _profile_events(paths[0])
                if e.get("cat") == "cpu_op" and e.get("ph") == "X"
            ]
            times = parse_events(events, len(data["samples"]))
            require(
                all(
                    t["aten_alloc_calls"] or r.get("alloc_requests", 1) == 0
                    for t, r in zip(times, data["samples"])
                ),
                "missing ATen scopes",
            )
            data["primary_diagnostics"] = data["warnings"]
            data["warnings"] = [s for s in data["warnings"] if s.startswith(("NPU allocator", "memory_stats"))]
            data["timer"] = "torch_npu_cpu"
            for sample, time_row in zip(data["samples"], times):
                sample.update(time_row)
            return
        except Exception as exc:
            why.append(f"CPU fallback trace: {exc}")
    data["warnings"].extend(why)
