"""Single-NPU global_clos planner replay. Python 3.9+ standard library only."""

import argparse
import csv
import ctypes as ct
import datetime
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import statistics
import subprocess
import sys

from workloads import DISTRIBUTIONS, EPS, EXPERTS, edges, reference, synthetic, validate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUILD = ROOT / "build" / "clos-lb-planner"
RANKS = 512
STATS = ("rounds", "queries", "exact", "heaviest", "same_gap", "capacity_reuse", "fallback",
         "raises", "initial_target", "target", "peak", "committed", "initial_peak")
PHASES = ("load", "init", "index", "search", "commit", "store")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--ep", nargs="+", type=int, choices=EPS, default=[512])
    parser.add_argument("--tolerance-bp", nargs="+", type=int, default=[100],
                        help="initial tolerance in basis points, 100 = 1%%")
    parser.add_argument("--cases", type=int, default=8, help="samples per synthetic workload (1..128)")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--workload", choices=("all", "edge", "balanced", "at_limit", "over_limit", *DISTRIBUTIONS),
                        default="all")
    parser.add_argument("--pipeline", action="store_true",
                        help="TopK -> statistics -> gated plan, replay peer histograms without network (requires numpy)")
    choice.add_argument("--counts-file", type=Path, help="JSON array of 1024 global row counts or a list of arrays")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20, help="launches in each timed event interval")
    parser.add_argument("--samples", type=int, default=3, help="event intervals per case")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--no-build", action="store_true", help="reuse the built library")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--cpu-only", action="store_true", help="generate and validate the CPU oracle only")
    modes.add_argument("--msprof", action="store_true", help="also collect and match per-kernel Task Duration")
    args = parser.parse_args()
    if args.pipeline and args.counts_file:
        parser.error("use built-in workloads for pipeline replay")
    if not args.pipeline and args.workload in ("balanced", "at_limit", "over_limit"):
        parser.error("balanced/at_limit/over_limit require --pipeline")
    if not (0 <= args.device and 1 <= args.cases <= 128 and 0 <= args.warmup <= 100000
            and 1 <= args.iterations <= 100000 and 1 <= args.samples <= 10000):
        parser.error("check device, cases, warmup, iterations and samples")
    if any(not 0 <= value <= 10000 for value in args.tolerance_bp):
        parser.error("tolerance must be 0..10000 basis points")
    if args.counts_file and len(args.ep) != 1:
        parser.error("use one EP size with a counts file")
    if args.out_dir is None:
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        args.out_dir = ROOT / "benchmark-runs" / "clos-lb-planner" / stamp
    args.out_dir = args.out_dir.resolve()
    return args


def inputs(args, ep):
    if args.pipeline:
        import pipeline
        yield from pipeline.inputs(args, ep)
    elif args.counts_file:
        data = json.loads(args.counts_file.read_text(encoding="utf-8"))
        if not isinstance(data, list) or not data:
            raise ValueError("empty or invalid counts file")
        for i, counts in enumerate(data if isinstance(data[0], list) else [data]):
            validate(counts)
            yield "custom", i, counts
    elif args.workload == "edge":
        yield from edges(ep)
    else:
        for k, name in enumerate(DISTRIBUTIONS):
            if args.workload in ("all", name):
                yield from synthetic(ep, k, args.cases)


def check_output(actual, plan, label):
    if len(actual) != len(plan.output):
        raise ValueError(f"{label} unexpected output size")
    for i, (got, expected) in enumerate(zip(actual, plan.output)):
        if got != expected:
            column, rank = divmod(i, len(actual) // 2)
            field = ("redundancy_mapping", "replica_blocks")[column]
            raise ValueError(f"{label} {field}[{rank}] got {got}, expected {expected}")


def check_trace(words, plan, ep):
    check_output(words[:2 * ep], plan, "trace")
    start = 2 * ep
    end = start + 4 * RANKS
    stats = dict(zip(STATS, words[end:end + len(STATS)]))
    for name in ("initial_peak", "initial_target", "target", "peak", "raises"):
        if stats[name] != getattr(plan, name):
            raise ValueError(f"{name} got {stats[name]}, expected {getattr(plan, name)}")
    if stats["rounds"] != len(plan.records) or stats["committed"] != plan.cut:
        raise ValueError(f"incorrect round count or prefix {stats}")
    if sum(stats[name] for name in STATS[2:7]) != stats["rounds"]:
        raise ValueError(f"inconsistent decision counters {stats}")
    if stats["queries"] - stats["rounds"] not in (0, 1):
        raise ValueError(f"unexpected query count {stats}")
    expected = {dst: (i, before, expert, take)
                for i, (dst, before, expert, take) in enumerate(plan.records, 1)}
    for dst in range(ep):
        record = tuple(words[start + j * RANKS + dst] for j in range(4))
        ref = expected.get(dst, (0, 0, -1, 0))
        if record != ref:
            raise ValueError(f"trial dst={dst} got {record}, expected {ref}")
    return stats


def open_device(device):
    lib = ct.CDLL(str(BUILD / "libclos_lb_planner.so"))
    ptr, integer = ct.c_void_p, ct.c_int
    lib.planner_open.argtypes = [integer]
    lib.planner_open.restype = ptr
    lib.planner_close.argtypes = [ptr]
    lib.planner_close.restype = integer
    lib.planner_run.argtypes = [ptr, integer, integer, ptr, integer, integer, integer, ptr, ptr, ptr]
    lib.planner_run.restype = integer
    ctx = lib.planner_open(device)
    if not ctx:
        raise RuntimeError(f"failed to open device {device}")
    return lib, ctx


def measure(device, args, ep, bp, counts, plan):
    lib, ctx = device
    data = (ct.c_int32 * EXPERTS)(*counts)
    per_launch = (ct.c_float * args.samples)()
    actual = (ct.c_int32 * (2 * ep * args.samples))()
    trace = (ct.c_int32 * (2 * ep + 4 * RANKS + 16 + 16))()
    if lib.planner_run(ctx, ep, bp, data, args.warmup, args.iterations, args.samples,
                       per_launch, actual, trace):
        raise RuntimeError("ACL benchmark failed")
    for i in range(args.samples):
        check_output(actual[2 * ep * i:2 * ep * (i + 1)], plan, f"event sample {i}")
    result = check_trace(trace, plan, ep)
    if any(not math.isfinite(v) or v <= 0 for v in per_launch):
        raise RuntimeError("invalid event time, try increasing --iterations")
    result["event_us"] = statistics.median(per_launch)
    result["event_samples_us"] = " ".join(f"{t:.5f}" for t in per_launch)
    ticks = (ct.c_uint64 * 8).from_buffer(trace, ct.sizeof(trace) - 64)
    if ticks[6] <= ticks[0] or any(ticks[i + 1] < ticks[i] for i in range(6)):
        raise RuntimeError(f"invalid diagnostic timestamps {list(ticks)}")
    # dav-3510 system timer. See csrc/direct/common/types.h (not the AIV core clock).
    for i, phase in enumerate(PHASES):
        result[f"trace_{phase}_us"] = (ticks[i + 1] - ticks[i]) / 1000
    result["trace_total_us"] = (ticks[6] - ticks[0]) / 1000
    return result


def run_cases(args):
    device = None if args.cpu_only else open_device(args.device)
    rows = []
    try:
        for ep in args.ep:
            for bp in args.tolerance_bp:
                for name, index, counts in inputs(args, ep):
                    row = dict(ep=ep, tolerance_bp=bp, workload=name, case=index)
                    plan = reference(counts, ep, bp)
                    row.update(rounds=len(plan.records), committed=plan.cut, peak=plan.peak,
                               initial_peak=plan.initial_peak, initial_target=plan.initial_target,
                               target=plan.target, raises=plan.raises)
                    if args.pipeline:
                        import pipeline
                        try:
                            pipeline.run_case(device, args, row, counts, plan)
                        except Exception:
                            print(f"Failed case {row}", file=sys.stderr)
                            raise
                    elif device:
                        try:
                            row.update(measure(device, args, ep, bp, counts, plan))
                        except Exception:
                            print(f"Failed case {row}", file=sys.stderr)
                            raise
                    rows.append(row)
    finally:
        if device and device[0].planner_close(device[1]):
            raise RuntimeError("ACL cleanup failed")
    return rows


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(rows, out):
    groups = {}
    for r in rows:
        names = [r["workload"], "overall"]
        if "triggered" in r:
            names.append("triggered" if int(r["triggered"]) else "bypassed")
        for name in names:
            groups.setdefault((r["ep"], r["tolerance_bp"], name), []).append(r)
    summary = []
    metrics = ["rounds", "committed", "fallback", "event_us", "kernel_us", "trace_total_us"]
    metrics += ["local_us", "global_us", "gated_us", "kernel_sum_us", "span_us", "gap_us"]
    metrics += [f"trace_{name}_us" for name in PHASES]
    for (ep, bp, name), data in groups.items():
        row = dict(ep=ep, tolerance_bp=bp, workload=name, cases=len(data))
        for key in metrics:
            if key not in data[0]:
                continue
            values = sorted(float(r[key]) for r in data)
            for tag, val in (("mean", statistics.mean(values)), ("p50", statistics.median(values)),
                             ("p95", values[math.ceil(len(values) * 0.95) - 1]), ("max", values[-1])):
                row[f"{key}_{tag}"] = round(val, 5)
        summary.append(row)
        display = ["rounds", "kernel_us", "event_us", "trace_search_us", "kernel_sum_us", "span_us"]
        timings = "  ".join(f"{key}={row[key + '_p50']:.2f}/{row[key + '_p95']:.2f}"
                            for key in display if key in data[0])
        print(f"EP{ep}  bp={bp}  {name:12s} n={len(data):3d}  P50/P95  {timings}")
    write_rows(out / "summary.csv", summary)
    print(f"Results in {out}")


def profile(args):
    from profile_tasks import attach_durations

    if not shutil.which("msprof"):
        raise RuntimeError("msprof is unavailable, check the CANN environment")
    out = args.out_dir
    child_args = [s for s in sys.argv[1:] if s != "--msprof"]
    command = [sys.executable, "-B", str(HERE / "bench.py"), *child_args,
               "--no-build", "--out-dir", str(out)]
    profile_dir = out / "profile"
    if profile_dir.exists():
        raise FileExistsError(f"use a fresh --out-dir, already exists: {profile_dir}")
    subprocess.run(["msprof", f"--output={profile_dir}", "--application=" + shlex.join(command)], check=True)
    with (out / "cases.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or "event_us" not in rows[0]:
        raise RuntimeError("missing verified event measurements in profiled run")
    if args.pipeline:
        from profile_tasks import attach_pipeline
        attach_pipeline(rows, profile_dir, args.warmup, args.iterations, args.samples)
    else:
        attach_durations(rows, profile_dir, args.warmup, args.iterations, args.samples)
    write_rows(out / "cases.csv", rows)
    report(rows, out)


def main():
    args = parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    if args.pipeline:
        print("Single-NPU TopK replay. Peer histograms preloaded. No inter-device communication.", flush=True)
    if not args.cpu_only and not args.no_build:
        subprocess.run(["bash", str(HERE / "build.sh"), str(BUILD)], check=True)
    if args.msprof:
        profile(args)
    else:
        if args.cpu_only:
            print("CPU reference only. No device kernel or device timing.")
        rows = run_cases(args)
        write_rows(out / "cases.csv", rows)
        if args.pipeline and not args.cpu_only:
            print(f"PASS: {len(rows)} cases, all interval statistics, gates and plans match CPU.")
        elif not args.cpu_only:
            print(f"PASS: {len(rows)} cases, timed outputs and all diagnostic transfers agree with the CPU reference.")
        report(rows, out)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
