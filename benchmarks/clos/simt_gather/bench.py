"""One-card FP8 scale gather benchmark. The CANN runtime is loaded only after the build."""

import argparse
import csv
import ctypes as ct
import json
import os
import platform
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np

from workloads import VARIANTS, matrix, prepare

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0, help="logical NPU device id")
    parser.add_argument("--suite", choices=("smoke", "quick", "full", "scalar"), default="quick")
    parser.add_argument("--cache", choices=("both", "fixed", "rotate"), default="both")
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--inner", type=int, default=8, help="gathers per kernel launch")
    parser.add_argument("--seed", type=int, default=20260823)
    parser.add_argument("--output", type=Path, help="new directory for this run")
    args = parser.parse_args()
    if args.warmup is None:
        args.warmup = 2 if args.suite == "smoke" else 10
    if args.iterations is None:
        args.iterations = 5 if args.suite == "smoke" else 100
    if not 0 <= args.warmup <= 10000 or not 1 <= args.iterations <= 10000 or not 1 <= args.inner <= 1024:
        parser.error("invalid warmup, iterations or inner")
    if args.cache != "fixed" and args.inner % 4:
        parser.error("rotation requires --inner to be a multiple of 4")
    if not 0 <= args.device < 2**31 or args.seed < 0:
        parser.error("invalid device or seed")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    args.output = (args.output or ROOT / "benchmark-runs" / f"simt-gather-{stamp}").resolve()
    return args


def build(out):
    with (out / "build.log").open("w", encoding="utf8") as log:
        proc = subprocess.run(["bash", str(HERE / "build.sh"), str(out)], stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError((out / "build.log").read_text(errors="replace")[-4000:])
    lib = ct.CDLL(str(out / "libsimt_gather.so"))
    lib.bench_open.argtypes = lib.bench_close.argtypes = [ct.c_int]
    lib.bench_run.argtypes = [ct.c_void_p] * 5 + [ct.c_size_t, ct.c_void_p, ct.c_void_p]
    return lib


def compare(actual, golden):
    mask = actual != golden
    count = int(np.count_nonzero(mask))
    if not count:
        return 0, ""
    slot, word = np.unravel_index(mask.argmax(), mask.shape)
    return count, (f"slot={slot} word={word} actual=0x{actual[slot, word]:08x} expected=0x{golden[slot, word]:08x}")


def measure(lib, args, case, buffers, variant):
    cfg, src, plan, prefix, golden, rows = buffers
    effective = case.implementation(variant)
    spec = np.array([effective, *cfg, args.inner, args.warmup, args.iterations], dtype=np.uint32)
    actual = np.empty_like(golden)
    ms = np.empty(args.iterations, dtype=np.float32)
    ticks = np.empty(args.iterations, dtype=np.uint64)
    ptrs = [x.ctypes.data for x in (spec, src, plan, prefix, actual)]
    if lib.bench_run(*ptrs, actual.size, ms.ctypes.data, ticks.ctypes.data):
        raise RuntimeError(f"device execution failed for {case} {VARIANTS[variant]}")
    errors, first = compare(actual, golden)
    launch = ms.astype(np.float64) * 1000
    if not np.all(np.isfinite(launch) & (launch > 0)) or not ticks.all():
        raise RuntimeError(f"invalid timestamps for {case} {VARIANTS[variant]}")
    p50, p95 = np.percentile(launch / args.inner, [50, 95])
    gather, tail = np.percentile(ticks / args.inner, [50, 95])
    precision_only = case.tokens == 131 or effective != variant
    record = dict(
        **asdict(case),
        experts=case.experts,
        scale_cols=case.cols,
        src_offset_bytes=cfg[7] * 4,
        token_stride=cfg[8],
        scale_stride=cfg[9],
        active_aiv=cfg[1],
        rows=rows,
        variant=VARIANTS[variant],
        effective=VARIANTS[effective],
        precision_only=precision_only,
        bitwise_passed=(errors == 0),
        mismatches=errors,
        first_error=first,
        kernel_us_p50=p50,
        kernel_us_p95=p95,
        launch_us_p50=p50 * args.inner,
        gather_cycles_p50=gather,
        gather_cycles_p95=tail,
        effective_gbps=2 * rows * case.cols * 4 / p50 / 1000,
        rows_per_us=rows / p50,
        speedup=None,
        gather_speedup=None,
    )
    return record, launch, ticks


def run(lib, args, cases, variants, records):
    samples = args.output / "samples.csv"
    with samples.open("w", newline="") as raw, (args.output / "summary.csv").open("w", newline="") as table:
        writer = csv.writer(raw)
        writer.writerow(["case", "variant", "effective", "sample", "launch_us", "max_aiv_cycles"])
        summary = None
        order_counts = Counter()
        for i, case in enumerate(cases, 1):
            buffers = prepare(case, args.seed)
            group = []
            # Balance A/H order within each layout, row width and path.
            reverse = False
            if args.suite == "scalar":
                key = (case.layout, case.cols, case.path)
                reverse = (order_counts[key] + args.seed) % 2
                order_counts[key] += 1
            order = variants[::-1] if reverse else variants
            for position, variant in enumerate(order, 1):
                rec, launch, ticks = measure(lib, args, case, buffers, variant)
                rec = dict(case=i, position=position, **rec)
                writer.writerows(
                    (i, rec["variant"], rec["effective"], j, us, cycles)
                    for j, (us, cycles) in enumerate(zip(launch, ticks))
                )
                if not rec["bitwise_passed"]:
                    print(f"FAIL {case} {rec['variant']} {rec['mismatches']} words {rec['first_error']}", flush=True)
                group.append(rec)
            if reverse:
                group.reverse()
            base = group[0]
            for rec in group:
                if rec["bitwise_passed"] and not rec["precision_only"] and base["bitwise_passed"]:
                    rec["speedup"] = base["kernel_us_p50"] / rec["kernel_us_p50"]
                    rec["gather_speedup"] = base["gather_cycles_p50"] / rec["gather_cycles_p50"]
                records.append(rec)
                if summary is None:
                    summary = csv.DictWriter(table, fieldnames=list(rec))
                    summary.writeheader()
                summary.writerow(rec)
            table.flush()
            raw.flush()
            state = "PASS" if all(r["bitwise_passed"] for r in group) else "FAIL"
            print(
                f"[{i}/{len(cases)}] {state} {case.path} EP{case.ep} H{case.hidden} T{case.tokens} "
                f"AIV{case.aiv} {case.pattern} {case.layout} slots={case.slots} rows={buffers[-1]}",
                flush=True,
            )
            del buffers


def write_report(args, records, variants, total, error):
    failed = sum(not r["bitwise_passed"] for r in records)
    passed = not error and not failed and len(records) == total
    sha = "unknown"
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    info = dict(
        passed=passed,
        completed=len(records),
        expected=total,
        failed=failed,
        error=error,
        revision=sha,
        options=vars(args),
        platform=platform.platform(),
        numpy=np.__version__,
        ascend_home=os.getenv("ASCEND_HOME_PATH"),
        results=records,
    )
    (args.output / "report.json").write_text(json.dumps(info, indent=2, default=str, allow_nan=False), encoding="utf8")
    lines = [
        "# SIMT Scale Gather 单卡对比",
        "",
        f"**{'PASS' if passed else 'FAIL'}**　已完成 {len(records)}/{total}，精度失败 {failed}，提交 `{sha}`。",
        f"设备 {args.device}，{args.suite}，预热 {args.warmup} 次，采样 {args.iterations} 次，每次 {args.inner} 轮。",
        "",
        "按相同配置的 A 组归一化。下表为各配置独立加速比的中位数与最小值，排除回退、边界和精度失败项。",
        "",
        "|方案|地址|有效组|Kernel 中位|最小|Gather 中位|最小|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    if error:
        lines[2:2] = ["运行中断，详见 report.json 或 build.log。", ""]
    names = [VARIANTS[v] for v in variants]
    for name in names:
        for slots in (1, 4):
            valid = [r for r in records if r["variant"] == name and r["slots"] == slots and r["speedup"]]
            if not valid:
                continue
            times = [r["speedup"] for r in valid]
            ticks = [r["gather_speedup"] for r in valid]
            lines.append(
                f"|{name}|{'固定' if slots == 1 else '轮换'}|{len(valid)}|{np.median(times):.3f}×|"
                f"{min(times):.3f}×|{np.median(ticks):.3f}×|{min(ticks):.3f}×|"
            )
    if args.suite == "scalar":
        lines.extend([
            "",
            "## H 相对 A 的分场景加速比",
            "",
            "汇总本次选中的地址模式。低于 1× 表示变慢，远端打包包括 Helper 和 Sender。",
            "",
            "|输入|列数|路径|有效组|H 更快|Kernel P50 中位|最小|Gather 中位|",
            "|---|---:|---|---:|---:|---:|---:|---:|",
        ])
        titles = {"column": "列连续", "row": "奇数列", "offset": "源偏移 4 B"}
        measured = [r for r in records if r["variant"] == "H_flat_scalar" and r["speedup"]]
        for layout, cols in sorted({(r["layout"], r["scale_cols"]) for r in measured}):
            for stage, paths in (("基础", ("direct",)), ("本卡", ("self",)), ("远端打包", ("helper", "sender"))):
                rows = [
                    r for r in measured
                    if r["layout"] == layout and r["scale_cols"] == cols and r["path"] in paths
                ]
                if rows:
                    times = [r["speedup"] for r in rows]
                    cycles = [r["gather_speedup"] for r in rows]
                    lines.append(
                        f"|{titles[layout]}|{cols}|{stage}|{len(rows)}|{sum(x > 1 for x in times)}|"
                        f"{np.median(times):.3f}×|{min(times):.3f}×|{np.median(cycles):.3f}×|"
                    )
    lines.extend(
        [
            "",
            "## 逐组结果",
            "",
            "A 列为归一化前的 Kernel P50 耗时，每轮单位为 µs。其余方案列为 Kernel 加速比。"
            "边界组只显示精度。详细耗时、读写带宽、回退路径和错误位置见 [summary.csv](summary.csv)。",
            "",
            "|组|路径 / 布局|EP|T|Hidden|预算/实际核数|槽|" + "|".join(name[0] for name in names) + "|",
            "|---|---|" + "---:|" * (5 + len(names)),
        ]
    )
    for i in range(0, len(records), len(names)):
        group = records[i : i + len(names)]
        a = group[0]
        cells = []
        for r in group:
            if not r["bitwise_passed"]:
                cells.append("FAIL")
            elif r["effective"] != r["variant"]:
                cells.append("回退 A")
            elif r["precision_only"]:
                cells.append("PASS")
            elif r is a:
                cells.append(f"{r['kernel_us_p50']:.3f}")
            else:
                cells.append(f"{r['speedup']:.3f}×" if r["speedup"] else "—")
        label = (a["path"] if a["ep"] > 1 else a["pattern"]) + " / " + a["layout"]
        lines.append(
            f"|{a['case']}|{label}|{a['ep']}|{a['tokens']}|{a['hidden']}|"
            f"{a['aiv']}/{a['active_aiv']}|{a['slots']}|" + "|".join(cells) + "|"
        )
    (args.output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    return passed


def main():
    args = options()
    cases = list(matrix(args.suite, args.cache))
    variants = (0, VARIANTS.index("H_flat_scalar")) if args.suite == "scalar" else tuple(range(len(VARIANTS)))
    args.output.mkdir(parents=True, exist_ok=False)
    print(f"Results: {args.output}", flush=True)
    records, error = [], ""
    try:
        lib = build(args.output)
        if lib.bench_open(args.device):
            raise RuntimeError(f"cannot initialize NPU {args.device}")
        try:
            run(lib, args, cases, variants, records)
        finally:
            if lib.bench_close(args.device):
                raise RuntimeError("ACL cleanup failed")
    except (Exception, KeyboardInterrupt) as exc:
        error = repr(exc)
        print(error, file=sys.stderr)
    passed = write_report(args, records, variants, len(cases) * len(variants), error)
    print("PASS" if passed else "FAIL", args.output / "summary.md")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
