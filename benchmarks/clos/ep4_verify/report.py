"""Offline report. All aggregate inputs live in the result directory."""

import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from suite import WORLD, OPS, PINS, REVS, digest, load, require, save, supported
from aggregate import TIMES, COUNTS, RATES, reduce_ranks, compare
from workload import routes_for, ledger, route_counts
from dashboard import render

METRICS = [key + "_" + q for key in TIMES + ("fused_combine_us",) for q in ("p50", "p95")] + list(
    COUNTS + RATES
)


def writer(fp, keys):
    w = csv.DictWriter(fp, fieldnames=keys, lineterminator="\n")
    w.writeheader()
    return w


def write_csv(path, keys, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as fp:
        writer(fp, keys).writerows(rows)


def inspect_runs(root, cfg, errors):
    libs, first = {}, None
    n = 0
    for run in cfg["runs"]:
        name, arm = run["name"], run["arm"]
        folder = root / name
        try:
            exit_status = load(folder / "exit.json")
            require(exit_status["code"] == 0, exit_status.get("error", "run failed"))
            for rank in range(WORLD):
                r = load(folder / f"identity{rank}.json")
                require(
                    r["plan_hash"] == cfg["plan_hash"]
                    and r["worker"] == cfg["identities"][arm]
                    and r["selected"] == "global_clos"
                    and r["rank"] == rank
                    and r["device"] == rank + cfg["first_device"],
                    "wrong version, plan, device or topology",
                )
                model = r["model"]
                first = first or model
                require(model == first, "NPU model mismatch")
                # Ignore per-process JIT paths. Compare executable and runtime file content.
                signatures = {
                    k: sorted(set(h for p, h in r["libraries"].items() if k in Path(p).name))
                    for k in ("libshmem", "kernel", "libascendcl", "libhccl", "libhcomm")
                }
                require(signatures["libshmem"] and signatures["kernel"], "missing SHMEM or kernel")
                require(
                    libs.setdefault(arm, signatures) == signatures, "loaded binaries changed within one arm"
                )
            n += 1
        except Exception as exc:
            errors.append(f"{name} / runtime: {exc}")
    if len(libs) == 2:
        for k in ("libascendcl", "libhccl", "libhcomm"):
            if libs["A"][k] != libs["B"][k]:
                errors.append(f"unmatched CANN libraries: {k}")
        for k in ("libshmem", "kernel"):
            if libs["A"][k] == libs["B"][k]:
                errors.append(f"same {k} binary loaded by A and B; check LD_LIBRARY_PATH and build")
    return n, first


def read_precision(folder, c, rank, run, cfg, route, route_hash, common):
    arm = run["arm"]
    record = dict(
        case=c["id"],
        run=run["name"],
        arm=arm,
        rank=rank,
        status="MISSING",
        stage="",
        checks="",
        error="",
        route_sha256=route_hash,
    )
    try:
        data = load(folder / "precision.json")
        record.update(stage=data.get("stage", ""), checks=" ".join(data["checks"]))
        if not data["passed"]:
            record["status"] = "ABORTED"
            raise ValueError("precision interrupted or failed, see failure*.json and run.log")
        need = {op for op in OPS if supported(c, arm, op)} | {"retained"}
        if c["api"] == "v2":
            need.add("snapshot" if c["copy"] else "borrowed")
        if c["stress"]:
            need.add("reuse")
        require(
            need == set(data["checks"]) and data["reuse_iterations"] == c["stress"], "missing golden checks"
        )
        x = load(folder / "identity.json")
        require(
            x["rank"] == rank
            and x["device"] == cfg["first_device"] + rank
            and x["arm"] == arm
            and x["harness"] == cfg["harness"]
            and x["plan_hash"] == cfg["plan_hash"]
            and x["case"] == c,
            "measurement settings mismatch",
        )
        require(x["route"] == route_hash and load(folder / "input_routes.json") == route, "routing differs")
        require(common.setdefault("local_aiv", x["local_aiv"]) == x["local_aiv"], "local AIV mismatch")
        require(common.setdefault("device_aiv", x["device_aiv"]) == x["device_aiv"], "device AIV mismatch")
        record.update(status="PASS", hint_bytes=x["hint"], local_aiv=x["local_aiv"])
    except Exception as exc:
        record["error"] = str(exc)
    return record


def paired_rows(c, op, cfg, metrics, invalid):
    runs = cfg["runs"]
    both = supported(c, "A", op)
    keys = set().union(*(v.keys() for v in metrics.values()))
    for metric in METRICS:
        if metric not in keys:
            continue
        vals = {run: v[metric] for run, v in metrics.items() if metric in v}
        row = dict(case=c["id"], op=op, metric=metric)
        if invalid:
            row["state"] = "数据不完整"
        elif len(vals) == len(runs):
            row.update(compare(vals, runs, metric))
            if "block_ratios" in row:
                row["block_ratios"] = json.dumps(row["block_ratios"])
        else:
            fused = c["api"] == "v1" and op.startswith("combine")
            side = (
                "A"
                if fused and metric.startswith("fused_combine_")
                else "B"
                if not both or (fused and (metric in RATES or metric.startswith(("comm_us", "reduce_us"))))
                else None
            )
            names = [r["name"] for r in runs if r["arm"] == side and r["block"]]
            if names and all(n in vals for n in names):
                row.update(state="仅主线" if side == "A" else "仅 PR")
                row[side] = statistics.median(vals[n] for n in names)
            else:
                row["state"] = "部分缺失"
        yield row


def generate(root):
    root = Path(root)
    cfg = load(root / "plan.json")
    require(
        cfg["plan_hash"] == digest({k: v for k, v in cfg.items() if k != "plan_hash"}), "plan hash mismatch"
    )
    require(cfg["format"] == 1 and cfg["revisions"] == REVS and cfg["shmem"] == PINS, "unexpected revisions")
    problems, prec, results, pairs = [], [], [], []
    completed, model = inspect_runs(root, cfg, problems)
    bad_run = bool(problems)
    n_samples = 0
    with (root / "samples.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        per_sample = writer(
            fp, ["case", "op", "run", "arm", "pass_type", "sample", *TIMES, "fused_combine_us", *COUNTS]
        )
        for c in cfg["cases"]:
            cid = c["id"]
            routes = routes_for(c)
            sha = digest(routes)
            counts = route_counts(routes, c["experts_per_rank"])
            by_op, common, invalid = defaultdict(dict), {}, set()
            bad_case = bad_run
            for run in cfg["runs"]:
                arm, name = run["arm"], run["name"]
                if not supported(c, arm, "fresh"):
                    continue
                rd = root / name / cid
                dirs = [rd / f"rank{rank}" for rank in range(WORLD)]
                complete = True
                for rank, d in enumerate(dirs):
                    record = read_precision(d, c, rank, run, cfg, routes[rank], sha, common)
                    prec.append(record)
                    if record["status"] != "PASS":
                        bad_case = True
                        complete = False
                        if rd.exists():
                            problems.append(f"{name}/{cid}/rank{rank} {record['stage']}: {record['error']}")
                    try:
                        require(load(d / "complete.json")["ok"], "missing completion flag")
                    except Exception as exc:
                        if rd.exists():
                            problems.append(f"{name}/{cid}/rank{rank}: {exc}")
                        complete = False
                        bad_case = True
                if not complete:
                    if not rd.exists() and (root / name / "exit.json").exists():
                        problems.append(f"{name}/{cid} missing")
                    continue
                for op in c["operations"]:
                    if not supported(c, arm, op):
                        continue
                    try:
                        rr = [load(d / op / "result.json") for d in dirs]
                        for rank, r in enumerate(rr):
                            expected = ledger(c, op, routes, rank, cfg["identities"][arm]["idx_bytes"], counts)
                            require(r["bytes"] == expected, f"byte ledger mismatch, rank {rank}")
                        metrics, details, warnings, pack, mapped = reduce_ranks(rr, cfg, c, arm, op)
                        timers = {r["allocation"]["timer"] for r in rr}
                        timer = "/".join(sorted(timers))
                        if len(timers) != 1 or common.setdefault(("timer", op), timer) != timer:
                            warnings.append("ATen timer differs between ranks or runs")
                            invalid.add(op)
                        if mapped:
                            require(
                                len(mapped) == 1 and common.setdefault("mapped", mapped) == mapped,
                                "mixed mapped count modes",
                            )
                        for message in warnings:
                            problems.append(f"{name}/{cid}/{op}: {message}")
                        tag = dict(case=cid, op=op, run=name, arm=arm)
                        per_sample.writerows(dict(**tag, **v) for v in details)
                        n_samples += len(details)
                        results.append(
                            dict(
                                **tag,
                                **metrics,
                                route_sha256=sha,
                                pack=pack,
                                tensor_timer=timer,
                                mapped_counts=mapped[0] if mapped else "",
                                logical_bytes=sum(r["bytes"]["logical"] for r in rr),
                                remote_bytes=sum(r["bytes"]["remote"] for r in rr),
                            )
                        )
                        by_op[op][name] = metrics
                    except Exception as exc:
                        problems.append(f"{name}/{cid}/{op}: {exc}")
                        invalid.add(op)
            for op in c["operations"]:
                pairs.extend(paired_rows(c, op, cfg, by_op[op], bad_case or op in invalid))

    write_csv(
        root / "precision.csv",
        [
            "case",
            "run",
            "arm",
            "rank",
            "status",
            "stage",
            "checks",
            "error",
            "route_sha256",
            "hint_bytes",
            "local_aiv",
        ],
        prec,
    )
    write_csv(
        root / "runs.csv",
        [
            "case",
            "op",
            "run",
            "arm",
            "pack",
            "tensor_timer",
            "mapped_counts",
            "route_sha256",
            "logical_bytes",
            "remote_bytes",
            *METRICS,
        ],
        results,
    )
    write_csv(
        root / "comparison.csv",
        [
            "case",
            "op",
            "metric",
            "A",
            "B",
            "abs_delta",
            "delta_pct",
            "aa_span_pct",
            "main_drift_pct",
            "pairs",
            "block_ratios",
            "state",
        ],
        pairs,
    )
    num_ok = sum(p["status"] == "PASS" for p in prec)
    expected = sum(
        supported(c, r["arm"], op) for c in cfg["cases"] for r in cfg["runs"] for op in c["operations"]
    )
    failures = sorted(str(p.relative_to(root)) for p in root.glob("*/failure*.json"))
    if (root / "failure.json").exists():
        failures.append("failure.json")
    if failures:
        problems.append("failure logs: " + ", ".join(failures))
    ok = not problems and num_ok == len(prec) and len(results) == expected
    summary = dict(
        status="COMPLETE" if ok else "INCOMPLETE",
        cases=len(cfg["cases"]),
        model=model,
        runs=completed,
        expected_runs=len(cfg["runs"]),
        golden_pass=num_ok,
        golden_expected=len(prec),
        measurements=len(results),
        expected_measurements=expected,
        sample_rows=n_samples,
        states=dict(Counter(p["state"] for p in pairs)),
        issues=problems,
    )
    save(root / "summary.json", summary)
    render(root, cfg, summary, pairs, prec)
    print(
        f"{summary['status']} | Golden {num_ok}/{len(prec)} | measurements {len(results)}/{expected}"
        f" | {len(problems)} issues | {root / 'report.html'}",
        flush=True,
    )
    for line in problems[:5]:
        print("! " + line, flush=True)
    return 0 if ok else 2
