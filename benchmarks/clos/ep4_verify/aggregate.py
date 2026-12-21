"""Pure Python aggregation, used both on the node and for offline replays."""

import math
import statistics as st
from decimal import Decimal

from suite import WORLD, require

TIMES = (
    "notify_us",
    "layout_us",
    "layout_notify_us",
    "notify_gap_us",
    "comm_us",
    "reduce_us",
    "permute_us",
    "unpermute_us",
    "combine_total_us",
    "device_span_us",
    "caller_us",
    "submit_us",
    "api_wall_us",
    "tensor_host_us",
    "api_to_notify_us",
    "notify_to_counts_us",
    "wait_total_us",
    "wait_experts_us",
    "counts_to_outputs_us",
)
FOOTPRINT = (
    "output_tensors",
    "output_storages",
    "output_storage_bytes",
    "live_bytes",
    "peak_bytes",
    "handle_bytes",
    "after_release_bytes",
)
COUNTS = ("alloc_requests", "aten_alloc_calls", "alloc_bytes", "requested_bytes") + FOOTPRINT
RATES = ("logical_GBps_rank", "remote_GBps_rank")
HOST_FIELDS = TIMES[-5:]


def number(value):
    f = float(value)
    require(math.isfinite(f) and f >= 0, f"invalid metric {value}")
    return f


def pctl(values, q):
    a = sorted(values)
    i = (len(a) - 1) * q
    return a[math.floor(i)] + (a[math.ceil(i)] - a[math.floor(i)]) * (i - math.floor(i))


def samples_for(row, cfg, c, arm, op):
    n, m = cfg["samples"], cfg["diagnostic_samples"]
    api = c["api"]
    fresh, combine = op.startswith("fresh"), op.startswith("combine")
    fused = api == "v1" and arm == "A" and combine
    samples = row["profile"]["samples"]
    require(
        len(samples) == len(row["clean"]) == n and len(row["allocation"]["samples"]) == m,
        "incomplete profile, full API or diagnostic",
    )
    bins = [{} for _ in range(n)]
    for k in row["profile"]["kernels"]:
        i = k["sample"]
        require(0 <= i < n, "invalid kernel sample id")
        stage = k["stage"]
        if stage not in ("notify", "comm", "fused_combine", "layout", "permute", "unpermute", "reduce"):
            continue
        require(stage not in bins[i], f"duplicate {stage} in sample {i}")
        begin = Decimal(k["start_us"])
        dur = Decimal(k["duration_us"])
        require(begin.is_finite() and dur.is_finite() and dur > 0, "invalid kernel timestamp")
        bins[i][stage] = (begin, begin + dur)
    prof = []
    for i, s in enumerate(samples):
        require(s["sample"] == i, "sample order")
        b = bins[i]
        main = "fused_combine" if fused else "comm"
        required = [main] if combine and not c["combine_notify"] else ["notify", main]
        if fresh:
            required.append("layout")
        if c["expand"]:
            required.append("unpermute" if combine else "permute")
        if combine and not fused:
            required.append("reduce")
        require(set(b) == set(required), f"wrong stages: {list(b)} / {required}")
        r = {"device_span_us": number(s["device_span_us"])}
        for stage in required:
            key = stage + "_us"
            r[key] = number(s[key])
            require(
                r[key] > 0 and abs(r[key] - float(b[stage][1] - b[stage][0])) < 1e-4,
                f"inconsistent timing for {stage}",
            )
        if fresh:
            r["layout_notify_us"] = float(b["notify"][1] - b["layout"][0])
            r["notify_gap_us"] = max(0.0, float(b[main][0] - b["notify"][1]))
        if combine:
            r["combine_total_us"] = r.get("unpermute_us", 0) + r[main + "_us"] + r.get("reduce_us", 0)
        prof.append(r)
    clean = [{k: number(s[k]) for k in ("caller_us", "submit_us", "api_wall_us")} for s in row["clean"]]
    require(all(min(s.values()) > 0 for s in clean), "missing clean timing")
    allocation = [
        {k: number(s[k]) for k in COUNTS + ("tensor_host_us",) if k in s} for s in row["allocation"]["samples"]
    ]
    groups = dict(profile=prof, clean=clean, allocation=allocation)
    footprint = {k: int(v) for k, v in row.get("lifetime", {}).items() if k in FOOTPRINT}
    groups["lifetime"] = [footprint]
    if fresh and api == "v2":
        require(len(row["host_diag"]) == m, "incomplete V2 host diagnostic")
        groups["host_diag"] = [{k: number(s[k]) for k in HOST_FIELDS} for s in row["host_diag"]]
    return groups


def reduce_ranks(records, cfg, c, arm, op):
    require(len(records) == WORLD, "missing rank")
    groups = [samples_for(r, cfg, c, arm, op) for r in records]
    warnings = set(m for r in records for m in r["allocation"]["warnings"])
    result, details = {}, []
    for kind, samples in groups[0].items():
        rows = []
        for i in range(len(samples)):
            same_call = [g[kind][i] for g in groups]
            keys = set.intersection(*(set(s) for s in same_call))
            out = {k: (st.mean if k in COUNTS else max)(s[k] for s in same_call) for k in keys}
            rows.append(out)
            details.append(dict(pass_type=kind, sample=i, **out))
        for key in sorted(set.intersection(*(set(s) for s in rows))):
            values = [s[key] for s in rows]
            if key in COUNTS:
                result[key] = st.mean(values)
            else:
                result[key + "_p50"] = pctl(values, 0.5)
                result[key + "_p95"] = pctl(values, 0.95)
            if key == "comm_us":
                # Per-rank rate = sum(bytes across ranks) / EP / mean(max rank comm us) / 1000.
                for name, field in zip(RATES, ("logical", "remote")):
                    result[name] = sum(r["bytes"][field] for r in records) / WORLD / st.mean(values) / 1000
    if "alloc_requests" not in result or "tensor_host_us_p50" not in result:
        warnings.add("missing NPU request count or ATen host timing")
    pack = sorted({r.get("metadata_pack_storage", "-") for r in records})
    if op.startswith("fresh") and arm == "B" and pack != ["shmem"]:
        warnings.add("PR Fresh did not consistently use SHMEM packing")
    if op == "cached_w" and pack != ["shmem"]:
        warnings.add("weighted cached metadata pack not confirmed")
    mapped = sorted({s["mapped_counts"] for r in records for s in r.get("host_diag", [])})
    return result, details, sorted(warnings), "/".join(pack), mapped


def compare(values, runs, metric):
    """Within each ABBA block take (B1/A1 * B2/A2)^0.5, not a ratio to prior hardware."""
    a = [values[r["name"]] for r in runs if r["arm"] == "A" and r["block"]]
    b = [values[r["name"]] for r in runs if r["arm"] == "B" and r["block"]]
    # Additional main runs plus first A1 estimate repeatability. They do not enter B/A.
    baseline = [values[r["name"]] for r in runs if not r["block"]] + a[:1]
    require(len(a) == len(b) and len(a) % 2 == 0 and a, "incomplete ABBA")
    noise = None
    if len(baseline) >= 2 and min(baseline) > 0:
        noise = (max(baseline) / min(baseline) - 1) * 100
    drift = max((abs(a[i + 1] / a[i] - 1) * 100 for i in range(0, len(a), 2) if a[i] > 0), default=None)
    out = dict(
        A=st.median(a),
        B=st.median(b),
        abs_delta=st.median([y - x for x, y in zip(a, b)]),
        aa_span_pct=noise,
        main_drift_pct=drift,
        pairs=len(a),
        delta_pct=None,
    )
    if min(a) <= 0:
        out["state"] = "零基线"
        return out
    ratios = [math.sqrt(b[i] / a[i] * b[i + 1] / a[i + 1]) for i in range(0, len(a), 2)]
    out.update(delta_pct=100 * (st.median(ratios) - 1), block_ratios=ratios)
    if metric in COUNTS:
        out["state"] = "减少" if out["abs_delta"] < 0 else "增加" if out["abs_delta"] > 0 else "相同"
    elif noise is None:
        out["state"] = "无独立 A/A"
    else:
        guard = max(noise, drift or 0.0)
        changes = [(r - 1) * 100 * (1 if metric in RATES else -1) for r in ratios]
        if min(changes) > guard:
            out["state"] = "改善信号"
        elif max(changes) < -guard:
            out["state"] = "回退待复测"
        else:
            out["state"] = "待定"
    return out
