"""Align msprof tasks to the exact single-stream launch order, including warmups."""

import csv
import math
import re
import statistics
from decimal import Decimal

SYMBOL = re.compile(r"clos_lb_(plan|trace|gated|local|global)(?:_(64|128|256|512))?(?!\w)")


def read_tasks(directory):
    tasks = []
    for path in sorted(directory.rglob("op_summary*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                match = SYMBOL.search(" ".join(v for v in row.values() if isinstance(v, str)))
                if not match:
                    continue
                fields = {k.strip().replace(" ", "").lower(): v.strip()
                          for k, v in row.items() if k and isinstance(v, str)}
                duration = float(fields["taskduration(us)"])
                start = Decimal(fields["taskstarttime(us)"])
                if not (math.isfinite(start) and math.isfinite(duration) and duration > 0):
                    raise ValueError(f"invalid task timing in {path}")
                tasks.append((start, match[1], int(match[2] or 0), duration))
    return sorted(tasks, key=lambda t: t[0])


def attach_durations(rows, directory, warmup, iterations, samples):
    tasks = read_tasks(directory)
    trials = iterations * samples
    stride = warmup + trials + 1  # one trace task after each case
    expected = len(rows) * stride
    if len(tasks) != expected:
        raise ValueError(f"msprof found {len(tasks)} of {expected} expected planner tasks in {directory}. "
                         "Check kernel names and op_summary files. Event results remain in cases.csv.")
    for i, row in enumerate(rows):
        batch = tasks[i * stride:(i + 1) * stride]
        for j, (_, kind, ep, _) in enumerate(batch):
            if ep != int(row["ep"]) or kind != ("trace" if j == stride - 1 else "plan"):
                raise ValueError(f"msprof launch order mismatch at case {i}, launch {j}")
        values = [t[3] for t in batch[warmup:-1]]
        row["kernel_us"] = statistics.median(values)
        row["kernel_samples_us"] = " ".join(str(t) for t in values)


def attach_pipeline(rows, directory, warmup, iterations, samples):
    """Pair the three kernels of each call before computing durations or quantiles."""
    tasks = read_tasks(directory)
    calls = warmup + iterations * samples
    if len(tasks) != len(rows) * calls * 3:
        raise ValueError(f"expected {len(rows) * calls * 3} pipeline tasks, found {len(tasks)}")
    for case, row in enumerate(rows):
        expected = [("local", 0), ("global", 0), ("gated", int(row["ep"]))]
        records = []
        for j in range(calls):
            first = (case * calls + j) * 3
            group = tasks[first:first + 3]
            if [t[1:3] for t in group] != expected:
                raise ValueError(f"incorrect pipeline task sequence at case {case}, call {j}")
            if j < warmup:
                continue
            durations = [t[3] for t in group]
            span = float(group[-1][0] - group[0][0]) + durations[-1]
            gap = span - sum(durations)
            if gap < -0.01:
                raise ValueError(f"unexpected overlapping tasks in case {case}, call {j}")
            records.append((*durations, sum(durations), span, gap))
        for name, values in zip(("local", "global", "gated", "kernel_sum", "span", "gap"), zip(*records)):
            row[name + "_us"] = statistics.median(values)
            row[name + "_samples_us"] = " ".join(f"{v:.4f}" for v in values)
