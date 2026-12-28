"""Align msprof tasks to the exact single-stream launch order, including warmups."""

import csv
import math
import re
import statistics

SYMBOL = re.compile(r"clos_lb_(plan|trace)_(64|128|256|512)(?!\d)")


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
                start = float(fields["taskstarttime(us)"])
                if not (math.isfinite(start) and math.isfinite(duration) and duration > 0):
                    raise ValueError(f"invalid task timing in {path}")
                tasks.append((start, match[1], int(match[2]), duration))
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
