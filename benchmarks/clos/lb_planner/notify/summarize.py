"""Summarize matched full-token inputs. Never add or subtract group medians."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median


def summarize(path):
    args = json.loads((path/"args.json").read_text())
    done = json.loads((path/"complete.json").read_text())
    if args["cpu"] or args["network"]:
        raise ValueError("expected a single-card timing run")
    with (path/"cases.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != done["cases"]:
        raise ValueError("incomplete results")
    groups = {}
    seen = set()
    for row in rows:
        key = (int(row["ep"]), row["name"], int(row["index"]))
        if key in seen:
            raise ValueError(f"duplicate case {key}")
        seen.add(key)
        for name in ("notify","layout_notify","lb_notify"):
            samples = json.loads(row[name+"_samples"])
            if (len(samples) != args["samples"] or not all(x > 0 and math.isfinite(x) for x in samples)
                    or median(samples) != float(row[name])):
                raise ValueError(f"invalid samples for {key}")
        if row["name"] in ("short","hot_topk","over_limit","split","wide_split","repeated_slot"):
            continue
        groups.setdefault((key[0],int(row["triggered"])),[]).append(row)
    result = []
    for (ep,trigger),cases in sorted(groups.items()):
        out = dict(ep=ep,triggered=trigger,cases=len(cases))
        for mode in ("notify","layout_notify","lb_notify"):
            t = [float(r[mode]) for r in cases]
            out[mode+"_us"] = round(median(t),3)
            if mode == "lb_notify":
                out["lb_notify_p95_us"] = round(sorted(t)[math.ceil(.95*len(t))-1],3)
            else:
                delta = [float(r["lb_notify"])-float(r[mode]) for r in cases]
                out["delta_"+mode+"_us"] = round(median(delta),3)
                out["delta_"+mode+"_pct"] = round(median(d/x*100 for d,x in zip(delta,t)),2)
        result.append(out)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    args = parser.parse_args()
    stats = summarize(args.run)
    with (args.run/"summary.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)
    for row in stats:
        print(row)
