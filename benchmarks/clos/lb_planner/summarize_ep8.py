"""Aggregate an uncontested eight-rank test_ep8_dispatch run. Input times are in us."""

import argparse
import json
from pathlib import Path
from statistics import median


def summarize(prefix):
    groups = {}
    for rank in range(8):
        rows = json.loads(Path(f"{prefix}.{rank}.json").read_text())
        if not rows:
            raise ValueError("no timing samples")
        for r in rows:
            if r["rank"] != rank:
                raise ValueError("rank mismatch")
            key = (r["hot"], r["expand"], r["op"], r["path"], r["sample"])
            group = groups.setdefault(key, {})
            if rank in group or not 0 < r["us"] < 1e7:
                raise ValueError("duplicate or invalid sample")
            group[rank] = r
    paths = ["original", "reference", "integrated"]
    if any(key[3] == "inline" for key in groups):
        paths.append("inline")
    summary = []
    for hot in (False, True):
        for expand in (False, True):
            for op in ("dispatch", "combine"):
                result = dict(hot=hot, expand=expand, op=op)
                samples = sorted({key[4] for key in groups})
                for path in paths:
                    batches = [groups[hot, expand, op, path, sample] for sample in samples]
                    if not all(len(batch) == 8 for batch in batches):
                        raise ValueError("missing rank")
                    slowest = [max(r["us"] for r in batch.values()) for batch in batches]
                    result[path] = round(median(slowest), 2)
                    result[path + "_samples"] = [round(v, 2) for v in slowest]
                    result[path + "_max_recv"] = max(r["recv"] for r in batches[0].values())
                    result[path + "_max_expanded"] = max(r["expanded"] for r in batches[0].values())
                result["delta"] = round(result["integrated"] - result["original"], 2)
                result["pct"] = round(100 * result["delta"] / result["original"], 2)
                if "inline" in result:
                    result["saved_us"] = round(result["integrated"] - result["inline"], 2)
                    result["saved_pct"] = round(100 * result["saved_us"] / result["integrated"], 2)
                    result["inline_minus_original"] = round(result["inline"] - result["original"], 2)
                summary.append(result)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("prefix")
    args = p.parse_args()
    table = summarize(args.prefix)
    Path(args.prefix + ".summary.json").write_text(json.dumps(table, indent=2) + "\n")
    extra = "   inline    saved(us)    saved(%)" if "inline" in table[0] else ""
    print("trigger  expand  operation     original    reference    integrated   change(us)   change(%)" + extra)
    for row in table:
        print("{hot:7d} {expand:7d}  {op:10s} {original:10.2f} {reference:12.2f} {integrated:13.2f} "
              "{delta:12.2f} {pct:11.2f}".format(**row)
              + ("{inline:10.2f} {saved_us:12.2f} {saved_pct:11.2f}".format(**row) if extra else ""))
