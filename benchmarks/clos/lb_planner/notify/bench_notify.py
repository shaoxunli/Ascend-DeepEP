"""Paired single-950DT replay. All reference generation is outside the timed region."""
import argparse
import csv
import ctypes as ct
import json
import os
from pathlib import Path
import statistics
import time

import numpy as np
from cpu import expected, make_case, repeated_slot_case, split_case, verify, wide_split_case
from pipeline import controls
from workloads import DISTRIBUTIONS, EPS, synthetic

HERE = Path(__file__).resolve().parent
MODES = ("notify","layout_notify","lb_notify")


def load_device(path):
    lib = ct.CDLL(str(path))
    i, v = ct.c_int, ct.c_void_p
    lib.replay_open.argtypes = [i]
    lib.replay_open.restype = v
    lib.replay_measure.argtypes = [v]+[i]*5+[v]*2+[i]*3+[v,v,ct.c_size_t]
    lib.replay_measure.restype = i
    lib.replay_close.argtypes = [v]
    lib.replay_close.restype = i
    handle = lib.replay_open(0)
    if not handle:
        raise RuntimeError("ACL initialization failed")
    return lib,handle


def measure(device, case, mode, output, args):
    words = sum(v.nbytes for v in output.values())//4
    if not device:
        data = np.concatenate([np.ascontiguousarray(v).ravel().view(np.int32) for v in output.values()])
        verify(output,data)
        data[0] ^= 1
        try:
            verify(output,data)
        except AssertionError:
            return None
        raise AssertionError("corrupted total escaped the checker")
    lib,ctx = device
    buf = np.empty(words,dtype=np.int32)
    times = np.empty(args.samples,dtype=np.float32)
    rc = lib.replay_measure(ctx,case["ep"],case["rank"],case["tokens"],case["bp"],mode,
                            case["topk"].ctypes.data,case["peers"][mode == 2].ctypes.data,
                            args.warmup,args.iterations,args.samples,times.ctypes.data,buf.ctypes.data,words)
    if rc or not np.all(np.isfinite(times) & (times>0)):
        raise RuntimeError(f"run failed with status {rc}")
    verify(output,buf)
    return times.tolist()


def cases(ep,args):
    count = args.cases
    for name,index,counts in controls(ep,count):
        if name == "over_limit" and not args.edge:
            continue
        yield make_case(ep,name,index,counts)
    for k in range(len(DISTRIBUTIONS)):
        for name,index,counts in synthetic(ep,k,count):
            yield make_case(ep,name,index,counts,choose="replica" if index%4==3 else None)
    if args.edge:
        for num_split in (1, 2, 3, 4, 5, 8):
            yield split_case(ep, num_split)
        yield wide_split_case(ep)
        yield repeated_slot_case(ep)
        for n in (0,1,31,249,8191):
            name,index,counts = next(controls(ep,1))
            yield make_case(ep,"short",n,counts,short=n)
        hot = [0] * 1024
        for expert in (0,1,255,256,511,512,1022,1023):
            hot[expert] = ep * 8192
        for rank in (0,ep//2,ep-1):
            yield make_case(ep,"hot_topk",rank,hot)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ep",type=int,nargs="+",choices=EPS,default=[64,128])
    parser.add_argument("--cases",type=int,default=2)
    parser.add_argument("--edge",action="store_true")
    parser.add_argument("--cpu",action="store_true")
    parser.add_argument("--warmup",type=int,default=5)
    parser.add_argument("--iterations",type=int,default=20)
    parser.add_argument("--samples",type=int,default=3)
    parser.add_argument("--library",type=Path,default=HERE.parents[3]/"build/lb-notify-replay/liblb_notify_replay.so")
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if min(args.cases,args.iterations,args.samples)<1 or args.warmup<0:
        parser.error("invalid timing settings")
    if not args.cpu and not os.environ.get("ASCEND_RT_VISIBLE_DEVICES","").isdigit():
        parser.error("select a single exclusive physical card with ASCEND_RT_VISIBLE_DEVICES")
    args.out.mkdir(parents=True,exist_ok=False)
    meta = dict(vars(args),physical_device=os.getenv("ASCEND_RT_VISIBLE_DEVICES"),network=False)
    (args.out/"args.json").write_text(json.dumps(meta,indent=2,default=str))
    device = None if args.cpu else load_device(args.library)
    count = 0
    try:
        with (args.out/"cases.csv").open("w",newline="") as f:
            writer = None
            for ep in args.ep:
                for c in cases(ep,args):
                    row = {k:v for k,v in c.items() if isinstance(v,(str,int))}
                    old = expected(c,False)
                    new = expected(c,True)
                    if not c["triggered"]:
                        for key in ("total","send","recv","inclusive","head","mask","lists"):
                            assert np.array_equal(old[key],new[key]),key
                    print(f"EP{ep} {c['name']}/{c['index']} rank={c['rank']} triggered={c['triggered']}",
                          end=" ",flush=True)
                    values = {}
                    for mode in ((0,1,2) if count%2==0 else (2,1,0)):
                        values[mode] = measure(device,c,mode,new if mode==2 else old,args)
                    if device:
                        for mode,label in enumerate(MODES):
                            row[label] = statistics.median(values[mode])
                            row[label+"_samples"] = json.dumps(values[mode])
                        row["delta_notify"] = row["lb_notify"]-row["notify"]
                        row["delta_layout_notify"] = row["lb_notify"]-row["layout_notify"]
                        print(" ".join(f"{label}={row[label]:.2f}" for label in MODES),end=" ")
                    print("PASS",flush=True)
                    if writer is None:
                        writer = csv.DictWriter(f,list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
                    count += 1
    finally:
        if device and device[0].replay_close(device[1]):
            raise RuntimeError("device release failed")
    (args.out/"complete.json").write_text(json.dumps(dict(cases=count,ended=time.time())))
    print("PASS",count,"CPU" if args.cpu else "NPU","matched cases",flush=True)


if __name__ == "__main__":
    main()
