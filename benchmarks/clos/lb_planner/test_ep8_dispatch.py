"""EP8 collective check of CLOS V2 LB. Run with torchrun on eight idle devices."""

import argparse
import datetime
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from workloads import reference


def inputs(n, width, hot, seed=471):
    rng = np.random.default_rng(seed)
    logical = np.empty((8, n, width), np.int64)
    # Every complete 64-row group has exactly equal logical counts.
    for src in range(8):
        offsets = rng.permutation(64)[:width]
        index = (np.arange(n)[:, None] + offsets) % 64
        logical[src] = rng.permutation(64)[index]
    if hot:
        for src, row in enumerate(logical):
            mask = (row[:, 1:] != 0).all(1)
            row[mask, 0] = 0
            row[src::113, -1] = -1
            row[src::307] = -1
    return logical


def physical_oracle(logical, tolerance_bp=100):
    counts = np.bincount(logical[logical >= 0], minlength=64)
    plan = reference(counts.tolist(), 8, tolerance_bp)
    result = np.where(logical >= 0, logical + logical // 8, -1)
    used = np.zeros(64, np.int32)
    for dst, expert in enumerate(plan.output[:8]):
        if expert >= 0:
            idx = np.flatnonzero(logical == expert)
            start = used[expert]
            used[expert] += 128 * plan.output[8 + dst]
            result.flat[idx[start:used[expert]]] = 9 * dst + 8
    return result, plan


def payload(row, hidden):
    # Signatures encode the source, token and column with bounded exact BF16 values.
    # Six base-7 digits distinguish every EP8 source row. Each row contains
    # repeated signatures so the full payload can be checked without large int64 tiles.
    powers = torch.tensor([1, 7, 49, 343, 2401, 16807, 1, 49])
    digits = ((row[:, None] // powers) % 7 - 3).bfloat16()
    return digits.repeat(1, (hidden + 7) // 8)[:, :hidden].contiguous()


def scales(rows, hidden):
    return (rows[:, None] * (hidden // 128) + torch.arange(hidden // 128) + 1).float() / 8192


def gate(row, k):
    return ((row[:, None] * 17 + torch.arange(k)) % 251 + 1).float() / 256


def receive(routes, rank, stride, expand, alignment):
    n, k = routes.shape[1:]
    ids = torch.from_numpy(routes).reshape(-1, k)
    valid = ids // stride == rank
    rows = torch.where(valid.any(1))[0]
    idx = torch.where(valid, ids % stride, -1)[rows]
    w = torch.where(idx >= 0, gate(rows, k), 0.)
    counts = torch.bincount(idx[idx >= 0], minlength=stride)
    padded = (counts + alignment - 1) // alignment * alignment
    if not expand:
        return rows, idx, w, counts, padded, None, rows
    offsets = padded.cumsum(0) - padded
    mapping = torch.full_like(idx, -1)
    expanded = torch.full((int(padded.sum()),), -1, dtype=torch.long)
    weights = torch.zeros(len(expanded))
    for slot in range(stride):
        row, col = torch.where(idx == slot)
        pos = torch.arange(len(row)) + offsets[slot]
        mapping[row, col] = pos
        expanded[pos] = rows[row]
        weights[pos] = w[row, col]
    return expanded, idx, weights, counts, padded, mapping, rows


def check(name, actual, expected):
    value = actual.cpu()
    if not torch.equal(value, expected):
        if value.shape != expected.shape:
            raise AssertionError(f"{name} shapes {value.shape} != {expected.shape}")
        bad = value != expected
        first = tuple(torch.nonzero(bad)[0])
        raise AssertionError(f"{name}: {bad.sum()} mismatches, {first} {value[first]} != {expected[first]}")


class RoutingChecks(unittest.TestCase):
    """Device-independent cross-check of the per-rank acceptance oracle."""

    def test_preserve_logical_hits(self):
        for k in (8, 16):
            for hot in (False, True):
                ids = inputs(512, k, hot)
                physical, gold = physical_oracle(ids)
                self.assertEqual(bool(gold.cut), hot)
                owner = physical // 9
                local = physical % 9
                replicas = np.array(gold.output[:8])
                decoded = np.where(local == 8, replicas[owner], 8 * owner + local)
                np.testing.assert_array_equal(np.where(physical < 0, -1, decoded), ids)
                seen = 0
                for rank in range(8):
                    expanded, idx, w, counts, padded, mapping, rows = receive(physical, rank, 9, True, 128)
                    valid = idx >= 0
                    self.assertTrue(valid.any(1).all())
                    self.assertEqual(len(expanded), int(padded.sum()))
                    self.assertEqual(int((expanded >= 0).sum()), int(counts.sum()))
                    check("expanded row", expanded[mapping[valid]], rows[:, None].expand_as(idx)[valid])
                    check("gate", w[mapping[valid]], gate(rows, k)[valid])
                    seen += int(counts.sum())
                self.assertEqual(seen, int((ids >= 0).sum()))

    def test_detect_corruption(self):
        with self.assertRaisesRegex(AssertionError, "1 mismatches"):
            check("corrupted", torch.tensor([2, 4]), torch.tensor([3, 4]))


def run(args):
    import torch.distributed as dist
    import torch_npu  # noqa: F401
    from deep_ep.backends.global_clos import ElasticBuffer
    from deep_ep.backends.direct.elastic import LBPlan

    rank = int(os.environ["RANK"])
    n, h, k = args.tokens, args.hidden, args.topk
    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=90))
    assert dist.get_world_size() == 8
    buf = ElasticBuffer(dist.group.WORLD, num_max_tokens_per_rank=n, hidden=h, num_topk=k,
                        explicitly_destroy=True, transport="udma", combine_notify=True, use_fp8_dispatch=args.fp8)
    if rank == 0:
        print("BUFFER READY", n, h, k, flush=True)
    rows = torch.arange(rank*n, (rank+1)*n)
    x = payload(rows, h)
    if args.fp8:
        assert h % 128 == 0
        quantized = x.to(torch.float8_e4m3fn)
        scale = scales(rows, h).T.contiguous().npu().T
        x = (quantized.npu(), scale)
        cached_x = ((-payload(rows, h)).to(torch.float8_e4m3fn).npu(), scale)
    else:
        x = x.npu()
        cached_x = -x
    weights = gate(rows, k).npu()
    measurements = []
    saved_batches = {}
    paths = ["original", "reference", "integrated"]
    if not args.before_only:
        paths.append("inline")
    for hot in (False, True):
        logical = inputs(n, k, hot)
        physical, gold = physical_oracle(logical)
        assert bool(gold.cut) == hot
        router = torch.from_numpy(logical[rank]).npu()
        for expand in (False, True):
            alignment = 128 if expand else 1
            handles = {}
            for path in paths:
                if rank == 0:
                    print("CHECK", hot, expand, path, flush=True)
                prepared = None
                if path in ("reference", "integrated"):
                    prepared = buf.lb_get_redundancy_mapping(router, 64)
                opts = dict(do_expand=expand, expert_alignment=alignment, topk_weights=weights, num_sms=32)
                if path == "inline":
                    # Inspect ownership only outside the timing loop. Capture a pointer,
                    # never a reference to the private plan that could extend its lifetime.
                    allocated = []
                    init = LBPlan.__init__

                    def capture(plan, *args):
                        init(plan, *args)
                        allocated.append(plan.physical_topk_idx.data_ptr())

                    with patch.object(LBPlan, "__init__", capture):
                        result = buf.dispatch(x, topk_idx=router, num_experts=64, num_redundant_experts=1, **opts)
                    assert allocated == [result[3].topk_idx.data_ptr()]
                    assert allocated[0] != router.data_ptr()
                elif path == "integrated":
                    result = buf.dispatch(x, lb_plan=prepared, **opts)
                    assert result[3].topk_idx.data_ptr() != prepared.physical_topk_idx.data_ptr()
                else:
                    idx = router if path == "original" else prepared.physical_topk_idx
                    result = buf.dispatch(x, topk_idx=idx, num_experts=64 if path == "original" else 72, **opts)
                recv, idx, rw, handle, _ = result
                torch.npu.synchronize()
                if prepared is not None:
                    check("physical", prepared.physical_topk_idx, torch.from_numpy(physical[rank]))
                    check("mapping", prepared.redundancy_mapping, torch.tensor(gold.output[:8]))
                    check("quota", prepared.transfer_blocks, torch.tensor(gold.output[8:]))
                    assert bool(prepared.triggered.item()) == hot
                routes = logical if path == "original" else physical
                stride = 8 if path == "original" else 9
                out, local, w, counts, aligned, mapping, source = receive(routes, rank, stride, expand, alignment)
                valid = out >= 0
                check("src_idx", handle._dispatch_layout[3], source % n)
                assert handle.num_recv_tokens == len(source)
                check("expert_counts", handle.num_unaligned_recv_tokens_per_expert, counts)
                assert handle.num_recv_tokens_per_expert_list == aligned.tolist()
                if prepared is not None:
                    check("planning counts", prepared.local_expert_counts, counts)
                if expand:
                    assert idx is None
                    check("permute", handle._permute_layout[2], mapping)
                else:
                    check("local topk", idx, local)
                check("weights", rw.cpu()[valid], w[valid])
                if args.fp8:
                    recv, recv_scale = recv
                    check("FP8 scales", recv_scale.cpu()[valid], scales(out[valid], h))
                for start in range(0, len(out), 1024):
                    sl = slice(start, start+1024)
                    check("x", recv[sl].cpu().bfloat16()[valid[sl]], payload(out[sl][valid[sl]], h))
                # An expert-dependent exact integer result, including the remote replica slot.
                slots = torch.arange(stride) + rank*8
                if stride == 9:
                    slots[-1] = gold.output[rank]
                values = (slots % 5 + 1).repeat_interleave(aligned) if expand else (
                    (slots[local] % 5 + 1) * (local >= 0)).sum(1)
                expert_y = values.bfloat16().view(-1, 1).expand(-1, h).contiguous().npu()
                y, gw, _ = buf.combine(expert_y, handle, topk_weights=rw, num_sms=32)
                expect = torch.from_numpy(logical[rank])
                total = ((expect % 5 + 1) * (expect >= 0)).sum(1)
                check("combine", y, total[:, None].expand(-1, h).bfloat16())
                check("weight return", gw, torch.where(expect >= 0, gate(rows, k), 0.))
                if path in ("integrated", "inline"):
                    assert handle.logical_num_experts == 64 and handle.num_experts == 72
                    assert bool(handle.lb_status[3].item()) == hot
                    check("handle physical", handle.topk_idx, torch.from_numpy(physical[rank]))
                    check("handle mapping", handle.redundancy_mapping, torch.tensor(gold.output[:8]))
                    check("handle quotas", handle.transfer_blocks, torch.tensor(gold.output[8:]))
                    # Ensure the first plan survives a subsequent call with different routes.
                    if hot:
                        old_handle, old_data, old_y, old_idx, old_sig, old_valid = saved_batches.pop((path, expand))
                        check("prior physical", old_handle.topk_idx, old_idx)
                        assert old_handle.topk_idx.data_ptr() != handle.topk_idx.data_ptr()
                        assert not bool(old_handle.lb_status[3].item())
                        if path == "inline":
                            replay_x = buf.dispatch(x, handle=old_handle, do_expand=expand)[0]
                            if args.fp8:
                                replay_x = replay_x[0]
                            check("prior cached x", replay_x[:, :8].cpu().bfloat16()[old_valid], old_sig)
                        replay, _, _ = buf.combine(old_data, old_handle, num_sms=32)
                        check("prior microbatch", replay, old_y)
                    else:
                        saved_batches[path, expand] = (
                            handle, expert_y, y.cpu(), handle.topk_idx.cpu(), recv[:, :8].cpu().bfloat16()[valid], valid
                        )
                    ref = handles["reference"][0]
                    check("rank prefix", handle._dispatch_layout[0], ref._dispatch_layout[0][:, rank].cpu())
                    for i in (1, 2, 3, 4, 5):
                        check("layout"+str(i), handle._dispatch_layout[i], ref._dispatch_layout[i].cpu())
                    check("dst slots", handle.dst_buffer_slot_idx, ref.dst_buffer_slot_idx.cpu())
                    for cached_w in (None, weights):
                        again = buf.dispatch(cached_x, handle=handle, do_expand=expand, topk_weights=cached_w)
                        cached = again[0]
                        if args.fp8:
                            cached, cached_scale = cached
                            check("cached scales", cached_scale.cpu()[valid], scales(out[valid], h))
                        check("cached x", cached.cpu().bfloat16()[valid], -recv.cpu().bfloat16()[valid])
                        if cached_w is not None:
                            check("cached weights", again[2].cpu()[valid], w[valid])
                handles[path] = (handle, expert_y, rw)
                dist.barrier()
            if not args.before_only:
                # Settings belong to the fresh call. A cached call must not replan.
                with unittest.TestCase().assertRaisesRegex(ValueError, "fresh dispatch"):
                    buf.dispatch(x, handle=handles["inline"][0], do_expand=expand, num_redundant_experts=1)
                if hot:
                    tolerant_routes, tolerant_plan = physical_oracle(logical, tolerance_bp=10000)
                    transient = router.clone()
                    other = buf.dispatch(
                        x, topk_idx=transient, num_experts=64, num_redundant_experts=1, load_tolerance=1.0,
                        async_with_compute_stream=True, **opts,
                    )
                    other[-1].current_stream_wait()
                    transient.fill_(-1)
                    check("input reuse", other[3].topk_idx, torch.from_numpy(tolerant_routes[rank]))
                    assert bool(other[3].lb_status[3].item()) == (
                        tolerant_plan.initial_peak > tolerant_plan.initial_target
                    )
                    del other
            check("logical unchanged", router, torch.from_numpy(logical[rank]))
            if rank == 0:
                print("PASS", hot, expand, "replicas", gold.cut, "peak", gold.initial_peak, gold.peak, flush=True)
            if not args.iters:
                continue

            def invoke(path, op):
                saved, data, gate_out = handles[path]
                if op == "combine":
                    return buf.combine(data, saved, topk_weights=gate_out, num_sms=32)
                if path == "original":
                    return buf.dispatch(x, topk_idx=router, num_experts=64, **opts)
                if path == "inline":
                    return buf.dispatch(x, topk_idx=router, num_experts=64, num_redundant_experts=1, **opts)
                plan = buf.lb_get_redundancy_mapping(router, 64)
                if path == "reference":
                    return buf.dispatch(x, topk_idx=plan.physical_topk_idx, num_experts=72, **opts)
                return buf.dispatch(x, lb_plan=plan, **opts)

            for op in ("dispatch", "combine"):
                assert list(handles) == paths
                for path in paths:
                    for _ in range(args.warmup):
                        invoke(path, op)
                for sample in range(args.samples):
                    shift = sample % len(paths)
                    for path in paths[shift:] + paths[:shift]:
                        a = torch.npu.Event(enable_timing=True)
                        b = torch.npu.Event(enable_timing=True)
                        torch.npu.synchronize()
                        dist.barrier()
                        a.record()
                        for _ in range(args.iters):
                            invoke(path, op)
                        b.record()
                        b.synchronize()
                        us = float(a.elapsed_time(b)) * 1000 / args.iters
                        assert 0 < us < 1e7
                        measurements.append(dict(hot=hot, expand=expand, op=op, path=path, sample=sample,
                                                 rank=rank, us=us, replicas=gold.cut,
                                                 recv=handles[path][0].num_recv_tokens,
                                                 expanded=handles[path][0].num_expanded_tokens))
    torch.npu.synchronize()
    dist.barrier()
    buf.destroy()
    dist.destroy_process_group()
    Path(f"{args.output}.{rank}.json").write_text(json.dumps(measurements))
    print("DONE", rank, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--fp8", action="store_true")
    parser.add_argument("--before-only", action="store_true", help="run the original three paths on an older LB wheel")
    parser.add_argument("--output", default="ep8")
    run(parser.parse_args())
