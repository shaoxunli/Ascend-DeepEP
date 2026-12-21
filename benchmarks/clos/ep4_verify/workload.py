"""Use one adapter, one route generator and one independent CPU oracle in both arms."""

from types import SimpleNamespace

from suite import WORLD, OPS, require, supported
from route_workloads import generate, statistics
from stage_metrics import route_counts, byte_ledger


def routes_for(c):
    mode = c["route"]
    opts = {
        "hot": {"route_mode": "rank_hotspot", "route_skew": 2.0},
        "group": {"route_mode": "local_group", "route_group_size": 2},
        "masked": {"route_mask_rate": 0.5},
    }.get(mode, {})
    e, k = c["experts_per_rank"], c["num_topk"]
    result = []
    for rank in range(WORLD):
        if mode in ("opposite", "zero_recv", "local"):
            dest = (rank + 2) % WORLD if mode == "opposite" else (0 if mode == "zero_recv" else rank)
            rows = [[dest * e + (t + j) % e for j in range(k)] for t in range(c["num_tokens"])]
        else:
            rows = generate(rank, c["num_tokens"], WORLD, e, k, seed=c["seed"], **opts)
        result.append(rows)
    return result


def ledger(c, op, routes, rank, idx_bytes, counts=None):
    if counts is None:
        counts = route_counts(routes, c["experts_per_rank"])
    raw = byte_ledger(
        counts,
        rank,
        tokens=c["num_tokens"],
        hidden=c["hidden"],
        topk=c["num_topk"],
        dtype=c["dtype"],
        idx_bytes=idx_bytes,
        op=OPS[op],
    )
    # Logical convention follows stage_metrics. A weight-free fresh call has no weight tensor.
    logical = raw["official_logical_bytes"]
    if op == "fresh":
        logical -= raw["official_logical_rows"] * c["num_topk"] * 4
    return {
        "logical": logical,
        "remote": raw["remote_payload_bytes"],
        "rows": raw["official_logical_rows"],
        "self_rows": raw["self_rows"],
    }


def make_buffer(c, huge):
    import torch.distributed as dist
    from deep_ep.backends.global_clos import Buffer, ElasticBuffer
    from deep_ep.backends.direct import Config

    fp8 = c["dtype"] == "fp8"
    common = dict(
        combine_notify=c["combine_notify"], transport="udma", explicitly_destroy=True, use_1g_huge_pages=huge
    )
    if c["api"] == "v1":
        hint = Config(c["num_aiv"]).get_nvl_buffer_size_hint(
            c["hidden"] * (1 if fp8 else 2),
            WORLD,
            c["num_tokens"],
            num_topk=c["num_topk"],
            use_fp8_dispatch=fp8,
            machine_type="global_clos",
        )
        return Buffer(dist.group.WORLD, num_nvl_bytes=hint, **common), hint
    v2 = ElasticBuffer(
        dist.group.WORLD,
        num_max_tokens_per_rank=c["num_tokens"],
        hidden=c["hidden"],
        num_topk=c["num_topk"],
        use_fp8_dispatch=fp8,
        **common,
    )
    return v2, getattr(v2, "num_bytes", None)


def combine_reference(g, a, rank):
    """Match BF16 rounding after the local expert reduction, before the inter-rank sum."""
    import torch

    source = g._dequantize_x(g._make_dispatch_x(rank, a), torch.bfloat16)
    idx = a.routes_cpu[rank]
    total = torch.zeros_like(source, dtype=torch.float32)
    for peer in range(WORLD):
        mask = (idx >= peer * a.experts_per_rank) & (idx < (peer + 1) * a.experts_per_rank)
        if a.expand:
            partial = torch.zeros_like(total)
            for j in range(a.num_topk):
                keep = mask[:, j]
                partial[keep] += source[keep].float()
            total += partial.to(torch.bfloat16).float()
        else:
            keep = mask.any(1)
            total[keep] += source[keep].float()
    weights = g._make_weights(rank, a).clone()
    weights[idx == -1] = 0
    return total.to(torch.bfloat16), weights


def check_dispatch(g, rank, a, out, ref, exp, handle=None, factor=1.0):
    import torch

    eq = g._assert_equal
    is_v1 = a.api == "v1"
    fresh = handle is None
    if is_v1:
        raw, perm, layout = out[:3]
        route = raw[4] if fresh else handle[0]
        eq("rank payload", raw[0], ref["recv_x"])
        if fresh:
            count, expert, membership = g._layout_reference(a.routes_cpu[rank], a)
            for name, v, expected in (
                ("layout rank", layout[0], count),
                ("layout expert", layout[2], expert),
                ("membership", layout[3], membership),
                ("local counts", torch.tensor(raw[3], dtype=torch.int32), ref["expert_counts"]),
                ("rank indices", raw[1], ref["recv_topk_idx"]),
            ):
                eq(name, v, expected)
        else:
            require(all(raw[i] is None for i in (1, 3, 4)), "cached V1 returned new route tensors")
        if factor is None:
            require(raw[2] is None, "V1 unexpected rank weights")
        else:
            eq("V1 rank weights", raw[2], ref["recv_topk_weights"] * factor)
        payload, weights = (perm[0], perm[1]) if a.expand else (raw[0], raw[2])
        if a.expand:
            p = perm[2] if fresh else handle[1]
            mapping = (p.expert_offsets, p.actual_expert_counts, p.recv_to_expanded_idx)
    else:
        payload, idx, weights, h, _ = out
        route = h._dispatch_layout
        require(h.num_channels == a.num_channels and h.num_sms == a.num_aiv, "V2 D/N mismatch")
        require(h.num_recv_tokens == ref["recv_src_idx"].numel(), "rank receive count mismatch")
        eq("public rank prefix", h.psum_num_recv_tokens_per_scaleup_rank, ref["rank_prefix"][:, rank])
        eq("expert counts", h.num_unaligned_recv_tokens_per_expert, ref["expert_counts"])
        eq(
            "expert prefix",
            h.psum_num_recv_tokens_per_expert,
            ref["expert_counts"].cumsum(0, dtype=torch.int32),
        )
        if not a.expand and fresh:
            eq("dispatch indices", idx, ref["recv_topk_idx"])
        else:
            require(idx is None, "unexpected received indices")
        if a.expand:
            mapping = h._permute_layout[:3]
    for i, key in (
        (0, "rank_prefix"),
        (1, "local_channel_prefix"),
        (2, "recv_channel_prefix"),
        (3, "recv_src_idx"),
        (5, "send_head"),
    ):
        eq(key, route[i], ref[key])
    if a.expand:
        for v, key in zip(mapping, ("expert_offsets", "actual_expert_counts", "recv_to_expanded_idx")):
            eq(key, v, exp[key])
    expected = exp["expanded_x"] if a.expand else ref["recv_x"]
    eq("dispatch payload/scales", payload, expected)
    if factor is None:
        require(weights is None, "unexpected returned weights")
    else:
        w = exp["expanded_topk_weights"] if a.expand else ref["recv_topk_weights"]
        eq("dispatch weights", weights, w * factor)
    return payload, weights


class Workload:
    def __init__(self, c, arm, rank, buffer):
        import torch
        import golden as g
        from deep_ep.backends.direct import Config, topk_idx_t

        self.c, self.arm, self.rank, self.b = c, arm, rank, buffer
        self.v1 = c["api"] == "v1"
        self.a = a = SimpleNamespace(**c)
        self.cfg = Config(a.num_aiv)
        limit = int(buffer._native.num_device_aiv())
        self.local_cfg = Config(min(64, limit))
        self.local_sms = self.local_cfg.num_aiv
        require(a.num_channels <= limit and a.num_aiv <= limit, "AIV limit")
        routes = routes_for(c)
        self.stats = statistics(routes, a.experts_per_rank, 2 if c["route"] == "group" else None)
        a.routes_cpu = [torch.tensor(rows, dtype=topk_idx_t) for rows in routes]
        self.idx = a.routes_cpu[rank].to("npu")
        self.x = g._to_npu(g._make_dispatch_x(rank, a))
        self.cx = g._to_npu(g._make_dispatch_x(rank, a, delta=1))
        self.w = g._make_weights(rank, a).to("npu")
        self.cw = self.w * 2
        counts = route_counts(routes, c["experts_per_rank"])
        self.ledgers = {
            op: ledger(c, op, routes, rank, self.idx.element_size(), counts) for op in c["operations"]
        }
        self.params = dict(async_finish=True, allocate_on_comm_stream=a.allocation_stream)
        self.experts = WORLD * a.experts_per_rank

    def dispatch(self, x, weights, handle=None):
        a, b = self.a, self.b
        if not self.v1:
            return b.dispatch(
                x,
                topk_idx=self.idx if handle is None else None,
                topk_weights=weights,
                handle=handle,
                num_experts=self.experts,
                num_sms=a.num_aiv,
                notify_num_sms=a.num_channels,
                do_expand=a.expand,
                expert_alignment=1,
                permute_num_sms=self.local_sms if a.expand else 0,
                do_handle_copy=a.copy,
                async_with_compute_stream=True,
                allocate_on_comm_stream=a.allocation_stream,
            )
        layout = perm = None
        if handle is None:
            layout = b.get_dispatch_layout(
                self.idx, self.experts, **self.params, **({"config": self.cfg} if self.arm == "B" else {})
            )
            raw = b.dispatch(
                x,
                num_tokens_per_rank=layout[0],
                num_tokens_per_expert=layout[2],
                is_token_in_rank=layout[3],
                topk_idx=self.idx,
                topk_weights=weights,
                expert_alignment=1,
                previous_event=layout[-1],
                config=self.cfg,
                **self.params,
                **({"notify_num_sms": a.num_channels} if self.arm == "B" else {}),
            )
        else:
            raw = b.dispatch(x, handle=handle[0], config=self.cfg, topk_weights=weights, **self.params)
        if a.expand:
            opts = (
                dict(recv_topk_idx=raw[1], num_tokens_per_expert=raw[3], expert_alignment=1)
                if handle is None
                else dict(handle=handle[1])
            )
            perm = b.permute(
                raw[0],
                config=self.local_cfg,
                topk_weights=raw[2],
                previous_event=raw[-1],
                **self.params,
                **opts,
            )
        return raw, perm, layout, (perm if a.expand else raw)[-1]

    def combine(self, weights):
        b, a = self.b, self.a
        if not self.v1:
            return b.combine(
                self.owned,
                self.handle,
                topk_weights=weights,
                num_sms=a.num_aiv,
                unpermute_num_sms=self.local_sms if a.expand else 0,
                async_with_compute_stream=True,
                allocate_on_comm_stream=a.allocation_stream,
            )
        agg = None
        x = self.owned
        if a.expand:
            agg = b.unpermute(x, self.handle[1], config=self.local_cfg, expanded_values=weights, **self.params)
            x, weights = agg[:2]
        result = b.combine(
            x,
            self.handle[0],
            config=self.cfg,
            topk_weights=weights,
            previous_event=agg[-1] if agg else None,
            **self.params,
        )
        return agg, result, result[-1]

    def functions(self):
        return {
            "fresh_w": lambda: self.dispatch(self.x, self.w),
            "fresh": lambda: self.dispatch(self.x, None),
            "cached": lambda: self.dispatch(self.cx, None, self.handle),
            "cached_w": lambda: self.dispatch(self.cx, self.cw, self.handle),
            "combine": lambda: self.combine(None),
            "combine_w": lambda: self.combine(self.rw),
        }

    def validate(self, progress):
        import torch
        import golden as g
        from profiling import _consume_profile_result as wait

        a, rank = self.a, self.rank
        done = []

        def gold(delta):
            ref = g._dispatch_reference(rank, a, delta=delta)
            exp = (
                g._permute_reference(
                    ref["recv_x"], ref["recv_topk_idx"], ref["recv_topk_weights"], ref["expert_counts"]
                )
                if a.expand
                else None
            )
            return ref, exp

        def run(name):
            progress(name, done)
            r = self.functions()[name]()
            wait(r)
            return r

        fresh = run("fresh_w")
        self.handle = (fresh[0][4], fresh[1][2] if a.expand else None) if self.v1 else fresh[3]
        ref, exp = gold(0)
        recv, self.rw = check_dispatch(g, rank, a, fresh, ref, exp)
        self.owned = g._dequantize_x(recv, torch.bfloat16).clone()
        expected_x = exp["expanded_x"] if a.expand else ref["recv_x"]
        g._assert_equal("expert input", self.owned, g._dequantize_x(expected_x, torch.bfloat16))
        del expected_x, recv
        done.append("fresh_w")
        check_dispatch(g, rank, a, run("fresh"), ref, exp, factor=None)
        done.append("fresh")
        del ref, exp
        if not self.v1:
            progress("snapshot" if a.copy else "borrowed", done)
            torch.npu.synchronize()
            if a.copy:
                # Destroy the original route contents once both fresh calls have completed.
                # Feed a new input to subsequent measured Fresh calls.
                self.idx.fill_(-1)
                torch.npu.synchronize()
                self.idx = a.routes_cpu[rank].to("npu")
            g._assert_equal("retained input route", self.handle.topk_idx, a.routes_cpu[rank])
            done.append("snapshot" if a.copy else "borrowed")
        ref, exp = gold(1)
        for op, factor in (("cached", None), ("cached_w", 2.0)):
            if supported(self.c, self.arm, op):
                check_dispatch(g, rank, a, run(op), ref, exp, self.handle, factor)
                done.append(op)
        del ref, exp
        expected, expected_w = combine_reference(g, a, rank)

        def compare(name, result):
            z = result[1] if self.v1 else result
            g._assert_equal(name, z[0], expected)
            if name.endswith("_w"):
                g._assert_equal("returned weights", z[1], expected_w)
            else:
                require(z[1] is None, "unexpected unweighted combine weights")

        for op in ("combine", "combine_w"):
            compare(op, run(op))
            done.append(op)
        if a.stress:
            progress("reuse", done)
            for i in range(a.stress):
                weighted = supported(self.c, self.arm, "cached_w") and i % 2 == 0
                factor = (2.0, 0.5, 4.0)[(i // 2) % 3]
                w = self.w * factor if weighted else None
                cached = self.dispatch(self.cx, w, self.handle)
                wait(cached)
                if i % 32 == 0 or i == a.stress - 1:
                    ref, exp = gold(1)
                    check_dispatch(g, rank, a, cached, ref, exp, self.handle, factor if weighted else None)
                    del ref, exp
                z = self.combine(self.rw if i % 2 == 0 else None)
                wait(z)
                if i % 32 == 0 or i == a.stress - 1:
                    compare("combine_w" if i % 2 == 0 else "combine", z)
                del z, cached
            done.append("reuse")
        del compare
        expected = expected_w = None
        progress("retained", done)
        ref, exp = gold(0)
        check_dispatch(g, rank, a, fresh, ref, exp)
        done.append("retained")
        torch.npu.synchronize()
        return done
