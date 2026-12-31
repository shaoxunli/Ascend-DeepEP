"""Migrated public helpers and Clos ABI contracts; CPU/framework only."""

import inspect
from contextlib import contextmanager
from types import SimpleNamespace
import pytest

torch = pytest.importorskip("torch")
import deep_ep  # noqa: E402
from deep_ep.backends.direct import Config as OriginalConfig  # noqa: E402
from deep_ep.backends.direct.elastic import EPHandle as ClosHandle  # noqa: E402
from deep_ep.backends.direct.api import Buffer, ElasticBuffer  # noqa: E402


def test_platform_aliases_preserve_source_size_hints_including_sixteen_ranks():
    canonical = deep_ep.Config(num_compute_units=32, udma_peers_per_worker=2)
    old = deep_ep.Config(num_sms=32, udma_peers_per_worker=2)
    for world in (2, 8, 16, 64):
        expected = OriginalConfig(32, udma_peers_per_worker=2).get_nvl_buffer_size_hint(12288, world, 129)
        assert canonical.get_scaleup_buffer_size_hint(12288, world, 129) == expected
        assert old.get_nvl_buffer_size_hint(12288, world, 129) == expected
    with pytest.raises(TypeError, match="conflicting"):
        deep_ep.Config(num_compute_units=20, num_sms=32)


def test_selected_clos_api_publishes_upstream_names():
    assert "num_nvl_bytes" in inspect.signature(Buffer).parameters
    assert "num_gpu_timeout_secs" in inspect.signature(ElasticBuffer).parameters
    assert "num_sms" in inspect.signature(ElasticBuffer.dispatch).parameters
    assert "num_sms" in inspect.signature(ElasticBuffer.combine).parameters


def test_public_handle_recognizes_both_backend_types_but_pod_checks_remain_specific():
    h = object.__new__(ClosHandle)
    h.num_sms = 32
    assert isinstance(h, deep_ep.EPHandle)
    assert h.num_compute_units == 32
    assert not issubclass(type(h), deep_ep.EPHandle)
    assert isinstance(object.__new__(deep_ep.EPHandle), deep_ep.EPHandle)


def test_cpu_helpers_do_not_initialize_npu():
    before = torch.npu.is_initialized() if hasattr(torch, "npu") else False
    deep_ep.Config(num_compute_units=64).get_scaleup_buffer_size_hint(256, 16, 17)
    assert (torch.npu.is_initialized() if hasattr(torch, "npu") else False) == before


def test_clos_accepts_public_event_dependencies_without_recording_or_waiting():
    from deep_ep.backends.direct.elastic import _validate_event_dependency, _validate_epilogue_event

    event = object.__new__(deep_ep.EventHandle)
    _validate_event_dependency(event, True)
    _validate_epilogue_event(event)
    with pytest.raises(ValueError):
        _validate_event_dependency(event, False)
    with pytest.raises(TypeError):
        _validate_epilogue_event(object())


def test_clos_event_imports_are_the_public_classes():
    from deep_ep.backends import direct as clos
    from deep_ep.backends.direct import event

    assert clos.EventHandle is event.EventHandle is deep_ep.EventHandle
    assert clos.EventOverlap is event.EventOverlap is deep_ep.EventOverlap


@pytest.mark.parametrize("expand", [False, True])
def test_inline_lb_dispatch_stream_and_ownership(monkeypatch, expand):
    """Exercise the actual Host path with CPU tensors in place of device allocations."""
    from deep_ep.backends.direct import elastic

    logical = torch.arange(8).view(1, 8)
    physical = logical.clone()
    mask = torch.ones(1, 8, dtype=torch.bool)
    counts = torch.ones(9, dtype=torch.int32)
    packed = torch.zeros(24, dtype=torch.int32)
    x = torch.ones(1, 128, dtype=torch.bfloat16)
    trace = []

    @contextmanager
    def stream_after(stream, event):
        assert stream == "comm" and event == "producer"
        trace.append("enter")
        yield
        trace.append("exit")

    def prepare(routes, experts, tolerance):
        assert routes is logical and (experts, tolerance) == (64, 100)
        trace.append("prepare")
        return physical, mask, counts, packed

    def dispatch(*args):
        assert args[2] is physical and args[4] == 72
        assert args[-2] == 32 and args[-1][0] is mask and args[-1][1] is counts
        trace.append("dispatch")
        return (x, None, logical, None, [1] * 9, *([None] * 6)), [None] * 5, mask

    def permute(*args):
        trace.append("permute")
        return x, None, None, None, None, None

    monkeypatch.setattr(elastic, "_get_allocation_stream_id", lambda _: None)
    monkeypatch.setattr(elastic, "_try_record_event", lambda _: "producer")
    monkeypatch.setattr(elastic, "_use_stream_after_event", stream_after)
    monkeypatch.setattr(elastic, "_record_recv_outputs_on_current_stream", lambda *a, **k: None)
    monkeypatch.setattr(elastic, "_is_capturing", lambda: False)
    buf = SimpleNamespace(
        _ensure_alive=lambda: None, use_fp8_dispatch=False, num_max_tokens_per_rank=1, num_topk=8,
        num_ranks=8, hidden=128, group=None, allow_hybrid_mode=True, transport="udma", num_device_aiv=64,
        _udma_schedule="peer", _udma_auto_policy=None, _udma_config=OriginalConfig(num_aiv=32),
        num_bytes=1, get_buffer_size_hint=lambda *a: 0, _communication_stream="comm", _handle_token=object(),
        _use_early_single_source_combine=False, _unpermute_pipeline_chunk_tokens=0, fused_layout_notify=False,
        _finish_comm_event=lambda *a, **k: trace.append("finish"),
        _validate_lb_inputs=lambda *args: round(args[-1] * 10000),
        _native=SimpleNamespace(prepare_load_balance=prepare, intranode_dispatch_from_topk=dispatch, permute=permute),
    )
    inline = dict(topk_idx=logical, num_experts=64, num_redundant_experts=1, do_expand=expand)
    for extra in (dict(lb_plan=object()), dict(handle=object()), dict(num_redundant_experts=2)):
        with pytest.raises(ValueError):
            ElasticBuffer.dispatch(buf, x, **(inline | extra))
    with pytest.raises(NotImplementedError):
        ElasticBuffer.dispatch(buf, x, do_cpu_sync=False, **inline)
    with pytest.raises(ValueError, match="load_tolerance"):
        ElasticBuffer.dispatch(buf, x, topk_idx=logical, num_experts=64, load_tolerance=0.0)
    assert not trace

    handle = ElasticBuffer.dispatch(buf, x, **inline)[3]
    assert handle.topk_idx is physical
    assert (handle.num_experts, handle.logical_num_experts) == (72, 64)
    tail = (["permute"] if expand else []) + ["exit", "finish"]
    assert trace == ["enter", "prepare", "dispatch"] + tail
    plan = elastic.LBPlan(buf._handle_token, 8, 64, (physical, mask, counts, packed))
    for copy in (True, False):
        trace.clear()
        handle = ElasticBuffer.dispatch(buf, x, lb_plan=plan, do_expand=expand, do_handle_copy=copy)[3]
        assert (handle.topk_idx is physical) == (not copy)
        assert trace == ["enter", "dispatch"] + tail
