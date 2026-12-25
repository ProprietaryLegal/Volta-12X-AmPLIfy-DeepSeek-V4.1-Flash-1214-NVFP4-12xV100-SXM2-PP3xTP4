# SPDX-License-Identifier: Apache-2.0
"""Five stages on three boards (layers 0-7, 8-13, 14-27, 28-35, 36-39): what
each stage owns and what crosses. The table is written by hand from the model:
KV sources 2, 8 (ratio 2), 14 (ratio 2), 20 (ratio 1), index sources 2, 8, 14,
20, 24, 28, 32, 36, Engram layers 1 and 14, drafter taps 37-39."""

from types import SimpleNamespace

import pytest

from vllm.models.deepseek_v41 import contract

FIVE = (0, 8, 14, 28, 36)
RESIDUAL = ("hidden", "pre")
MIRROR = RESIDUAL + ("kv_rows", "index_keys")
ENGRAM = RESIDUAL + ("engram_rows",)


@pytest.fixture
def config(monkeypatch):
    monkeypatch.setenv(contract.DIAGNOSTIC_KNOB, "1")
    return SimpleNamespace(
        num_hidden_layers=40,
        kv_source_layer_ids=[2, 8, 14, 20],
        index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
        engram_layer_ids=[1, 14],
        compress_ratios=[0, 0] + [2] * 18 + [1] * 20 + [0] * 3,
    )


@pytest.mark.parametrize(
    "rank, layers, own, mirror, export, upstream, tail, commits, receives, sends",
    [
        (0, (0, 8), (2,), None, None, None, None, True, (), ENGRAM),
        (1, (8, 14), (8,), None, None, None, 14, True, ENGRAM, RESIDUAL),
        (2, (14, 28), (14, 20), None, 20, 14, None, True, RESIDUAL, MIRROR),
        (3, (28, 36), (), 20, 20, None, None, False, MIRROR, MIRROR),
        (4, (36, 40), (), 20, None, None, None, False, MIRROR, ()),
    ],
)
def test_plan(
    config, rank, layers, own, mirror, export, upstream, tail, commits, receives, sends
):
    plan = contract.stage_plans(config, FIVE)[rank]
    assert (plan.first, plan.stop) == layers
    assert plan.own_sources == own
    assert plan.store_sources == tuple(sorted(own + ((20,) if mirror else ())))
    assert (plan.mirror_source, plan.export_source) == (mirror, export)
    assert (plan.upstream_engram, plan.tail_engram) == (upstream, tail)
    assert plan.commits is commits
    assert (plan.receives, plan.sends) == (receives, sends)
    assert plan.holds_embedding is (rank in (0, 4))


def test_hand_offs_meet(config):
    for starts in (FIVE, (0, 14, 28)):
        plans = contract.stage_plans(config, starts)
        assert plans[0].receives == () and plans[-1].sends == ()
        for a, b in zip(plans, plans[1:]):
            assert a.sends == b.receives


def test_three_stages_are_unchanged(config):
    plans = contract.stage_plans(config, (0, 14, 28))
    assert [p.sends for p in plans] == [RESIDUAL, MIRROR, ()]
    assert [p.tail_engram for p in plans] == [14, None, None]


def test_skip_on_every_stage_from_layer_20_on(config):
    plans = contract.stage_plans(config, FIVE)
    assert contract.mid_prefill_skip_ranks(plans, 20) == (2, 3)
    assert [contract.prefill_skip_stage(p, 20, True) for p in plans] == [
        False, False, True, True, True,
    ]


def test_not_without_the_diagnostic_switch(config, monkeypatch):
    monkeypatch.delenv(contract.DIAGNOSTIC_KNOB)
    with pytest.raises(ValueError, match="not qualified"):
        contract.stage_plans(config, FIVE)


@pytest.mark.parametrize(
    "starts, reason",
    [
        ((0, 7, 14, 28, 36), "only a ratio-1 source can be mirrored"),
        ((0, 2, 8, 14, 28), "two stages after the reader"),
        ((0, 8, 14, 28, 37), "not an index source"),
    ],
)
def test_other_cuts_name_their_reason(config, monkeypatch, starts, reason):
    monkeypatch.setattr(contract, "DIAGNOSTIC_STARTS", (starts,))
    with pytest.raises(ValueError, match=reason):
        contract.stage_plans(config, starts)


def test_engram_weights_are_loaded_where_they_are_applied(config):
    plans = contract.stage_plans(config, FIVE)
    name = "model.layers.14.engram.wkv.weight"
    keeps = [contract.stage_keeps_weight(p, name) for p in plans[1:3]]
    assert keeps == [True, False]
    assert not contract.stage_keeps_weight(plans[1], "model.layers.14.attn.wq_a.weight")


def test_seats(config, monkeypatch):
    """Boards X = cards 0-3, Y = 4-7, P = 8-11 (the server's device order xyp)."""
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "8,6,14,8,4")
    seats = contract.worker_seats(5, 4)
    assert [s.card for s in seats] == [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3
    ]
    assert [str(s.share) for s in seats[::4]] == ["3/4", "3/4", "1", "1/4", "1/4"]
    for card in range(12):
        assert sum(s.share for s in seats if s.card == card) == 1
    # The first stage's reader needs device = rank; no hand-off stays on a card.
    assert [s.card for s in seats[:4]] == [0, 1, 2, 3]
    assert all(seats[r].card != seats[r + 4].card for r in range(16))


def test_seats_of_today(config, monkeypatch):
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "14,14,12")
    assert [s.card for s in contract.worker_seats(3, 4)] == list(range(12))
    assert not any(s.shared for s in contract.worker_seats(3, 4))
    with pytest.raises(ValueError, match="no board is named"):
        contract.worker_seats(5, 4)
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "8,8,8,8,8")
    with pytest.raises(ValueError, match="no board is named"):
        contract.worker_seats(5, 4)


def test_two_workers_stay_under_one_card_limit():
    from fractions import Fraction

    from vllm.models.deepseek_v41 import card_limit as cl

    # A card of 32,494 MiB with 29,998 used by two workers that reserved 17,000
    # and 9,000: 2,000 MiB are left under 31,998, 1,500 and 500 of them.
    parts = [
        cl.plan(cl.CardMemory(32494, 29998, reserved), 31998, Fraction(share))
        for reserved, share in ((17000, "3/4"), (9000, "1/4"))
    ]
    assert [p.allocator_limit for p in parts] == [18500, 9500]
    assert [p.headroom for p in parts] == [1500, 500]
    # One worker on a card: the limit less what is outside the allocator.
    alone = cl.plan(cl.CardMemory(32494, 28091, 25650), 31998)
    assert alone.allocator_limit == 31998 - (28091 - 25650) == 29557
    met = []
    with pytest.raises(ValueError, match="barrier"):
        cl.apply_checks(Fraction(1, 4), None)
    cl.apply_checks(Fraction(1, 4), met.append)
    cl.apply_checks(Fraction(1), None)


@pytest.mark.parametrize("partition, stages, waits", [("8,6,14,8,4", 5, 2), ("14,14,12", 3, 0)])
def test_every_worker_leaves_the_end_of_warm_up(monkeypatch, partition, stages, waits):
    """The runner's own capture_model, once a worker, all at the same time. The barrier is
    the world's: the middle one of five stages has its cards alone and must come to it too,
    or the other sixteen workers wait for ever. Three stages: nobody waits."""
    import contextlib
    import threading

    import torch

    from vllm.distributed import parallel_state, utils
    from vllm.v1.worker.gpu import model_runner as runner

    monkeypatch.setenv(contract.DIAGNOSTIC_KNOB, "1")
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", partition)
    monkeypatch.setenv("VLLM_V41_CARD_LIMIT_MIB", "31998")
    world, came, lock = 4 * stages, [], threading.Lock()
    wall = threading.Barrier(world)

    def barrier(group):
        assert group == "world"
        with lock:
            came.append(threading.current_thread().name)
        wall.wait(20)

    monkeypatch.setattr(torch.distributed, "barrier", barrier)
    monkeypatch.setattr(parallel_state, "get_world_group", lambda: SimpleNamespace(cpu_group="world"))
    monkeypatch.setattr(utils, "get_worker_rank_suffix", lambda: threading.current_thread().name)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    for name, value in dict(
        synchronize=None, mem_get_info=(4000 << 20, 32494 << 20), memory_reserved=9000 << 20,
        set_per_process_memory_fraction=None,
    ).items():
        monkeypatch.setattr(torch.cuda, name, lambda *a, value=value, **k: value)
    done, errors = [], []

    def worker(rank):
        me = SimpleNamespace(
            cudagraph_manager=SimpleNamespace(needs_capture=lambda: True, capture=lambda *a, **k: None),
            _check_graph_capture_headroom=lambda free: None, _ple_offload_connector=None,
            maybe_setup_dummy_loras=lambda c: contextlib.nullcontext(), lora_config=None, model=None,
            input_buffers=None, intermediate_tensors=None, block_tables=None, attn_groups=None,
            kv_cache_config=None, use_aux_hidden_state_outputs=False, v41_multi_seq=None, speculator=None,
            model_state=object.__new__(runner.DeepseekV41ModelState), device=None,
            parallel_config=SimpleNamespace(pipeline_parallel_size=stages, tensor_parallel_size=4, rank=rank),
        )
        try:
            runner.GPUModelRunner.capture_model(me)
            done.append(rank)
        except BaseException as e:  # noqa: BLE001 - judged below
            errors.append((rank, repr(e)))

    threads = [threading.Thread(target=worker, args=(r,), name=f"rank{r}") for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and sorted(done) == list(range(world))
    assert sorted(came) == sorted(f"rank{r}" for r in range(world) for _ in range(waits))


@pytest.mark.parametrize("partition, stages", [("8,6,14,8,4", 5), ("14,14,12", 3)])
def test_no_communicator_names_a_card_twice(monkeypatch, partition, stages):
    """NCCL refuses one. vLLM's own set-up, every
    group it asks for looked at through the seats: with a communicator no card comes twice."""
    from vllm import config as vllm_config
    from vllm.distributed import parallel_state as ps

    monkeypatch.setenv(contract.DIAGNOSTIC_KNOB, "1")
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", partition)
    seats, asked = contract.worker_seats(stages, 4), {}
    parallel = SimpleNamespace(
        data_parallel_size=1, enable_elastic_ep=False, pipeline_parallel_size=stages, tensor_parallel_size=4,
        enable_expert_parallel=False, prefill_context_parallel_size=1, enable_eplb=False,
    )
    whole = SimpleNamespace(
        parallel_config=parallel, model_config=SimpleNamespace(is_moe=True),
        kernel_config=SimpleNamespace(collective_kernel_selections={}),
    )

    def group(ranks, local_rank, backend, use_message_queue_broadcaster=False, group_name=None, use_device_communicator=True):
        asked[group_name] = ([list(r) for r in ranks], use_device_communicator)
        return SimpleNamespace(rank_in_group=0, use_device_communicator=use_device_communicator, unique_name=group_name)

    monkeypatch.setattr(vllm_config, "get_current_vllm_config", lambda: whole)
    monkeypatch.setattr(ps, "init_model_parallel_group", group)
    monkeypatch.setattr(ps, "get_world_group", lambda: SimpleNamespace(local_rank=0, device_group=None))
    for name, value in dict(is_initialized=True, get_world_size=4 * stages, get_rank=0, get_backend="nccl").items():
        monkeypatch.setattr(ps.torch.distributed, name, lambda *a, value=value: value)
    for name in ("_TP", "_PP", "_DP", "_EP", "_PCP", "_DCP", "_EPLB"):
        monkeypatch.setattr(ps, name, None)
    ps.initialize_model_parallel(4, stages, 1, 1, "nccl")
    assert {"tp", "pp"} <= set(asked) and asked["tp"][1]
    assert asked["pp"][1] is (stages == 3)
    for name, (ranks, communicator) in asked.items():
        for one in ranks:
            cards = [seats[r].card for r in one]
            assert not communicator or len(set(cards)) == len(cards), (name, one)


def test_shared_cards_need_the_direct_return(monkeypatch):
    import numpy as np  # noqa: F401 - the handler's own
    import torch

    from vllm.v1.worker.gpu import pp_utils

    monkeypatch.setenv(contract.DIAGNOSTIC_KNOB, "1")
    monkeypatch.setenv("VLLM_V41_PP_HOP6", "0")
    monkeypatch.setattr(torch.cuda, "current_stream", lambda d=None: None)
    monkeypatch.setattr(torch.cuda, "Stream", lambda d=None: None)
    for partition, stages in (("14,14,12", 3), ("8,6,14,8,4", 5)):
        monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", partition)
        pp = SimpleNamespace(is_last_rank=False, last_rank=4 * stages - 4, world_size=stages, rank_in_group=0,
                             make_sibling_device_group=lambda group_desc: None)
        monkeypatch.setattr(pp_utils, "get_pp_group", lambda pp=pp: pp)
        monkeypatch.setattr(pp_utils, "get_tp_group", lambda: SimpleNamespace(world_size=4, rank_in_group=0))
        if stages == 3:
            assert pp_utils.PPHandler(4, 5, None).back is None
        else:
            with pytest.raises(ValueError, match="PP_HOP6=1 is required"):
                pp_utils.PPHandler(4, 5, None)
