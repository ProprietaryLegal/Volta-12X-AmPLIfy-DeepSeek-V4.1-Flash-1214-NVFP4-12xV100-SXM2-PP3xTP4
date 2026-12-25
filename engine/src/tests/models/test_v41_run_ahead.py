# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_PP_RUN_AHEAD: the host's own last position, and what checks it."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.models.deepseek_v41 import run_ahead
from vllm.v1.worker.gpu.model_states.deepseek_v41 import DeepseekV41ModelState

pytestmark = pytest.mark.cpu_test


@pytest.fixture(autouse=True)
def nothing_left():
    run_ahead._witnesses.clear()
    yield
    assert run_ahead._step is None
    run_ahead._witnesses.clear()


class Asked(torch.Tensor):
    """Positions that count how often the host asked for a value."""

    asked = 0

    def item(self):
        Asked.asked += 1
        return super().item()


def positions(start: int, rows: int) -> torch.Tensor:
    return torch.arange(start, start + rows).as_subclass(Asked)


def test_the_host_asks_only_outside_a_step() -> None:
    Asked.asked = 0
    p = positions(131072, 877)
    assert run_ahead.end_position(p) == 131949 and Asked.asked == 1
    with run_ahead.prompt_step(877, 131949):
        assert [run_ahead.end_position(p) for _ in range(6)] == [131949] * 6
    assert Asked.asked == 1 and len(run_ahead._witnesses) == 1
    with run_ahead.prompt_step(9, 9):
        assert not run_ahead._witnesses  # the earlier step was compared


def test_a_wrong_number_is_found_one_step_later() -> None:
    with run_ahead.prompt_step(877, 131950):
        assert run_ahead.end_position(positions(131072, 877)) == 131950
    with pytest.raises(RuntimeError, match="131950.*131949"):
        with run_ahead.prompt_step(9, 9):
            pass


def test_refusals() -> None:
    for rows, end in ((8, 8), (2048, 4096), (877, 876)):
        with pytest.raises(ValueError):
            with run_ahead.prompt_step(rows, end):
                pass
    with run_ahead.prompt_step(877, 877):
        with pytest.raises(RuntimeError, match="positions"):
            run_ahead.end_position(positions(0, 876))
        with pytest.raises(RuntimeError, match="inside"):
            with run_ahead.prompt_step(877, 877):
                pass


@pytest.mark.parametrize(
    ("change", "named"),
    [
        ({}, True),
        ({"on": False}, False),
        ({"capture": True}, False),
        ({"is_dummy_batch": True}, False),
        ({"mode": CUDAGraphMode.FULL}, False),
        ({"num_reqs": 2}, False),
        ({"computed": 131949}, False),  # a decode step of a long group
        ({"rows": 8}, False),
        ({"rows": 2048}, False),
        ({"rows": 2047}, True),
    ],
)
def test_which_steps_name_their_end(change: dict, named: bool) -> None:
    c = {"on": True, "capture": False, "is_dummy_batch": False, "mode": CUDAGraphMode.NONE,
         "num_reqs": 1, "computed": 131072, "rows": 877} | change
    batch = SimpleNamespace(
        is_dummy_batch=c["is_dummy_batch"],
        num_reqs=c["num_reqs"],
        num_scheduled_tokens=np.array([c["rows"]] * c["num_reqs"], dtype=np.int32),
        num_computed_tokens_np=np.array([c["computed"]] * c["num_reqs"]),
        prefill_len_np=np.array([131949] * c["num_reqs"]),
    )
    state = SimpleNamespace(_run_ahead=c["on"])
    with DeepseekV41ModelState._ahead_step(state, batch, c["mode"], c["capture"]):
        step = run_ahead._step
        assert (step is not None) == named
        if named:
            assert (step.rows, step.end) == (c["rows"], c["computed"] + c["rows"])
