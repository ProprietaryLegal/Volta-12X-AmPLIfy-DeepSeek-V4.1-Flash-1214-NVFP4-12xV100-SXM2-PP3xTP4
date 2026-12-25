# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_STORE_MARKS: the rule by hand. The tests through the real scheduler and store workers need
simulated slots and are not part of this tree."""

import pytest

from vllm.v1.core.sched import v41_store_files as sf
from vllm.v1.core.sched.v41_multi_seq import MarkRule, RingTrack


def test_rule_by_hand():
    rule = MarkRule(4_092, 3_072)
    kept = [end for end in range(1, 128_001) if rule.keeps(end, 128_000)]
    assert kept == [4_092, 8_184, 12_276, 16_368, 32_736, 65_472, 98_208]
    assert not rule.keeps(4_092, 7_163) and rule.keeps(4_092, 7_164)
    track = RingTrack(3_072)
    with pytest.raises(RuntimeError):
        track.start_mark(4_092, 4_092)
    track.start_mark(4_092, 4_092 + 2_286)
    assert not track.live_clean(4_092)  # no ordinary hit may start there


def test_fingerprint():
    assert "VLLM_V41_LOAD_AHEAD" in sf.FINGERPRINT_EXCLUDED  # changes no saved bit
    assert "VLLM_V41_STORE_MARKS" not in sf.FINGERPRINT_EXCLUDED  # an engine without marks never opens such a set
