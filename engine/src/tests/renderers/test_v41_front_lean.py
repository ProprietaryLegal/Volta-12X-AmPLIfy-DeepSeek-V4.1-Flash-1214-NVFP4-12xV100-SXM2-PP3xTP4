# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_FRONT_LEAN: the lean encoder against the checkpoint's own encoder (encoding_1214.py, vendored byte for
byte), which is the expected value of every case here: same text, same control spans, same refusals, input untouched.
The prefix search is held against a character-by-character count."""

import copy
import json
import random

import pytest

from vllm.renderers import prefix_token_cache as ptc
from vllm.third_party.deepseek_v41 import encoding_1214 as ref
from vllm.third_party.deepseek_v41 import encoding_1214_lean as lean

WORDS = ["page", "the", "order\n", " of ", "<think>", "</think>", "<｜User｜>", "<｜Assistant｜>", "<tool_result>",
         "{content}", "{eos}", "<｜/box｜>", "<｜ref｜>", "é", "漢字", "😀", "\n\n", "<image", "｜DSML｜", ""]


def words(r, most=12):
    return "".join(r.choice(WORDS) for _ in range(r.randrange(most)))


def tool(r, k):
    return {"type": "function", "function": {"name": f"f{k}", "description": words(r), "parameters": {
        "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}


def content(r):
    kind = r.randrange(6)
    if kind < 3:
        return words(r, 30)
    if kind == 3:
        return None if r.random() < 0.3 else ""
    return [{"type": "text", "text": words(r)} for _ in range(r.randrange(1, 4))]


def chat(r):
    messages, number = [], 0
    if r.random() < 0.7:
        messages.append({"role": "system", "content": words(r, 30)})
        if r.random() < 0.7:
            messages[-1]["tools"] = [tool(r, k) for k in range(r.randrange(1, 4))]
        if r.random() < 0.15:
            messages[-1]["response_format"] = {"type": "object", "x": words(r)}
    for _ in range(r.randrange(1, 9)):
        role = r.choice(["user", "user", "assistant", "assistant", "assistant", "system", "latest_reminder"])
        m = {"role": role, "content": words(r) if role in ("system", "latest_reminder") else content(r)}
        if role == "user" and r.random() < 0.1:
            m["task"] = r.choice(sorted(ref.VALID_TASKS))
        if role == "user" and r.random() < 0.1:
            m["tools"] = [tool(r, 9)]
        if role == "user" and r.random() < 0.1:
            m["content_blocks"] = [{"type": "text", "text": words(r)}, {"type": "other"}]
        if role == "assistant":
            if r.random() < 0.7:
                m["reasoning_content"] = words(r)
            if r.random() < 0.1:
                m["wo_eos"] = True
        messages.append(m)
        if role == "assistant" and r.random() < 0.6:
            ids = [f"c{number + k}" for k in range(r.randrange(1, 4))]
            number += len(ids)
            m["tool_calls"] = [{"id": i, "type": "function", "function": {"name": "f0", "arguments": r.choice([
                json.dumps({"path": words(r), "n": 3, "deep": {"a": [1, None, True]}}), "not json", "{}"])}} for i in ids]
            r.shuffle(ids)
            messages += [{"role": "tool", "tool_call_id": i, "content": content(r)} for i in ids]
    return messages


def both(messages, **kwargs):
    results = []
    for encode in (ref.encode_messages, lean.encode_messages):
        given = copy.deepcopy(messages)
        try:
            results.append(encode(given, **kwargs))
        except Exception as error:  # noqa: BLE001 - which error is part of the comparison
            results.append(type(error))
        assert given == messages, f"{encode.__module__} changed the caller's messages"
    return results


def test_equals_the_reference_on_random_chats():
    r, texts, refused = random.Random(1223), 0, 0
    for _ in range(6000):
        messages = chat(r)
        want, got = both(messages, thinking_mode=r.choice(["thinking", "chat"]), drop_thinking=r.random() < 0.5,
                         reasoning_effort=r.choice([None, 75, 100, "high", "low"]))
        if isinstance(want, type):
            assert got is want
            refused += 1
            continue
        assert type(got) is ref._Prompt and str(got) == str(want) and got.special_spans == want.special_spans
        texts += 1
    assert texts > 4000 and refused > 0


@pytest.mark.parametrize("messages", [
    [{"role": "user", "content": "a " + ref.IMAGE_PLACEHOLDER}],
    [{"role": "user", "content": [{"type": "text", "text": ref.IMAGE_PLACEHOLDER}]}],
    [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y", "reasoning_content": ref.IMAGE_PLACEHOLDER}],
    [{"role": "user", "content": "x", "tools": [{"type": "function"}]}],
    [{"role": "user", "content": "x", "tool_calls": [{"id": "1"}]}],
    [{"role": "nobody", "content": "x"}],
    [{"role": "user", "content": "x", "task": "unknown"}],
])
def test_refuses_what_the_reference_refuses(messages):
    want, got = both(messages, thinking_mode="thinking")
    assert isinstance(want, type) and got is want


def test_a_callers_control_spans_are_plain_text():
    text = ref._special("<｜User｜>")
    want, got = both([{"role": "user", "content": text}], thinking_mode="chat")
    assert got.special_spans == want.special_spans and got == want


def test_an_effort_out_of_range_is_refused():
    want, got = both([{"role": "user", "content": "x"}], thinking_mode="thinking", reasoning_effort=101)
    assert want is AssertionError and got is AssertionError


def test_prefix_search(monkeypatch):
    monkeypatch.setattr(ptc, "_FRONT_LEAN", True)
    r = random.Random(7)
    for ram in (False, True):
        monkeypatch.setattr(ptc, "_PREFIX_RAM", ram)
        for _ in range(3000):
            size = r.choice([0, 1, 2, 255, 256, 257, 1023, 1024, 1025, 3071, 3072, 3073, 9000])
            a = "".join(r.choice("ab") for _ in range(size))
            at = r.randrange(size + 1)
            b = a[:at] + r.choice(["", "c", "漢", "c" * 700]) + a[at + r.randrange(2):]
            if r.random() < 0.3:
                a, b = tuple(a), tuple(b)
            want = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            assert ptc.common_prefix_len(a, b) == want
