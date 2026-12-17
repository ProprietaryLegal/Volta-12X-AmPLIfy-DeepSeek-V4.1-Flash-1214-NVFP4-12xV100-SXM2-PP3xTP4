# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_DETOK_TAIL through the output processor's incremental detokenizer, on CPU, with the checkpoint's tokenizer.

Expected streamed text: kit 11's tree (the old path, the stream primed with the whole prompt), and kit 12's tree with
the switch off. Every delta, the final text and the matched stop string must be identical in all three runs.
Prompts: the upstream test's public multilingual string (vllm#67153, tests/detokenizer/test_decode_stream_seed.py)
cut at every token, so that some prompts end inside a multi-byte character; the public chats of front_common rendered
by the 1214 reference encoder; runs of the end-of-sentence token; the empty prompt. Stop strings with and without
include_stop_str_in_output, fed one and three tokens at a time.
Run: python -m pytest -q tests/v41_front1214/test_detok_tail.py  (K12_ENGINE_TREE, K12_BASE_TREE, K12_MODEL_DIR)
"""
import json
import os
import subprocess
import sys
import tempfile

import pytest

import front_common as fc

MODEL = fc.model_dir()
TEXT = ("Hi.  café naïve e\u0301 我很感谢你的热情 🙂🌶️ 👩\u200d💻 𠜎 ပုံပြင် "
        "the is ok , isn't it ? i do not          know   ")
CONTINUATION = " Sure 🙂 the thing , 我 isn't ."


def tok():
    return fc.reference()[1].backend_tokenizer


def enc(s):
    return tok().encode(s, add_special_tokens=False).ids


def eos():
    return tok().token_to_id("<｜end▁of▁sentence｜>")


def cases():
    out, cont = [], enc(CONTINUATION)
    ids = enc(TEXT)
    for cut in range(1, len(ids) + 1):
        for specials in (0, 1, 7):
            prompt = ids[:cut] + [eos()] * specials
            for skip in (True, False):
                out.append({"prompt": prompt, "output": cont + [eos()], "skip": skip})
                out.append({"prompt": prompt, "output": [prompt[-1]] + cont, "skip": skip})
    # the public chats as the 1214 reference renders them, answered with a reasoning turn
    answer = enc("<think>It reads the file 我很感谢 🙂.</think>The answer is 42 🌶️.<｜end▁of▁sentence｜>")
    for name, (msgs, tools, kw) in fc.chat_cases().items():
        prompt, _ = fc.ref_ids(msgs, tools, thinking=kw.get("thinking", True))
        for skip in (True, False):
            out.append({"prompt": prompt, "output": answer, "skip": skip})
    for stop in (["the thing"], ["我", "isn't"]):
        for include in (False, True):
            for chunk in (1, 3):
                out.append({"prompt": ids, "output": cont + [eos()], "skip": True, "stop": stop,
                            "include_stop": include, "chunk": chunk})
    for skip in (True, False):
        out.append({"prompt": [], "output": cont + [eos()], "skip": skip})
    return out


CASES = cases()


def run(tree, env):
    if not os.path.isdir(os.path.join(tree, "vllm")):
        pytest.skip(f"INCONCLUSIVE: engine tree {tree} not present")
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "out.json")
        e = {k: v for k, v in os.environ.items() if not k.startswith("VLLM_")}
        e.update(env, PYTHONPATH=tree)
        job = {"model": MODEL, "out": out, "cases": CASES, "time_prompts": TIME_PROMPTS}
        p = subprocess.run([sys.executable, "-B", os.path.join(fc.HERE, "detok_worker.py")], input=json.dumps(job),
                           text=True, capture_output=True, env=e, timeout=1800, cwd=td)
        if p.returncode != 0:
            raise RuntimeError(p.stderr[-3000:])
        with open(out) as f:
            return json.load(f)


def long_prompt(n_tokens):
    src = fc.stdlib()
    ids = enc(src)
    while len(ids) < n_tokens:
        ids = ids + ids
    return ids[:n_tokens]


TIME_PROMPTS = [long_prompt(128000), long_prompt(250000)]
_R = {}


def runs():
    if not _R:
        _R["tail"] = run(fc.ENGINE, {"VLLM_V41_DETOK_TAIL": "1"})
        _R["off"] = run(fc.ENGINE, {"VLLM_V41_DETOK_TAIL": "0"})
        if os.path.isdir(os.path.join(fc.BASE, "vllm")):
            _R["kit11"] = run(fc.BASE, {})
    return _R


def test_cases_cover_prompt_ends_inside_a_character():
    ends = sum(tok().decode(c["prompt"], skip_special_tokens=c["skip"]).endswith("\ufffd")
               for c in CASES if c["prompt"])
    assert ends >= 8, ends


def test_switch_read_from_environment():
    r = runs()
    assert r["tail"]["detok_tail"] is True and r["off"]["detok_tail"] is False
    assert all(c["class"] == "FastIncrementalDetokenizer" for c in r["tail"]["cases"])


def test_tail_streams_the_same_text_as_the_whole_prompt():
    r = runs()
    tail, off = r["tail"]["cases"], r["off"]["cases"]
    bad = [i for i, (a, b) in enumerate(zip(tail, off)) if a != b]
    assert len(tail) == len(off) == len(CASES) and not bad, bad[:10]
    stops = [c["stop"] for c, case in zip(tail, CASES) if case.get("stop")]
    assert any(s is not None for s in stops), stops   # the stop cases do stop


def test_switch_off_identical_to_kit11():
    r = runs()
    if "kit11" not in r:
        pytest.skip(f"INCONCLUSIVE: kit 11's tree {fc.BASE} is not here")
    assert r["off"]["cases"] == r["kit11"]["cases"]
    assert r["tail"]["cases"] == r["kit11"]["cases"]


def test_first_update_time():
    """MEASURED on this host, one core: the first update after a long prompt, whole-prompt seed against the tail."""
    r = runs()
    for t, o in zip(r["tail"]["times_ms"], r["off"]["times_ms"]):
        print(f"DETOK first update at {o['prompt_tokens']} prompt tokens: whole prompt {o['first_update_ms']:.2f} ms, "
              f"tail {t['first_update_ms']:.3f} ms")
        assert t["first_update_ms"] < o["first_update_ms"] / 10
