# SPDX-License-Identifier: Apache-2.0
"""The served parsers (tool calls: deepseek_v41; reasoning: deepseek_v4) against the 1214 reference parser.

Kit 12 does not change either parser; this records whether they agree with 1214's parse_message_from_completion_text
on 1214-format output. The model outputs are the reference encoder's own rendering of assistant turns (reasoning,
content, parallel tool calls with string, number, object and array arguments), i.e. exactly what the template teaches
the model to emit. Expected: the reference parser's result on the same text (with its EOS). A difference is a finding
to report, not a failure to fix here: the one known difference (a trailing "\n\n" in the content before tool calls)
is printed; any other difference fails the test.
"""
import json
import os
import subprocess
import sys
import tempfile

import pytest

import front_common as fc

MODEL = fc.model_dir()

ASSISTANTS = {
    "reasoning_and_answer": ({"role": "assistant", "reasoning_content": "The user asks for the module's purpose.",
                              "content": "textwrap wraps and fills text. 我很感谢 🙂"}, True),
    "parallel_two_calls": ({"role": "assistant", "reasoning_content": "Two independent calls.", "content": "",
                            "tool_calls": [
                                {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments":
                                 json.dumps({"location": "Paris", "unit": "celsius"})}},
                                {"id": "c2", "type": "function", "function": {"name": "read_file", "arguments":
                                 json.dumps({"path": "textwrap.py", "lines": 20})}}]}, True),
    "parallel_three_calls_text_first": ({"role": "assistant", "reasoning_content": "Three calls.",
                                         "content": "Calling three tools.",
                                         "tool_calls": [
                                             {"id": "c3", "type": "function", "function": {"name": "get_weather",
                                              "arguments": json.dumps({"location": "São Paulo \"centro\"\nline 2"})}},
                                             {"id": "c4", "type": "function", "function": {"name": "read_file",
                                              "arguments": json.dumps({"path": "a b/c.py", "lines": 0})}},
                                             {"id": "c5", "type": "function", "function": {"name": "get_weather",
                                              "arguments": json.dumps({"location": "Rome", "unit": "fahrenheit",
                                                                       "extra": {"k": [1, 2.5, None, True]}})}}]},
                                        True),
    "chat_mode_call": ({"role": "assistant", "content": "One call.",
                        "tool_calls": [{"id": "c6", "type": "function", "function": {"name": "read_file",
                                        "arguments": json.dumps({"path": "shutil.py"})}}]}, False),
    "spellings_in_arguments": ({"role": "assistant", "reasoning_content": "Odd argument text.", "content": "",
                                "tool_calls": [{"id": "c7", "type": "function", "function": {"name": "read_file",
                                                "arguments": json.dumps({"path": "<｜ref｜>x<｜/ref｜> & </tag>"})}}]},
                               True),
}


def completion(assistant, thinking):
    """The text the model emits after the generation prompt: the reference prompt of [user, assistant] minus the
    reference prompt of [user] (which ends with the generation prompt). Tools keep the reasoning rendered."""
    enc, _ = fc.reference()
    user = {"role": "user", "content": "Use the tools as needed."}
    mode = "thinking" if thinking else "chat"
    sys_tools = {"role": "system", "tools": fc.TOOLS}
    head = str(enc.encode_messages([sys_tools, user], thinking_mode=mode))
    full = str(enc.encode_messages([sys_tools, user, assistant], thinking_mode=mode))
    assert full.startswith(head), "the reference's assistant turn does not continue its generation prompt"
    return full[len(head):]


def _norm_args(a):
    return json.loads(a) if isinstance(a, str) else a


def test_parsers_agree_with_reference():
    enc, _ = fc.reference()
    names = list(ASSISTANTS)
    texts = {n: completion(*ASSISTANTS[n]) for n in names}
    eos = enc.eos_token
    cases = [{"text": texts[n][:-len(eos)] if texts[n].endswith(eos) else texts[n], "thinking": ASSISTANTS[n][1]}
             for n in names]
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "out.json")
        e = {k: v for k, v in os.environ.items() if not k.startswith("VLLM_")}
        e.update(PYTHONPATH=fc.ENGINE, VLLM_V41_ENCODING_1214="1")
        p = subprocess.run([sys.executable, "-B", os.path.join(fc.HERE, "parser_worker.py")],
                           input=json.dumps({"model": MODEL, "out": out, "tools": fc.TOOLS, "cases": cases}),
                           text=True, capture_output=True, env=e, timeout=600, cwd=td)
        assert p.returncode == 0, p.stderr[-3000:]
        with open(out) as f:
            got = json.load(f)
    diffs = []
    for n, g in zip(names, got):
        want = enc.parse_message_from_completion_text(texts[n], "thinking" if ASSISTANTS[n][1] else "chat")
        w_calls = [{"name": t["function"]["name"], "arguments": _norm_args(t["function"]["arguments"])}
                   for t in want["tool_calls"]]
        for mode, r in (("non-streaming", g), ("streaming", g["stream"])):
            calls = [{"name": t["name"], "arguments": _norm_args(t["arguments"])} for t in r["tool_calls"]]
            if calls != w_calls:
                diffs.append((n, mode, "tool_calls", calls, w_calls))
            if (r["reasoning"] or "") != (want["reasoning_content"] or ""):
                diffs.append((n, mode, "reasoning", r["reasoning"], want["reasoning_content"]))
            if (r["content"] or "") != (want["content"] or ""):
                diffs.append((n, mode, "content", r["content"], want["content"]))
    # KNOWN difference (reported to the owner, parsers unchanged): the served tool parser keeps the "\n\n" that
    # separates the text from the DSML calls block in the content; the reference strips it (its block start token
    # includes it). The chat route turns an all-whitespace content into None (_parse_tool_calls_from_content).
    known = [d for d in diffs if d[2] == "content" and (d[3] or "") == (d[4] or "") + "\n\n"]
    for d in diffs:
        print("PARSER DIFFERENCE", "KNOWN" if d in known else "NEW", json.dumps(d, ensure_ascii=False))
    assert len(known) == len(diffs), f"{len(diffs) - len(known)} new differences (printed above)"
