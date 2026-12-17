# SPDX-License-Identifier: Apache-2.0
"""Kit 12 parser worker: the served tool-call parser (deepseek_v41) and reasoning parser (deepseek_v4) on model output.

  PYTHONPATH=<engine tree> python parser_worker.py < job.json

job: {"model": DIR, "out": PATH, "tools": [...], "cases": [{"text": model output without the final EOS,
       "thinking": bool}, ...]}
Non-streaming: the reasoning parser's extract_reasoning, then the tool parser's extract_tool_calls on the content (the
chat route's order). Streaming: the output ids (the checkpoint tokenizer's encode of the text, control tokens as ids)
go one at a time through the output processor's incremental detokenizer (skip_special_tokens False, as the tool
parser's adjust_request sets), the reasoning parser's extract_reasoning_streaming until is_reasoning_end_streaming,
then the tool parser's extract_tool_calls_streaming; deltas are joined per tool-call index.
"""
import json
import sys


def main():
    job = json.load(sys.stdin)
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.reasoning import ReasoningParserManager
    from vllm.sampling_params import SamplingParams
    from vllm.tokenizers.deepseek_v41 import DeepseekV41Tokenizer
    from vllm.tool_parsers import ToolParserManager
    from vllm.v1.engine import EngineCoreRequest
    from vllm.v1.engine.detokenizer import IncrementalDetokenizer

    tok = DeepseekV41Tokenizer.from_pretrained(job["model"])
    tool_cls = ToolParserManager.get_tool_parser("deepseek_v41")
    reasoning_cls = ReasoningParserManager.get_reasoning_parser("deepseek_v4")
    out = []
    for c in job["cases"]:
        kw = {"thinking": c["thinking"]}
        req = ChatCompletionRequest.model_validate({"model": "m", "messages": [{"role": "user", "content": "x"}],
                                                    "tools": job["tools"], "chat_template_kwargs": kw})
        rp = reasoning_cls(tok, chat_template_kwargs=kw)
        tp = tool_cls(tok, req.tools)
        req = tp.adjust_request(rp.adjust_request(request=req))
        reasoning, content = rp.extract_reasoning(c["text"], req)
        info = tp.extract_tool_calls(content or "", req)
        res = {"reasoning": reasoning, "content": info.content if info.tools_called else content,
               "tools_called": info.tools_called,
               "tool_calls": [{"name": t.function.name, "arguments": t.function.arguments} for t in info.tool_calls],
               "skip_special_tokens": req.skip_special_tokens}
        # streaming
        ids = tok.encode(c["text"], add_special_tokens=False)
        sp = SamplingParams(skip_special_tokens=req.skip_special_tokens, max_tokens=8192)
        d = IncrementalDetokenizer.from_new_request(tok, EngineCoreRequest(
            request_id="p", prompt_token_ids=[0], mm_features=None, sampling_params=sp, pooling_params=None,
            arrival_time=0.0, lora_request=None, cache_salt=None, data_parallel_rank=None))
        rp2, tp2 = reasoning_cls(tok, chat_template_kwargs=kw), tool_cls(tok, req.tools)
        prev_text, prev_ids, in_reasoning = "", [], c["thinking"]
        s_reason, s_content, calls = [], [], {}
        tool_prev, tool_prev_ids = "", []
        for tid in ids:
            d.update([tid], False)
            delta = d.get_next_output_text(False, delta=True)
            cur_text, cur_ids = prev_text + delta, prev_ids + [tid]
            if in_reasoning:
                m = rp2.extract_reasoning_streaming(prev_text, cur_text, delta, prev_ids, cur_ids, [tid])
                if m is not None:
                    if m.reasoning:
                        s_reason.append(m.reasoning)
                    if m.content:   # content after </think> in the same delta goes to the tool parser below
                        tm = tp2.extract_tool_calls_streaming(tool_prev, tool_prev + m.content, m.content,
                                                              tool_prev_ids, tool_prev_ids + [tid], [tid], req)
                        tool_prev, tool_prev_ids = tool_prev + m.content, tool_prev_ids + [tid]
                        if tm is not None:
                            _collect(tm, s_content, calls)
                if rp2.is_reasoning_end_streaming(cur_ids, [tid]):
                    in_reasoning = False
            else:
                tm = tp2.extract_tool_calls_streaming(tool_prev, tool_prev + delta, delta, tool_prev_ids,
                                                      tool_prev_ids + [tid], [tid], req)
                tool_prev, tool_prev_ids = tool_prev + delta, tool_prev_ids + [tid]
                if tm is not None:
                    _collect(tm, s_content, calls)
            prev_text, prev_ids = cur_text, cur_ids
        res["stream"] = {"reasoning": "".join(s_reason) or None, "content": "".join(s_content) or None,
                         "tool_calls": [calls[k] for k in sorted(calls)]}
        out.append(res)
    with open(job["out"], "w") as f:
        json.dump(out, f)


def _collect(m, content, calls):
    if m.content:
        content.append(m.content)
    for tc in m.tool_calls or []:
        e = calls.setdefault(tc.index, {"name": None, "arguments": ""})
        if tc.function is not None:
            if tc.function.name:
                e["name"] = tc.function.name
            if tc.function.arguments:
                e["arguments"] += tc.function.arguments


if __name__ == "__main__":
    main()
