# SPDX-License-Identifier: Apache-2.0
"""Kit 12 front-end worker: turns chats into ids through the API server's own objects, on CPU.

Run by the tests in a fresh process so the switches are read from the environment at import, exactly as on the
server (VLLM_V41_ENCODING_1214, VLLM_V41_PREFIX_TOKEN_CACHE, VLLM_V41_DETOK_TAIL):

  PYTHONPATH=<engine tree> python front_worker.py < job.json

job: {"model": DIR, "out": RESULT_JSON_PATH, "jobs": [{"kind": ..., ...}, ...]}; kinds:
  openai     {"request": ChatCompletionRequest body}         -> OpenAIServingRender.render_chat (the chat route's
                                                                 preprocessing: OpenAIServingChat.render_chat_request)
  anthropic  {"request": AnthropicMessagesRequest body}      -> AnthropicServingMessages._convert_anthropic_to_openai_request,
                                                                 then render_chat (the /v1/messages route)
  tokenize   {"request": TokenizeChatRequest body}           -> OpenAIServingTokenization.create_tokenize (/tokenize)
  sync       {"request": ChatCompletionRequest body}         -> BaseRenderer.render_chat (the synchronous renderer path)
  text       {"request": ChatCompletionRequest body}         -> the rendered prompt text (tokenize=False) and its spans
  direct     {"messages": [...], "tools": ..., "kwargs": {...}} -> tokenizer.apply_chat_template(tokenize=True)
  encode     {"messages", "tools", "kwargs", "encode_kwargs"}  -> tokenizer.encode of the rendered prompt, and of str()
  refuse     {"messages", "kwargs"}                            -> tokenizer(prompt) and tokenizer([prompt, prompt])
  concurrent {"requests": [ChatCompletionRequest body, ...]}   -> render_chat of all of them at once (asyncio.gather)
Every job reports the ids the prefix token caches reused for it ("reused"). Every chat job also reports _PrefixCacheBoundaries' boundaries for its ids, the tool dicts the route rendered with,
and (openai, anthropic) the prompt text handed to tokenization (read by wrapping the renderer's
_tokenize_prompt_async, which then runs unchanged) and the request's messages after the route's conversion. The result lists, per job, the ids or the
error ("error": "<type>: <message>"), and at the end the prefix token caches' statistics.
The server is the profile's: tool parser deepseek_v41, reasoning parser deepseek_v4, default chat template kwargs
{"thinking": true}, auto tool choice, max_model_len 524288.
"""
import asyncio
import json
import sys
from types import SimpleNamespace


def main():
    job = json.load(sys.stdin)
    model = job["model"]
    from vllm.config import ModelConfig, VllmConfig
    from vllm.entrypoints.anthropic.protocol import AnthropicMessagesRequest
    from vllm.entrypoints.anthropic.serving import AnthropicServingMessages
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.chat_completion.serving import _PrefixCacheBoundaries
    from vllm.entrypoints.serve.render.serving import OpenAIServingRender
    from vllm.entrypoints.serve.tokenize.protocol import TokenizeChatRequest
    from vllm.entrypoints.serve.tokenize.serving import OpenAIServingTokenization
    from vllm.renderers.registry import renderer_from_config

    mc = ModelConfig(model=model, tokenizer=model, tokenizer_mode="deepseek_v41", dtype="half",
                     max_model_len=524288, served_model_name="deepseek-v4.1-flash")
    vc = VllmConfig(model_config=mc)
    renderer = renderer_from_config(vc)
    kwargs = {"thinking": True}

    class Registry:   # the model registry's one question: is this the served model
        async def check_model(self, name):
            return None

    render = OpenAIServingRender(mc, renderer, Registry(), request_logger=None, chat_template=None,
                                 chat_template_content_format="auto", enable_auto_tools=True,
                                 tool_parser="deepseek_v41", reasoning_parser="deepseek_v4",
                                 default_chat_template_kwargs=kwargs)
    engine = SimpleNamespace(model_config=mc, renderer=renderer, input_processor=None, vllm_config=vc,
                             io_processor=None)
    models = SimpleNamespace(lora_requests={}, is_base_model=lambda name: True,
                             model_name=lambda lora=None: "deepseek-v4.1-flash")
    tokenize = OpenAIServingTokenization(engine, models, render, request_logger=None, chat_template=None,
                                         chat_template_content_format="auto", default_chat_template_kwargs=kwargs)
    tokenize._is_model_supported = lambda name: True
    boundaries = _PrefixCacheBoundaries()
    tok = renderer.get_tokenizer()

    def ids_of(engine_inputs):
        assert len(engine_inputs) == 1, len(engine_inputs)
        return list(engine_inputs[0]["prompt_token_ids"])

    def sync_render(req):
        from vllm.renderers import merge_kwargs as mk   # as preprocess_chat merges its defaults
        tool_dicts = [t.model_dump() for t in req.tools] if req.tools else None
        defaults = mk(kwargs, dict(tools=tool_dicts, tokenize=False))
        chat_params = req.build_chat_params(None, "auto").with_defaults(defaults)
        tok_params = req.build_tok_params(mc)
        (_,), (engine_input,) = renderer.render_chat([req.messages], chat_params, tok_params)
        return [engine_input]

    # the prompt text of the last chat render, as the renderer handed it to tokenization (str of the TextPrompt)
    last_text = [None]
    base_tokenize = type(renderer)._tokenize_prompt_async

    async def tokenize_and_record(self, prompt, params):
        last_text[0] = str(prompt["prompt"])
        return await base_tokenize(self, prompt, params)
    type(renderer)._tokenize_prompt_async = tokenize_and_record

    async def run_one(j):
        kind = j["kind"]
        if kind == "direct":   # the tokenizer's own chat template call, for cases that are not OpenAI requests
            ids = tok.apply_chat_template(j["messages"], tools=j.get("tools"), tokenize=True, **j["kwargs"])
            return {"ids": list(ids)}
        if kind == "encode":   # tokenizer.encode of the rendered prompt (intact) and of its plain str copy
            text = tok.apply_chat_template(j["messages"], tools=j.get("tools"), tokenize=False, **j["kwargs"])
            return {"ids": list(tok.encode(text, **j["encode_kwargs"])),
                    "plain_ids": list(tok.encode(str(text), **j["encode_kwargs"]))}
        if kind == "refuse":   # the batched tokenizer call on a rendered prompt (the microbatcher's call)
            text = tok.apply_chat_template(j["messages"], tokenize=False, **j["kwargs"])
            out = {}
            for name, arg in (("single", text), ("batch", [text, text])):
                try:
                    r = tok(arg, add_special_tokens=False)
                    out[name] = {"ids": r["input_ids"]}
                except Exception as e:
                    out[name] = {"error": f"{type(e).__name__}: {e}"}
            return out
        if kind == "concurrent":   # several chat requests rendered at once (the microbatcher would batch them)
            reqs = [ChatCompletionRequest.model_validate(b) for b in j["requests"]]
            results = await asyncio.gather(*(render.render_chat(r) for r in reqs))
            return {"ids_list": [ids_of(r[1]) for r in results]}
        body = j["request"]
        if kind == "anthropic":
            req = AnthropicServingMessages._convert_anthropic_to_openai_request(
                AnthropicMessagesRequest.model_validate(body))
        elif kind == "tokenize":
            req = TokenizeChatRequest.model_validate(body)
        else:
            req = ChatCompletionRequest.model_validate(body)
        if kind == "text":
            tool_dicts = [t.model_dump() for t in req.tools] if req.tools else None
            text = tok.apply_chat_template(req.messages, tools=tool_dicts, tokenize=False, **kwargs)
            return {"text": str(text), "type": type(text).__name__,
                    "spans": [list(s) for s in getattr(text, "special_spans", ())]}
        if kind == "tokenize":
            resp = await tokenize.create_tokenize(req, None)
            if not hasattr(resp, "tokens"):
                raise RuntimeError(f"tokenize route answered {resp}")
            ids = list(resp.tokens)
        elif kind == "sync":
            ids = ids_of(sync_render(req))
        else:
            result = await render.render_chat(req)
            if not isinstance(result, tuple):
                raise RuntimeError(f"render_chat answered {result}")
            ids = ids_of(result[1])
        out = {"ids": ids}
        if kind in ("openai", "anthropic", "tokenize"):
            out["tool_dicts"] = [t.model_dump() for t in req.tools] if req.tools else None
        if kind in ("openai", "anthropic"):
            out["text"] = last_text[0]
            out["messages"] = [m if isinstance(m, dict) else m.model_dump(exclude_none=True) for m in req.messages]
            out["boundaries"] = boundaries(tok, req, list(ids), None, kwargs)
        return out

    import importlib
    import importlib.util
    from vllm.renderers import prefix_token_cache
    span_mod = (importlib.import_module("vllm.renderers.span_token_cache")
                if importlib.util.find_spec("vllm.renderers.span_token_cache") is not None else None)

    def reused():   # ids reused so far by both prefix token caches of this process
        caches = list(prefix_token_cache._CACHES.values()) + (list(span_mod._CACHES.values()) if span_mod else [])
        return sum(c.stats["tokens_reused"] for c in caches)

    async def run_all():
        res = []
        for j in job["jobs"]:
            before = reused()
            try:
                r = await run_one(j)
            except Exception as e:   # reported per job; the test decides
                r = {"error": f"{type(e).__name__}: {e}"}
            r["reused"] = reused() - before
            res.append(r)
        return res

    results = asyncio.run(run_all())
    stats = {"kit11": [c.stats for c in prefix_token_cache._CACHES.values()],
             "spans": [c.stats for c in span_mod._CACHES.values()] if span_mod else None}   # absent in kit 11
    with open(job["out"], "w") as f:   # vLLM's logger writes to stdout
        json.dump({"results": results, "stats": stats, "tokenizer_class": type(tok).__name__}, f)


if __name__ == "__main__":
    main()
