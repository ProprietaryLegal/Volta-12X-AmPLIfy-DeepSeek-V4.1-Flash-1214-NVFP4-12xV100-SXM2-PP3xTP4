# SPDX-License-Identifier: Apache-2.0
"""Kit 12 detokenizer worker: streams output tokens through the API server's own incremental detokenizer, on CPU.

  PYTHONPATH=<engine tree> python detok_worker.py < job.json      (VLLM_V41_DETOK_TAIL from the environment)

job: {"model": DIR, "out": PATH, "cases": [{"prompt": [ids], "output": [ids], "skip": bool, "stop": [str] | null,
       "include_stop": bool, "chunk": int}, ...], "time_prompts": [[ids], ...]}
For each case: IncrementalDetokenizer.from_new_request (the output processor's call) on an EngineCoreRequest with the
case's prompt ids and sampling parameters, then update(...) with the output ids `chunk` at a time, as the output
processor feeds them, collecting get_next_output_text(finished, delta=True) after each update and the matched stop
string. Reports the detokenizer's class, every delta, the final text and the stop string; for time_prompts, the time
of the first update (one output token: the step that decodes the stream's seed), median of 5.
"""
import json
import statistics
import sys
import time


def main():
    job = json.load(sys.stdin)
    from vllm.sampling_params import SamplingParams
    from vllm.tokenizers.deepseek_v41 import DeepseekV41Tokenizer
    from vllm.v1.engine import EngineCoreRequest
    from vllm.v1.engine import detokenizer as detok_mod
    from vllm.v1.engine.detokenizer import IncrementalDetokenizer

    tok = DeepseekV41Tokenizer.from_pretrained(job["model"])

    def request(prompt, skip, stop=None, include_stop=False):
        sp = SamplingParams(skip_special_tokens=skip, stop=stop, include_stop_str_in_output=include_stop,
                            max_tokens=4096)
        return EngineCoreRequest(request_id="k12", prompt_token_ids=prompt, mm_features=None, sampling_params=sp,
                                 pooling_params=None, arrival_time=0.0, lora_request=None, cache_salt=None,
                                 data_parallel_rank=None)

    out = {"detok_tail": getattr(detok_mod, "DETOK_TAIL", None), "cases": [], "times_ms": []}
    for c in job["cases"]:
        d = IncrementalDetokenizer.from_new_request(tok, request(c["prompt"], c["skip"], c.get("stop"),
                                                                 c.get("include_stop", False)))
        deltas, stop_str = [], None
        ids, n = c["output"], c.get("chunk", 1)
        for i in range(0, len(ids), n):
            stop_str = d.update(ids[i:i + n], False)
            finished = stop_str is not None or i + n >= len(ids)
            deltas.append(d.get_next_output_text(finished, delta=True))
            if stop_str is not None:
                break
        out["cases"].append({"class": type(d).__name__, "deltas": deltas, "text": d.output_text, "stop": stop_str})
    for p in job.get("time_prompts", []):
        ts = []
        for _ in range(5):
            d = IncrementalDetokenizer.from_new_request(tok, request(p, True))
            t0 = time.perf_counter()
            d.update([p[-1]], False)
            ts.append((time.perf_counter() - t0) * 1000)
        out["times_ms"].append({"prompt_tokens": len(p), "first_update_ms": statistics.median(ts)})
    with open(job["out"], "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main()
