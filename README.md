# Volta 12X AmPLIfy: DeepSeek-V4.1-Flash-1214 on twelve V100-SXM2 32 GB cards, every routed expert in NVFP4 (PP3 x TP4)

Built by **Nick Mermiges, Esq.**, founder of [PLI Labs](https://proprietarylegal.ai/labs.html) · [proprietarylegal.ai](https://proprietarylegal.ai)

DeepSeek-V4.1-Flash-1214 served from twelve Tesla V100 cards: three pipeline stages of four tensor-parallel cards, all
15,360 routed experts in NVFP4 in card memory, eight slots of 524,288 tokens each, DSpark speculative decoding, and
vLLM's OpenAI and Anthropic APIs. The engine is PLI Labs' copy of [1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM), the
SM70 fork of vLLM; every change for this build is a kit of whole engine files in [`kit/`](kit/). This repository holds
no weights and no compiled libraries, and it downloads nothing.

Weights: [LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4)
@ `cfb4d6fa`, made from [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
@ `8108c1f4` (MIT). The experts, dense weights, Engram table, drafter and tokenizer are converted from that pack by
private tools into the record formats the kit reads.

## Speed

All figures MEASURED on our twelve cards with our own bench tool, on the serving port.

<!-- speed:begin -->
Conditions: DeepSeek-V4.1-Flash-1214, kit PP3KIT23-over-cut (92 rows, 2026-12-20), twelve V100-SXM2 32 GB at 185 W a card, no clock ceiling, memory clock 1,053 MHz on the middle stage's four cards and stock 877.5 MHz on the other eight; greedy, thinking off, 1,024 tokens out, prompts read cold, one run per cell.

**One request** (writing is the request's own output rate after its first token; reading is the prompt over the time to the first token):

| Context | Code: writing, tok/s | Prose: writing, tok/s | Code: reading, tok/s | Prose: reading, tok/s | First token |
|---|---:|---:|---:|---:|---:|
| 1K | 207.2 | 104.8 | 1,842 | 2,009 | 0.5 to 0.6 s |
| 8K | 241.9 | 106.7 | 4,851 | 5,044 | 1.6 to 1.7 s |
| 32K | 218.8 | 102.2 | 7,537 | 7,611 | 4.3 s |
| 64K | 236.4 | 103.0 | 8,166 | 8,149 | 8.0 s |
| 128K | 213.7 | 112.4 | 8,220 | 8,208 | 15.9 to 16.0 s |
| 256K | 188.2 | 106.3 | 7,838 | 7,800 | 33.4 to 33.6 s |

**Several requests at once, 32K tokens each**, released together (each request's own writing rate, their sum, and the first tokens from the first to the last request):

| Requests | Code: each, tok/s | Code: sum, tok/s | Prose: each, tok/s | Prose: sum, tok/s | First tokens |
|---|---:|---:|---:|---:|---:|
| 1 | 218.8 | 219 | 102.2 | 102 | 4.3 s |
| 2 | 206.2 to 216.2 | 422 | 99.1 to 101.3 | 200 | 7.9 to 8.2 s |
| 3 | 160.8 to 173.0 | 500 | 78.5 to 81.3 | 240 | 11.7 to 12.2 s |
| 4 | 119.3 to 129.4 | 497 | 58.6 to 60.9 | 239 | 15.4 to 16.1 s |
<!-- speed:end -->

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/speed-1214-dark.svg">
  <img alt="Writing and reading speed of one request by prompt length, code and prose" src="docs/img/speed-1214-light.svg" width="880">
</picture>

Every cell: [docs/speed-1214.md](docs/speed-1214.md). Tables, chart and cell page are written by
`python3 tools/speed_tables.py BENCH.jsonl` from the bench's own output; the conditions are one line at the top of that
script. Each cell is one run, started with the hottest card at 68 C or under. A request's writing speed depends on the
text it generates (code drafts well, prose less), so read the figures as bands of a few per cent. The pipeline carries one
request per step, so prompts released together share one reading speed: their first tokens arrive close together, once
all of them are read, and then they write together.

Eight requests at once (the build has eight slots), released together, summed over the eight: 461 tok/s code and 242
prose at 1K each, 529 and 239 at 64K each, 481 and 261 at 128K each; at 64K the eight first tokens arrive after 60 to
62 s, at 128K after 124 to 126 s. Eight requests of 8K or 32K released together were read one after another in this
run (the last first token after 32 to 39 s and after 61 to 67 s), so those cells have no simultaneous writing figure and are left out of
the tables.

**What changed since the first 1214 tables (2026-12-17).** The same bench, cell for cell: one request writes 5.9 to
8.2 % faster and reads prompts of 32K and more 8.8 to 11.8 % faster (128K: first token after 15.9 s, was 17.8 s).
Between the two runs: prepared dense projection weights for full prompt chunks, ten new exact kernels for the six-row
decode step and the prompt read ([kit README](kit/PP3KIT23-over-cut/README.md), "The two re-cuts"), the memory clock of
the middle stage's four cards raised from 877.5 to 1,053 MHz, and the power limit lowered from 190 to 185 W a card. The
run does not separate them. No change alters rounding: the build repeats the same seven reference answers token for
token.

### vLLM's own benchmark

`vllm bench serve` (the engine's own benchmark tool, version 1.5.2.dev of our engine copy) against the serving port:
`--dataset-name random`, `--request-rate inf`, temperature 0, `--ignore-eos`, eight prompts per unit of concurrency,
same conditions as above. MEASURED, one run each, no failed request.

| Prompt / output tokens | Concurrency | Requests | Output tok/s | Total tok/s | Mean first token | Median first token | Mean time per output token | Mean end to end |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 / 128 | 1 | 8 | 83.9 | 755 | 0.55 s | 0.55 s | 7.7 ms | 1.53 s |
| 1,024 / 128 | 4 | 32 | 167.2 | 1,505 | 0.51 s | 0.53 s | 19.5 ms | 2.99 s |
| 1,024 / 128 | 8 | 64 | 198.9 | 1,790 | 0.63 s | 0.52 s | 34.8 ms | 5.05 s |
| 8,192 / 256 | 1 | 8 | 85.1 | 2,807 | 1.62 s | 1.61 s | 5.5 ms | 3.01 s |
| 8,192 / 256 | 4 | 32 | 109.0 | 3,596 | 6.93 s | 8.29 s | 8.0 ms | 8.96 s |
| 8,192 / 256 | 8 | 64 | 149.5 | 4,933 | 9.79 s | 11.82 s | 12.0 ms | 12.84 s |

Its output rate divides the output tokens by the whole run, reading included, and its prompts are random tokens, which
the drafter predicts poorly; the code and prose tables above are the build's writing speed on text.

## Against four DGX Sparks

The one published four-Spark result for 1214 we could verify: [tonyd2wild/DeepSeek-V4.1-Flash-TP2-and-TP4-DGX-Sparks](https://github.com/tonyd2wild/DeepSeek-V4.1-Flash-TP2-and-TP4-DGX-Sparks)
(commit `876b216`, measured 2026-12-15; UPSTREAM). Their conditions: four DGX Sparks, TensorFold TP4, 1214 as their EXL3
4.0 bpw pack or DeepSeek's native FP8 / MXFP4 weights (both variants with a `wo_b` overlay), DSpark on, temperature 0,
thinking off, one-line prompts of a few dozen tokens, 200 tokens out. Ours: the 1K cells above (a 1,024-token prompt,
1,024 tokens out); reading against our nearest lengths.

| Cell | Four Sparks, EXL3 / native | This build |
|---|---:|---:|
| Code, writing, one request | 142.9 / 123.8 tok/s | 207.2 |
| Code, writing, each of four requests | 70.1 / 55.9 | 107.6 to 123.9 |
| Prose, writing, one request | 75.0 / 72.7 | 104.8 |
| Prose, writing, each of four requests | 44.6 / 40.3 | 58.6 to 62.8 |
| Cold read, one request | 2,755 / 3,003 tok/s at 93,335 tokens (filler text) | 8,166 code / 8,149 prose at 65,536; 8,220 / 8,208 at 131,072 |

In these cells this build writes faster per request and reads long prompts at least 2.7 times as fast. The Sparks build
holds more: 1,048,576 tokens a request and sixteen such chats at once, against 524,288 and eight here. Its first token on
a short prompt (0.15 to 0.21 s on a few dozen tokens) has no matching cell here. Its aggregate over eight prompt kinds is
not compared. We found no other published four-Spark figures for code or prose.

## What it needs

- Twelve V100-SXM2 32 GB cards as three NVLink boards of four. Tensor parallelism stays inside a board; the two pipeline
  hand-offs go over PCIe. Cooling that holds every card under load: a hot card throttles and slows the whole pipeline.
- PCIe ACS redirect cleared above the cards (with it set, card-to-card copies hang). On our host, direct copies between
  cards behind two different PCIe root ports lost about 1 % of the words with no error; `NCCL_P2P_LEVEL=PXB` keeps direct
  copies inside a switch and sends the other hand-off through host memory. Check your own topology with a full-message
  comparison before trusting it. The rank order inside a board is part of the arithmetic (large sums are added in FP16
  by rank): keep it fixed.
- The base engine at commit `f20d155` (1Cat-vLLM [#1277](https://github.com/1CatAI/1Cat-vLLM/pull/1277) with PLI Labs'
  eight-card patch series), Python 3.12, CUDA 12.x (13 dropped Volta), with kit `PP3KIT23-over-cut` applied to both its
  source tree and its venv ([engine/README.md](engine/README.md)).
- Volta has FP16 tensor cores only: every 4-bit format is decoded in software, so NVFP4 pays by reading fewer bytes.

## How it works

- Layers 0-13, 14-27 and 28-39 on the three boards, the cuts of PLI Labs' 1Cat-vLLM pull request
  [#1031](https://github.com/1CatAI/1Cat-vLLM/pull/1031). The first stage holds the embedding and the Engram of layers 1
  and 14; the last the drafter, the head and a mirror of KV source 20. 5,376 / 5,376 / 4,608 routed experts by stage, none
  in host memory.
- Eight slots keep eight conversations warm; a chat's next turn reads only what it added. A conversation store saves
  finished prompts to host memory and disk and restores them later.
- Custom SM70 kernels for the six-row decode step (the drafter's five rows plus one) and for 4,096-row prompt chunks:
  experts, router, attention, the sparse index and its top-512 selection, the mHC transition. Each keeps the reduction
  order of the path it replaces; each is a default-off switch ([kit README](kit/PP3KIT23-over-cut/README.md)).
- A serving form that never serves while it checks: the checks run on a test port and write a record; the serving boot
  refuses bytes the record does not name ([RUNNING.md](RUNNING.md), [docs/OPERATIONS.md](docs/OPERATIONS.md)).

## Kits and running it

[`kit/PP3KIT23-over-cut`](kit/PP3KIT23-over-cut/) serves 1214: 92 files, 67 published (re-cut 2026-12-20). Withheld, as in the kits before it:
the conversation store's modules, the compiled libraries (build them from its `lib/`) and the pack tool's `apply.sh`.
Earlier kits, back to the first three-stage kit, are in `kit/` with their states in [engine/README.md](engine/README.md).
[RUNNING.md](RUNNING.md) gives the steps and the switches that serve. Our launcher and window driver name our host's
layout and are not published ([NOT-YET-PUBLISHED.md](NOT-YET-PUBLISHED.md)). `make test` runs the CPU tests,
`make check` the data-boundary scan.

## Quality, as tested on 1214

1214 repeats its own seven long reference answers token for token across captures, and the conversation-store and
prefix-cache checks pass. No benchmark set has been run on 1214; the published scores below are of the 1017 build.

## Limits

- Prompts released together share one reading speed, so each first token waits for all of them (see the tables).
- A cached or restored turn is not token-identical to a cold read of the same text: the new rows are read in another
  chunk, so the four-card sums round in another order.
- Hours-long serving under load, and slot counts above eight, are not measured.
- Answer quality in use is not established beyond the checks above.

## Related builds and research

[Volta Max uPLIft](https://github.com/ProprietaryLegal/Volta-Max-uPLIft-FP4-DeepSeek-V4.1-Flash-1017-NVFP4-8xV100-SXM2-PP2xTP4) ·
[Volta Full NVFP4](https://github.com/ProprietaryLegal/Volta-Full-NVFP4-DeepSeek-V4.1-Flash-8xV100) ·
[Volta sPLIt](https://github.com/ProprietaryLegal/Volta-sPLIt-DeepSeek-V4.1-Flash-1017-8xV100-SXM2-PP2xTP4) ·
[volta-v100-research](https://github.com/ProprietaryLegal/volta-v100-research)

## Work with PLI Labs

[PLI Labs](https://proprietarylegal.ai/labs.html) is the open research arm of Proprietary Legal Intelligence, which builds
AI around an organization's own work product and runs it privately on hardware it owns. For private, on-prem LLM
serving of your own, from the hardware to the measured stack: [proprietarylegal.ai](https://proprietarylegal.ai).

## Licence and credits

Original documentation and code are Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)); kit files are whole engine files
of 1Cat-vLLM and vLLM and keep their licence. Thanks to DeepSeek (the model, the drafter, the Engram design, the 1214
encoder), LibertAIDAI (the 1214 NVFP4 pack), NVIDIA (the 1017 NVFP4 pack), 1CatAI and the authors of 1Cat-vLLM's SM70
work, Dennis Vertzyas ([v100-skinny](https://github.com/dnv2003/v100-skinny)), ISTA-DASLab, ggml, OpenMMLab and the vLLM
project. Every source: [CREDITS.md](CREDITS.md).

## The 1017 build (legacy)

Until 2026-12-16 this build served DeepSeek-V4.1-Flash-1017 (NVIDIA's NVFP4 experts with the ISTA-DASLab GGUF, four
slots, 175 W; kit 11 at the end). It measured 135 to 138 tok/s for one request on fresh text and 324 to 329 tok/s summed
over four, read cold prompts of 60K to 426K tokens at 4,300 to 4,760 tok/s, and scored 92.7 on HumanEval+, 97.0 on
MATH-500 and 86.4 on MMLU-Pro (community sets, run on 1017 only). Its full page, release history, measurements and
benchmarks are in [docs/legacy-1017.md](docs/legacy-1017.md).
