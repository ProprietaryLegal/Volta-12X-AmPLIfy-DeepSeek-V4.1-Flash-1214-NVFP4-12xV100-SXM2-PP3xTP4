# Volta 12X AmPLIfy: DeepSeek-V4.1-Flash-1214 on twelve V100-SXM2 32 GB cards, all routed experts from the NVFP4 pack (PP3 x TP4)

Built by **Nick Mermiges, Esq.**, founder of [PLI Labs](https://proprietarylegal.ai/labs.html) · [proprietarylegal.ai](https://proprietarylegal.ai)

DeepSeek-V4.1-Flash-1214 served from twelve Tesla V100 cards: three pipeline stages of four tensor-parallel cards, all
15,360 routed experts in card memory (MXFP4 with the exact values of the NVFP4 source), eight slots for chats of up to 524,288 tokens, DSpark speculative decoding, and
vLLM's OpenAI and Anthropic APIs. The engine is PLI Labs' copy of [1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM), the
SM70 fork of vLLM; its whole source with every change of this build is in [`engine/src`](engine/src), the kernels are in [`kernels/`](kernels).

## Run it

```sh
sudo apt-get update && sudo apt-get install -y git          # Ubuntu 24.04
git clone https://github.com/ProprietaryLegal/Volta-12X-AmPLIfy-DeepSeek-V4.1-Flash-1214-NVFP4-12xV100-SXM2-PP3xTP4 volta-12x
cd volta-12x
sudo apt-get install -y $(cat config/apt-packages.txt)
scripts/install.sh                                          # check, compiler, engine, model, start, smoke test
```

The [converted model](https://huggingface.co/ProprietaryLegal/Volta-12X-AmPLIfy-DeepSeek-V4.1-Flash-1214-NVFP4-12xV100-SXM2-PP3xTP4) is ready to download.
`scripts/install.sh` builds the engine and 36 kernel libraries, then runs `scripts/model.sh` to download 415 GB and check each file against [its SHA-256](config/model.txt).
For the model alone, run `scripts/model.sh`. To convert the original checkpoint yourself, use `scripts/install.sh --convert`.

You need twelve V100-SXM2 32 GB on three NVLink boards of four, an NVIDIA driver from 550 to 580, twelve processor cores,
152 GiB of memory and about 450 GB of drive space, plus room for saved conversations ([what it needs](#what-it-needs)).
[RUNNING.md](RUNNING.md) covers each step, settings and troubleshooting.

**What was tested, 2026-12-25.** In an empty Ubuntu 24.04 container a fresh clone from GitHub fetched the compiler and the Python packages and built the engine and all 36 kernel
libraries. The result loads; 34 of the libraries hold the same code as our server's, the other two hold no kernel and differ only through the version of the host compiler. From the public
checkpoint the programs in `convert/` made every model file, the 320 of the experts, the dense weights, the drafter and the Engram tables, each equal to the sha256 of the file we serve. On our twelve cards
`scripts/install.sh` then ran from its first step to its last, with a container build of the same source, the checkpoint and the converted files already in place: the server was ready after 229 seconds and passed the
smoke test, and seven long prompts got the same answers from it, token for token, as from our own server. On the same machine `scripts/weights.sh` checked
all 51 files of the checkpoint, and `scripts/convert.sh` ran from its first line to its last, with 38 of the 40 expert layers and the Engram tables already converted. The ready model was tested on 2026-12-26: from an empty folder `scripts/model.sh` fetched and checked its nine small files,
and the 165 large ones agree in size and sha256 with the list Hugging Face keeps. **Not run:** the 415 GB of the model or the 429 GB of the checkpoint downloaded in one go, and any machine but ours.

Weights: [LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4)
@ `cfb4d6fa`, made from [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
@ `8108c1f4` (MIT). The experts, dense weights, Engram table and drafter are converted from that pack by [`convert/`](convert).

## Speed

All figures MEASURED on our twelve cards with our own bench tool, on the serving port. The speed tables and the picture of writing beside a read were taken on the cut before this one (175 rows), with every switch the same; the cut published here adds three cures (kit README, "Three faults cured at the end") and passed the same qualification.

<!-- speed:begin -->
Conditions: DeepSeek-V4.1-Flash-1214, kit PP3KIT23-over-cut (175 rows, 2026-12-24), twelve V100-SXM2 32 GB at 185 W a card, no clock ceiling, memory clock 1,053 MHz on eight cards and stock 877.5 MHz on the first stage's four; greedy, thinking off, 1,024 tokens out, prompts read cold, one run per cell.

**One request** (writing is the request's own output rate after its first token; reading is the prompt over the time to the first token):

| Context | Code: writing, tok/s | Prose: writing, tok/s | Code: reading, tok/s | Prose: reading, tok/s | First token |
|---|---:|---:|---:|---:|---:|
| 1K | 273.5 | 146.0 | 2,191 | 2,678 | 0.4 to 0.5 s |
| 8K | 307.6 | 146.1 | 6,348 | 6,669 | 1.2 to 1.3 s |
| 32K | 283.7 | 141.5 | 9,062 | 9,084 | 3.6 s |
| 64K | 309.8 | 142.2 | 9,543 | 9,532 | 6.9 s |
| 128K | 286.8 | 154.9 | 9,715 | 9,702 | 13.5 s |
| 256K | 252.0 | 147.7 | 9,442 | 9,457 | 27.7 to 27.8 s |

**Several requests at once, 32K tokens each**, released together (each request's own writing rate, their sum, and the first tokens from the first to the last request):

| Requests | Code: each, tok/s | Code: sum, tok/s | Prose: each, tok/s | Prose: sum, tok/s | First tokens |
|---|---:|---:|---:|---:|---:|
| 1 | 283.7 | 284 | 141.5 | 142 | 3.6 s |
| 2 | 231.0 to 276.7 | 508 | 125.4 to 138.5 | 264 | 6.0 to 7.3 s |
| 3 | 177.2 to 256.6 | 660 | 102.8 to 126.5 | 347 | 7.9 to 11.1 s |
| 4 | 134.0 to 220.0 | 709 | 75.8 to 99.0 | 353 | 9.9 to 15.2 s |
| 8 | in turn | - | 45.1 to 61.3 | 410 | 16.2 to 33.4 s |
<!-- speed:end -->

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/speed-1214-dark.svg">
  <img alt="Writing and reading speed of one request by prompt length, code and prose" src="docs/img/speed-1214-light.svg" width="880">
</picture>

Every cell: [docs/speed-1214.md](docs/speed-1214.md). Tables, pictures and cell page are written by
`tools/speed_tables.py` from the bench's own output. Each cell is one run, started with the hottest card at 68 C or
under. A request's writing speed depends on the text it generates (code drafts well, prose less), so read the figures as
bands of a few per cent. The pipeline carries one request per step, so prompts released together share one reading speed.
The first of them is answered while the others are still being read, the last once all of them are read.

Eight requests at once (the build has eight slots), released together, summed over the eight: 704 tok/s code and 392 prose at 1K (last first token after 3 to 4 s); 398 prose at 8K; 410 prose at 32K. With code at 8K and 32K the first of the eight had finished before the last began to write, so there is no sum. Longer prompts were not run with eight.

## Before and after this release

The same bench on the same twelve cards, cell for cell: the kit of 2026-12-20 (before) and the kit of this release
(after). Between the two runs the third stage's four cards also got the higher memory clock that the second stage had already (877.5 to 1,053 MHz), so the kit alone did not make the whole difference.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/speed-1214-change-dark.svg">
  <img alt="Reading and writing speed of one chat by prompt length, before and after this release" src="docs/img/speed-1214-change-light.svg" width="880">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/speed-1214-chats-dark.svg">
  <img alt="What one to four chats write together at 128K tokens each, before and after this release" src="docs/img/speed-1214-chats-light.svg" width="880">
</picture>

<!-- change:begin -->
**One chat**, kit of 20 December -> kit of 24 December:

| Context | Reading, tok/s | Writing code, tok/s | Writing prose, tok/s | First token, code prompt |
|---|---:|---:|---:|---:|
| 1K | 1,842 -> 2,191 (+18.9 %) | 207 -> 274 (+32.0 %) | 105 -> 146 (+39.3 %) | 0.56 -> 0.47 s |
| 8K | 4,851 -> 6,348 (+30.9 %) | 242 -> 308 (+27.2 %) | 107 -> 146 (+36.9 %) | 1.69 -> 1.29 s |
| 32K | 7,537 -> 9,062 (+20.2 %) | 219 -> 284 (+29.7 %) | 102 -> 142 (+38.5 %) | 4.35 -> 3.62 s |
| 64K | 8,166 -> 9,543 (+16.9 %) | 236 -> 310 (+31.0 %) | 103 -> 142 (+38.1 %) | 8.03 -> 6.87 s |
| 128K | 8,220 -> 9,715 (+18.2 %) | 214 -> 287 (+34.2 %) | 112 -> 155 (+37.8 %) | 15.95 -> 13.49 s |
| 256K | 7,838 -> 9,442 (+20.5 %) | 188 -> 252 (+33.9 %) | 106 -> 148 (+38.9 %) | 33.45 -> 27.76 s |

**Several chats at once, 128K tokens each**:

| Chats | Code: sum, tok/s | Prose: sum, tok/s | Last first token |
|---|---:|---:|---:|
| 1 | 214 -> 287 (+34.2 %) | 112 -> 155 (+37.8 %) | 16.0 -> 13.5 s |
| 2 | 414 -> 503 (+21.6 %) | 220 -> 285 (+29.4 %) | 31.6 -> 27.2 s |
| 3 | 488 -> 652 (+33.4 %) | 264 -> 381 (+44.2 %) | 47.6 -> 40.9 s |
| 4 | 484 -> 695 (+43.6 %) | 263 -> 393 (+49.4 %) | 63.6 -> 54.9 s |
<!-- change:end -->

**A follow-up in a long chat, and energy.** A separate test on 23 and 24 December, with the same cards, power, clocks and requests in
both states, so only the kit differs: on a chat of 131,072 tokens the first word of the answer to a follow-up of 1,024 new
tokens comes after 0.52 s (was 0.76 s), of 4,096 new tokens after 1.00 s (was
1.41 s). Energy of the twelve cards for the same requests: -23.7 %. All 27 greedy answers of that test were the same before and after; the eight sampled ones were drawn anew, as said below.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/speed-1214-followup-dark.svg">
  <img alt="Seconds to the first word of a follow-up in a long chat, and the energy of the whole test, before and after this release" src="docs/img/speed-1214-followup-light.svg" width="880">
</picture>

**What is new.** Greedy answers are the same as before. One change, the rule that keeps more guesses in a sampled answer,
draws sampled answers anew from the same chances: with the same seed the words come out different. Each change is a switch of its
own ([kit README](kit/PP3KIT23-over-cut/README.md), "The third re-cut").

- **Reading a prompt.** The drafter computes only the prompt rows it can ever read; the ends of a stage split their rows
  over the four cards like the middle; a layer's four-card sum brings each card only its own rows; more dense weights stay
  prepared in FP16.
- **The sparse index** sends each card's scores straight to the card that picks from them.
- **A long read no longer stops the chats that write**: it is cut into parts of about 30 ms, with a round for every writer in between ([below](#reading-beside-chats-that-write)).
- **Between boards**, a prompt chunk travels by the cards' copy engines, so the next chunk's kernels keep their speed. Cut reads need it.
- **Writing.** The drafter's three layers, its five picks and the check of its guesses have their own kernels; a round's
  hand-offs between boards take one launch a side instead of a chain of NCCL calls.
- **Fewer launches a layer** when writing: from the experts to the next half of a layer in one.
- **A layer's attention in one launch** when writing. Alone on a card it was slower than the launches it replaces; in the server it is faster.
- **Smaller programs** when writing: between two uses a kernel's code had dropped out of the card's caches, and each launch waited for it to come back.
- **A guess the drafter itself doubts** no longer reads its own experts from memory; most of the gain is on prose and legal text.
- **Sampled answers keep more of the drafter's guesses**, as many as a rule can that leaves the model's own chances untouched.
- **The search over a chat's index** when writing: each card chooses in its own quarter and sends only what can still win.
- **An edited long prompt** starts at a saved place before the change, not at its beginning.
- **The start**: the next layer's experts are read while this layer goes to the card.
- **Rotation angles once a step**, not in every layer: this chip's sine is slow from position 105,615 on.
- **Long chats.** A prompt's token ids travel as one array from the web server to the cards, and a returning chat keeps
  the hashes it already has.

### Reading beside chats that write

One chat sends a prompt of 128,000 tokens while others are in the middle of an answer (prose; prose and code; prose, code and legal text).
The same build with this one switch (`READ_SLICES`) off and on, in one start of the server, on / off / off / on. MEASURED 2026-12-24, means of two
runs, the longest pause is the worst of all writers in both. Every answer was the same in all four laps.

| Chats writing | Read, off | Read, on | Writers together, off | On | Longest pause, off | On |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 22.5 s | 15.8 s | 48 tok/s | 63 tok/s | 1.08 s | 0.12 s |
| 2 | 23.6 s | 18.6 s | 148 tok/s | 174 tok/s | 1.09 s | 0.09 s |
| 3 | 24.2 s | 21.3 s | 192 tok/s | 202 tok/s | 1.00 s | 0.09 s |

With no other chat busy the same read takes 13.0 s. The switch has a price where equal prompts arrive in the same instant: against a
start of this build without it, two to four of them were done 1.2 to 1.5 % later in the median, and one group of four 7 % later.

### RealMark

[RealMark](https://github.com/kindlingai/realmark) 1.1.0 (`3f1912d`) sends one, two and four chats at once, with tool calls and texts that grow past 65,000
tokens. This build, thinking off, seed 42: score **2,948.5**. One run of our own, not submitted.

### vLLM's own benchmark

`vllm bench serve` (the engine's own benchmark tool, version 1.5.2.dev of our engine copy) against the serving port:
`--dataset-name random`, `--request-rate inf`, temperature 0, `--ignore-eos`, eight prompts per unit of concurrency,
same conditions as above. MEASURED, one run each, no failed request.

| Prompt / output tokens | Concurrency | Requests | Output tok/s | Total tok/s | Mean first token | Median first token | Mean time per output token | Mean end to end |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 / 128 | 1 | 8 | 110.7 | 996 | 0.42 s | 0.39 s | 5.8 ms | 1.16 s |
| 1,024 / 128 | 4 | 32 | 251.4 | 2,262 | 0.63 s | 0.70 s | 10.5 ms | 1.97 s |
| 1,024 / 128 | 8 | 64 | 329.1 | 2,962 | 0.86 s | 0.99 s | 17.0 ms | 3.03 s |
| 8,192 / 256 | 1 | 8 | 116.7 | 3,851 | 1.15 s | 1.15 s | 4.1 ms | 2.19 s |
| 8,192 / 256 | 4 | 32 | 219.8 | 7,252 | 2.10 s | 2.10 s | 9.7 ms | 4.59 s |
| 8,192 / 256 | 8 | 64 | 281.0 | 9,273 | 4.00 s | 3.33 s | 11.4 ms | 6.90 s |

Its output rate divides the output tokens by the whole run, reading included, and its prompts are random tokens, which
the drafter predicts poorly; the code and prose tables above are the build's writing speed on text.

## Option: a build that reads faster and writes slower

For work that is mostly reading, the same engine can run in five stages instead of three: 13,302 tok/s on a 128K prompt instead of 9,715
(first token 9.9 s instead of 13.5 s), and 13 to 19 % slower writing. It is experimental: four chats instead of eight, two unexplained
stops with three chats writing, and the quality of its sampled answers is not established. Figures, profile, switches and start:
[options/prefill-five-stages](options/prefill-five-stages/README.md).

## Against four DGX Sparks

The one published four-Spark result for 1214 we could verify: [tonyd2wild/DeepSeek-V4.1-Flash-TP2-and-TP4-DGX-Sparks](https://github.com/tonyd2wild/DeepSeek-V4.1-Flash-TP2-and-TP4-DGX-Sparks)
(commit `876b216`, measured 2026-12-15; UPSTREAM). Their conditions: four DGX Sparks, TensorFold TP4, 1214 as their EXL3
4.0 bpw pack or DeepSeek's native FP8 / MXFP4 weights (both variants with a `wo_b` overlay), DSpark on, temperature 0,
thinking off, one-line prompts of a few dozen tokens, 200 tokens out. Ours: the 1K cells above (a 1,024-token prompt,
1,024 tokens out); reading against our nearest lengths.

| Cell | Four Sparks, EXL3 / native | This build |
|---|---:|---:|
| Code, writing, one request | 142.9 / 123.8 tok/s | 273.5 |
| Code, writing, each of four requests | 70.1 / 55.9 | 152.7 to 182.7 |
| Prose, writing, one request | 75.0 / 72.7 | 146.0 |
| Prose, writing, each of four requests | 44.6 / 40.3 | 92.7 to 98.2 |
| Cold read, one request | 2,755 / 3,003 tok/s at 93,335 tokens (filler text) | 9,543 code / 9,532 prose at 65,536; 9,715 / 9,702 at 131,072 |

In these cells this build writes faster per request and reads long prompts at least 3.1 times as fast. The Sparks build
holds more: 1,048,576 tokens a request and sixteen such chats at once, against 524,288 a request here and eight chats of that length at once. Its first token on
a short prompt (0.15 to 0.21 s on a few dozen tokens) has no matching cell here. Its aggregate over eight prompt kinds is
not compared. We found no other published four-Spark figures for code or prose.

## What it needs

- Twelve V100-SXM2 32 GB cards as three NVLink boards of four. Tensor parallelism stays inside a board; the two pipeline
  hand-offs go over PCIe. Cooling that holds every card under load: a hot card throttles and slows the whole pipeline.
- Optional: a higher memory clock, on cards that pass its tests. How ours is set and checked at boot, and the card that failed: [v100-memory-clock](https://github.com/ProprietaryLegal/v100-memory-clock).
- PCIe ACS redirect cleared above the cards (with it set, card-to-card copies hang). On our host, direct copies between
  cards behind two different PCIe root ports lost about 1 % of the words with no error; `NCCL_P2P_LEVEL=PXB` keeps direct
  copies inside a switch and sends the other hand-off through host memory. `scripts/check.sh` compares full messages between the cards of your machine. The rank order inside a board is part of the arithmetic (large sums are added in FP16
  by rank): `scripts/cards.py` keeps it fixed.
- An NVIDIA driver from 550 to 580 (580 is the last series for the V100), twelve processor cores, 152 GiB of memory, and drive space: 30 GB for the build,
  415 GB for the model and up to 430 GB for saved conversations. Allow another 432 GB for the 429 GB checkpoint if you use `--convert`. The compiler (CUDA 12.8, 12.6 and 12.4) and Python packages come with the scripts.
- Volta has FP16 tensor cores only: every 4-bit format is decoded in software, including the MXFP4 layout used here.

## How it works

- Layers 0-13, 14-27 and 28-39 on the three boards, the cuts of PLI Labs' 1Cat-vLLM pull request
  [#1031](https://github.com/1CatAI/1Cat-vLLM/pull/1031). The first stage holds the embedding and the Engram of layers 1
  and 14; the last the drafter, the head and a mirror of KV source 20. 5,376 / 5,376 / 4,608 routed experts by stage, none
  in host memory.
- Eight slots keep eight conversations warm; a chat's next turn reads only what it added. Eight chats of 524,272 tokens each fit at once: the fullest card used 30,593 of the 31,998 MiB we allow it, at 75 C at most. A conversation store saves
  finished prompts to host memory and disk and restores them later.
- Custom SM70 kernels for the six-row decode step (the drafter's five rows plus one) and for 4,096-row prompt chunks:
  experts, router, attention, the sparse index and its top-512 selection, the mHC transition. Each keeps the reduction
  order of the path it replaces; each is a default-off switch ([kit README](kit/PP3KIT23-over-cut/README.md)).
- Data between cards goes by our own kernels where they beat NCCL, checked word for word on the cards; where two boards sit
  behind different PCIe root ports it goes through host memory, never directly.

## What is in this repository

| Folder | What it is |
|---|---|
| [`engine/src`](engine/src) | the engine that serves, whole: 1Cat-vLLM with every change of this build, the conversation store included ([engine/README.md](engine/README.md)) |
| [`kernels/`](kernels) | the source of the 36 kernel libraries, the table of their build flags and one program that builds them |
| [`convert/`](convert) | from the public checkpoint to the files the server reads |
| [`scripts/`](scripts), [`config/`](config) | install, start, stop, smoke test; settings, switches, checksums |
| [`docs/`](docs), [`tools/`](tools), [`tests/`](tests) | measurements, history, our judges and probes. `make test` runs their CPU tests |
| [`kit/`](kit) | history: each release's changes as a set of files. Nothing in it is needed to run the build; the [page of kit 23](kit/PP3KIT23-over-cut/README.md) explains every switch |
| [`options/prefill-five-stages`](options/prefill-five-stages/README.md) | the experimental option above |

## Quality, as tested on 1214

1214 repeats its own seven long reference answers token for token across captures, and the conversation-store and
prefix-cache checks pass. No benchmark set for answer quality has been run on 1214; the published scores below are of the 1017 build.

## Limits

- **A bare "Hi" often gets a broken answer.** Without a system prompt, 17 of 36 short greetings to this build came back with stray line breaks or tags ("Hi" 9 of
  12, "Hello" 8 of 12, "Good morning" 0 of 12; 2026-12-24). This is a fault of the 1214 weights, not of the installation: others report it on other engines,
  [sglang #58929](https://github.com/sgl-project/sglang/pull/58929) and [vLLM #77409](https://github.com/vllm-project/vllm/pull/77409), both open on that day. Longer first
  messages are the way round it: with the same model on other cards of ours, our check marked none of 94 prompts of 20 tokens or more as broken and left two open.
  This build has no fix for it.
- Prompts released together share one reading speed, so the last first token waits for all of them (see the tables).
- A cached or restored turn is not token-identical to a cold read of the same text: the new rows are read in another
  chunk, so the four-card sums round in another order.
- Thousands of short requests in a row leave a queue of saved chats in host memory, and what still waits when the server stops is not saved. With three
  chats writing beside two or three reads the longest pause of a writing chat was 0.84 s on the cut before this one and 0.30 s on this one ([kit README](kit/PP3KIT23-over-cut/README.md), "Known limits of this cut").
- Hours-long serving under load, and slot counts above eight, are not measured.
- Answer quality in use is not established beyond the checks above.

## Related builds and research

[Volta Max uPLIft](https://github.com/ProprietaryLegal/Volta-Max-uPLIft-FP4-DeepSeek-V4.1-Flash-1017-NVFP4-8xV100-SXM2-PP2xTP4) ·
[Volta Full NVFP4](https://github.com/ProprietaryLegal/Volta-Full-NVFP4-DeepSeek-V4.1-Flash-8xV100) ·
[Volta sPLIt](https://github.com/ProprietaryLegal/Volta-8X-AmPLIfy-DeepSeek-V4.1-Flash-1214-EXL3-8xV100-SXM2-PP2xTP4/tree/volta-split-1017) ·
[volta-v100-research](https://github.com/ProprietaryLegal/volta-v100-research)

## Work with PLI Labs

[PLI Labs](https://proprietarylegal.ai/labs.html) is the open research arm of Proprietary Legal Intelligence, which builds
AI around an organization's own work product and runs it privately on hardware it owns. For private, on-prem LLM
serving of your own, from the hardware to the measured stack: [proprietarylegal.ai](https://proprietarylegal.ai).

## Licence and credits

Original documentation and code are Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)); the engine is 1Cat-vLLM and vLLM with our changes and
keeps their licence, and parts of it have their own ([LICENSES](LICENSES)). Thanks to DeepSeek (the model, the drafter, the Engram design, the 1214
encoder), LibertAIDAI (the 1214 NVFP4 pack), NVIDIA (the 1017 NVFP4 pack), 1CatAI and the authors of 1Cat-vLLM's SM70
work, Dennis Vertzyas ([v100-skinny](https://github.com/dnv2003/v100-skinny)), ISTA-DASLab, ggml, OpenMMLab and the vLLM
project. Every source: [CREDITS.md](CREDITS.md).

## The 1017 build (legacy)

Until 2026-12-16 this build served DeepSeek-V4.1-Flash-1017 (NVIDIA's NVFP4 experts with the ISTA-DASLab GGUF, four
slots, 175 W; kit 11 at the end). It measured 135 to 138 tok/s for one request on fresh text and 324 to 329 tok/s summed
over four, read cold prompts of 60K to 426K tokens at 4,300 to 4,760 tok/s, and scored 92.7 on HumanEval+, 97.0 on
MATH-500 and 86.4 on MMLU-Pro (community sets, run on 1017 only). Its full page, release history, measurements and
benchmarks are in [docs/legacy-1017.md](docs/legacy-1017.md).
