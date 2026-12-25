# Option: the prefill build (five stages)

The same engine, kit, weights and twelve cards as the default build, cut into five pipeline stages instead of three. It reads
prompts of 32K tokens and more 22 to 40 % faster and writes 13 to 19 % slower. Take it for work that is mostly reading: long
documents read cold with short answers.

**It is an experimental option, not what we serve.** It stopped twice with three chats writing beside a read, the cause is
not known, and the quality of its sampled answers is not established (both [below](#what-is-worse-and-what-is-not-settled)).
The default build is on the [front page](../../README.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/prefill-dark.svg">
  <img alt="Reading and writing speed of one chat by prompt length: the prefill build against the default build" src="img/prefill-light.svg" width="880">
</picture>

## Speed

MEASURED 2026-12-24, both builds with the same bench on the same day: 185 W a card, memory clock 1,053 MHz on eight cards and
stock 877.5 MHz on four, greedy, thinking off, 1,024 tokens out, prompts read cold, one run per cell. Each build ran on an engine cut a
few hours older than the published one.

**One chat**, default build -> prefill build:

| Context | Reading, tok/s | Writing code, tok/s | Writing prose, tok/s | First token, code prompt |
|---|---:|---:|---:|---:|
| 1K | 2,191 -> 1,559 (-28.8 %) | 274 -> 236 (-13.8 %) | 146 -> 126 (-13.7 %) | 0.47 -> 0.66 s |
| 8K | 6,348 -> 5,433 (-14.4 %) | 308 -> 268 (-12.9 %) | 146 -> 125 (-14.7 %) | 1.29 -> 1.51 s |
| 32K | 9,062 -> 11,096 (+22.4 %) | 284 -> 244 (-14.1 %) | 142 -> 120 (-15.5 %) | 3.62 -> 2.95 s |
| 64K | 9,543 -> 12,539 (+31.4 %) | 310 -> 262 (-15.3 %) | 142 -> 119 (-16.2 %) | 6.87 -> 5.23 s |
| 128K | 9,715 -> 13,302 (+36.9 %) | 287 -> 241 (-15.9 %) | 155 -> 131 (-15.5 %) | 13.49 -> 9.85 s |
| 256K | 9,442 -> 13,177 (+39.6 %) | 252 -> 204 (-18.8 %) | 148 -> 122 (-17.6 %) | 27.76 -> 19.89 s |

**Several chats at once, 128K tokens each**, released together:

| Chats | Code: sum, tok/s | Prose: sum, tok/s | Last first token |
|---|---:|---:|---:|
| 1 | 287 -> 241 (-15.9 %) | 155 -> 131 (-15.5 %) | 13.5 -> 9.9 s |
| 2 | 503 -> 430 (-14.5 %) | 285 -> 240 (-16.1 %) | 27.2 -> 19.6 s |
| 3 | 652 -> 562 (-13.7 %) | 381 -> 320 (-16.0 %) | 40.9 -> 29.8 s |
| 4 | 695 -> 656 (-5.6 %) | 393 -> 375 (-4.5 %) | 54.9 -> 40.2 s |

The highest sum it wrote was 804 tok/s, four chats with code prompts of 8K tokens. Its limit is four chats.

## Why it reads faster

A long read on three stages is paced by the first board; the second waits about half the time and the third is nearly idle. Here
the first and the last stage share one board and the second and the fourth share another, so more boards work on the read at once:

| Stage | Layers | Board | Workers on each card |
|---|---|---|---|
| 1 | 0-7 | first | shared with stage 5 |
| 2 | 8-13 | second | shared with stage 4 |
| 3 | 14-27 | third | alone |
| 4 | 28-35 | second | shared with stage 2 |
| 5 | 36-39 and the drafter | first | shared with stage 1 |

Writing is slower, among other things because every round now crosses four hand-offs instead of two.

## What is worse, and what is not settled

- **Four chats at once, not eight.** With four full chats of 524,288 tokens the fullest card stood at 31,909 of the 31,998 MiB we allow.
- **Two unexplained stops.** Both came on 2026-12-24 with three chats writing and a fourth reading: four cards stopped in the same
  second and the server ended. The second time the log showed that one card of the first stage held another last token than its
  three partners, and the check that compares them stopped the server. Why that card differed is not known.
  The default build passed 128 repeats of the same test; this one stopped in the 43rd.
- **Quality of sampled answers: not established.** At temperature 0 it was good in our checks and repeats the seven long reference
  answers token for token. At temperature 1 more of its answers scored low than the default build's in a small test (8, 7 and 3 of 33 to 36 against 1 of 36
  twice); the difference did not reach the limit we had set, so the question is open.
- **One crash takes two workers.** Where two workers share a card, the MPS service ends both.
- **Prompts of 1K and 8K tokens read slower** than on the default build.

## What it needs beyond the default build

The default build, installed and converted ([RUNNING.md](../../RUNNING.md)). Engine, kernels and weights are the same. In this folder:

| File | What it is |
|---|---|
| [`serve.yaml.in`](serve.yaml.in) | the server's settings: five stages, twenty workers, four chats |
| [`switches.env`](switches.env) | the switches that differ from the default list |
| [`cores.c`](cores.c) | a small library, loaded first, that tells every CUDA library the card's true size |
| [`check_cores.py`](check_cores.py) | reads the server's log: did all twenty workers load it |

Two workers share a card under NVIDIA MPS, and three things hold that together. Leave none of them out:

1. **`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=97`.** Kernels of a four-card sum wait on each other. Without a limit one worker's waiting
   kernel can fill the card, the other worker's kernel never starts, and all wait for ever.
2. **`libcores.so`.** Under that limit a card reports 76 cores instead of 80, and cuBLAS picks its kernels by that number: 95 of 663
   products we compared came out rounded differently. The library answers that one question with 80.
3. **`VLLM_V41_ONE_SPLIT=1`.** Kernels that ask for different splits of the on-chip memory cannot stand on the same unit. Without this
   switch the server stood still for good after about a minute with three chats writing.

## Start

```sh
scripts/start.sh --five-stages
scripts/stop.sh
```

The start script builds `libcores.so`, starts the MPS service, sets the three things above, starts the server and checks its log with `check_cores.py`; the stop script ends
both. The engine calls this cut a test layout and refuses it unless `VLLM_V41_PP_DIAGNOSTIC_LAYOUT=1` is set (it is in `switches.env`). Loading takes two to four
minutes. It keeps its own folder for saved chats, because a chat saved by the default build does not fit it.

The figures on this page were taken with our own launcher, whose steps these are. `scripts/start.sh --five-stages` itself was started once
on our cards, on 2026-12-25, and answered a short test; nothing more was tried with it.

**Power**: this build keeps all three boards busy at once. Do not raise a power limit for it without counting what the twelve cards draw together.
