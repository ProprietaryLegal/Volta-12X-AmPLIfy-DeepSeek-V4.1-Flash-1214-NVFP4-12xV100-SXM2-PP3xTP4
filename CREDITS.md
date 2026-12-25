# Credits

Volta 12X AmPLIfy is PLI Labs' work: the kit that teaches the fast engine a third pipeline stage, the scheduler's
spacing rule for a pipeline of three, the middle-stage memory changes, the card limit, the window driver with its
rules, the serving form (the checks on a test port and a serving boot that sends no request),
the probes (the four-card sum, the dense library's split count), the time budget's tools, and the measurements. It stands on the projects below. Each is credited where its code or ideas are used. If
we have missed or misdescribed anyone's contribution, open an issue and it will be corrected.
Pull request states and authors were read on GitHub on 2026-11-17 where a line says so; the other lines are carried
from the credits of the eight-card builds (checked there on 2026-11-03 and 2026-11-09).

## The layout: 1Cat-vLLM #1031

- **[1CatAI/1Cat-vLLM #1031](https://github.com/1CatAI/1Cat-vLLM/pull/1031)**, "DeepSeek-V4.1-Flash on V100: PP3xTP4
  (12 GPUs, 256K) and PP2xTP4 (8 GPUs)", opened 2026-10-07 by PLI Labs' founder (open on 2026-11-17). It ran DeepSeek-V4.1-Flash from the official checkpoint on twelve V100 cards as three stages
  of four, with `VLLM_PP_LAYER_PARTITION=14,14,12`. This build takes from it:
  - the two cuts, at layers 14 and 28, and the rule behind them ("Only legal stage cuts are accepted: 20 for PP2; 14
    and 28 for PP3");
  - the mirror of KV source 20 on the last stage ("Under PP3, stage 3 holds a mirror of kv source 20, which is
    shipped in the PP payload");
  - the evidence that the three-stage layout is exact: PP3 against PP2 bitwise identical over 2,744 tensors
    (UPSTREAM, the pull request's own figure).
  The pull request ran at about 3 tok/s on an eager engine. The kit in this repository is new code on the fast
  engine of the eight-card builds; no file of #1031 is copied here. The record of that earlier twelve-card work is
  in the research hub [volta-v100-research](https://github.com/ProprietaryLegal/volta-v100-research).
- **[#1030](https://github.com/1CatAI/1Cat-vLLM/pull/1030)** (same author; open on 2026-11-17): the MXFP4 MoE
  geometry for V4.1 (384 experts, top-6; drafter 128, top-3) and the skinny split-K, which #1031 is stacked on.

## Model and weights

Since 2026-12-17 the build serves DeepSeek-V4.1-Flash-1214:

- **DeepSeek** ([deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
  @ `8108c1f4`, MIT): the 1214 model and its reference encoder `encoding/encoding.py`, vendored byte for byte in kit 23
  as `third_party/deepseek_v41/encoding_1214.py`.
- **LibertAIDAI** ([LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4)
  @ `cfb4d6fa`): the 1214 NVFP4 pack every weight of the 1214 build is converted from.
- **ggml** (in [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) @ `1acee6bf`, MIT): its quantizer makes the 1214 build's dense GGUF (Q5_K); fetched
  and built by `scripts/convert.sh`.
- **ISTA-DASLab** ([DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF) @ `ad1e8991`): the tensor names,
  shapes and types and four integer Engram tables that the dense GGUF takes over. No weight of it is in the 1214 build.

The 1017 build (until 2026-12-16):

- **DeepSeek** ([deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017),
  MIT): the model, its official MXFP4 routed experts, the DSpark speculative drafter, the config and tokenizer, and
  the Engram design.
- **NVIDIA** ([nvidia/DeepSeek-V4.1-Flash-1017-NVFP4](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4),
  MIT): the NVFP4 pack whose routed experts this build serves, all 15,360 of them.
- **ISTA-DASLab** ([DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF),
  MIT): the GSQ-RCO quantization. The eight-card builds take the non-expert tensors and the IQ4_NL Engram from it,
  and this build loads the same files.
- **ggml** ([ggml-org/ggml](https://github.com/ggml-org/ggml), MIT): the GGUF container and the IQ quantization
  formats.

## Engine and kernels

- **1CatAI** ([1CatAI/1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM), Apache-2.0): the SM70 vLLM fork.
  - **yangzhuxinyzx**: [#1277](https://github.com/1CatAI/1Cat-vLLM/pull/1277) (merged 2026-10-27), the
    DeepSeek-V4.1-Flash package for 4x V100. Volta sPLIt ported it to two boards; this build's engine descends from
    that port. The kit changes files of that package (`models/deepseek_v41/`) and of the engine around it.
  - **Peuqui**: [#742](https://github.com/1CatAI/1Cat-vLLM/pull/742) (merged 2026-10-03), the `sm70_skinny` QPN MoE
    backend for NVFP4 and MXFP4, which runs every routed expert of this build;
    [#1362](https://github.com/1CatAI/1Cat-vLLM/pull/1362) (merged 2026-11-16), "Skip the embedding, final norm, LM
    head and encoder towers a pipeline stage does not hold", the precedent for taking the embedding off the middle
    stage (our change is new code); [#1282](https://github.com/1CatAI/1Cat-vLLM/pull/1282) and
    [#1280](https://github.com/1CatAI/1Cat-vLLM/pull/1280), prompt-read work carried in the engine's patch series.
  - **kezboard233**: [#1157](https://github.com/1CatAI/1Cat-vLLM/pull/1157) (merged 2026-11-10), the native
    block-scale QPN8 GEMM, read for the kernel research.
  - Since December 2026 the project's repository is named 1CatRT. Read for the third re-cut of kit 23 (states read on
    2026-12-23): **yangzhuxinyzx**, [#1588](https://github.com/1CatAI/1Cat-vLLM/pull/1588) (merged 2026-11-21), whose
    register-resident mHC kernel ours is adapted from; **Peuqui**, [#2063](https://github.com/1CatAI/1Cat-vLLM/pull/2063)
    (merged 2026-12-23), the idea of tensor cores for block FP8 from two rows on, used in the drafter's kernels (no code
    copied); **Leonccaa**, [#1974](https://github.com/1CatAI/1Cat-vLLM/pull/1974) and
    [#2018](https://github.com/1CatAI/1Cat-vLLM/pull/2018), two faults in a card-to-card gather that we checked our own
    sums and gathers for (absent); **Jozkah**, [#2140](https://github.com/1CatAI/1Cat-vLLM/pull/2140) (open), prompt kernels
    for NVFP4 experts, read and not used.
  - The rule by which a sampled guess is kept (`MAX_COUPLING`): speculative sampling, Leviathan et al.
    ([arXiv 2211.17192](https://arxiv.org/abs/2211.17192)) and Chen et al. ([arXiv 2302.01318](https://arxiv.org/abs/2302.01318)); the
    kernels are our own.
  - The engine's push all-reduce (`custom_all_reduce.cuh`, Apache-2.0): the flag and fence order our exchange kernels follow.
  - Every author Volta sPLIt credits for its patch series: see its
    [CREDITS.md](https://github.com/ProprietaryLegal/Volta-sPLIt-DeepSeek-V4.1-Flash-1017-8xV100-SXM2-PP2xTP4/blob/main/CREDITS.md).
- **Dennis Vertzyas** ([dnv2003/v100-skinny](https://github.com/dnv2003/v100-skinny), MIT kernels and docs,
  Apache-2.0 fork patches): the QPN W4A16 kernels and their prepack, which reach the engine through #742, and the
  Volta bandwidth findings (the read ceiling of about 879 GB/s). Copies of some of its files are in the Volta research hub,
  [volta-v100-research](https://github.com/ProprietaryLegal/volta-v100-research), with its LICENSE and NOTICE.
- **OpenMMLab**: the TurboMind dense multiply library of lmdeploy, carried in the engine's tree under
  `csrc/sm70_turbomind/lmdeploy/` (its source files read "Copyright (c) OpenMMLab"; READ in the build's tree on
  2026-11-17). Its dispatch picks the split count of a multiply from the row count; this build found that on the
  cards and uses the library's own switch `TM_GEMM_TUNE` in its arm G (windows g1 and t1).
  `tools/tm_dispatch_emulation.py` re-implements that dispatch's cost model in Python to predict the split counts.
  The licence of the carried TurboMind sources is that of lmdeploy; the folder in the engine tree carries no
  licence file, so check lmdeploy's own repository before reusing them.
- **vLLM** ([vllm-project/vllm](https://github.com/vllm-project/vllm), Apache-2.0): the serving engine underneath,
  and its torch-profiler hooks used by the time budget (arm T). Kit 23's detokenizer tail is vLLM
  [#67153](https://github.com/vllm-project/vllm/pull/67153) with the docstring of
  [#68780](https://github.com/vllm-project/vllm/pull/68780), as carried to 1Cat-vLLM in
  [#1824](https://github.com/1CatAI/1Cat-vLLM/pull/1824).
- **NVIDIA** NCCL and the CUDA toolkit: the four-card sums and the hand-off probes. The order in which NCCL adds
  (`device/all_reduce.h`, BSD-3) is reproduced by `ROWS_EXCHANGE`; no NCCL code is copied.
- **potatoesndbacon** ([maya-volta-deepseek](https://github.com/potatoesndbacon/maya-volta-deepseek), MIT): the idea of one
  kernel for the push sum and the mHC step after it (`HC_ONE`), the start of `PUSH_HC6` and `SETTLE6`; own code and own order of sums.
- **FBR-ROM** ([FBR-RAM-Downloader](https://github.com/FBR-ROM/FBR-RAM-Downloader), MIT): the memory clock agent used on the
  cards; not part of this repository.

## Our earlier builds

- **Volta Max uPLIft** (PLI Labs, Apache-2.0): the native NVFP4 expert path, the tier planner, the packs and the
  routing tally this build reads, the launcher and serve scripts this build's own are derived from, and the closeness
  method.
- **Volta Full NVFP4** (PLI Labs, Apache-2.0): the host-memory expert residency with which this build's all-native
  reference is computed.
- **Volta sPLIt** (PLI Labs, Apache-2.0): the PP2 x TP4 port and the engine underneath. Its credits (DeepSeek,
  ISTA-DASLab, 1CatAI and the authors of its patch series, vLLM, Phil Tompkins, TensorFold, sudoingX, Dennis
  Vertzyas) apply to everything this build runs on.
- **The conversation store and pinned-prefix cache** (PLI Labs, a private working repository): the store's kit that
  sits over kit 6c in this build's trees (store off in what serves), its test tools and its rule. Its whole server
  test list passed on this build in window st4.

## Research

PLI Labs' Volta architecture research and custom-kernel research, which this build stands on, are published in the
research hub [volta-v100-research](https://github.com/ProprietaryLegal/volta-v100-research), with the author and
licence of every file, including the third-party kernels and the pull request descriptions.
