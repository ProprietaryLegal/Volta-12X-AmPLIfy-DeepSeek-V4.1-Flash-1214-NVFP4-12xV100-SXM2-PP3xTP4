# PP3KIT23-over-cut

The kit that serves DeepSeek-V4.1-Flash-1214 on the twelve cards (published 2026-12-17). It carries kit 11 and every
change made for 1214 since (kits 12 to 23, never published one by one) as whole engine files over the base engine
`f20d155`. `MANIFEST` has 92 rows: the base and new sha256 of every file it replaces or adds. The kit was re-cut twice
after its first publication under the same name, first to 75 rows (prepared dense projection weights and a store reader
fix), then to 92 rows (ten exact six-row and prompt-read switches); the section on the two re-cuts below names them. The name
alone does not tell the cuts apart: check the `MANIFEST`.

**What it adds over kit 11.** Every new path is behind a default-off `VLLM_V41_*` switch and is taken only at the shapes
named; everything else keeps the earlier dispatch. The switches that serve are listed in [RUNNING.md](../../RUNNING.md).

- 1214's control-id rule (`ENCODING_1214`, DeepSeek's own `encoding.py` of the 1214 checkpoint, vendored byte for
  byte) and a detokenizer primed on a short prompt tail (`DETOK_TAIL`, vLLM #67153 with the docstring of #68780, as
  carried to 1Cat-vLLM in #1824).
- Six-row decode kernels (the drafter's five rows plus one): router scores and expert grouping, the expert projections,
  the shared expert, the query and output expansions, query-key and probability-value attention, the index scorer and
  its top 512, the mHC transition.
- Prompt-read kernels: expert projections in panels of 8 to 32 rows, the index scorer and selection over 64K to 256K
  keys, attention passes, and four switches that split replicated row work across the four cards of a stage
  (`HC_ROWS`, `GATE_ROWS`, `QKV_ROWS`, `C2_ROWS`).
- Scheduler and memory: eight slots, KV arrays that grow inside fixed address ranges (`KV_PAGES`), host-side token
  reuse (`PREFIX_RAM`), and read alignment when several long prompts arrive together (`PP_ALIGN_READS`,
  `PP_ALIGN_BURSTS`, `PP_DECODE_PHASE`).

Kit 23's own switches (the earlier kits' switches are named in `files/envs.py`):

| VLLM_V41_ suffix | Work changed | Where it applies |
|---|---|---|
| SHARED6 | Publish each split once, keep the local sum and read only its partner | Six-row Q5_K shared gate and up, 5120 inputs, two 576 outputs, DMV_X |
| QB6_XOR | Map adjacent activation stores to different shared memory banks | Six-row query expansion with QB6 on |
| WOB6_XOR | Same bank layout for output projection | Six-row output expansion with WOB6 on |
| SWIGLU6 | Compute two neighboring channels per thread and keep the FP32 operation order | Six routed tokens with the packed576 activation kernel |
| SWIGLU_TAIL | Use 256 threads with the same paired channels | Short prompt tails of 7 through 36 tokens on that kernel |
| EXPERT_W13_K64 | Stage 64 channels at a time and handle 17–24 rows with three panels | Gate and up projection with all 384 experts resident and 192–4096 input tokens |
| SCORE6 | Fetch the next tile of packed keys during the current multiply and combine query bounds within each warp | Six tokens, eight heads on the guarded INDEX_TC and INDEX_TILED path, compression 1 or 2 |
| SCORE_PREFILL | Reuse eight queries for up to eight passes per warp and multiply pairs of weights | Contiguous FP16 partials, ilp4, 64–1024 rows in multiples of eight, 65536–262144 keys, up to 64 MiB |
| INDEX_PREFILL | Use two histograms per row and count threshold ties in each segment | Contiguous FP16 score blocks of 64–1024 rows and 32768–262144 keys up to 64 MiB, compression 1 or 2 |
| INDEX_SPARSE | Read two scores at once and skip empty groups | Same shape limits as INDEX_PREFILL, takes precedence |
| INDEX_WARP | One warp per segment | Ahead of both prefill selectors at ratio 1, at least 128 rows, 172032 columns and 27 × 2²⁰ scores, same upper bounds |
| INDEX_SELECT_WIDE | Vector reads for histogram bins | Six-row INDEX_SELECT route with the original stream-local workspace |
| SCORE_PAIRS | Store adjacent head scores together | Even widths in the SCORE_PREFILL range, independent of that switch |
| ATTN_BANKS | Change shared-memory layout and issue key reads earlier | Packed mode 3 passes at 960, 1020 and 1024 rows |
| ATTN_PV_DECODE | Multiply probabilities by values | Attention chain with 2–6 tokens and 640 keys |
| ATTN_QK6 | Compute query-key scores | Six-token attention chain |
| EXPERT_REDUCE_PREFILL | Vectorize the weighted sum in the original order of six routes | Native resident experts, 1024–4096 tokens |
| EXPERT_INTER_FULL | Omit the clear before a complete write | Resident packed576 activation kernel at 1024–4096 tokens |
| PP_DECODE_PHASE | Give established answers a bounded turn during a single long read | Debt and overlap checks in the multi-sequence scheduler |
| PP_ALIGN_READS | Dispatch the longest remaining read, oldest first for ties | At least four comparable long reads runnable with no waiter |
| PP_ALIGN_BURSTS | Rotate nearby prompts through their final chunks before opening answers | Two to four similar fresh reads on PP3 with turn chunks. Keep PP_ALIGN_READS for four long prompts. |
| PP_GATHER6 | Send each rank's four fields together and reorder after one gather | Y to P only, six-row verification with multiple residents and lean handoff. Keep off. The busy receiver gained 1.08%, below the 1.8% threshold. |
| PP_SKIP_RESIDUAL | Send the layer 20 mirror and sentinel, omit unused hidden state | Confirmed skipped Y forward to P only |
| KV_DIRECT_SCRATCH | Omit the selected-key workspace | All layers on the direct hot decode route |
| KV_PAGES | Grow physical allocations within fixed virtual ranges | Slot-local hot and index arrays, including restored reads |
| PREFIX_RAM | Reuse CPU token data across continuations | PREFIX_TOKEN_CACHE, both encoding modes |
| HC_ROWS | One quarter of the replicated mHC updates on each card, original attention and expert reductions | Fused mHC prompt steps of 768–4092 rows on the 14/28 cuts, no stage-local skip or simulated boundary |
| GATE_ROWS | Compute the target router scores for one quarter and gather in rank order | 4,092 rows, FP16 inputs and the exact BF16 384-expert matrix only |
| QKV_ROWS | Gather the two replicated Q8 attention inputs in rank order | 4,092 target rows only, before per-rank query expansion |
| C2_ROWS | Gather the replicated FP32 projections before pooling the full sequence | 4,092 rows at the ratio-2 sources only |
| ENCODING_1214 | Apply the 1214 control-id rules introduced in kit 12 | Verify accepted prompt ids in both modes before adoption |

## The two re-cuts

Every switch below is default-off and changes no rounding: each keeps the reduction order and the single final
rounding of the path it replaces. With all twelve on, 1214 repeated its seven accepted reference answers token for
token. All twelve are on in what serves ([RUNNING.md](../../RUNNING.md)); an absent line keeps the earlier dispatch.

| VLLM_V41_ suffix | Work changed | Where it applies |
|---|---|---|
| PROMPT_CACHE=2 | Keep the dense query and output expansion weights (wq_b, wo_b) in FP16 in card memory freed by the KV pages, instead of expanding them for every chunk | Full prompt chunks of 4,092 and 4,096 rows, eager only. Needs KV_PAGES. Borrows up to 560 MiB a card on the first two stages and 480 MiB on the last, given back before any slot maps more memory. Mode 1 is a research control, not served |
| STORE_EMPTY_ROWS | Accept a zero-length row file after checking the file, its size and its checksum | The conversation store's reader (a record written at a multiple of 16,384 tokens or one token later). In the withheld store modules |
| ENGRAM_DMA | Split each 48-entry hash row into the two contiguous lists the reader expects and copy each list in one transfer on the current stream | Prompt Engram reads; the per-channel check, release, wait and consume stay in order |
| ENGRAM_UNPACK | Load eight 144-byte MXFP4 rows per block once and expand each row in one warp, multiplying in FP32 and rounding to half once | Prompt Engram reads of the MXFP4 table, row counts in multiples of 24 |
| EXPERT_W2_K80 | Seven double-buffered 80-value tiles and a 16-value tail for the expert down projection, with the same eight accumulators and merge order | Prompt expert panels at 192 to 4,096 tokens (EXPERT_PANELS), no weight repacking |
| INDEX_ROWS | After the unchanged four-card sum of the scores, each card selects one quarter of the rows and the results are gathered in place | Prompt index selection on TP4 PyNCCL, within the bounds that keep the selector's dispatch (`index_fuse._share_rows`) |
| SCORE_PUSH6 | Each card sends its partial index scores to the card that owns the 128-key stripe; the owner adds the four in rank order and writes the sum to all four cards. Long histories send half the score data | Six-row SCORE6 scoring on the tiled index. Direct reads below 40,960 keys at ratio 1 and 81,920 at ratio 2. Up to 6.01 MiB more per card inside the existing IPC allocation |
| TILE_KV6 | Gather the 128 window keys and 512 selected keys in 16 × 16 tiles that one warp reads in one pass for both attention multiplies | Six-row direct packed attention with the hot gather, QK6 and PV_DECODE; working memory only, the stored keys keep their layout |
| PREP_SIDE6 | Run the head projection and rotation of the query on a second stream; the indexer waits for the low-rank query, attention for the rest | Six-row graphs at indexer layers with their own compressor (first two stages) |
| PUSH_HC6 | One kernel for the four-card push all-reduce and the first part of the following mHC transition | The target model's six-row graph wherever a mix follows. Needs HC6_PARTS, HC6_FINISH and the ordinary four-card push; not with TP_EXACT_SUM. 491,776 bytes more per card inside the existing IPC allocation |
| RETRY_QKV6 | Six-row Q8 query and KV projections with a bank-aligned activation tile, keeping the four cumulative sums and their order | Inside QKV6: six rows, 5,120 inputs, widths 1,280 and 512 |
| RETRY_GATE6 | Six-row BF16 expert-gate projection reusing its operands; groups of eight threads reproduce each of the twenty original warp sums | Inside GATE6: 384 FP32 scores per row; the existing selector assigns the experts |

Two more store switches of the first re-cut, `STORE_LRU` and `STORE_VERIFY4` (a faster save path), are in the withheld
store modules and off.

**Libraries of the second re-cut.** Five new libraries, each loaded beside its Python file and checked against its
`.sha256` before use: `v41decode_ops.so` (TILE_KV6, SCORE_PUSH6; sources `lib/v41decode/`, build with its
`build.py`), `v41pf20.so` (ENGRAM_DMA, ENGRAM_UNPACK; `lib/v41pf20/`), `v41pfw2.so` (EXPERT_W2_K80; `lib/v41pfw2/`),
`v41retry.so` (RETRY_QKV6, RETRY_GATE6) and `v41_push_hc6_sm70.so` (PUSH_HC6). For `v41retry.so`, `lib/v41retry/prepare.py
ENGINE_SRC OUT` stages `retry.cu` as `v41retry.cu` with the Q8 load helpers it cuts from the engine's
`csrc/sm70_turbomind/ops/gguf_dmv13_x.cuh` (pinned by sha256). Our two plain builds, `v41retry.so` from that folder and
`v41_push_hc6_sm70.so` from `lib/v41_push_hc6/v41_push_hc6.cu`, were one `nvcc -std=c++17 --diag-error=940
-Xcompiler=-Werror=return-type -O3 -arch=sm_70 --shared -Xcompiler=-fPIC --ptxas-options=-v -lineinfo` each, CUDA 12.8,
no register spill allowed. `check_layout.cpp` (C++17, assertions on) checks the score exchange's scratch layout for every
supported bank width. The replays in `tests/v41decode/` compare TILE_KV6 and SCORE_PUSH6 (including four processes over
the real IPC allocation and CUDA graph replay) and PREP_SIDE6 against the kit 23 path on captured 1214 inputs; the
captures are not published.

**Numerics.** Each kernel keeps the reduction order of the path it replaces (ordered partial sums, the FP32 activation
expression, the original head reduction); index selection orders by value with the sign of zero and takes the lowest
position on a tie. The proof of each is a replay of real captured inputs against the original path on one V100, under
compute-sanitizer at each kernel's smallest and largest shape (`tests/v41k23/`, `tests/v41tiles/`); the captures
are not published. On the cards, 1214 with this kit repeats its own seven long reference answers token for token.

**Files.** Withheld, as in kits 9X to 11: the conversation store's eight modules and its test, the compiled libraries
(`v41k23_ops.so`, `v41tiles.so`, `v41qpn576.so`, `v41mhc.so`, and since the second re-cut `v41decode_ops.so`,
`v41pf20.so`, `v41pfw2.so`, `v41retry.so`, `v41_push_hc6_sm70.so`) and their `.sha256` pins, and `apply.sh`
(it calls the withheld pack tool). Their MANIFEST rows keep the private sha256. Build the libraries from `lib/` with
CUDA 12.x and the serving interpreter, server down (`lib/*/build.py`; `lib/SHA256SUMS` pins every source), then
write each library's own sha256 into its `.sha256` file and its MANIFEST row. `apply_files.sh` installs the files
into the engine's source tree and venv and checks every digest; `rollback_files.sh` puts them back.

**Published copy.** Comment lines naming private hosts, folders, repositories, reviewers or people were reworded. The
kernel library's working name was renamed throughout to `v41k23` (file names, identifiers, the torch op namespace,
messages), and the second re-cut's working label in `model.py`'s graph-settings log line to `K23`; nothing else in the
code changed. Every published file's sha256 in `MANIFEST` is recomputed. The CUDA tile
kernels in `lib/v41tiles/` adapt the engine's grouped SM70 MoE and QPN code, derived from v100-skinny (MIT, notice kept in
`lib/v41tiles/LICENSE.v100-skinny`), and reuse the load, unpack and MMA helpers of the engine's `gguf_dmv13_x.cuh`.
`lib/v41pfw2/` adapts `lib/v41tiles/panels.cu` and `fp4.cuh` (the same notice kept in `lib/v41pfw2/LICENSE.v100-skinny`);
`lib/v41retry/` uses the engine's Q8 helpers of `gguf_dmv13_x.cuh` and the arithmetic of `lib/v41tiles/dense.cu` and
`lib/v41k23/routing.cu`; `lib/v41_push_hc6/` follows the push protocol of the engine's `custom_all_reduce.cuh`;
`lib/v41decode/` derives from `lib/v41k23/attention.cu`, `chain.cu` and `score6.cu` and the engine's live-prefix index
reduce. The Engram kernels of `lib/v41pf20/` are new.
