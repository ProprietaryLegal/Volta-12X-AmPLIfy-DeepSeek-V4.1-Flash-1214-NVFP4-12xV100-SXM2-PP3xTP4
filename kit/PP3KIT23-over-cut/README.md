# PP3KIT23-over-cut

The kit that serves DeepSeek-V4.1-Flash-1214 on the twelve cards (published 2026-12-17). It carries kit 11 and every
change made for 1214 since (kits 12 to 23, never published one by one) as whole engine files over the base engine
`f20d155`. `MANIFEST` has 176 rows: the base and new sha256 of every file it replaces or adds. The kit was re-cut
three times after its first publication under the same name: to 75 rows (prepared dense projection weights and a store
reader fix), to 92 rows (ten exact six-row and prompt-read switches) and on 2026-12-24 to 176 rows (the third re-cut
below). The name alone does not tell the cuts apart: check the `MANIFEST`.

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
token. All twelve are on in what serves ([RUNNING.md](../../RUNNING.md)); an absent line keeps the earlier dispatch. The third re-cut
raises `PROMPT_CACHE` to 3.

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

## The third re-cut

Every switch is default-off and, but for PP_SHORT_TURN and MAX_COUPLING, exact: the prompt and writing switches give the bytes of the path they replace, and the
drafter's switches, whose rounding differs, change only which guesses are offered: the target model checks every guess, so
the text is the target's own. MAX_COUPLING changes the words of a sampled answer and leaves their chances as they were. The kit that serves repeated its seven long reference answers token for token when it was qualified. The last column says what serves.

| VLLM_V41_ suffix | Work changed | Where it applies | Serves |
|---|---|---|---|
| **Reading a prompt** | | | |
| DRAFT_CONTEXT_ROWS | The drafter turns only those prompt rows into context that a later round can read, a quarter on each card; before, all of them on every card | Prompt chunks; under 80 rows the kept rows are computed whole, because small shares sum in another order | on |
| EDGE_ROWS | A stage's first mix, its Engram projections and the gather before its hand-off run on a quarter of the rows a card, as HC_ROWS does between them | The prompt steps of HC_ROWS, which it needs | on |
| ROWS_EXCHANGE | A layer's four-card sum gives each card only the quarter of the rows it works on next, added in NCCL's own order; that order is learned from NCCL at start, and a piece that fits none stops the boot | Prompt chunks under HC_ROWS, from 820 rows of 5,120 values | on |
| PROMPT_CACHE=3 | Also the shared expert's gate and up and the Engram projections in FP16. A chunk may be padded with zero rows to the next row count whose product is exact, while that is still faster | Chunks of more than 64 rows, inside the same borrowed memory as mode 2 | on |
| HOST_ROWS | A chunk's packed KV rows are written to host memory as whole rows | Prompt chunks. In the withheld store modules | on |
| STEP_ROPE | A step's rotation angles are computed once instead of in every layer. From position 105,615 on, this chip's cosine and sine take about three and a half times as long | Every step; positions from 16,384 up are the ones that were computed in place | on |
| NORM_ROWS | Query and window rows are normalized and rounded on a quarter of the rows a card, before the gathers that carry them | Full prompt chunks under QKV_ROWS | on |
| FFN_SUM | The routed experts' weighted sum, its rounding and the shared expert's output added in one launch, not three | Prompt chunks | on |
| HC_FOLD | The mHC coefficient sums of eight rows are folded together, so a warp's exchanges serve eight sums and not one | Prompt chunks on the register-resident mHC kernel | on |
| INDEX_PUSH | Each row's partial index scores go straight to the card that picks that row's keys; that card adds the four parts in the order the full sum used | Prompt index selection under INDEX_ROWS | on |
| INDEX_LONG | INDEX_PUSH for chats past 131,072 tokens, where the full sum travels in many pieces: the picking card adds the parts piece by piece in that same order. Shorter on the cards; a whole 250,000-token read gave the same answer and the same stored rows, and showed no gain | Prompt index selection past 131,072 keys. Needs INDEX_PUSH and ROWS_EXCHANGE | on |
| SKIP_SPLIT | The chunks a stage stops early on, because only their stored keys are read later, also run on a quarter of the rows a card and use the FP16 weights PROMPT_CACHE keeps | Long prompts, second stage. Needs EDGE_ROWS | on |
| SKIP_KEYS | On such a chunk the last attention stores its rows, keys and window and leaves out the rest, which nothing reads | As SKIP_SPLIT. Needs HC_FUSED=1 | on |
| STORE_MARKS | A long read also saves its state at a few places on the way. The same prompt with a change in it, or a new chat behind a known opening, starts at the last saved place before the difference | Cold reads with the conversation store on. Partly in the withheld store modules | on |
| PP_BULK | A prompt chunk is handed to the next board by the copy engines: straight across where both cards hang under one PCIe switch, through pinned host memory elsewhere. No kernel runs for it, so the next chunk's kernels keep the card. Exact; by itself it brings a read nothing in the whole server, because the first board sets the pace. It serves because READ_SLICES needs it | Prompt steps with the lean hand-off | on |
| READ_SLICES=30 | A long prompt is read in parts of about 30 ms, and every chat that is writing gets a round between two parts. Without it a chunk goes through a board in one piece and the writers wait behind it. The same answers. Nobody else busy: no cut, but for the first 60 s after two chats were seen side by side (`READ_SLICES_CALM`) | Prompts read beside chats that write. Needs PP_BULK=1 and PP_HOP6 | on |
| COMPANY_FILE=path | A file with the two words `slices=1 groups=0`, read while no request is open: it turns READ_SLICES off and on in a running server, for a test in one start. `groups` belongs to a switch that is not in this kit; leave it 0 | With READ_SLICES. The file must exist | on |
| PP_RUN_AHEAD | In a short prompt step the host does not wait for the card's last position, which the scheduler already knows; the card's own number is checked against it afterwards. Exact and not slower; no gain shown | Prompt steps of 9 to 2,047 rows | on |
| PP_SHORT_TURN=n | A follow-up of 512 to 2,047 new rows is cut in n chunks so that two boards work at once. Failed its closeness test (first difference at token 4 where 104 were asked); leave it off | Needs PP_TURN_CHUNKS | off |
| **Writing** | | | |
| DRAFT_CHAIN | The drafter's three layers on their own kernels: block-FP8 matrices from their own bytes, one window attention, the expert kernels at fifteen routes, one launch for the four-card sum and the mHC mix | Five rows, tensor parallel 4 | on |
| DRAFT_TOKENS | The drafter's five picks in one launch: a 4-bit copy of the table ranks the vocabulary, and only rows that can still win get the exact product | Greedy and keyed sampled requests | on |
| ACCEPT_SHARD | The check of a round's guesses runs over the four cards' vocabulary shards in one launch; the logits are no longer gathered | Greedy and keyed sampled requests | on |
| PP_HOP6 | A round's hand-offs between boards in one launch a side; the receiving card passes each tile on to its three neighbours. Straight across inside one PCIe switch, through host memory elsewhere | Six-row rounds | on |
| ENGRAM_QUICK | The Engram reader answers a round's 144 rows itself instead of waking 64 threads | Rounds whose rows are in host memory | on |
| SETTLE6 | From a layer's experts to its next half in one launch: the routes' sum, the four-card sum and the mHC mix | Six-row graph, after the experts. Needs PUSH_HC6, HC6_PARTS and HC6_FINISH | on |
| ATTEND6 | A layer's attention from rotated queries to rounded output in one launch, reading the packed keys where they lie | Six-row graph, layers with a window ring and 512 chosen keys. Needs TILE_KV6, ATTN_POST_DECODE and STEP_ROPE | on |
| SLIM6 | The four dense projections of a layer as two small programs (48.4 to 13.4 KB of code), the same sums in the same order. A launch no longer waits for its own code | Six-row graph. Needs QKV6, QB6, WOA6 and WOB6 | on |
| SLIM_EXPERTS6 | The experts' two multiplies and the shared expert's first in small programs (62.9 to 14.2 KB, the last one runs SLIM6's) | Six-row graph. Needs SLIM6 | on |
| SLIM_ATTEND6 | ATTEND6 in half its program code (60.5 to 29.9 KB) | Six-row graph. Needs ATTEND6 | on |
| SLIM_SETTLE6 | Both changes between a layer's halves in one program of 24.1 KB, in place of the three (80 KB) of SETTLE6, PUSH_HC6 and HC6_FINISH | Six-row graph. Needs SETTLE6 | on |
| SLIM_ROUTE6 | The router's scores and its choice of experts in 5.7 KB of program code, before 20.8. The same bytes, but a whole layer was slower with it: leave it off | Six-row graph. Needs GATE6, ROUTE6, ROUTE_FAST=1 and ROUTE_WARPS=4 | off |
| ROUTE4 | The router's scores shared over the four cards, its picks and the experts' plan in one launch. The same bytes, 2 to 4 microseconds a layer slower on the cards: leave it off | Six-row graph | off |
| LIVE_ROWS=cost | A guess the drafter itself doubts gives up its own experts, not its row | Six-row rounds | on |
| SPLIT_QKV6 | Each card computes a quarter of the columns of the query and KV projections and sends them to the other three; the query's norm is taken where the parts meet, in the same launch | Six-row graph | on |
| INDEX_OWN6 | Each card adds the scores of its quarter of the places, chooses there and sends only what can still be among the best 512: one launch for seven | Six-row index search on the tiled index | on |
| MAX_COUPLING | A guess x that the drafter drew with chance q(x) is kept with chance min(1, p(x)/q(x)), and the first one refused is replaced by a draw from what p has left: the most any exact rule can keep. The words follow the target's own chances; with a fixed seed they are the same only from the same saved state | Sampled requests of one chat at a time without a grammar, log-probabilities, top-k, top-p, min-p or penalties. One worker a card | on |
| START_SIDE | A round's Engram request and small writes run beside the first layer. Not cleared: a one-card test was stopped by a kernel's own check and the cause was not found | First stage | off |
| **Long chats** | | | |
| TOKEN_I32 | A prompt's ids travel as one int32 array from the web server to the workers, and a returning chat's block hashes are reused | Every request without images, embeddings or LoRA | on |
| FRONT_LEAN | The web server copies a long chat's text once on its way to token ids, not once a message | The chat route. Needs ENCODING_1214 and PREFIX_TOKEN_CACHE | on |
| **Start and host** | | | |
| LOAD_AHEAD | A second thread maps and checks the next layer's expert files while this layer goes to the card, and the card puts all matrices of a part in order at once. The same experts on the card, sooner | Loading | on |
| WORKER_CORE | Each worker's main thread, the one that launches the kernels, stays on a processor core of its own after the warm-up. Not slower; no gain shown | All steps. Refused with fewer cores than workers | on |

**Libraries of the third re-cut**, each checked against its `.sha256` before use: `v41dk23_ops.so` (the drafter's kernels,
SETTLE6, ATTEND6; `lib/v41dk23/`, built with its `build.py`), `v41lk23_exchange.so` (ROWS_EXCHANGE), `v41lk23_hop.so`
(PP_HOP6), `v41lk23_engram.so` (ENGRAM_QUICK, no CUDA) and `v41bt23_engram.so` (the same reader with a longer wait, for prompt chunks under READ_SLICES) from `lib/v41lk23/build.sh`, `v41pf23_layer.so` (FFN_SUM, HC_FOLD)
and `v41pf23_index.so` (INDEX_PUSH) from `lib/v41pf23/build.sh`.
INDEX_LONG has `v41pf23_long.so` from the same script. The small programs have a library each, from `lib/v41slim/`: `v41slim.so` (SLIM6),
`v41slimx.so` (SLIM_EXPERTS6), `v41slima.so` (SLIM_ATTEND6), `v41slims.so` (SLIM_SETTLE6), `v41slimr.so` (SLIM_ROUTE6), `v41split.so` (SPLIT_QKV6)
and `v41index.so` (INDEX_OWN6), built by `build_slim.sh`, `build_slimx.sh`, `build_slima.sh`, `build_slims.sh`, `build_slimr.sh`, `build_split.sh`,
`build_index.sh` and `build_route4.sh` (`v41route4.so`, ROUTE4). MAX_COUPLING has `v41emc.so` (`lib/v41emc/build.sh`); `law.py` beside it is the rule
in plain Python and proves by enumeration that the text keeps the target's chances. The sources carry `BREAK` builds: deliberately wrong
kernels that the card tests must catch.

**How each was proven.** Bytes against the served path on captured and drawn inputs, over every row count or shape it
admits; then the broken builds, each of which must fail; then the whole server: the seven reference answers, and mirrored
runs of old and new.

**Code that serves nothing here.** The files also hold switches that this release leaves off, some of them written for other layouts. Nothing about
their quality or speed is established by this release. The one layout with a page of its own is the experimental
[prefill option](../../options/prefill-five-stages/README.md).

**Three faults cured at the end.** Reading the code after the speed tests turned them up; none had shown itself in a run, but for the slower writing in the third.

- *A host buffer used again too early.* With long reads cut into parts, more steps are on their way at once than there were buffers for the small
  tables each step sends to the cards. With four or more chats busy a chat's new page numbers could have been overwritten before the first
  layer had read them, and that layer would then have read another chat's rows without any error. A buffer is now used again only when the card has read it,
  and if none is free one more is made. Whoever cuts prompts into parts in their own engine should check the same.
- *A chat looked up twice before it was let in* kept the note of the first lookup. Ended while its prompt was still being read, it could lose its saved
  state and be read from the start at its next turn.
- *Every step walked the whole queue of saves for the disk*, and after thousands of short test requests a writing round had gone from about 17 to
  22 ms. A step now looks at the oldest one only.

**Known limits of this cut.**

- *The conversation store's queue for the disk still has no upper limit.* When finished prompts arrive faster than the disk takes them, they wait in
  host memory: after those thousands of requests about 3,200 for each card, some 190 GiB in all. Whatever still waits when the server is stopped is not saved: those chats are read again after the
  restart. With a few long chats reading and writing beside each other at most some sixty waited for each card. Give the store a fast disk, and watch the server's host memory.
- *Saving on the way can lengthen a pause.* While another chat's long prompt is read, a chat that is writing paused for about 0.1 s at most (the
  table on the front page). Where that read also saves its state on the way, or starts from such a saved place, the longest pauses
  were between 0.07 and 0.42 s in six runs. In longer tests with three chats writing beside two or three reads the longest pause was
  0.84 s on the cut before this one and 0.30 s on this one. One source is known: a step that replaces a saved copy of a chat deletes the old one itself and waits
  for the disk, measured at up to 0.19 s. The longer pauses are not explained.

## Numerics, files and the published copy

**Numerics.** Each kernel keeps the reduction order of the path it replaces (ordered partial sums, the FP32 activation
expression, the original head reduction); index selection orders by value with the sign of zero and takes the lowest
position on a tie. The proof of each is a replay of real captured inputs against the original path on one V100, under
compute-sanitizer at each kernel's smallest and largest shape (`tests/v41k23/`, `tests/v41tiles/`); the captures
are not published. On the cards, 1214 with this kit repeats its own seven long reference answers token for token.

**Files.** Withheld, as in kits 9X to 11: the conversation store's eight modules and its test, the compiled libraries
(`v41k23_ops.so`, `v41tiles.so`, `v41qpn576.so`, `v41mhc.so`, and since the second re-cut `v41decode_ops.so`,
`v41pf20.so`, `v41pfw2.so`, `v41retry.so`, `v41_push_hc6_sm70.so`, since the third the seventeen named above) and their `.sha256` pins, and `apply.sh`
(it calls the withheld pack tool). Their MANIFEST rows keep the private sha256. Build the libraries from `lib/` with
CUDA 12.x and the serving interpreter, server down (`lib/*/build.py`, `lib/*/build.sh`; `lib/SHA256SUMS` pins every source), then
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
reduce. The Engram kernels of `lib/v41pf20/` are new. Of the third re-cut, `lib/v41dk23/` carries the v100-skinny notice for its
expert kernels (`experts.cu`, `fp4.cuh`; `lib/v41dk23/LICENSE.v100-skinny`), and `lib/v41slim/` for its own (`slim_experts.cu`, `fp4.cuh`; `lib/v41slim/LICENSE.v100-skinny`); `v41lk23_exchange.cu` was written after reading the
engine's `custom_all_reduce.cuh` (Apache-2.0) and NCCL's `device/all_reduce.h` (BSD-3) for flag order and order of sums, no code
copied; `v41pf23_layer.cu` folds the sums of the mHC kernel adapted from 1Cat-vLLM #1588.
