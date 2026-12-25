# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_DRAFT_CONTEXT_ROWS: which rows of a prompt chunk the drafter computes.

The V4.1 drafter turns every target row into three context latents (main_proj,
then one wkv per layer), but its attention reads only the DRAFT_WINDOW rows
before the anchor (attention_ops._gather_draft). A later request can start at
most ``reach`` rows before the last processed position of a chunk
(kv_cache_manager._V41_RING_REACH), and the store saves whole pages of the
window of an earlier grain. So a chunk that ends at e needs its rows of
[e - keep, e) and no others; an earlier chunk wrote the same interval before
its own end, which covers what a short chunk leaves over.

Every step of the computation works on single rows, so the kept rows are also
divided over the four TP ranks and their latents gathered: the same bytes, a
quarter of the work.
"""

from __future__ import annotations

from dataclasses import dataclass

DRAFT_WINDOW = 128  # rows before the anchor the draft attention reads
RANKS = 4
# A row gets the bytes an undivided chunk gives it only in a call of at least 16
# rows: below that torch splits the norms' sums another way, and at 8 rows the
# FP8 multiply changes its kernel. MEASURED on a V100 with the 1214 drafter
# against a 4,092-row call: norms differ at 7 to 15 rows, nothing at 16 to 4,091.
MIN_SHARE_ROWS = 16
# From 73 rows on the last share, the shortest, holds at least 16.
MIN_SPLIT_ROWS = 80


def keep_rows(reach: int, page_window: int, grain: int, block: int) -> int:
    """Rows before a chunk's end that anything can still read, rounded up to 64.

    ``page_window``: the sliding window of the drafter's cache spec. The store
    copies the pages of [floor(P / grain) * grain - grain - page_window + 1, P)
    (v41_store.saved_pages), up to one block earlier at the page's start.
    """
    if min(reach, page_window, grain, block) <= 0 or page_window < DRAFT_WINDOW:
        raise ValueError(
            f"V4.1 draft context: reach {reach}, window {page_window}, "
            f"grain {grain}, block {block}"
        )
    needed = max(reach + page_window, 2 * grain + page_window + block)
    return -(-needed // 64) * 64


@dataclass(frozen=True)
class ContextShare:
    """Rows [first, tokens) of a chunk, ``width`` per rank, ``begin:end`` here."""

    tokens: int
    first: int
    width: int
    begin: int
    end: int

    @classmethod
    def plan(cls, tokens: int, keep: int, rank: int) -> "ContextShare | None":
        """None: the chunk is too short to divide; compute it whole."""
        if not 0 <= rank < RANKS or keep < MIN_SPLIT_ROWS:
            raise ValueError(f"V4.1 draft context: rank {rank}, keep {keep}")
        if tokens < MIN_SPLIT_ROWS:
            return None
        first = max(0, tokens - keep)
        width = -(-(tokens - first) // RANKS)
        begin = first + rank * width
        return cls(tokens, first, width, begin, min(begin + width, tokens))

    @property
    def rows(self) -> int:
        return self.tokens - self.first
