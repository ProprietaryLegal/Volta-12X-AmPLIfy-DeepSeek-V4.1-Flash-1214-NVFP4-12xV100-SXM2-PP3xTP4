# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_TOKEN_I32: a prompt's token ids travel as one int32 array.

Every turn of a grown chat carries its whole prompt again. As Python lists, 130,000 ids are decoded, hashed, compared,
copied and pickled number by number about twenty times between the web server and the workers. As one array each of
these is a memory copy or a memory compare. Three pieces, all with the same results as the lists:

  TokenIds    a list of ids that also holds its int32 array (made by the web server's token cache);
  TokenRow    one request's prompt and answer in the engine core, append only; readers take read-only views;
  ChainCache  the last prompts seen by the engine core with their block hashes. A prompt that begins like one of them takes
              over the hashes of the full blocks inside the common part. A block hash is a function of its parent's hash, its
              tokens and its extra keys; a chain is used only by requests without images, embeddings or LoRA and with the
              chain's own cache salt, so equal tokens give equal extra keys and equal hashes.

Values: 0 = off (the lists, as before); 1 = on.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, NamedTuple

import msgspec
import numpy as np

from vllm import envs
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_utils import BlockHash
    from vllm.v1.engine import EngineCoreRequest

logger = init_logger(__name__)

KNOB = "VLLM_V41_TOKEN_I32"
CHAINS = 16  # prompts remembered: eight slots' chats and the sub-agents beside them
ROOM = 4096  # numbers left free behind a prompt for its answer; a longer answer moves the row once


def enabled() -> bool:
    return envs.VLLM_V41_TOKEN_I32


class TokenIds(list):
    """Token ids as the callers know them (a list), with the same ids as an int32 array beside them."""

    __slots__ = ("i32",)

    def __init__(self, ids: Iterable[int], i32: np.ndarray):
        super().__init__(ids)
        if i32.dtype != np.int32 or i32.ndim != 1 or len(i32) != len(self):
            raise ValueError(f"{KNOB}: array {i32.dtype} {i32.shape} beside {len(self)} ids")
        self.i32 = i32


    @classmethod
    def join(cls, head: tuple[int, ...], head_i32: np.ndarray, end: int, tail: list[int]) -> TokenIds:
        """head[:end] followed by tail."""
        ids = cls.__new__(cls)
        ids.extend(head if end == len(head) else head[:end])
        ids.extend(tail)
        ids.i32 = np.concatenate((head_i32[:end], np.array(tail, dtype=np.int32)))
        return ids


def as_i32(ids: Sequence[int]) -> np.ndarray:
    """The ids as int32: the array they carry, or a new one. A TokenIds changed in length since it was made has lost its
    array's meaning and is an error, not a conversion."""
    if isinstance(ids, np.ndarray):
        if ids.dtype != np.int32 or ids.ndim != 1:
            raise ValueError(f"{KNOB}: expected int32 ids, got {ids.dtype} {ids.shape}")
        return ids
    if isinstance(ids, TokenIds):
        if len(ids.i32) != len(ids):
            raise RuntimeError(f"{KNOB}: {len(ids)} ids beside an array of {len(ids.i32)}")
        return ids.i32
    return np.array(ids, dtype=np.int32)


def common_len(a: np.ndarray, b: np.ndarray) -> int:
    """Length of the common prefix of two id arrays."""
    n = min(len(a), len(b))
    if n == 0:
        return 0
    differ = a[:n] != b[:n]
    at = int(differ.argmax())
    return at if differ[at] else n


def wire(request: EngineCoreRequest) -> EngineCoreRequest:
    """The request as it goes to the engine core: its ids as the array (one buffer) instead of a list of numbers."""
    if not enabled() or request.prompt_token_ids is None:
        return request
    return msgspec.structs.replace(request, prompt_token_ids=None, prompt_i32=as_i32(request.prompt_token_ids))


class TokenRow:
    """A request's tokens, prompt first, append only. A view stays valid and unchanged when the row grows or moves."""

    __slots__ = ("_buf", "_n")

    def __init__(self, prompt: np.ndarray):
        self._n = len(prompt)
        self._buf = np.empty(self._n + ROOM, dtype=np.int32)
        self._buf[: self._n] = prompt

    def __len__(self) -> int:
        return self._n

    def extend(self, ids: Sequence[int]) -> None:
        end = self._n + len(ids)
        if end > len(self._buf):
            grown = np.empty(end + max(ROOM, end // 8), dtype=np.int32)
            grown[: self._n] = self._buf[: self._n]
            self._buf = grown
        self._buf[self._n : end] = ids
        self._n = end

    def view(self, end: int | None = None) -> np.ndarray:
        end = self._n if end is None else end
        if not 0 <= end <= self._n:
            raise IndexError(f"{KNOB}: {end} of {self._n} tokens")
        view = self._buf[:end]
        view.flags.writeable = False
        return view


class _Chain(NamedTuple):
    salt: str | None
    ids: np.ndarray
    tokens: list[int]
    hashes: list[BlockHash]


class Adopted(NamedTuple):
    """What a new request takes over: its ids as a list, its row, and the hashes of its first full blocks."""

    tokens: list[int]
    row: TokenRow
    hashes: list[BlockHash]


class ChainCache:
    """Owned by the engine core's input thread; no other thread touches it."""

    def __init__(self, block_size: int, chains: int = CHAINS):
        self._block = block_size
        self._max = chains
        self._chains: OrderedDict[int, _Chain] = OrderedDict()
        self._next = 0
        logger.info("%s=1 active (engine core: %d prompts' block hashes kept)", KNOB, chains)

    @staticmethod
    def plain(request: EngineCoreRequest) -> bool:
        """Equal tokens and salt mean equal block hashes for this request."""
        return not request.mm_features and request.prompt_embeds is None and request.lora_request is None

    def adopt(self, ids: np.ndarray, salt: str | None, plain: bool) -> tuple[Adopted, int | None]:
        """The request's tokens and the hashes it may take over; the chain it continues to its end, or None."""
        best, key = 0, None
        if plain:
            for k, chain in self._chains.items():
                if chain.salt == salt and (n := common_len(ids, chain.ids)) > best:
                    best, key = n, k
        if key is None:
            return Adopted(ids.tolist(), TokenRow(ids), []), None
        chain = self._chains[key]
        tokens = chain.tokens[:best]
        tokens.extend(ids[best:].tolist())
        hashes = chain.hashes[: best // self._block]
        return Adopted(tokens, TokenRow(ids), hashes), key if best == len(chain.ids) else None

    def store(self, adopted: Adopted, salt: str | None, hashes: list[BlockHash], continues: int | None) -> None:
        """Remember a prompt with the hashes of its full blocks, in place of the chain it continues."""
        ids = adopted.row.view()
        if len(hashes) != len(ids) // self._block:
            raise RuntimeError(f"{KNOB}: {len(hashes)} block hashes for {len(ids)} tokens")
        if continues is not None:
            del self._chains[continues]
        # The request owns its list and extends it; the chain keeps the prompt alone.
        self._chains[self._next] = _Chain(salt, ids, adopted.tokens, list(hashes))
        self._next += 1
        while len(self._chains) > self._max:
            self._chains.popitem(last=False)
