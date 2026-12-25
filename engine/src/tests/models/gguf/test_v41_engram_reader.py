# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_ENGRAM_QUICK through its Python class, four ranks played by the test."""

import hashlib
import os
import re
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vllm.model_executor.layers.v41_engram_reader import EngramTable, QuickEngramReader

ROOT = Path(__file__).resolve().parents[3]
MAXIMUM, ROWS = 2048, 5000
CHANNEL = 8 + 4 * (MAXIMUM + 8)


@pytest.fixture(scope="module", params=[5000, 200000], ids=["rounds", "chunks"])
def library(tmp_path_factory, request) -> Path:
    path = tmp_path_factory.mktemp("lib") / "v41lk23_engram.so"
    subprocess.run(
        ["g++", f"-DV41_ENGRAM_IDLE_NS={request.param}", "-std=c++17", "-O2", "-fPIC", "-shared", "-pthread", str(ROOT / "csrc/v41lk23/engram_reader.cpp"), "-o", str(path)],
        check=True, timeout=60,
    )
    path.with_suffix(".sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest())
    return path


def test_rows_errors_and_digest(library: Path) -> None:
    random = np.random.default_rng(1223)
    table = random.integers(0, 256, (2, ROWS, 144), dtype=np.uint8)
    data = np.zeros((2, MAXIMUM, 144), dtype=np.uint8)
    words = np.zeros(2 * CHANNEL + 8, dtype=np.uint64)
    words = words[(-words.ctypes.data % 64) // 8 :][: 2 * CHANNEL]
    with tempfile.TemporaryFile(dir=ROOT) as file:  # a disk: tmpfs cannot say what is in memory
        file.write(b"x" * 416 + table.tobytes())
        file.flush()
        tables = [EngramTable(file.fileno(), 416 + c * ROWS * 144, ROWS) for c in range(2)]
        reader = QuickEngramReader(data.ctypes.data, data.nbytes, words.ctypes.data, MAXIMUM, 144, tables, 10**10, library)

        def ask(channel: int, number: int, ids: np.ndarray) -> None:
            for rank in range(4):
                request = channel * CHANNEL + 8 + rank * (MAXIMUM + 8)
                words[request + 8 : request + 8 + len(ids)] = ids
                words[request + 2] = len(ids)
                words[request] = number

        for number, count in enumerate((144, 24, 2048, 144, 1024, 1025), start=1):
            ids = random.integers(0, ROWS, (2, count))
            ids[:, -1] = ids[:, 0]
            for c in range(2):
                ask(c, number, ids[c])
            until = time.monotonic() + 5
            while min(words[0], words[CHANNEL]) < number:
                assert time.monotonic() < until, reader.error()
            for c in range(2):
                assert np.array_equal(data[c, :count], table[c, ids[c]])
                assert words[c * CHANNEL + 2] == len(np.unique(ids[c])) and words[c * CHANNEL + 5] == count
                words[[c * CHANNEL + 9 + r * (MAXIMUM + 8) for r in range(4)]] = number
        assert reader.counts() == (8, 4, 0) and reader.error() == ""
        ask(1, 7, np.array([ROWS]))
        until = time.monotonic() + 5
        while not words[1]:
            assert time.monotonic() < until
        assert "outside table" in reader.error()
        reader.stop()
        del reader

        with pytest.raises(RuntimeError, match="geometry"):
            QuickEngramReader(data.ctypes.data, 10, words.ctypes.data, MAXIMUM, 144, tables, 10**10, library)
        library.with_suffix(".sha256").write_text("0" * 64)
        with pytest.raises(RuntimeError, match="digest"):
            QuickEngramReader(data.ctypes.data, data.nbytes, words.ctypes.data, MAXIMUM, 144, tables, 10**10, library)
        assert os.fstat(file.fileno()).st_size == 416 + table.nbytes


def test_the_chunks_reader_leaves_the_core_alone(library: Path, request: pytest.FixtureRequest) -> None:
    """Two seconds with nothing to do. (The rounds' reader takes a good part of a core on a free machine; how much, the output says.)"""
    library.with_suffix(".sha256").write_text(hashlib.sha256(library.read_bytes()).hexdigest())
    data, words = np.zeros((2, MAXIMUM, 144), dtype=np.uint8), np.zeros(2 * CHANNEL + 8, dtype=np.uint64)
    words = words[(-words.ctypes.data % 64) // 8 :][: 2 * CHANNEL]
    with tempfile.TemporaryFile(dir=ROOT) as file:
        file.write(b"x" * 2 * ROWS * 144)
        file.flush()
        tables = [EngramTable(file.fileno(), c * ROWS * 144, ROWS) for c in range(2)]
        reader = QuickEngramReader(data.ctypes.data, data.nbytes, words.ctypes.data, MAXIMUM, 144, tables, 10**10, library)
        begin = time.process_time()
        time.sleep(2)
        used = (time.process_time() - begin) / 2
        reader.stop()
        del reader  # before its memory: closing it writes the stop words once more (SharedEngramOwner.close keeps the same order)
    print(f"idle reader: {used:.3f} of a core")
    if "[chunks]" in request.node.name:
        assert used < 0.06


# -- why a reader refused ------------------------------------------------------
TOKENS = 64


@pytest.fixture(params=[False, True], ids=["rounds", "chunks"])
def owner(library: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest):
    """The real owner of a reader (the first card's process) on a small table; the cards are played by the test."""
    import fcntl

    from vllm.model_executor.layers import deepseek_v41_engram_io as io

    # Linux's own numbers (linux/fcntl.h), for a Python that was built without them.
    for name, value in dict(F_ADD_SEALS=1033, F_GET_SEALS=1034, F_SEAL_SEAL=1, F_SEAL_SHRINK=2, F_SEAL_GROW=4).items():
        if not hasattr(fcntl, name):
            monkeypatch.setattr(fcntl, name, value, raising=False)
    library.with_suffix(".sha256").write_text(hashlib.sha256(library.read_bytes()).hexdigest())
    monkeypatch.setenv("VLLM_V41_ENGRAM_QUICK", "1")
    layout = lambda m: (2 * (8 + 4 * (m + 8)), 8 + 4 * (m + 8), m + 8)  # noqa: E731
    monkeypatch.setattr(io, "_native", lambda: SimpleNamespace(shared_engram_control_layout=layout))
    monkeypatch.setattr(io, "QuickEngramReader", lambda *a: QuickEngramReader(*a[:7], library))
    with tempfile.NamedTemporaryFile(dir=ROOT) as file:
        file.write(bytes(2 * ROWS * 144))
        file.flush()
        specs = [io.EngramTableSpec(file.name, c * ROWS * 144, ROWS, "mxfp4") for c in range(2)]
        owner = io.SharedEngramOwner(specs, TOKENS, for_chunks=request.param)
        yield owner, "chunks" if request.param else "rounds"
        owner.close()


@pytest.fixture
def said(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    from vllm.model_executor.layers import v41_engram_reader

    lines: list[str] = []
    monkeypatch.setattr(v41_engram_reader.logger, "error", lambda text, *a: lines.append(text % a))
    return lines


def put(owner, table: int, request: int, asked: list[np.ndarray]) -> None:
    card_words = TOKENS * 24 + 8
    for card, ids in enumerate(asked):
        at = (table * (8 + 4 * card_words) + 8 + card * card_words) * 8
        struct.pack_into(f"={ids.size}q", owner.control.buffer, at + 64, *ids.ravel().tolist())
        struct.pack_into("=q", owner.control.buffer, at + 16, ids.size)
        struct.pack_into("=q", owner.control.buffer, at, request)


def test_a_refusal_says_what_each_card_asked_for(owner, said: list[str]) -> None:
    owner, name = owner
    ids = np.random.default_rng(5).integers(1000, ROWS, (16, 24))
    other = ids[:6].copy()
    other[4:] = ids[8:10]
    put(owner, 1, 1, [ids[:6], ids[:6], other, ids[2:8]])
    until = time.monotonic() + 5
    while len(said) < 11:
        assert time.monotonic() < until, said
        time.sleep(0.01)
    time.sleep(0.6)
    owner.close()  # said once, not again at the end
    assert len(said) == 11
    assert said[0] == f"Engram reader of the {name} refused: shared Engram ranks requested different rows"
    line = {int(m[1]): text for text in said if (m := re.search(r"table 1 card (\d)", text))}
    digest = [hashlib.sha256(np.asarray(a, dtype=np.int64).tobytes()).hexdigest()[:16] for a in (ids[:6], ids[:6], other, ids[2:8])]
    for card in range(4):
        assert f"request 1, used 0, 144 rows (6 tokens), digest {digest[card]}," in line[card]
    assert line[1].endswith("as card 0") and "NOT" not in line[1]
    assert line[2].endswith("NOT as card 0: 2 of 6 tokens differ, first token 4")
    assert line[3].endswith("NOT as card 0: 6 of 6 tokens differ, first token 0; it starts 2 tokens behind card 0")
    spoken = set(re.findall(r"\d+", " ".join(re.sub(r"digest \w+", "", t) for t in said)))
    assert not spoken & {str(i) for i in ids.ravel()}, "ids are private"


def test_different_row_counts_are_said(owner, said: list[str]) -> None:
    owner, _ = owner
    ids = np.random.default_rng(6).integers(1000, ROWS, (6, 24))
    put(owner, 0, 1, [ids, ids, ids, ids[:5]])
    until = time.monotonic() + 5
    while len(said) < 11:
        assert time.monotonic() < until, said
        time.sleep(0.01)
    line = next(t for t in said if "table 0 card 3" in t)
    assert "120 rows (5 tokens)" in line and "NOT as card 0: 0 of 5 tokens differ" in line


def test_a_reader_that_served_and_was_closed_says_nothing(owner, said: list[str]) -> None:
    owner, _ = owner
    ids = np.random.default_rng(7).integers(0, ROWS, (6, 24))
    for table in range(2):
        put(owner, table, 1, [ids] * 4)
    until = time.monotonic() + 5
    while not struct.unpack_from("=q", owner.control.buffer, 0)[0]:
        assert time.monotonic() < until
    owner.close()
    assert said == []
