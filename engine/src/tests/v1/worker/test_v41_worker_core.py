# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_WORKER_CORE with real threads of real processes: where they may run is asked of Linux (/proc/self/task)."""

import multiprocessing as mp
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from vllm.models.deepseek_v41 import store_io
from vllm.v1.worker import gpu_worker
from vllm.v1.worker import v41_worker_core as wc

pytestmark = pytest.mark.cpu_test

# A host with 12 cores, thread k and thread k + 12 on core k.
HOST = {cpu: f"{cpu % 12},{cpu % 12 + 12}\n" for cpu in range(24)}


@pytest.fixture
def host(tmp_path, monkeypatch):
    for cpu, siblings in HOST.items():
        folder = tmp_path / f"cpu{cpu}/topology"
        folder.mkdir(parents=True)
        (folder / "thread_siblings_list").write_text(siblings)
    monkeypatch.setattr(wc, "TOPOLOGY", tmp_path)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(24)))


def test_twelve_workers_on_the_serving_host(host):
    assert [wc.core_of(rank, 12) for rank in range(12)] == list(range(12))


def test_twenty_workers_are_refused(host):
    with pytest.raises(ValueError, match="20 workers, 12 cores"):
        wc.core_of(3, 20)


def test_a_server_kept_off_some_threads(host):
    # Core 0 keeps its second thread only, core 1 none.
    assert wc.cores(set(range(24)) - {0, 1, 13}) == [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]


def test_list_forms():
    assert wc._threads("0-1\n") == {0, 1}
    assert wc._threads("3,15\n") == {3, 15}


def _where(tid: int) -> set[int]:
    line = next(x for x in Path(f"/proc/self/task/{tid}/status").read_text().splitlines() if x.startswith("Cpus_allowed_list"))
    return wc._threads(line.split(":")[1])


def _worker(rank: int, workers: int, answers) -> None:
    go = threading.Event()
    seen: dict[str, set[int]] = {}
    early = threading.Thread(target=go.wait)
    early.start()
    pool = ThreadPoolExecutor(1, initializer=wc.anywhere)  # made before, starts its thread after, as the store's do
    wc.settle(rank, workers)
    seen["main"] = _where(threading.get_native_id())
    seen["early"] = _where(early.native_id)
    seen["pool"] = pool.submit(lambda: _where(threading.get_native_id())).result()
    bare = ThreadPoolExecutor(1)
    seen["bare"] = bare.submit(lambda: _where(threading.get_native_id())).result()
    go.set()
    try:
        wc.settle(rank, workers)
    except RuntimeError as error:
        seen["again"] = str(error)
    answers.put((rank, seen))


def test_real_threads():
    free = os.sched_getaffinity(0)
    places = wc.cores(free)
    count = min(4, len(places))
    context = mp.get_context("spawn")
    answers = context.Queue()
    workers = [context.Process(target=_worker, args=(rank, count, answers)) for rank in range(count)]
    for worker in workers:
        worker.start()
    seen = dict(answers.get(timeout=120) for _ in workers)
    for worker in workers:
        worker.join()
        assert worker.exitcode == 0
    for rank in range(count):
        assert seen[rank]["main"] == {places[rank]}
        assert seen[rank]["early"] == free
        assert seen[rank]["pool"] == free
        assert seen[rank]["bare"] == {places[rank]}  # the trap the initializer is for
        assert "has its core already" in seen[rank]["again"]
    assert os.sched_getaffinity(0) == free


def test_switched_off_a_pool_thread_is_left_alone(monkeypatch):
    monkeypatch.setattr(os, "sched_setaffinity", lambda *_: pytest.fail("moved a thread"))
    assert ThreadPoolExecutor(1, initializer=wc.anywhere).submit(lambda: 7).result() == 7


def test_every_late_pool_of_the_store_has_the_initializer():
    text = Path(store_io.__file__).read_text()
    assert text.count("ThreadPoolExecutor(\n") == text.count("initializer=v41_worker_core.anywhere") == 2


@pytest.mark.parametrize("on", [False, True])
def test_the_worker_asks_first_and_settles_last(on, monkeypatch):
    """The worker's own two methods, up to the call and from the call on."""
    calls = []
    monkeypatch.setattr(gpu_worker.envs, "VLLM_V41_WORKER_CORE", on, raising=False)
    monkeypatch.setattr(wc, "core_of", lambda rank, workers: calls.append(("ask", rank, workers)))
    monkeypatch.setattr(wc, "settle", lambda rank, workers: calls.append(("settle", rank, workers)))

    class Stop(Exception):
        pass

    class Worker:
        rank = 5

        class parallel_config:
            world_size = 12

        @property
        def _v41_lean_enabled(self):
            raise Stop

    with pytest.raises(Stop):
        gpu_worker.Worker.init_device.__wrapped__(Worker()) if hasattr(
            gpu_worker.Worker.init_device, "__wrapped__"
        ) else gpu_worker.Worker.init_device(Worker())
    assert calls == ([("ask", 5, 12)] if on else [])
