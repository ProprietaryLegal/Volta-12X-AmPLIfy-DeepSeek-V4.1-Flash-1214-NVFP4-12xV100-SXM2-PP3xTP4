#!/usr/bin/env python3
"""experts.py CHECKPOINT OUT --schema expert_pack576.py [--workers N] [--layers 0,1]: the routed experts, as the engine's kernels read them.

NVIDIA's NVFP4 has one FP8 scale per 16 values and one FP32 scale per tensor; the kernels read MXFP4, one power of two per 32 values. fold() finds
the MXFP4 form that has exactly the same values and stops at the first block that has none. Nothing is rounded. Each expert is cut in four for the
four cards of a stage: w1 and w3 by rows, w2 by columns.

Files: OUT/L<layer>-r<card>-hot.bin with all 384 experts in order (the format also knows a cold file, for builds that keep experts in host memory;
here it is empty), and OUT/manifest.json, written last. Each file must have the sha256 in config/experts.sha256. A finished layer is not made again.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from checkpoint import E4M3, Checkpoint, pinned

LAYERS, EXPERTS, RANKS, CUT = 40, 384, 4, 576
MAGNITUDE = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)


def projection(ck: Checkpoint, name: str, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray, np.float32]:
    codes, ctype, cshape = ck.raw(name + ".weight")
    block, btype, bshape = ck.raw(name + ".weight_scale")
    whole, wtype, _ = ck.raw(name + ".weight_scale_2")
    if ctype not in ("U8", "I8") or cshape != (rows, cols // 2):
        raise ValueError(f"{name}: codes {ctype} {cshape}")
    if btype != "F8_E4M3" or bshape != (rows, cols // 16) or ((block & 127) == 127).any():
        raise ValueError(f"{name}: block scales {btype} {bshape}")
    if wtype != "F32" or whole.size != 4:
        raise ValueError(f"{name}: tensor scale {wtype}")
    scales, factor = E4M3[block].reshape(bshape), whole.view("<f4")[0]
    if (scales < 0).any() or not np.isfinite(factor) or factor <= 0:
        raise ValueError(f"{name}: a scale is negative or not finite")
    return codes.reshape(cshape), scales, factor


NIBBLES = np.arange(256) & 15, np.arange(256) >> 4  # the two codes of every byte: a sign and one of eight magnitudes
BYTE_MAX = np.maximum(*(MAGNITUDE[n & 7] for n in NIBBLES))


def fold(codes: np.ndarray, scales: np.ndarray, factor: np.float32) -> tuple[np.ndarray, np.ndarray]:
    """The same values with one power of two per 32, or an error. A block's new bytes depend on its scale and its new exponent alone, and a
    tensor has few such pairs: one table of 256 bytes for each."""
    rows, half = codes.shape
    max16 = (BYTE_MAX[codes].reshape(rows, -1, 8).max(axis=2) * scales) * factor
    max32 = max16.reshape(rows, -1, 2).max(axis=2)
    exponent = np.zeros(max32.shape, np.int32)
    used = max32 > 0
    exponent[used] = np.ceil(np.log2(max32[used].astype(np.float64) / 6)).astype(np.int32)
    if ((exponent < -127) | (exponent > 127)).any():
        raise ValueError("a scale is outside the range of the format")
    kinds, scale_kind = np.unique(scales, return_inverse=True)
    pairs, pair = np.unique(scale_kind.reshape(scales.shape) * 256 + np.repeat(exponent, 2, axis=1) + 127, return_inverse=True)
    power = (pairs % 256 - 127)[:, None]
    value = (MAGNITUDE[None, :] * kinds[pairs // 256][:, None]) * factor
    mapped = np.searchsorted(MAGNITUDE, np.ldexp(value, -power)).clip(0, 7).astype(np.uint8)
    exact = np.ldexp(MAGNITUDE[mapped], power) == value
    low, high = NIBBLES
    table = (mapped[:, low & 7] | (low & 8) | (mapped[:, high & 7] | (high & 8)) << 4).astype(np.uint8)
    at = pair.reshape(rows, -1, 1) * 256 + codes.reshape(rows, -1, 8)
    if not (exact[:, low & 7] & exact[:, high & 7]).ravel()[at].all():
        raise ValueError("a block has no exact MXFP4 form")
    return table.ravel()[at].reshape(rows, half), (exponent + 127).astype(np.uint8)


def one_layer(checkpoint: Path, out: Path, layer: int) -> tuple[int, float]:
    started, ck = time.monotonic(), Checkpoint(checkpoint)
    names = [f"L{layer:02d}-r{rank}-hot.bin" for rank in range(RANKS)]
    files = [(out / (n + ".part")).open("wb") for n in names]
    after, before = [hashlib.sha256() for _ in names], [hashlib.sha256() for _ in names]
    for expert in range(EXPERTS):
        stem = f"layers.{layer}.ffn.experts.{expert}."
        try:
            w1, w3 = (fold(*projection(ck, stem + w, 2304, 5120)) for w in ("w1", "w3"))
            w2 = fold(*projection(ck, stem + "w2", 5120, 2304))
        except ValueError as error:
            raise ValueError(f"{stem}: {error}") from error
        for rank in range(RANKS):
            a, b = rank * CUT, (rank + 1) * CUT
            head = b"".join(x[a:b].tobytes() for w in (w1, w3) for x in w)
            codes, scales = w2[0][:, a // 2:b // 2], w2[1][:, a // 32:b // 32]
            record = head + codes.tobytes() + scales.tobytes()
            files[rank].write(record)
            after[rank].update(record)
            # The manifest also names the digest of the older padded form of the same records.
            before[rank].update(head + np.pad(codes, ((0, 0), (0, 32))).tobytes() + np.pad(scales, ((0, 0), (0, 2)), constant_values=127).tobytes())
    want = pinned("experts.sha256")
    for f, name, digest in zip(files, names, after):
        f.close()
        if digest.hexdigest() != want[name]:
            raise ValueError(f"{name}: sha256 {digest.hexdigest()} is not the {want[name]} of config/experts.sha256")
        (out / (name + ".part")).rename(out / name)
    receipt = out / f".L{layer:02d}.json"
    receipt.write_text(json.dumps([[b.hexdigest(), a.hexdigest()] for b, a in zip(before, after)]))
    return layer, time.monotonic() - started


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--schema", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--layers", help="only these, and no manifest: for a trial")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    layers = [int(x) for x in a.layers.split(",")] if a.layers else list(range(LAYERS))
    todo = [n for n in layers if not (a.out / f".L{n:02d}.json").exists()]
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = [pool.submit(one_layer, a.checkpoint, a.out, n) for n in todo]
        for done, job in enumerate(as_completed(jobs), len(layers) - len(todo) + 1):
            try:
                layer, seconds = job.result()
            except (OSError, ValueError) as error:
                pool.shutdown(cancel_futures=True)
                sys.exit(f"experts.py: {error}")
            print(f"layer {layer}: {seconds:.0f} s, {done} of {len(layers)}", flush=True)
    if a.layers:
        return
    spec = importlib.util.spec_from_file_location("expert_pack576", a.schema)
    schema = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = schema
    spec.loader.exec_module(schema)
    rows, nothing = {}, hashlib.sha256().hexdigest()
    for layer in range(LAYERS):
        for rank, (before, after) in enumerate(json.loads((a.out / f".L{layer:02d}.json").read_bytes())):
            hot, cold = schema.FileKey(layer, rank, "hot"), schema.FileKey(layer, rank, "cold")
            rows[hot] = schema.PackedFile(hot, tuple(range(EXPERTS)), before, after)
            rows[cold] = schema.PackedFile(cold, (), nothing, nothing)
            (a.out / cold.name).touch()
            if (a.out / hot.name).stat().st_size != rows[hot].bytes_after:
                sys.exit(f"experts.py: {hot.name} has the wrong size; delete {a.out / f'.L{layer:02d}.json'} and start again")
    part = a.out / "manifest.json.part"
    part.write_text(json.dumps(schema.PackedPack(a.out, rows).document(), separators=(",", ":")) + "\n")
    part.rename(a.out / "manifest.json")
    print(f"experts: {len(rows)} files, equal to config/experts.sha256")


if __name__ == "__main__":
    main()
