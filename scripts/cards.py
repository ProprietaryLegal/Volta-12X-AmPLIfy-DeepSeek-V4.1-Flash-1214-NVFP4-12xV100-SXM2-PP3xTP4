#!/usr/bin/env python3
"""cards.py [auto | N,N,...]: the twelve cards in stage order, as nvidia-smi numbers them, on one line; or a refusal that says what is missing.

The build needs twelve Tesla V100 with 32 GB on three NVLink boards: the four cards of a stage add up their results over NVLink many times in every
layer. auto takes the cards in groups of four that all reach each other by NVLink. Two groups below one PCIe switch come first, so that at least
the first hand-off is direct. Inside a group the order is the bus order: another order rounds some sums differently.
"""
import itertools
import re
import subprocess
import sys

EIGHT = "https://github.com/ProprietaryLegal/Volta-8X-AmPLIfy-DeepSeek-V4.1-Flash-1214-EXL3-8xV100-SXM2-PP2xTP4"


def refuse(text: str) -> None:
    sys.exit(f"cards.py: {text}")


def smi(*arguments: str) -> str:
    try:
        return subprocess.run(["nvidia-smi", *arguments], capture_output=True, text=True, check=True).stdout
    except FileNotFoundError:
        refuse("nvidia-smi is not there: the NVIDIA driver is not installed (550 to 580, see RUNNING.md, What you need)")
    except subprocess.CalledProcessError as error:
        refuse(f"nvidia-smi failed: {(error.stdout + error.stderr).strip()[:300]}")


def links(text: str) -> dict[tuple[int, int], str]:
    """`nvidia-smi topo -m` as {(card, card): NV2, PXB, PHB ...}."""
    lines = [re.sub(r"\x1b\[[0-9;]*m", "", line).split() for line in text.splitlines()]
    top = next(line for line in lines if "GPU0" in line and line[0] != "X")
    columns = [int(name[3:]) for name in top if re.fullmatch(r"GPU\d+", name)]
    out = {}
    for line in lines:
        if line and line is not top and re.fullmatch(r"GPU\d+", line[0]):
            for other, kind in zip(columns, line[1:]):
                out[int(line[0][3:]), other] = kind
    return out


def boards(cards: list[int], how: dict[tuple[int, int], str]) -> list[tuple[int, ...]] | None:
    """Three groups of four, each joined by NVLink throughout; cards that fit nowhere are left out. None: there are no three."""
    whole = [g for g in itertools.combinations(cards, 4) if all(how[a, b].startswith("NV") for a, b in itertools.combinations(g, 2))]
    for three in itertools.combinations(whole, 3):
        if len({c for g in three for c in g}) == 12:
            return list(three)
    return None


def near(a: tuple[int, ...], b: tuple[int, ...], how: dict[tuple[int, int], str]) -> bool:
    return all(how[x, y] in ("PIX", "PXB") or how[x, y].startswith("NV") for x, y in zip(a, b))


def stages(groups: list[tuple[int, ...]], how: dict[tuple[int, int], str]) -> list[tuple[int, ...]]:
    return list(max(itertools.permutations(groups), key=lambda o: (near(o[0], o[1], how) + near(o[1], o[2], how), near(o[0], o[1], how), [-g[0] for g in o])))


def main() -> None:
    wish = sys.argv[1] if len(sys.argv) > 1 else "auto"
    names = {}
    for line in smi("--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits").splitlines():
        if line.count(", ") != 2:
            refuse(f"nvidia-smi names no card: {line}")
        index, name, memory = line.split(", ")
        names[int(index)] = (name, int(memory) if memory.isdigit() else 0)  # some display cards say [N/A]
    fit = [i for i, (name, memory) in names.items() if "V100" in name and memory > 30000]
    if len(fit) < 12:
        seen = ", ".join(f"{n} x {name} {memory} MiB" for (name, memory), n in {v: list(names.values()).count(v) for v in names.values()}.items()) or "no card"
        refuse(f"this build needs twelve Tesla V100 with 32 GB, here are {len(fit)} ({seen}). For eight: {EIGHT}")
    how = links(smi("topo", "-m"))
    if wish == "auto":
        found = boards(fit, how)
        if found is None:
            refuse("there are no three groups of four V100 that all reach each other by NVLink. `nvidia-smi topo -m` shows the connections; a card without "
                   "its links is often one that is not seated well. PCIe cards cannot run this build")
        order = [c for g in stages(found, how) for c in g]
    else:
        if not re.fullmatch(r"\d+(,\d+){11}", wish) or len(set(wish.split(","))) != 12:
            refuse(f"CARDS must be auto or twelve different card numbers with commas, it is {wish}")
        order = [int(c) for c in wish.split(",")]
        for c in order:
            if c not in fit:
                refuse(f"card {c} of CARDS is not a V100 with 32 GB of this machine")
        for s in range(3):
            for a, b in itertools.combinations(order[4 * s:4 * s + 4], 2):
                if not how[a, b].startswith("NV"):
                    refuse(f"cards {a} and {b} of stage {s + 1} have no NVLink between them (nvidia-smi says {how[a, b]})")
    print(",".join(map(str, order)))


if __name__ == "__main__":
    main()
