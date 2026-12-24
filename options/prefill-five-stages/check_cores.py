#!/usr/bin/env python3
"""check_cores.py SERVER.LOG WORKERS: every worker of a five-stage start loaded libcores.so and was told its card's own 80 cores.
Exit 0 all of them; 1 a worker is missing or was told another number."""
import re
import sys

text = open(sys.argv[1], errors="replace").read()
want = int(sys.argv[2])
workers = {int(pid): name for name, pid in re.findall(r"\((Worker_PP\d+_TP\d+) pid=(\d+)\)", text)}
said = {int(pid): (int(real), int(told)) for pid, real, told in re.findall(r"V41_CARD_CORES: process (\d+): the driver reports (\d+) cores, every library is told (\d+)", text)}
missing = sorted(name for pid, name in workers.items() if pid not in said)
other = sorted(f"{name} {said[pid]}" for pid, name in workers.items() if pid in said and said[pid] != (76, 80))
print(f"cores: {len(workers)} workers of {want}, {len(workers) - len(missing)} named their card's cores, driver / told {sorted(set(said.values()))}")
if len(workers) != want or missing or other:
    sys.exit(f"cores: FAIL, missing {missing}, other numbers {other}")
