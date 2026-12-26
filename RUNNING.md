# Running it

Everything the server needs is in this repository or is fetched by its scripts from a public address, with a fixed version and a checksum. Work in
a folder of the clone; nothing is installed outside it except the Ubuntu packages of step 1.

```sh
sudo apt-get update && sudo apt-get install -y git
git clone https://github.com/ProprietaryLegal/Volta-12X-AmPLIfy-DeepSeek-V4.1-Flash-1214-NVFP4-12xV100-SXM2-PP3xTP4 volta-12x
cd volta-12x
sudo apt-get install -y $(cat config/apt-packages.txt)
cp config/settings.env.example config/settings.env     # folders, port, cards: change what you need
scripts/install.sh                                     # every step below, one after the other, to an answering server
```

Run `scripts/model.sh` to download just the converted model. If the download stops, run the same command again to resume.
For a full installation from the original checkpoint, run `scripts/install.sh --convert` in a fresh model folder.
The installer runs the machine check again after the build. The individual steps are listed below.

| Step | What it does | Needs |
|---|---|---|
| `scripts/check.sh` | says what this machine has and what is missing: programs, driver, cards and their NVLink boards, memory and drive space. Use `--convert` to include the checkpoint | |
| `scripts/toolchain.sh` | NVIDIA's compiler, CUDA 12.8, 12.6 and 12.4, from NVIDIA's archives into the build folder. No root | 1.9 GB download |
| `scripts/build.sh` | the Python environment (every package by hash), the engine from [`engine/src`](engine/src), the 36 kernel libraries from [`kernels/`](kernels) | 6 GB download, 4 GB of memory for each of `JOBS` compilers, no card |
| `scripts/model.sh` | the converted model from [our page on Hugging Face](https://huggingface.co/ProprietaryLegal/Volta-12X-AmPLIfy-DeepSeek-V4.1-Flash-1214-NVFP4-12xV100-SXM2-PP3xTP4), every file checked against the sha256 of the file this build serves | 415 GB download |
| `scripts/weights.sh`, only with `install.sh --convert` | the checkpoint, [LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4) at `cfb4d6fa`, every file checked | 429 GB download |
| `scripts/convert.sh`, only with `install.sh --convert` | builds the model from the checkpoint and checks the expert packs, dense weights and Engram tables | 415 GB, no card |
| `scripts/start.sh` | starts the server and waits until it answers; if it was started before, only waits. Ctrl-C while it loads ends it | twelve free cards |
| `scripts/smoke.sh` | six questions with known answers | |
| `scripts/stop.sh` | ends the server and waits until its processes are gone | |

Each script stops with one plain line if something it needs is missing.

## What you need

- **Twelve Tesla V100-SXM2 with 32 GB** on three NVLink boards of four. PCIe cards, 16 GB cards and boards with missing links do not work; the check says
  which. Cooling that holds every card under load.
- **Linux on x86_64.** The build was tried on Ubuntu 24.04.
- **An NVIDIA driver from 550 to 580**, with its proprietary kernel modules (Ubuntu: `nvidia-driver-580`); the open ones (`nvidia-driver-580-open`) do
  not know the V100. 580 is the last series that supports it; the build runs on 580.159.03. No CUDA has to be installed.
- **Twelve processor cores**, hyper-threads not counted: each card's worker keeps one for itself (`VLLM_V41_WORKER_CORE=1` in `config/engine.env`; with `0` the server starts
  with fewer).
- **152 GiB of memory**: about 64 for the server and 88 for saved conversations, which can be made smaller (below). Measured: 34 GiB after the start, 40 after a hundred requests. Our machine has 1 TB, and what the server does
  not use holds the Engram file in the page cache; how much slower it is with little memory was not measured.
- **Drive space**: 30 GB for the build, 415 GB for the model, up to 430 GB for saved conversations. The installer checks for 418 GB for the model and, with `--convert`, another 432 GB for the 429 GB checkpoint.
  The model belongs on NVMe: the server reads its Engram table from there while it answers.

## Settings

[`config/settings.env`](config/settings.env.example) holds what differs from machine to machine: folders, address, port, the cards, the memory limit of a card, the
number of compilers. The two other files are the build itself and normally stay as they are:

- [`config/serve.yaml.in`](config/serve.yaml.in): three stages of four cards, eight requests at once, 524,288 tokens of context each, DSpark with five guesses, thinking
  on unless a request says `"chat_template_kwargs": {"thinking": false}`.
- [`config/engine.env`](config/engine.env): the engine's switches. What each does is in the [kit's page](kit/PP3KIT23-over-cut/README.md). The limits for saved
  conversations are at its top, in bytes.

The server listens on `127.0.0.1:8000` and has no password. If you open it to a network, put something in front that asks for one.

## The cards

`scripts/cards.py` finds the three boards by their NVLink connections and prints the twelve cards in stage order; `CARDS=` in the settings overrides it. The
four cards of a stage add up their results over NVLink many times in every layer. The first of them must be the first card the server sees, and their order is part of the
arithmetic, because large sums are added in half precision; the script keeps the bus order.

Between the boards data goes over PCIe. Two things there can go wrong, and `scripts/check.sh` tries them once the engine is built:

- **Access control on PCIe bridges (ACS redirect) or an IOMMU** can make a direct copy between two cards hang. Switch them off in the BIOS or start Linux with `iommu=off`.
- **Direct copies between cards behind two different PCIe root ports** arrived damaged on our machine, about 1 % of the words, without any error. So
  `NCCL_P2P_LEVEL=PXB` in `config/engine.env` allows direct copies only below one switch and sends the rest through host memory. `NVL` is the careful setting: only NVLink is direct, and the server gave the same seven answers with it.

Power and clocks are yours to set. The published speeds were measured at 185 W a card, with the memory clock at 1,053 MHz on eight cards and at the stock 877.5 MHz on four.

## The conversion

`scripts/convert.sh` makes four things from the checkpoint. No value of the experts and of the Engram table is rounded:

| File | From | How |
|---|---|---|
| `experts/` | the NVFP4 experts, repacked as MXFP4 | [`convert/experts.py`](convert/experts.py): the same values with one power of two per 32 instead of an FP8 scale per 16; it stops at the first block that has no exact form |
| `engram.bin` | the two Engram tables | [`convert/engram.py`](convert/engram.py): codes and scales side by side in rows of 144 bytes |
| `dense.gguf` | every other weight | [`convert/dense.py`](convert/dense.py): Q8_0 and Q5_K by ggml's own quantizer, the rest exact |
| `drafter/` | the DSpark drafter | [`convert/drafter.py`](convert/drafter.py): its shards as they are, with a configuration of their own |

The names and shapes in `dense.gguf` and four small integer tables come from a published GGUF of the model's sister release; the script reads 6 MB of it by byte range, no weight.
The server can rank experts by use, for builds that keep some of them in host memory. Here all 15,360 are on the cards, so the script writes a file in which every count is one.

## If something goes wrong

- `build/logs/` holds the log of each build step, `build/run/server.log` the server's.
- A start that ends with "out of memory" on a card: something else uses that card, or `CARD_LIMIT_MIB` is higher than your driver leaves free.
- A build that was stopped goes on where it was. After a `git pull`: `scripts/stop.sh`, then `scripts/install.sh`; it builds what changed.
  To start over, delete `build/venv` for the Python packages, `build/engine` and `build/wheel` for the engine, `build/kernels` for the kernel libraries, and run `scripts/build.sh`.
- "Hi" or "Hello" without a system prompt gets a broken answer about two times in three: that is the model, not your installation ([README, Limits](README.md#limits)). Test with a real question, or
  run `scripts/smoke.sh`.
- Saved conversations belong to one set of switches. After a change in `config/engine.env` give the server another `STORE_DIR` or empty the old one.

How the build of November was run, and how we tested a change before it served: [docs/running-1017.md](docs/running-1017.md).
