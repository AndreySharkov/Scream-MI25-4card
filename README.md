<div align="center">

# 😱 Scream MI25

**Qwen4-35B-A3B on two AMD Radeon Instinct MI25s (2017, Vega 10). Loud fans, fast tokens.**

[![Qwen4-35B on two 2017 MI25s: 94 tok/s writing, 1,111 tok/s reading, 192k context](docs/gfx900-mi25-benchmark.png)](docs/GFX900-MI25.md)

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![GPU: 2× Radeon Instinct MI25](https://img.shields.io/badge/GPU-2%C3%97%20Radeon%20Instinct%20MI25%2016%20GB-ed1c24?logo=amd&logoColor=white)
![ROCm · HIP · gfx900](https://img.shields.io/badge/ROCm-HIP%20%C2%B7%20gfx900-ed1c24)
![Context 192k](https://img.shields.io/badge/context-196%2C608%20tokens-orange)
![API: OpenAI-compatible](https://img.shields.io/badge/API-OpenAI--compatible-412991)

[**Full guide**](docs/GFX900-MI25.md) · [Results](#-results) · [Quick start](#-quick-start) · [What you need](#-what-you-need) · [How it works](#-how-it-works) · [Credits](#-credits)

</div>

This is a fork of [Scream-P100](https://github.com/Megla123/Scream-P100), a fast two-GPU engine for big mixture-of-experts
models that was written for NVIDIA Tesla P100s. This fork runs **one model, Qwen4-35B-A3B, on one setup: two AMD Radeon
Instinct MI25 16 GB cards**. The CUDA engine compiles for the MI25's gfx900 GPU with ROCm's HIP; every expert stays in
the cards' 32 GB of VRAM, and the server speaks the OpenAI API.

It is only built and tested for two MI25s (gfx900). For Tesla P100s and the other models, use
[upstream](https://github.com/Megla123/Scream-P100); its README is kept here as [docs/README-P100.md](docs/README-P100.md).

## 🧩 Four cards (this branch)

This branch adds a **four-card** split (`-DFNX_NCARD=4`): the same model spread across 4× MI25, every weight stored
once instead of twice. Measured on this box: 4× gfx900 (MI25 16 GB), AMD Ryzen Threadripper 1920X, 32 GB RAM, two
PSUs (one for the four cards, one for the board and CPU), ROCm 7.2.4, Qwen4-35B-A3B UD-Q4_K_XL, 196,608-token context:

- **92.6 tok/s** writing fresh prompts, **1,323 tok/s** reading a 38.8K-token prompt, **88.1 tok/s** writing after it
- **6,996 MiB VRAM free per card**, load in 23.3 s, MTP draft (K=4)
- outputs checked: 23×17=391, Tokyo, Rayleigh scattering, a 718-token explanation — correct (no full quality suite run)

Why it needed code: a 4-way split cuts the 512-wide FF down-expert matrices into 128 columns per card, which does
not fall on a Q5_K super-block (256 values), so layers 0-15's down experts fail to load:

```
card 2: blk.0.ffn_down_exps.weight: columns [256, 384) do not fall on its 256-value blocks
```

The fix repacks each Q5_K block into two 128-value half blocks (`T_Q5_KH`, type 47: `qs 64 | qh 16 | sc 4 |
mn 4 | d 2 | dmin 2`, 92 B each — the same values, no re-quantisation, 184 B per 256 values instead of 272 as Q8_0)
and reads them in the P100 expert kernels and the CPU reference decoder. The prompt ring also needed `peer_in[d]`
relinked for every card (it fixed `prefill: ring error 2049`).

Build: `MODEL=q35 STRATA=/path/to/strata-v0.2.9 bash hip-gfx900/build-gfx900-4card.sh` →
`build-gfx900-q35-4card/strata-split-4` (`-DFNX_NCARD=4 -DFNX_RING_OWNX=0 -DFNX_PF_JOB=96`). Started from
sinonsenpai's `gfx900-mi25` branch, commit `4dcd363`.

## 📊 Results

Upstream's two-card numbers (sinonsenpai's PC: two MI25s, i7-6700K, 32 GB RAM, 175 W and 150 W caps; the second
card runs at 165 W since 10 Dec, +1-3 %, ROCm 7.2.4, Unsloth's UD-Q4_K_XL, 196,608-token context):

| | Scream MI25 | llama.cpp, same PC's CPU |
|---|---:|---:|
| Writing (fresh) | **93.8 tok/s** | 7.1 |
| Code and doc edits | **224 / 246 tok/s** | |
| Reading a 38.8K-token prompt | **1,111 tok/s** | 20 |
| Reading a 190K-token prompt | **996 tok/s** | |
| Writing after a 38.8K read | **89.4 tok/s** | |

Quality: 17/18 on an 18-prompt suite (the miss is a right answer in a longer sentence) and 13/15 on a long-recall test
up to 190K tokens (two of the three 190K cases right; the miss names the neighbouring item). Details, and every setting measured on the way: [docs/GFX900-MI25.md](docs/GFX900-MI25.md).

## 🚀 Quick start

You need a ROCm that still supports gfx900 (see [What you need](#-what-you-need)); `rocminfo` must list two `gfx900` agents.

```bash
source /path/to/your/rocm-gfx900/env.sh            # sets ROCM_PATH, PATH, LD_LIBRARY_PATH

git clone https://github.com/sinonsenpai/Scream-MI25.git Scream-MI25
cd Scream-MI25
git clone --depth 1 --branch v0.2.9 https://github.com/Niko1221/Strata.git strata-v0.2.9
export STRATA="$PWD/strata-v0.2.9"
MODEL=q35 bash hip-gfx900/build-gfx900.sh           # ~20 min; fetches llama.cpp's GGUF tools

SCREAM_GFX900=1 bash setup.sh ~/qwen4-data --model qwen4_35b --no-pictures --strata "$STRATA"   # downloads ~22 GB
ulimit -c 0
bash run.sh ~/qwen4-data --strata "$STRATA" --port 8080
```

Then point any OpenAI-compatible client at `http://127.0.0.1:8080/v1`. Text only.

## 🧰 What you need

- **Two Radeon Instinct MI25 16 GB** (gfx900). Other Vega 10 cards with 16 GB may work but are untested. No
  peer-to-peer support is needed: the cards exchange through pinned host memory.
- **A ROCm that still runs gfx900.** Current rocBLAS dropped it. What works here: ROCm 7.2.4's runtime, compiler and
  hipBLAS, plus the gfx900 rocBLAS kernel files from ROCm 6.3.4, unpacked into a folder and selected with an `env.sh`.
  The [Scream-GFX900 Docker image](https://github.com/bicktwister/Scream-GFX900#quick-start-docker) is another route.
- **About 16 GB of host RAM** (14 GiB peak while loading, about 2 GiB while serving) and 22 GB of disk for the model.
- **Real cooling.** MI25s are passive server cards. One card here fell off the PCIe bus from heat until it got its own
  fan and a 175 W cap. Example boot-time cooling script: [hip-gfx900/cooling/](hip-gfx900/cooling/).
- **PCIe:** a CPU x16 slot per card is best. With one card on a chipset x4 slot (as here) the cross-card sums limit
  prompt reading; x8/x8 would read about 7 % faster.

## 🔧 How it works

The engine is Scream-P100's `strata-split-2`, which splits every layer of the model across the two cards. For the MI25:

- the CUDA sources build with HIP for gfx900 (wave64), through a small header shim in [hip-gfx900/](hip-gfx900/);
- the two cards add their partial results through page-locked host memory, and each keeps its own half of every sum on
  the card (a third less PCIe traffic);
- the hyper-connection kernel runs in 64 blocks, one per MI25 compute unit;
- prompts are read in 4096-token chunks with f16 matrix products, which the MI25 runs up to twice as fast as f32;
- the context is 196,608 tokens with int8 K/V; writing uses Qwen's MTP draft layer plus n-gram lookup drafts.

The [full guide](docs/GFX900-MI25.md) lists each setting, what it gained, and what was tried and dropped.

## 🙏 Credits

- **[Scream-P100](https://github.com/Megla123/Scream-P100)** by Megla123: the engine this fork is built on.
- **[Strata](https://github.com/Niko1221/Strata)** by Niko1221 and contributors, with its HIP compatibility headers, and
  **[sFNX](https://github.com/johnfink8/sfnx)** by John Fink, the engine Strata ported.
- **[Scream-GFX900](https://github.com/bicktwister/Scream-GFX900)**: the first Vega port, whose fixes this one carries over.
- **[TK-P100](https://github.com/JahadTK/TK-P100)** (branch `qwen4-2x`): Qwen4 decode switches merged here.
- **Qwen** for Qwen4-35B-A3B, **Unsloth** for the GGUF, and **ggml / llama.cpp** for the block formats.

MIT licensed: see [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).
