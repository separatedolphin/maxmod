# DeepSeek-V4.1-Flash-1214 (748B) — MaxMod Kernels & Quantization Tools

Standalone CUDA `sm_86` (`RTX 3060`) MoE expert kernels and quantization/compression tooling for **DeepSeek-V4.1-Flash-1214** (`748B`, `215–217 GiB`).

> **Note on current status:** These are the standalone **MoE expert compute kernels** (`maxmod_ds41_gpu.cu`) and quantization/analysis tools. Unlike Qwen (`maxmod_fast.cu`, `maxmod_qwen4.cu`, `maxmod_pkg`), the full standalone DeepSeek-V4.1-Flash transformer loop (MLA attention, Engram lookup, tokenizer) has not yet been ported off external runtimes.

## CUDA Kernels (`maxmod_ds41_gpu.cu`)

Single (`cne1=1`) and batched (`cne1=1..8`, for speculative verification) `sm_86` `dp4a` kernels with zero-copy `cudaHostRegister` DMA and a 2-stage async pipeline:

| Kernel / Format | Type ID | Parity (`rel_l2`) | Used By |
|---|---:|---:|---|
| `IQ1_S` | `19` | `0.000000` | Unsloth `UD-IQ1_S` (`88/120`), AtomicChat `IQ1_M` (`83/120`) |
| `IQ1_M` | `29` | `0.00000007–9` | AtomicChat `IQ1_M` (`15/120`) |
| `IQ2_XXS` | `16` | `0.000000` | Unsloth `UD-IQ1_S` (`32/120`), AtomicChat `IQ1_M` (`20/120`) |
| `IQ2_S` | `22` | `0.00000007–9` | AtomicChat `IQ1_M` (`2/120`) |
| `1-bit g128` (experimental) | `99` | `0.00000007` | `quant_ds41_1bit.c` (`9.6 tok/s`, collapsed quality) |

## Measured Benchmarks (RTX 3060 12 GB + 2× Samsung 980 PRO, All 6 Active Experts)

| Config | Model | Cache | `tg64` | `cli` Gen |
|---|---|---:|---:|---:|
| Baseline (single-NVMe `mmap`) | Unsloth `UD-IQ1_S` | — | `0.77 tok/s` | `0.8 tok/s` |
| Packed dual-pool + zero-copy DMA + async overlap | Unsloth `UD-IQ1_S` | `14–16 GiB` | `5.88 tok/s` | `~4.5 tok/s` |
| + DSpark `n-max=3` (`-ngld 0`) | Unsloth `UD-IQ1_S` | `10 GiB` | — | **`5.4 tok/s`** |
| **+ AtomicChat GSQ-RCO `IQ1_M`** | **AtomicChat `IQ1_M`** | **`16 GiB`** | **`6.22 tok/s`** | `5.1 tok/s` |

## Files
- `maxmod_ds41_gpu.cu` — Standalone RTX 3060 `dp4a` kernels (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_S`, `1-bit g128`), single & batched, zero-copy DMA, async 2-stage pipeline.
- `ds41_layer_map.h` — 40-layer `gate`/`up`/`down` offset map.
- `iq1s_luts.h` — Precomputed `IQ1_S` codebook remapping LUTs (`K=1024/512/256`).
- `quant_ds41_1bit.c` — 12-thread `1-bit sign g128` expert quantizer.
- `bench_ds41_quant_survey.py` — 18-method sub-`1.56 bpw` reconstruction & entropy survey.
- `bench_ds41_mxfp4_survey.py` — Direct-from-`MXFP4` comparison vs. Unsloth `UD-IQ1_S`.
