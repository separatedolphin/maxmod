# DeepSeek-V4.1-Flash-1214 (748B) — Standalone MaxMod Engine

Fully standalone, **zero-`llama.cpp`** C++/CUDA runtime for **DeepSeek-V4.1-Flash-1214** (`748B`, `215.6 GiB`) on a single **RTX 3060 12 GB** (`sm_86`) + **32 GB DDR4** + **2× Samsung 980 PRO NVMe SSDs**.

## Architecture (`engine/`)
- **`engine/include/maxmod_ds41.h` & `engine/src/ds41_gguf.cpp`** — Zero-dependency GGUF v3 multi-shard parser, buffered dense/Engram row reader, and 50/50 dual-NVMe `O_DIRECT` mirror reader.
- **`engine/include/ds41_tokenizer.h`** — Byte-level BPE tokenizer loaded directly from GGUF shard 1 (`129,280` tokens, `127,741` merges).
- **`engine/src/ds41_ops.cu`** — Standalone `sm_86` backbone ops: `rmsnorm`, `silu_clamp_mul`, interleaved YaRN RoPE + inverse RoPE, sliding-window MLA attention with sinks, block-diagonal `wo_a` (`o_groups=8`), Hyper-Connections (`hc=4`, Sinkhorn `20` iters), `IQ4_NL` Engram dequant + signed-sqrt gate (`ple.layers=[1, 14]`), `F32`/`BF16`/`Q8_0`/`Q5_K` matvec, and `F32 -> Q8_K` activation quantization.
- **`engine/src/ds41_engine.cpp`** — 40-layer forward pass with persistent 6-worker parallel `O_DIRECT` pool, exact-fit dual-pool RAM cache (`5,240 × 2.25 MiB + 1,528 × 3.00 MiB = 6,768` zero-copy DMA slots in `16 GiB`), and batched `down` projection.
- **`deepseek_v41/maxmod_ds41_gpu.cu`** — Single (`cne1=1`) and batched (`cne1=1..8`) `sm_86` `dp4a` MoE kernels (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_S`, experimental `1-bit g128`).

## Standalone Benchmarks (`maxmod_ds41`, Zero `llama.cpp`)

Measured on **RTX 3060 12 GB + Ryzen 9 3900X + 32 GB DDR4 + 2× Samsung 980 PRO 1 TB**, `16 GiB` exact-fit packed zero-copy DMA cache (`6,768` slots), **all 6 routed experts + shared expert + Engram ON**, prompt `"Explain in two sentences why NVMe SSDs differ from DRAM."` (`15` prompt + `64` generated = `78` steps):

| Model | Mode | Load (shards) | Backbone Upload | Free VRAM | Avg (`78` steps) | Peak Warm Step | Cache Hit |
|---|---|---:|---:|---:|---:|---:|---:|
| **AtomicChat `IQ1_M`** | Serial `O_DIRECT` (`12 GiB`, `8` tok) | `87.0 ms` | `2.76 s` | `4.25 GiB` | `1.40 tok/s` | `2.11 tok/s` (`473 ms`) | `42.5%` |
| **AtomicChat `IQ1_M`** | **Parallel 6-worker (`16 GiB`, `78` steps)** | **`52.2 ms`** | **`3.53 s`** | **`4.00 GiB`** | **`2.42 tok/s`** | **`3.18 tok/s` (`314 ms`)** | **`68.7%`** |

Per-step timing breakdown on the peak warm step (`step 77`, `314.0 ms`): **`attn = 5 ms` · `eng = 0 ms` · `moe = 291 ms` (93% of step time)**.

## MoE Kernel Parity (`maxmod_ds41_gpu.cu`)

| Format | Type ID | Parity (`rel_l2`) |
|---|---:|---:|
| `IQ1_S` | `19` | `0.000000` |
| `IQ1_M` | `29` | `0.00000007–9` |
| `IQ2_XXS` | `16` | `0.000000` |
| `IQ2_S` | `22` | `0.00000007–9` |
| `1-bit g128` (experimental) | `99` | `0.00000007` |

## Build & Run

```bash
nvcc -O3 -arch=sm_86 -shared -Xcompiler -fPIC -diag-suppress 177 \
  maxmod_ds41_gpu.cu -o libmaxmod_ds41_gpu.so
g++  -O3 -std=c++17 -pthread -c ../engine/src/ds41_gguf.cpp   -o ds41_gguf.o
nvcc -O3 -arch=sm_86         -c ../engine/src/ds41_ops.cu     -o ds41_ops.o
g++  -O3 -std=c++17 -pthread -c ../engine/src/ds41_engine.cpp -o ds41_engine.o
g++  -O3 -pthread ds41_gguf.o ds41_ops.o ds41_engine.o libmaxmod_ds41_gpu.so \
  -Wl,-rpath,. -L/usr/local/cuda/lib64 -lcudart -ldl -lpthread -o maxmod_ds41

MAXMOD_CACHE_MB=16384 ./maxmod_ds41 /path/to/ac_iq1m/IQ1_M /path/to/ac_iq1m_nvme0 64 \
  "Explain in two sentences why NVMe SSDs differ from DRAM."
```

## Notes & Known Gaps
- **AtomicChat `IQ1_M`** backbone (`Q5_K`/`Q8_0`/`BF16`/`F32`) is fully supported. **Unsloth `UD-IQ1_S`** backbone uses `Q6_K` (`type=14`), which is not yet added to `ds41_ops.cu` (pending).
- Attention currently uses the `128`-token sliding window ring buffer; compressed KV / `indexer` for contexts `> 128` tokens is not yet wired.

## Files
- `maxmod_ds41_gpu.cu` — Standalone RTX 3060 `dp4a` MoE kernels, zero-copy DMA, async 2-stage pipeline.
- `ds41_layer_map.h`, `iq1s_luts.h` — 40-layer offset map & `IQ1_S` codebook LUTs.
- `quant_ds41_1bit.c`, `bench_ds41_quant_survey.py`, `bench_ds41_mxfp4_survey.py` — Experimental compression & `MXFP4` survey tools.
