# DeepSeek-V4.1-Flash-1214 (748B)

Standalone, **zero-`llama.cpp`** C++/CUDA runtime (`maxmod_ds41`) that runs a **748B-parameter MoE model** (`215.6 GiB`) on a single **RTX 3060 12 GB** at **`6.06–6.10 tok/s` warm** (**`4.75 tok/s` avg** from cold start).

---

## Benchmarks

Measured on **RTX 3060 12 GB + Ryzen 9 3900X + 32 GB DDR4 + 2× Samsung 980 PRO 1 TB** (`AtomicChat IQ1_M`, **all 6 routed experts + shared expert + Engram ON**, prompt: `"Explain in two sentences why NVMe SSDs differ from DRAM."`, 78 steps = 15 prompt + 64 generated):

| Stage | Cache | Avg (`78` steps) | Warm Steady-State | Free VRAM | Hit Rate |
|---|---:|---:|---:|---:|---:|
| Serial `O_DIRECT` | `12 GiB` | `1.40 tok/s` | `2.11 tok/s` | `4.25 GiB` | `42.5%` |
| + 6-worker parallel pool + batched `down` | `16 GiB` | `2.42 tok/s` | `3.18 tok/s` | `4.00 GiB` | `68.7%` |
| **+ Coalesced `Q5_K`/`Q8_0` + fused HC + zero-`memmove`** | **`16 GiB`** | **`4.75 tok/s`** | **`6.06–6.10 tok/s`** | **`4.11 GiB`** | **`70.9%`** |

Steady-state per-token breakdown (`164 ms/tok` at `70.4%` hit):
- **Attention + HC:** `2 ms`
- **Dense backbone (`Q5_K`/`Q8_0` + shared expert + router):** `46 ms`
- **Routed MoE (`gate` + `up` + `SwiGLU` + `down`):** `112 ms` (`gt=34 ms · up=32 ms · sw=8 ms · dn=38 ms`)

**Shard & tokenizer load:** `52–87 ms` · **Backbone VRAM upload:** `3.75 s`

---

## Kernel Parity

All `sm_86` `dp4a` MoE kernels in `maxmod_ds41_gpu.cu` are verified numerically against reference dequantizers:

| Quant Format | Type ID | Parity (`rel_l2`) |
|---|---:|---:|
| `IQ1_S` | `19` | `0.000000` |
| `IQ1_M` | `29` | `0.00000007–9` |
| `IQ2_XXS` | `16` | `0.000000` |
| `IQ2_S` | `22` | `0.00000007–9` |
| `1-bit g128` *(experimental)* | `99` | `0.00000007` |

---

## Build & Run

```bash
# 1. Build standalone MoE CUDA kernel library
nvcc -O3 -arch=sm_86 -shared -Xcompiler -fPIC -diag-suppress 177 \
  maxmod_ds41_gpu.cu -o libmaxmod_ds41_gpu.so

# 2. Build standalone 40-layer engine
g++  -O3 -std=c++17 -pthread -c ../engine/src/ds41_gguf.cpp   -o ds41_gguf.o
nvcc -O3 -arch=sm_86         -c ../engine/src/ds41_ops.cu     -o ds41_ops.o
g++  -O3 -std=c++17 -pthread -c ../engine/src/ds41_engine.cpp -o ds41_engine.o
g++  -O3 -pthread ds41_gguf.o ds41_ops.o ds41_engine.o libmaxmod_ds41_gpu.so \
  -Wl,-rpath,. -L/usr/local/cuda/lib64 -lcudart -ldl -lpthread -o maxmod_ds41

# 3. Run (model_dir on nvme1, mirror_dir on nvme0)
MAXMOD_CACHE_MB=16384 ./maxmod_ds41 /path/to/ac_iq1m/IQ1_M /path/to/ac_iq1m_nvme0 64 \
  "Explain in two sentences why NVMe SSDs differ from DRAM."
```

---

## Current Limitations
- **AtomicChat `IQ1_M`** (`Q5_K`/`Q8_0`/`BF16`/`F32` backbone) runs end-to-end. **Unsloth `UD-IQ1_S`** requires adding a `Q6_K` (`type=14`) backbone kernel in `engine/src/ds41_ops.cu`.
- Uses a `128`-token sliding-window KV ring; compressed KV / `indexer` for longer contexts is not yet wired.

---

## Files
- **`engine/src/ds41_engine.cpp`** — 40-layer runtime, 6-worker `O_DIRECT` pool, exact-fit `16 GiB` cache
- **`engine/src/ds41_ops.cu`** — Coalesced `Q5_K`/`Q8_0`/`F32`/`BF16`, MLA, YaRN RoPE, fused HC Sinkhorn, Engram
- **`engine/src/ds41_gguf.cpp`** — Zero-dependency GGUF v3 multi-shard loader & dual-NVMe reader
- **`engine/include/ds41_tokenizer.h`** — Byte-level BPE tokenizer loaded from GGUF metadata
- **`deepseek_v41/maxmod_ds41_gpu.cu`** — `sm_86` `dp4a` MoE kernels (single & batched `cne1=1..8`)
- **`deepseek_v41/bench_ds41_*_survey.py`** — Sub-`1.56 bpw` & `MXFP4` quantization survey scripts
