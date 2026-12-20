# MaxMod

**Run massive Mixture-of-Experts LLMs on a single consumer GPU — completely standalone, no `llama.cpp` required.**

On one **RTX 3060 (12 GB)** + **32 GB DDR4** + **2× NVMe SSDs**:

| Model | Size | Speed | RAM / VRAM |
|---|---:|---:|---|
| **Qwen3.6-35B-A3B** | 35B | **81–88 tok/s** | `4.7 GB` VRAM · `11.3 GB` RAM (or `2.9 GB` RAM @ `46.8 tok/s`) |
| **Qwen4-35B-A3B** | 55B *(w/ PLE)* | **60.5 tok/s** | `3.0 GB` VRAM |
| **DeepSeek-V4.1-Flash-1214** | **748B** | **`6.06 tok/s` warm** *(`4.75` avg cold→warm)* | `7.5 GB` VRAM · `16 GB` packed RAM cache |

---

## How It Works

Instead of squeezing an entire model into GPU memory, MaxMod splits it across three tiers:

1. **GPU (VRAM)** — Holds attention, norms, shared experts, and embeddings. Runs fast `dp4a` / coalesced CUDA kernels.
2. **RAM Cache (DDR4)** — Exact-fit packed LRU pools pinned with `cudaHostRegister` for zero-copy PCIe DMA straight to the GPU.
3. **Dual-NVMe SSDs** — Streams only the active routed experts on cache misses using 50/50 striped `O_DIRECT` reads across both drives in parallel.

---

## Results

### Qwen (35B–55B)

![MaxMod Architecture Evolution](docs/figures/fig7_evolution.svg)

| Configuration | Model | VRAM | RAM | Decode | Quality |
|---|---|---:|---:|---:|---|
| **MaxMod v14 `P1_Desktop_12G`** | Qwen3.6-35B | `4.74 GiB` | `11.32 GiB` | **88.0 tok/s** warm | HE `95.0%` · GSM8K `65.0%` |
| **MaxMod v14 `P2_MacMini_Sim`** | Qwen3.6-35B | `4.74 GiB` | `9.32 GiB` | **56.7 tok/s** warm | HE `97.5%` · GSM8K `67.5%` |
| **MaxMod v14 `P3_ZeroDDR4_NVMe`** | Qwen3.6-35B | `4.74 GiB` | **`2.89 GiB`** | **46.8 tok/s** warm | HE `95.0%` · `0.65 s` load |
| **`maxmod_qwen4.cu`** | Qwen4-55B | `3.01 GiB` | — | **60.5 tok/s** | WT2 PPL `5.06` w/ PLE |
| `llama.cpp UD-Q4_K_XL` *(baseline)* | Qwen3.6-35B | — | — | `42.7 tok/s` | HE `95.0%` · GSM8K `65.0%` |

### DeepSeek-V4.1-Flash-1214 (748B — Standalone `maxmod_ds41`)

Zero `llama.cpp`. Includes all 40 layers, Hyper-Connections, MLA sliding-window attention, Engram (`ple.layers=[1, 14]`), BPE tokenizer, shared expert, and all 6 active routed experts.

| Optimization Stage (`AtomicChat IQ1_M`) | Avg Speed | Warm Steady-State | Cache Hit |
|---|---:|---:|---:|
| Initial standalone (serial `O_DIRECT`, `12 GiB`) | `1.40 tok/s` | `2.11 tok/s` | `42.5%` |
| + 6-worker parallel `O_DIRECT` + batched `down` (`16 GiB`) | `2.42 tok/s` | `3.18 tok/s` | `68.7%` |
| **+ Coalesced `Q5_K`/`Q8_0` + fused GPU HC + zero-`memmove`** | **`4.75 tok/s`** | **`6.06–6.10 tok/s`** | **`70.9%`** |

Full details and build steps: **[`deepseek_v41/README.md`](deepseek_v41/README.md)**.

---

## Quickstart

### Qwen
```bash
pip install -e .
maxmod info
maxmod serve --model /path/to/model.mmpack --profile P1_Desktop_12G
```

### DeepSeek-V4.1-Flash-1214 (748B)
```bash
nvcc -O3 -arch=sm_86 -shared -Xcompiler -fPIC deepseek_v41/maxmod_ds41_gpu.cu -o libmaxmod_ds41_gpu.so
g++  -O3 -std=c++17 -pthread -c engine/src/ds41_gguf.cpp   -o ds41_gguf.o
nvcc -O3 -arch=sm_86         -c engine/src/ds41_ops.cu     -o ds41_ops.o
g++  -O3 -std=c++17 -pthread -c engine/src/ds41_engine.cpp -o ds41_engine.o
g++  -O3 -pthread ds41_gguf.o ds41_ops.o ds41_engine.o libmaxmod_ds41_gpu.so \
  -Wl,-rpath,. -L/usr/local/cuda/lib64 -lcudart -ldl -lpthread -o maxmod_ds41

MAXMOD_CACHE_MB=16384 ./maxmod_ds41 /path/to/model_dir /path/to/mirror_dir 64 "Hello!"
```

---

## Repository Layout

```text
maxmod/
├── maxmod_pkg/       # Python CLI, FastAPI server, .mmpack tools, HUD
├── engine/           # Standalone C++/CUDA core (Qwen + DeepSeek-V4.1-Flash)
├── kernels/          # CUDA & AVX2 kernels for Qwen3.6 / Qwen4
├── deepseek_v41/     # DeepSeek-V4.1-Flash MoE dp4a kernels & quant survey tools
└── docs/             # Figures
```

*Requires Linux, CUDA 12.x, and AVX2 CPU. Model weights are not included.*
