# MaxMod

**Run 35B–748B Mixture-of-Experts LLMs at up to 88 tok/s (35B–55B) and 6.22 tok/s (748B) on consumer hardware.**

MaxMod is an experimental inference engine and research suite exploring **tiered VRAM · DDR4 RAM · Dual-NVMe execution** for sparse MoE models: **`Qwen3.6-35B-A3B`**, **`Qwen4-35B-A3B` (55B total w/ PLE)**, and **`DeepSeek-V4.1-Flash-1214` (748B, 215–217 GiB)**.

On a single **RTX 3060 12 GB** (`sm_86`) + Ryzen 9 3900X + 32 GB DDR4 + 2× Samsung 980 PRO 1 TB:
- **Qwen3.6-35B:** Matches `llama.cpp UD-Q4_K_XL` identically on HumanEval (**95.0%**) and GSM8K (**65.0%**) at **1.90× / 1.77× higher throughput** (**81.0 / 75.6 tok/s** vs. 42.7 tok/s), and scales down to **2.89 GiB system RAM** (**46.8 tok/s**).
- **DeepSeek-V4.1-Flash-1214 (748B):** Streams **100% losslessly** (exact all 6 active experts) at **`6.22 tok/s`** (`llama-bench tg64`, AtomicChat `IQ1_M`) and **`5.4 tok/s`** (`llama-cli` + DSpark speculative decoding, Unsloth `UD-IQ1_S`) — up **`~8.1×`** from the `0.77 tok/s` baseline. See **[`deepseek_v41/`](deepseek_v41/README.md)**.

---

## Key Results

![MaxMod Architecture Evolution](docs/figures/fig7_evolution.svg)

| Configuration | Model | VRAM (GiB) | RAM RSS (GiB) | Decode (tok/s) | Quality / Headline |
|---|---|---:|---:|---:|---|
| **MaxMod-5GB v12 `prog018`** | Qwen3.6-35B | 4.77 | — | **81.0 / 75.6** | 6V PPL **7.4784** · HE **95.0%** · GSM8K **65.0%** |
| **MaxMod-5GB v12 `prog100`** | Qwen3.6-35B | 4.77 | — | **82.9 / 78.9** | 6V PPL **7.4707** (best overall) |
| **MaxMod v14 `P1_Desktop_12G`** | Qwen3.6-35B | 4.74 | 11.32 | **88.0** warm | HE **95.0%** @ 64.6 · GSM8K **65.0%** @ 61.9 tok/s |
| **MaxMod v14 `P2_MacMini_Sim`** | Qwen3.6-35B | 4.74 | 9.32 | **56.7** warm | HE **97.5%** @ 31.0 · GSM8K **67.5%** @ 29.4 tok/s |
| **MaxMod v14 `P3_ZeroDDR4_NVMe`** | Qwen3.6-35B | 4.74 | **2.89** | **46.8** warm | **0.65 s load** · HE **95.0%** @ 46.3 tok/s |
| **`maxmod_fast.cu` (top-3, k=4)** | Qwen3.6-35B | **2.81** | — | **84.3** | Dual-NVMe streaming · 0.11 ms NVMe wait |
| **`maxmod_qwen4.cu` (top-3, k=4)** | Qwen4-55B | **3.01** | — | **60.5** | WT2 PPL **5.06** w/ PLE (vs. 16.79 w/o PLE) |
| **`deepseek_v41` + AtomicChat `IQ1_M`** | **DS-V4.1-Flash (748B)** | ~9–10 | **16.0** cache | **`6.22`** `tg64` | **8.1× vs. 0.77 baseline** · Lossless all 6 experts |
| **`deepseek_v41` + DSpark `n-max=3`** | **DS-V4.1-Flash (748B)** | ~9–10 | **10.0** cache | **`5.4`** `cli` | Lossless speculative decode · Unsloth `UD-IQ1_S` |
| `llama.cpp UD-Q4_K_XL` (baseline) | Qwen3.6-35B | — | — | 42.7 / 42.7 | 6V PPL 7.5267 · HE 95.0% · GSM8K 65.0% |

Full vector figures are in **[`docs/figures/`](docs/figures/)**.

![HumanEval & GSM8K Comparison](docs/figures/fig4_downstream_tasks.svg)

---

## Core Ideas

1. **Dual-NVMe Lookahead Ring (`kernels/nvme_ring.c`, `kernels/maxmod_fast.cu`)** — Asynchronous `O_DIRECT` ring buffers striped across two NVMe drives paired with lookahead routers predicting experts `k=3..4` layers ahead collapse exposed NVMe wait time from **14.97 ms → 0.18 ms/token**.
2. **Progressive INT5 / Plane-A (`kernels/maxmod_5gb*.cu`, `kernels/cpu_moe_avx2*.cpp`)** — Splits 5-bit weights into a 4-bit base plane (`Plane-A`) and a 1-bit refinement plane. Cold/low-weight experts execute in 4 bits while hot paths run at full 5-bit precision, cutting bandwidth with zero accuracy loss.
3. **Built-In MTP-2 Speculative Decoding** — Drafts 2 tokens ahead per step with **80–83% acceptance rate** on coding and math benchmarks, amortizing RAM/NVMe dispatch latency.
4. **Elastic Hardware Profiles (`P0`–`P3`)** — Single engine adapts seamlessly from 48 GB workstations down to 2.9 GiB RAM NVMe-only nodes.
5. **Micro-Expert Predictor (MEP) Sidecar** — Learned burst prefetcher achieves **91.9% Precision@16** (vs. 10.7% static frequency) and lifts `P3_ZeroDDR4` warm decode from **25.95 → 39.36 tok/s (+52%)**.

![6-Vertical Macro Perplexity](docs/figures/fig3_6v_macro_ppl.svg)

---

## Repository Layout

```text
maxmod/
├── maxmod_pkg/       # Python serving package (CLI, OpenAI FastAPI server, .mmpack, HUD, online ES)
├── engine/           # Cross-platform C++ core library (C API, NVMe ring, elastic router, CUDA/Metal)
├── kernels/          # CUDA & AVX2 C++/C kernels (maxmod_fast, maxmod_5gb v12/v13/v14, Qwen4, nvme_ring)
├── deepseek_v41/     # DeepSeek-V4.1-Flash-1214 (748B) standalone CUDA kernels & quant survey tools
└── docs/             # Vector SVG figures
```

---

## Quickstart

```bash
# Install Python package
pip install -e .

# Probe local GPU / RAM / NVMe hardware
maxmod probe

# Start OpenAI-compatible serving endpoint
maxmod serve --model /path/to/model.mmpack --profile P1_Desktop_12G

# Build C++ core library (optional)
cmake -B engine/build -S engine && cmake --build engine/build -j
```

*(Requires Linux + CUDA 12.x for GPU kernels, AVX2 CPU for RAM-tier MoE, and Python 3.10+. Model weights are not included.)*

---

## Documentation

- **Figures:** [`docs/figures/`](docs/figures/)
