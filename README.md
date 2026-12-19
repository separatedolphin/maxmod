# MaxMod

**Run 35B–55B Mixture-of-Experts LLMs at 60–88 tok/s inside 2.8–4.8 GB of VRAM on consumer hardware.**

MaxMod is an experimental inference engine and research suite exploring **tiered VRAM · DDR4 RAM · Dual-NVMe execution** for sparse MoE models (`Qwen3.6-35B-A3B` and `Qwen4-35B-A3B` / 55B total with 20.5B Per-Layer Embeddings).

On a single **RTX 3060 12 GB** (`sm_86`) + Ryzen 9 3900X + 32 GB DDR4 + 2× Samsung 980 PRO 1 TB:
- **Matches `llama.cpp UD-Q4_K_XL` identically** on HumanEval (**95.0%**) and GSM8K (**65.0%**) at **1.90× / 1.77× higher throughput** (**81.0 / 75.6 tok/s** vs. 42.7 tok/s).
- **Beats every tested baseline** on 6-vertical Macro Perplexity (**7.4707** vs. 7.5267 `llama.cpp UD-Q4_K_XL`, 7.5407 `Strata`, 7.7023 `SGLang NVFP4`, 7.9128 `llama.cpp UD-IQ2_M`).
- **Scales all the way down to 2.89 GiB system RAM** (`P3_ZeroDDR4_NVMe`: **0.65 s load**, **95.0% HumanEval @ 46.3 tok/s**).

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
