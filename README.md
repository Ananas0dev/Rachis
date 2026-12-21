# RACHIS: Routing-Aware Coarse Hierarchical Intelligent Spine

> **Etymology:** Named after the Greek *rhákhis* ("spine / backbone"), the central core of an *Ananas* (pineapple) around which modular fruitlets assemble — mirroring a **pinned Reasoning Spine** in GPU VRAM surrounded by **swappable Fragments** in RAM and NVMe SSD.

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

---

## How RACHIS v0.4 Works (In 10 Seconds)

- **Normal big MoEs (100B–671B)** ping random experts scattered across SSD on **every single word** → lags at **`0.2–0.8 tok/s`** on consumer PCs.
- **RACHIS v0.4** keeps the **Spine** (`Attention + Shared Expert`) pinned in GPU VRAM, stays inside **1 active Fragment** for a whole 32-token chapter, silently **prefetches the next fragment 32 tokens early**, scales to **`K=2`** only on topic pivots, and bridges rare swaps with **exact speculative verification** (`100%` identical answers).

> **Interactive Visual Guide (Zero Install):** Open [docs/rachis_3d_architecture.html](docs/rachis_3d_architecture.html) in any browser — 100% offline live animated pipeline (`Token-MoE` vs. `RACHIS v0.4`), **Trigger Topic Pivot** button, real RTX 4070 Super benchmark, and interactive 6-PC hardware selector.

```mermaid
flowchart LR
    subgraph L3["L3: NVMe SSD (75%+ Sleeping)"]
        F1["F1: Science"]
        F2["F2: English"]
        F3["F3: Math"]
    end

    subgraph L2["L2: System RAM (Async DMA Ring)"]
        LA["1-Chunk Lookahead Prefetch\n(72.9% Top-1 · 89.3% Top-2)"]
        ENT["Calibrated Entropy Adaptive-K\n(25.7% single vs 38.0% pivot)"]
    end

    subgraph L1["L1: GPU VRAM (Fast Compute)"]
        SPINE["Pinned RACHIS SPINE\n(Attn + Shared Expert + Spec Draft)"]
        F0["Active Fragment: F0 Python\n(Q4 +0.21% PPL · 111.7× fewer swaps)"]
        SPINE <-->|"Chunk-32 Causal Gate"| F0
    end

    F1 -.->|"Prefetched 32 tok early"| LA
    LA -.->|"Async PCIe DMA (24.54 GB/s)"| F0
    ENT -->|"K=2 boost on pivot"| F0
```

---

## Real PC Hardware Proof (`16.0 GiB` Uncached NVMe → `RTX 4070 SUPER`)

Measured directly on this consumer PC (`G:` NVMe SSD with Windows cache bypassed via `FILE_FLAG_NO_BUFFERING`, streaming a **`16.0 GiB`** file into **`2.19 GB` peak VRAM** on an `NVIDIA GeForce RTX 4070 SUPER 12.88 GB` — temp file auto-deleted):

| Mode ([bench_real_nvme_vram_pager.py](scripts/bench_real_nvme_vram_pager.py)) | Real Measured Speed | Speedup vs. `Token-MoE` |
| :--- | :--- | :--- |
| **`Token-MoE`** (`128 MiB/tok` scattered uncached NVMe, `32` tok) | **`23.26 tok/s`** | `1.00×` |
| **`RACHIS K=1`** (`1.0 GiB` contiguous sync swap, `96` tok) | **`251.22 tok/s`** | **`10.80×`** |
| **`RACHIS v0.4`** (`1.0 GiB` async 1-chunk-ahead prefetch, `96` tok) | **`260.49 tok/s`** | **`11.20×`** |

*Raw measured hardware ceilings: NVMe seq read **`2.43 GB/s`**, NVMe seq write **`4.80 GB/s`**, PCIe Gen4 H2D pinned DMA **`24.54 GB/s`**. Source: [results/rachis_real_pc_nvme_vram_bench.json](results/rachis_real_pc_nvme_vram_bench.json). (Honest note: the lightweight GPU proxy matmul ran in ~16 ms/chunk, overlapping `15.2 ms [4.5%]` of the `334.8 ms` cold swap; heavier real LLM chunks hide a larger share.)*

---

## 6-Environment `549B` Hardware Matrix (`v0.4.0` Physics Projection)

Built from our A100-40GB verified **`111.65×` swap reduction**, **`72.87%` Top-1 / `89.31%` Top-2 lookahead prefetch**, and **`100.0%` bit-exact speculative verification**:

| PC Environment | Stock `Token-MoE Q4` | `RACHIS Q4 + Spec` (`+0.21%` PPL) | `RACHIS 1.58-bit` (`3.39 GB`/frag) |
| :--- | :--- | :--- | :--- |
| **`Laptop_4GB`** (`1.58-bit` in RAM) | `0.19 tok/s` | `2.20 tok/s` | **`11.64 tok/s`** |
| **`Budget_6GB`** (VRAM resident) | `0.26 tok/s` | `2.67 tok/s` | **`61.95 tok/s`** |
| **`Mainstream_8GB`** (VRAM resident) | `0.37 tok/s` | `3.36 tok/s` | **`69.39 tok/s`** |
| **`Gaming_12GB`** (VRAM resident) | `0.37 tok/s` | `3.36 tok/s` | **`96.76 tok/s`** |
| **`Workstation_24GB`** (VRAM resident) | `0.80 tok/s` | `39.07 tok/s` | **`193.52 tok/s`** |
| **`Unified_64GB`** (VRAM resident) | `0.40 tok/s` | `16.71 tok/s` | **`86.38 tok/s`** |

*(Honest scope: `549B` numbers are physics projections pending native C++/CUDA NVMe pager and `1.58-bit` QAT training; post-training `1.58-bit` without QAT currently adds `+7.8%` PPL.)*

---

## Key Empirical Findings (Complete Research Arc)

1. **Post-hoc slicing/capping breaks multi-step coding & math (`EXP-017`, `EXP-018`, `EXP-021`):**
   - Frozen-expert LoRA (`EXP-018`, `Qwen1.5-MoE`): `ARC 70.0%`, **but** `HumanEval 44% → 4%`, `MATH-500 24% → 0%`.
   - Unfreezing all `6,144` experts (`EXP-021`, `Qwen3-30B-A3B`, `7.56 h` A100): recovered `HumanEval 35%` & `MATH-500 15%`, yet still trailed stock (`55% / 35%`).
2. **From-scratch Fragment-Native pretraining solves it (`EXP-019`, `EXP-020`):**
   - Unlabeled 4-domain self-organization (`Python → F0`, `Science → F1`, `English → F2`, `Math → F3`), beating `Token-MoE` on Python AST (`46.67%` vs `43.33%`, `EXP-020`) with `25.8×–30.8×` fewer SSD faults.
3. **End-to-End Lossless Speculative Swap-Hiding (`rachis_swap_speculation_results.json`):**
   - **`100.0%` bit-exact match (`16/16` prompts)**, **`120.48×` fewer swaps** (`134.56 → 1.12`), **`4.65` exact tokens covered/swap** (`49.18%` acc with 4-layer `15.49M` draft), **`-8.8%` faster A100 wall time**.
4. **RACHIS v0.4 Full Upgrades (`rachis_v04_full_results.json`, `3,500` steps A100-40GB):**
   - **Lookahead Prefetch:** **`72.87%` Top-1 / `89.31%` Top-2** (`10,752` held-out chunks).
   - **Calibrated Entropy `Adaptive-K` (`0.7476`):** **`25.68%`** `K=2` on pure single-domain vs **`38.03%`** on pivots (**`+12.35` pts**), beating `K=1` on every split (`65.05` vs `65.41`; `+5.8%` vs `Token-MoE` `61.47`).
   - **Fragment Quantization (`FP` Spine):** `Q4` = **`65.55` (`+0.21%` PPL)**; post-training `1.58-bit` ternary = `70.50` (`+7.8%`).
   - **Draft Comparison:** 1-layer `3.15M` Spine EAGLE head (`25.31%` acc) trailed `v0.3.0`'s 4-layer `15.49M` draft (`49.18%` acc).
5. **Real PC `16.0 GiB` Uncached NVMe-to-VRAM Benchmark (`rachis_real_pc_nvme_vram_bench.json`):**
   - **`23.26 tok/s`** (`Token-MoE`) → **`251.22 tok/s`** (`RACHIS K=1`) → **`260.49 tok/s`** (`RACHIS v0.4` async prefetch, **`11.20×`** faster) on `RTX 4070 SUPER` (`2.19 GB` peak VRAM).

---

## Repository Map

| Folder / File | Purpose |
| :--- | :--- |
| [docs/rachis_3d_architecture.html](docs/rachis_3d_architecture.html) | Interactive offline visual guide + live pipeline simulator (`v0.4`) |
| [scripts/bench_real_nvme_vram_pager.py](scripts/bench_real_nvme_vram_pager.py) | Real `16.0 GiB` uncached NVMe-to-VRAM Windows benchmark |
| [src/rachis/v04_swap_engine.py](src/rachis/v04_swap_engine.py) | Hardware-general PyTorch engine (auto-detects A100/L4/T4/RTX/MPS/CPU) |
| [notebooks/rachis_v04_colab_full_improvements.ipynb](notebooks/rachis_v04_colab_full_improvements.ipynb) | Self-contained `v0.4.0` Colab notebook |
| [docs/04_experiment_roadmap.md](docs/04_experiment_roadmap.md) | Complete lab log (`EXP-001` through `v0.4`) |
| [docs/05_paper_draft.md](docs/05_paper_draft.md) | Full research manuscript draft |
| [results/](results/) | Verified JSON artifacts (`exp_001`–`exp_022`, `rachis_swap_speculation_results.json`, `rachis_v04_full_results.json`, `rachis_real_pc_nvme_vram_bench.json`) |

---

## Citation

If you use **RACHIS** in your research, please cite it using [CITATION.cff](CITATION.cff) or [CITATION.bib](CITATION.bib).
