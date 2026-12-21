# RACHIS: Routing-Aware Coarse Hierarchical Intelligent Spine

> **Etymology:** Named after the Greek *rhákhis* ("spine / backbone"), the central fibrous core of an *Ananas* (pineapple) around which modular fruitlets assemble — mirroring a **pinned Reasoning Spine** in GPU VRAM surrounded by **swappable Fragments** in RAM and NVMe SSD.

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

---

## Why RACHIS Exists (The Problem in 10 Seconds)

- **Big MoE models (100B–671B)** are smart, **but** every single word pings random experts scattered across SSD $\rightarrow$ **`0.2–1.3 tok/s`** lag on consumer PCs.
- **Small dense models (1B–4B)** fit in 4 GB VRAM and run fast, **but** lack broad knowledge.
- **RACHIS** keeps the **Spine** (`Attention + Shared Expert`) pinned in GPU VRAM, and organizes all routed experts into coarse **Fragments (`F0, F1, F2, F3...`)** swapped only at **32-token chapter boundaries**.

---

## How RACHIS Works (Interactive 3D + Visual Diagram)

> **Interactive 3D Model:** Open [docs/rachis_3d_architecture.html](docs/rachis_3d_architecture.html) in any browser (works 100% offline — drag to rotate 3D, scroll to zoom, toggle **RACHIS Fragment** vs. **Standard Token-MoE**). *(GitHub READMEs block interactive `<script>` tags, so the diagram below summarizes the live 3D layout.)*

```mermaid
flowchart LR
    subgraph L3["L3: NVMe SSD (Cold Storage — 50–75% Sleeping)"]
        F1["F1: Science (44.4%)"]
        F3["F3: Math (36.4%)"]
    end

    subgraph L2["L2: System RAM (Warm Cache)"]
        F2["F2: English (29.2%)"]
    end

    subgraph L1["L1: GPU VRAM (Fast Compute — Zero SSD Reads)"]
        SPINE["Pinned RACHIS SPINE\n(Attention + Shared Expert)"]
        F0["Mounted Fragment: F0 Python (35.4%)\n(4 Experts -> Inner Top-2)"]
        SPINE <-->|"Chunk-32 Causal Gate"| F0
    end

    F2 -.->|"Fast PCIe Swap on Topic Pivot"| F0
    F1 -.->|"Async Prefetch"| F2
```

**Why `F0 / F1 / F2 / F3` don't need manual categories (`EXP-020`):**
Zero category labels are ever fed to the model. From Step 0 of training, the 4 Fragments self-organize in hidden space (`Python -> F0 35.4%`, `Science -> F1 44.4%`, `English -> F2 29.2%`, `Math -> F3 36.4%`), while the always-on **Shared Spine** handles universal grammar, reasoning, and cross-topic bridges.

---

## Key Empirical Findings

1. **Frozen post-hoc slicing/capping breaks multi-step code & math (`EXP-017`–`EXP-018`):**
   - Static GGUF slicing (`GLM-4.7-Flash` `64 -> 16`) boosted speed `22.6×` (`2.71 -> 61.25 tok/s`), **but** collapsed into gibberish.
   - Spine-Healing LoRA over frozen experts (`EXP-018`, `14.3B` `Qwen1.5-MoE`) hit **`70.0%` `ARC-Challenge` (`100%` of stock)** while **`HumanEval` collapsed `44% -> 4%`** and **`MATH-500` collapsed `24% -> 0%`** (*The MC-vs-Generative Mirage*).
2. **All-expert post-hoc QLoRA helps, but still trails stock (`EXP-021`):**
   - Unfreezing all `6,144` experts (`415M` expert LoRA) on `30.5B` `Qwen3-30B-A3B` recovered **`81.67%` `ARC`** (`87.5%` stock), **`35%` `HumanEval`** (`63.6%` stock), and **`15%` `MATH-500`** at `50%` active experts (`4/8`), proving expert reorganization works — yet `200` steps still trails `100%` stock (`93.3% / 55% / 35%`).
3. **Training Fragment-Native from Step 0 solves it cleanly (`EXP-019`–`EXP-020`):**
   - Trained from scratch on real BPE text (`TinyStories` + `Python` + `Math` + `FineWeb-Edu`), **RACHIS (`K=1/4`)** kept **`95%` (`63.33%` vs `66.67%`, `EXP-019`)** and **beat `Token-MoE` (`46.67%` vs `43.33%`, `EXP-020`)** on held-out Python `ast.parse` code validity — while cutting SSD page faults **`25.8×–30.8×`** and projecting **`5.8×–6.8×`** faster 100 GB NVMe streaming (`9.08` vs `1.34 tok/s`).
4. **Zero-loss (`100%` IQ) `2–40 GB` VRAM scaling law (`EXP-022`):**
   - On unmodified `Qwen3-30B-A3B`, **Co-Activation Graph clustering** reached **`88.71%` Top-4 page capture** (`+20.26` pts over random), a 2-layer ridge lookahead probe hit **`Recall@16 = 93.05%`**, and **`12 GB` VRAM hit `95.8%` L1 residency** (`93.06 tok/s`, `248.98 tok/s` w/ MTP).
   - Scaled to **`768B` (`4-bit 384 GB`, `32 GB` RAM)**, `78.6%` SSD misses still physically cap throughput at **`0.29–0.38 tok/s`** (`4.36–4.62 tok/s` at `2-bit + MTP 3×` on `64 GB` RAM).
5. **End-to-End Lossless Speculative Swap-Hiding (`rachis_swap_speculation_colab`):**
   - Trained `Token-MoE-141M`, `RACHIS-Fragment-MoE-141M`, and a tiny `Draft-Dense-32M` (`15.49M` params) from scratch on A100-40GB across 4 domains (`2,000` steps) and evaluated `16` multi-topic + single-domain prompts (`96` generated tokens, `gamma=8`).
   - Achieved **`100.0%` bit-exact token match** (`16/16` prompts, both `K=1` and `Adaptive-K`), **`120.48×` fewer swaps** (`1.12` fragment swaps vs `134.56` token-MoE expert swaps per 96 tokens), **`4.65` exact tokens verified per swap** (`3.65` draft + `1` free, `49.18%` acc), and **`-8.8%` faster raw A100 wall time** (`3264.0 -> 2977.1 ms`).
   - Physics projection for `549B Q4` (`16 × 17.16 GB` fragments, `12 GB VRAM + 32 GB RAM + 7 GB/s NVMe`): **`0.37 -> 3.31 tok/s` (`8.9×`, `94.6%` of the `3.50 tok/s` DDR5 RAM ceiling)**.
6. **RACHIS v0.4 Full Upgrades (`rachis_v04_full_results.json`, `3,500` steps A100-40GB):**
   - **1-Chunk-Ahead Lookahead Prefetch:** **`72.87%` Top-1** / **`89.31%` Top-2** (`10,752` held-out chunks), enabling async NVMe prefetching 32 tokens before the swap boundary.
   - **Calibrated Normalized-Entropy `Adaptive-K` (`thresh=0.7476`):** `K=2` fires only **`25.68%`** on pure single-domain prompts vs **`38.03%`** (`+12.35` pts) on cross-domain pivots, improving PPL on every split (`65.05` vs `65.41` fixed `K=1`; closing the `Token-MoE` `61.47` gap to `+5.8%`).
   - **Per-Fragment Quantization (`FP` Spine):** `Q4` routed fragments (`65.55` vs `65.41` FP, **`+0.21%` PPL — virtually lossless**); post-training `1.58-bit` ternary routed fragments (`70.50`, `+7.8%` PPL with zero QAT).
   - **6-Env `549B` Hardware Matrix (`111.65×` swap reduction + `72.87%` lookahead):** `RACHIS 1.58-bit` (`3.39 GB` active fragment in VRAM `>= 6 GB`) projects **`11.64 tok/s`** (`4 GB` Laptop), **`61.95 tok/s`** (`6 GB`), **`69.39 tok/s`** (`8 GB`), **`96.76 tok/s`** (`12 GB` Gaming), **`193.52 tok/s`** (`24 GB`), and **`86.38 tok/s`** (`64 GB` Unified) vs `0.19–0.80 tok/s` for `Token-MoE Q4`.
   - **Honest Draft-Model Finding:** `100.0%` bit-exact match (`16/16`) held for `SpineEagleDraftHead` (`3.15M`, 1-layer), **but** acceptance (`25.31%`, `1.88` tok/swap) trailed `v0.3.0`'s 4-layer `15.49M` draft model (`49.18%`, `3.65` tok/swap) — establishing the optimal hybrid pairing (`v0.4` Lookahead + Entropy `Adaptive-K` + Quantized Fragments + `v0.3` 4-layer draft).

---

## Repository Map

| Folder / File | Purpose |
| :--- | :--- |
| [docs/rachis_3d_architecture.html](docs/rachis_3d_architecture.html) | Standalone offline 3D interactive architecture visualizer |
| [docs/01_architecture_blueprint.md](docs/01_architecture_blueprint.md) | Full system topology, memory tiers, Crown Waiter, and JIT design |
| [docs/02_prior_art_and_novelty.md](docs/02_prior_art_and_novelty.md) | Literature comparison (`Lory`, `Edge0`, `REAP`, `Stepped MoE`, `FlashMoE`, `Text-to-LoRA`) |
| [docs/04_experiment_roadmap.md](docs/04_experiment_roadmap.md) | Complete lab log (`EXP-001` through `EXP-022` + `SwapSpec` + `v0.4`) |
| [docs/05_paper_draft.md](docs/05_paper_draft.md) | Full research manuscript draft + `671B–1T` scaling blueprint |
| [src/rachis/](src/rachis/) | Runtime (`crown`, `mmu`, `topic_graph`, `gguf_shredder`, `ollama_spine`, `hypernet`, `v04_swap_engine`) |
| [notebooks/](notebooks/) | Reproducible Colab notebooks (`EXP-012`–`EXP-022`, `rachis_swap_speculation_colab.ipynb`, `rachis_v04_colab_full_improvements.ipynb`) |
| [results/](results/) | Raw JSON artifacts (`exp_001`–`exp_022`, `rachis_swap_speculation_results.json`, `rachis_v04_full_results.json`) |

---

## Run the Local CLI Prototype (`RTX 4070 Super` / Consumer PC)

```powershell
E:\Anaconda_all\NAnaconda\envs\gpu_env\python.exe g:\AItmp\scripts\chat_rachis.py --user ananas --vram-gb 12
```

Commands inside chat: `/vram <gb>`, `/graph`, `/deep <prompt>`, `/jit <id> | <topic>`, `/skills`, `/switch <user>`, `/interview`.

---

## Citation

If you use **RACHIS** in your research, please cite it using [CITATION.cff](CITATION.cff) or [CITATION.bib](CITATION.bib).
