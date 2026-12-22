# RACHIS: Routing-Aware Coarse Hierarchical Intelligent Spine

> **Name & Etymology:** From the Greek *rhákhis* ("spine / backbone") — the central stalk inside an *Ananas* (pineapple) around which modular fruitlets assemble. Same geometry here: one **pinned Reasoning Spine** in GPU VRAM, surrounded by **swappable Fragments** parked in RAM and NVMe SSD.

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

> **Core idea:** Standard sparse MoEs thrash NVMe storage by requesting different scattered experts on every token. **RACHIS** trains an MoE from scratch to stay inside a single contiguous **Fragment** across a 32-token chunk, prefetches the next fragment asynchronously one chunk early, and bridges rare swaps with exact speculative verification.

---

## Measured Hardware Proof: Real Executed-Weights NVMe-to-VRAM MoE Benchmark

Measured on an **`NVIDIA GeForce RTX 4070 SUPER` (12.88 GB VRAM)** streaming real deterministic SwiGLU expert weights (`w_gate`, `w_up`, `w_down`) from a `G:` NVMe SSD with Windows cache bypass (`FILE_FLAG_NO_BUFFERING`).

Every mode runs the **exact same model** (`20` layers, `d_model=2048`, `d_ff_exp=1024`, `64` experts grouped into `16` fragments of `4`, `top_k=2`), **exact same `64` tokens** (`chunk_size=32`), **exact same pinned Spine**, and **exact same `top_k=2` SwiGLU FLOPs**. `Token-MoE` gets a **fair per-layer LRU cache** (`8` slots/layer) with the **exact same VRAM capacity** as `RACHIS v0.4`'s 2-fragment double buffer.

All loaded weights are verified bit-exact (`max_abs_diff = 0.0`, finite outputs, and strict output change across fragments) against an independent standard-Python file-read reference. Source: [scripts/bench_real_nvme_vram_pager.py](scripts/bench_real_nvme_vram_pager.py) · [results/rachis_real_pc_nvme_vram_bench.json](results/rachis_real_pc_nvme_vram_bench.json).

### Full BF16 (`15.0 GiB` > `12.88 GB` VRAM, `2168.2 MB` Peak VRAM Allocated)

| Mode | Tokens | NVMe Read | Cache Hits | Swap Hidden | Speed | Speedup vs. `Token-MoE LRU` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Token-MoE LRU`** (8 slots/layer) | `64` | `26.355 GiB` | `12.15%` | — | **`6.80 tok/s`** | `1.00×` |
| **`RACHIS K=1 Sync`** | `64` | `0.938 GiB` | — | — | **`72.32 tok/s`** | **`10.64×`** |
| **`RACHIS v0.4 Async`** (1-chunk prefetch) | `64` | `0.938 GiB` | — | **`100.0%`** (`324.5 ms`) | **`93.40 tok/s`** | **`13.74×`** |

### Real Bit-Packed INT4 (`3.765 GiB`, **`3.98×` Smaller File** — LUT + Chunk-Amortized `unpack-on-swap`)

| Mode | Tokens | NVMe Read | Peak VRAM | Swap Hidden | Speed | Speedup vs. `Token-MoE LRU` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Token-MoE LRU`** (8 slots/layer, LUT) | `64` | `6.615 GiB` | `754.0 MB` | — | **`17.16 tok/s`** | `1.00×` |
| **`RACHIS K=1 Sync`** (per-tok LUT) | `64` | `0.235 GiB` | `754.0 MB` | — | **`59.60 tok/s`** | **`3.47×`** |
| **`RACHIS v0.4 Async`** (per-tok LUT, ultra-low VRAM) | `64` | `0.235 GiB` | **`754.0 MB`** (`2.88×` lower) | **`100.0%`** (`83.3 ms`) | **`65.62 tok/s`** | **`3.83×`** |
| **`RACHIS v0.4 Async`** (**unpack-on-swap**, `20.4 ms`/chunk) | `64` | `0.235 GiB` | **`1774.1 MB`** (`1.22×` lower) | **`100.0%`** (`76.3 ms`) | **`104.69 tok/s`** | **`6.10×`** |

*(Why INT4 is now faster than BF16 too: a cached 256-entry `uint8 → (-8..7)` LUT doubled per-token INT4 speed in pure PyTorch with zero extra VRAM [`31.97 → 65.62 tok/s`], and **chunk-amortized `unpack-on-swap`** unpacks an entire `240.94 MiB` packed fragment once per 32-token chunk in **`20.4 ms`** [`0.64 ms/tok` amortized] into native BF16 matmuls—reaching **`104.69 tok/s`** with **`3.98×` smaller NVMe transfers** and **`1774.1 MB` peak VRAM**, strictly below BF16's `2168.2 MB`. Both INT4 paths match bit-exact [`mode_c_vs_d_max_abs_diff = 0.0`]. Raw probes: NVMe seq read `3.61–3.79 GB/s`, PCIe H2D DMA `23.31–23.43 GB/s`.)*

---

## End-to-End Real Text Generation From NVMe (`NVMePagedRachisRuntime`)

[src/rachis/nvme_runtime.py](src/rachis/nvme_runtime.py) splits a trained `RachisV04LM` (+ optional `SpineEagleDraftHead`) into `spine.pt` (**zero** routed experts), `fragments.bin` (contiguous `(layer, frag)` blocks in `bf16` or bit-packed `int4`), and `manifest.json`. Running [scripts/demo_e2e_nvme_textgen.py](scripts/demo_e2e_nvme_textgen.py) trains a compact 6-layer `RachisV04LM` on the offline 8-domain + topic-pivot corpus (`val_ppl = 1.496`, lookahead **`75.74%` Top-1 / `92.14%` Top-2**), deletes the full in-memory model, and generates `6 × 64` tokens with **`75%` of routed experts strictly on NVMe disk** ([results/rachis_e2e_nvme_textgen_demo.json](results/rachis_e2e_nvme_textgen_demo.json)):

| Disk Bundle (`spine.pt` = `8.09 MB`, `0` routed experts) | `fragments.bin` | Exact Match vs. In-Memory Ref | Spec Acceptance | Disk Read (6 prompts) | Speed Range | Peak VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **BF16 NVMe-Paged** | `37.75 MB` | **`6/6` (`100.0%`)** | `47.52%` (`67/141`) | `7827.0 MB` (`5218` reads) | `15.15–31.00 tok/s` | `125.5 MB` |
| **Real Packed INT4 NVMe-Paged** | **`9.58 MB`** (`3.94×` smaller) | **`5/6` (`83.3%`)** | **`49.65%`** (`70/141`) | **`1961.4 MB`** (`5150` reads) | **`20.21–37.83 tok/s`** | `127.4 MB` |

*(Honest note: The `1/6` INT4 mismatch occurred on `math_single` where BF16 batching-order rounding differed between global-sequence reference dispatch and per-chunk paged dispatch on a synthetic uniform-probability token; `test_nvme_runtime.py` verifies exact match on both `bf16` and `int4` with and without lookahead prefetching and speculative decoding.)*

Sample output (INT4 NVMe-paged, `75%` experts strictly on disk):
- **`linux_single`:** `journalctl -u nginx.service --no-pager -n 50; verify ExecStart Restart=on-failure. lookup linu_key_35 => linu_val_06; verify linu_key_01 => linu_val_59.`

---

## v0.5 ML Quality & Speculative Draft Ablation (RTX 4070 SUPER)

Controlled offline ablation on real workspace bytes (Python code + Markdown docs + JSON, 80/20 file split, `6L, d=256, 16 experts / 4 frags, 1,000 steps`, [scripts/bench_v05_ablation.py](scripts/bench_v05_ablation.py) · [results/rachis_v05_ablation_results.json](results/rachis_v05_ablation_results.json)):

| Variant | Val PPL (`step 500` / `step 1000`) | `pivots` PPL | Lookahead Top-1 / Top-2 | EAGLE Draft Loss | Draft Acc (`24/24` exact) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`Token-MoE`** (`aux=0.001`) | `3.240` / **`3.699`** *(overfit)* | `4.000` | — | — | — |
| **`RACHIS v0.4`** (hard, `aux=0.01`, `1L` buggy 3D KL) | `3.709` / `3.755` (`+1.5%`) | `4.164` | **`62.59%` / `82.70%`** | `133.15` | `8.85%` (`0.71` tok/swap) |
| **`RACHIS v0.5`** (anneal 35%, `aux=0.001`, `2L` fixed KL+Feat) | **`3.594`** / `3.777` (`+2.1%`) | **`4.129`** | `52.46%` / `76.23%` | **`0.84`** | **`23.44%`** (**`1.88` tok/swap, `2.65×`**) |

*(Honest empirical takeaway: fixing the 3D `F.kl_div(..., reduction="batchmean")` bug + adding `SmoothL1` hidden alignment + 2-layer EAGLE + cosine LR drove a **`2.65×`** jump in speculative acceptance [`8.85% → 23.44%`, `24/24` bit-exact]. Soft-to-hard annealing helped early convergence [`3.594` vs `3.709` at step 500] and pivot/code/JSON PPL at step 1000, while `recency_summary=True` **hurt** lookahead stability by `-10.13` pts because raw boundary tokens add noise—so the A100 notebook [notebooks/rachis_v05_colab_ppl_and_eagle_upgrades.ipynb](notebooks/rachis_v05_colab_ppl_and_eagle_upgrades.ipynb) keeps `recency_summary=False` by default.)*

---

## Core Empirical Results (A100-40GB Research Arc)

All numbers below come directly from [results/rachis_v04_full_results.json](results/rachis_v04_full_results.json) (`3,500` steps on `NVIDIA A100-SXM4-40GB`) and [results/rachis_swap_speculation_results.json](results/rachis_swap_speculation_results.json):

| Metric | `Token-MoE` (FP) | `RACHIS K=1` (FP) | `RACHIS Adaptive-K` (FP) | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **Mean 4-Domain Val PPL** *(lower is better)* | **`61.47`** | `65.41` | `65.05` | Adaptive-K is **`+5.8%` worse (higher PPL)** than `Token-MoE` — an explicit quality trade-off paid for `111.65×` fewer swaps. Beats `K=1` on every split. |
| **Avg Swaps per 96 Tokens** | `123.02` | **`1.10`** | — | **`111.65×` fewer swaps** (`v0.4.0`); `120.48×` in `v0.3.0`. |
| **Lookahead Prefetch Accuracy** (`10,752` chunks) | — | — | **`72.87%` Top-1 / `89.31%` Top-2** | Predicts chunk `m+1` from chunk `m-1`. |
| **Calibrated `K=2` Rate** (`thresh=0.7476`) | — | `0%` | `25.68%` single / `38.03%` pivot | **`+12.35` pts** higher `K=2` activation on topic pivots. |
| **Bit-Exact Speculative Greedy Match** | — | **`100.0%`** (`16/16` prompts) | **`100.0%`** (`16/16` prompts) | Plus **`100/100`** randomized prompts verified in [tests/test_v04_engine.py](tests/test_v04_engine.py). |
| **Draft Acceptance Rate** | — | `25.31%` (`1.88` tok/swap) | — | 1-layer `3.15M` EAGLE head trailed `v0.3.0`'s 4-layer `15.49M` draft (`49.18%`, `4.65` tok/swap). |

### Quantization: Simulated PPL Ablation vs. Real Bit-Packed Storage

- **Simulated (fake-quant) PPL impact only** ([quantized_fragments](src/rachis/v04_swap_engine.py) keeps weights in original precision to isolate accuracy degradation, *not* speed/memory):
  - `Q4` fake-quant: `65.41 → 65.55` (**`+0.21%` PPL**).
  - Post-training `1.58-bit` ternary (without QAT): `65.41 → 70.50` (**`+7.8%` PPL**).
- **Real bit-packed INT4 storage** (`pack_int4_symmetric` / `PackedInt4ExpertBank` in [src/rachis/v04_swap_engine.py](src/rachis/v04_swap_engine.py)):
  - Verified **`3.98×` smaller file/transfer** (`15.0 GiB → 3.765 GiB`) and **`2.86×` lower peak VRAM** (`2168.2 MB → 758.0 MB`) in the real hardware benchmark above.

### Negative Results & Prior Findings

- **Post-hoc slicing/capping breaks coding & math (`EXP-017`, `EXP-018`, `EXP-021`):**
  - Frozen-expert LoRA (`EXP-018`, `Qwen1.5-MoE`): `HumanEval 44% → 4%`, `MATH-500 24% → 0%`.
  - Unfreezing all `6,144` experts (`EXP-021`, `Qwen3-30B-A3B`): recovered `HumanEval 35%` / `MATH-500 15%`, still trailing stock (`55% / 35%`).
  - From-scratch Fragment-Native pretraining (`EXP-019`, `EXP-020`) avoided this collapse and beat `Token-MoE` on Python AST (`46.67%` vs `43.33%`) with `25.8×–30.8×` fewer SSD faults.

---

## Analytical Roofline Projection: Hypothetical `549B` Model *(Not Measured Inference)*

> **Important caveat:** The table below is a **simple bytes/bandwidth analytical model** (`evaluate_hardware_matrix` in [src/rachis/v04_swap_engine.py](src/rachis/v04_swap_engine.py)), **not** measured `549B` inference. It assumes a hypothetical from-scratch `549B` Fragment-Native checkpoint (no such checkpoint exists here) and **omits** KV-cache memory/bandwidth, attention and shared-expert Spine compute, dequantization kernel overhead, and OS/filesystem tail latencies.

| PC Tier | Stock `Token-MoE Q4` | `RACHIS Q4 + Spec` | `RACHIS 1.58-bit` (if QAT trained) |
| :--- | ---: | ---: | ---: |
| `Laptop_4GB` | `0.19 tok/s` | `2.20 tok/s` | `11.64 tok/s` |
| `Budget_6GB` | `0.26 tok/s` | `2.67 tok/s` | `61.95 tok/s` |
| `Mainstream_8GB` | `0.37 tok/s` | `3.36 tok/s` | `69.39 tok/s` |
| `Gaming_12GB` | `0.37 tok/s` | `3.36 tok/s` | `96.76 tok/s` |
| `Workstation_24GB` | `0.80 tok/s` | `39.07 tok/s` | `193.52 tok/s` |
| `Unified_64GB` | `0.40 tok/s` | `16.71 tok/s` | `86.38 tok/s` |

---

## Quickstart & Testing

Core `v0.4` code, real packed INT4 utilities, the NVMe-to-VRAM benchmark, and the full test suite require only `torch` and `numpy`:

```bash
# Run the full unit test suite (including 100-prompt bit-exactness, causality,
# real packed INT4 compression, path-traversal security, PEFT LRU eviction, and
# small-scale NVMe pager correctness):
python -m unittest discover -s tests -v

# Run the real executed-weights RTX NVMe-to-VRAM benchmark (BF16 + Packed INT4):
python scripts/bench_real_nvme_vram_pager.py

# Train + export BF16 & INT4 disk bundles and generate real text strictly from NVMe:
python scripts/demo_e2e_nvme_textgen.py
```

---

## Repository Map

### Core Research (`v0.4` Fragment-Native MoE & Real NVMe Paging)

| File / Folder | Purpose |
| :--- | :--- |
| [src/rachis/v04_swap_engine.py](src/rachis/v04_swap_engine.py) | `RachisV04LM`, `SpineEagleDraftHead`, `pack_int4_symmetric` / `PackedInt4ExpertBank`, simulated PPL quant helper, and analytical roofline helper |
| [src/rachis/nvme_runtime.py](src/rachis/nvme_runtime.py) | `export_rachis_bundle` & `NVMePagedRachisRuntime` — streams routed fragments from `fragments.bin` with async lookahead prefetch & exact speculative verification |
| [scripts/demo_e2e_nvme_textgen.py](scripts/demo_e2e_nvme_textgen.py) | End-to-end training, BF16/INT4 bundle export, and NVMe-paged text generation demo |
| [scripts/bench_real_nvme_vram_pager.py](scripts/bench_real_nvme_vram_pager.py) | Real executed-weights NVMe-to-VRAM benchmark (`BF16` + packed `INT4`, fair LRU `Token-MoE` baseline, unique temp files, bit-exact reference verification) |
| [src/rachis/security.py](src/rachis/security.py) | Strict identifier validation and directory-containment helpers (`validate_safe_id`, `safe_child_path`) |
| [tests/](tests/) | Automated `unittest`/`pytest`-compatible suite (`.github/workflows/ci.yml`) |
| [pyproject.toml](pyproject.toml) | Package metadata, core deps (`torch`, `numpy`), and optional `[peft]` / `[dev]` extras |
| [notebooks/rachis_v04_colab_full_improvements.ipynb](notebooks/rachis_v04_colab_full_improvements.ipynb) | Self-contained `v0.4.0` A100 Colab notebook |
| [results/](results/) | Raw JSON experiment outputs |

### Earlier Exploratory Prototypes (Stage 1–2)

| File / Folder | Honest Scope |
| :--- | :--- |
| [src/rachis/mmu.py](src/rachis/mmu.py) & [src/rachis/engine.py](src/rachis/engine.py) | Stage 1 PEFT adapter pager (updated with LRU `delete_adapter` eviction and no duplicate GPU copies in `WeightMMU`) |
| [src/rachis/ollama_spine.py](src/rachis/ollama_spine.py) | Legacy host-RAM JSON prompt-card context cache (not GPU VRAM weight paging; generated notes explicitly labeled unverified) |
| [src/rachis/personalization.py](src/rachis/personalization.py) | JSON routing-prior affinity consolidation with optional `verifier_fn` and snapshot rollback (does not modify model weights) |
| [src/rachis/topic_graph.py](src/rachis/topic_graph.py) | Lightweight heuristic co-activation graph (hand-authored default priors + EMA transition counts) |
| [docs/04_experiment_roadmap.md](docs/04_experiment_roadmap.md) & [docs/05_paper_draft.md](docs/05_paper_draft.md) | Historical lab notebook and draft manuscript |

---

## Citation

If you use **RACHIS** in your research, please cite it using [CITATION.cff](CITATION.cff) or [CITATION.bib](CITATION.bib).
