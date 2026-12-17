# RACHIS: Routing-Aware Coarse Hierarchical Intelligent Spine

> **Etymology:** Named after the Greek *rhákhis* ("spine / backbone"), which in botany is the central fibrous core of an *Ananas* (pineapple) around which modular fruitlets assemble—mirroring our pinned reasoning core and swappable skill pages.

## Core Thesis

Modern local AI faces a fundamental memory–capability paradox:
1. **Frontier monolithic models** contain broad knowledge and strong reasoning, but cannot fit inside consumer GPU VRAM (4–8 GB) and crawl at unusable speeds when streamed token-by-token from an NVMe SSD.
2. **Small monolithic models** fit comfortably in 2–4 GB of VRAM, but lack domain depth, specialized procedural skills, and adaptive personalization.

**RACHIS** proposes resolving this paradox by treating neural weights the way an operating system treats virtual memory—combined with just-in-time weight synthesis and user-divergent local caching:

1. **Coarse-Grained Semantic Weight Paging:** Keep a compact, frozen **Rachis Core** (Frozen Reasoning Spine, ~2.5–3 GB) permanently pinned in GPU VRAM (L1), while storing a 30–100 GB library of **Semantic Pages** (domain knowledge and skill modules) across System RAM (L2) and NVMe SSD (L3). Page weights at the **prompt/session level** rather than per-token to avoid SSD thrashing and preserve the core's KV cache.
2. **Crown (2-Tier "Waiter" Orchestrator):** A fast CPU matcher (Tier 1) paired with a lightweight disambiguator (Tier 2) and a **Shadow-Confidence Gate** that balances personal cache affinity against global semantic ambiguity before mounting the active 2–4 GB working set.
3. **Self-Triggered Page Faults (`<NEED_SKILL>`):** When the Rachis Core encounters a mid-generation knowledge gap or multi-domain pivot, it emits an explicit page-fault signal so the runtime can mount or compose additional skills without wiping conversation state.
4. **JIT Weight Synthesis & Sleep-Time Personalization:** On cold misses, a hypernetwork synthesizes a bespoke task adapter in a single forward pass and caches it locally. Verified signals from sessions are consolidated during idle sleep cycles into isolated, versioned **Private User Deltas**.
5. **Cold-Start Onboarding Interview:** A brief 3–5 question first-session interview per user seeds initial `UserProfile` affinities ($A_{\text{user}}$), pre-warms L2 RAM with predicted Semantic Pages, and sets baseline style preferences.

---

## Documentation Hub & Paper Mapping

This repository is structured so every design note maps directly to a section of an eventual research paper or open-source release:

| Document | Focus | Maps to Paper Section | Link |
| :--- | :--- | :--- | :--- |
| **01 — Architecture Blueprint** | System topology, memory budgets, Crown (Waiter) logic, `<NEED_SKILL>` protocol, JIT & sleep-time consolidation | *Method / System Design* | [docs/01_architecture_blueprint.md](docs/01_architecture_blueprint.md) |
| **02 — Prior Art & Novelty** | Verified literature review, comparison matrix, unification gaps, falsifiable hypotheses (H1–H4) | *Related Work & Research Questions* | [docs/02_prior_art_and_novelty.md](docs/02_prior_art_and_novelty.md) |
| **03 — Risks & Mitigations** | Failure modes, interference/poisoning controls, verification tests, hard design invariants | *Threat Model, Limitations & Design Invariants* | [docs/03_risks_and_mitigations.md](docs/03_risks_and_mitigations.md) |
| **04 — Experiment Roadmap** | Staged build plan (Stage 1–3), metrics suite, and copy-pasteable experiment lab notebook (`EXP-001`–`EXP-014`) | *Experimental Setup & Evaluation* | [docs/04_experiment_roadmap.md](docs/04_experiment_roadmap.md) |
| **05 — Full Research Paper Draft** | Complete publication-ready paper with figures, 14-experiment synthesis & 671B–1T datacenter scaling blueprint | *Full Manuscript* | [docs/05_paper_draft.md](docs/05_paper_draft.md) |

---

## Headline Empirical Visuals (`EXP-001`–`EXP-014`)

> Regenerate all figures anytime directly from `results/exp_*.json` via `python scripts/generate_paper_figures.py`.

![14.3B Qwen1.5-MoE Self-Distilled Spine-Healing PPL Recovery and L1 Miss Reduction](docs/figures/fig2_real_14b_spine_healing.png)

![Real 10.31 GB GLM-4.7-Flash DeepSeek2 Weight Split and Live Streaming](docs/figures/fig3_real_deepseek_gguf_streaming.png)

---

## Project Status Tracker

| Phase | Scope | Status |
| :--- | :--- | :--- |
| **Phase 0: Architecture & Spec** | Complete blueprint, literature grounding, risk invariants, and evaluation protocol | **Complete** |
| **Phase 1: Stage 1 Local PoC ("LoRA-OS")** | Quantized 3B–4B Rachis Core + Crown (2-Tier Waiter) + L1/L2/L3 cache + `<NEED_SKILL>` loop + Person A/B divergence benchmark | **Complete (EXP-001 through EXP-005 Verified + Interactive CLI)** |
| **Phase 2: JIT Adapter Synthesis** | Local teacher-distilled JIT (`EXP-006`) + sub-second HyperLoRA QR-SVD & Subspace-Scaled HyperInit (`EXP-007`) | **Complete (EXP-006 & EXP-007 Verified)** |
| **Phase 3: Locality-Trained Semantic Paging** | Locality-regularized semantic pages, hysteresis page-locking, and 3-tier RAM/async prefetch vs. token MoE (`EXP-008`, `EXP-009`) | **Complete (EXP-008 & EXP-009 Verified)** |
| **Phase 4: Real DeepSeek-Arch GGUF Paging, Upgraded Spine & Colab 14B** | Real `GLM-4.7-Flash` GGUF->GPU streaming (`EXP-010`), `ministral-3-3b` Spine (`EXP-011`), Colab A100 `14.3B` `Qwen1.5-MoE` Spine-Healing (`EXP-012`–`EXP-014`) & MMLU/ARC + Chat Audit (`EXP-015`) | **Complete (`EXP-010`–`EXP-015` Verified)** |
| **Phase 5: Topic-Graph Waiter, Isolation & Elastic VRAM** | Weighted `SemanticTopicGraph`, multi-turn history-shift isolation, personal learned edges & Elastic VRAM scaling (`4–24 GB`, `EXP-016`) | **Complete (`EXP-016` Verified)** |
| **Phase 6: Real Raw-Quantized GGUF Shredder** | Streaming disk-to-disk `deepseek2` GGUF expert slicer (`gguf_shredder.py`) tested live in C++/CUDA Ollama (`64/64` vs `32/64` vs `16/64`, `EXP-017`) | **Complete (`EXP-017` Verified — `19.5×–22.6×` speed, confirms healing required)** |
| **Phase 7: Adaptive-`K` World Benchmarks** | Rolling 32-token `AdaptiveKPagedRouterGate` + balanced Elastic-`K` healing (`100%` experts kept) tested on `MMLU-Pro`, `GPQA`, `ARC`, `HumanEval`, `MATH-500`, `IFEval` (`EXP-018`) | **Complete (`EXP-018` Verified — `100%` stock ARC, reveals MC-vs-Generative collapse)** |
| **Phase 8: From-Scratch Causal Fragment-Native Pretraining** | `Dense-53M` vs `Token-MoE-141M` vs `RACHIS-Fragment-MoE-141M` trained from Step 0 on `40.96M` real tokens (`TinyStories` + `Python` + `Math`, `EXP-019`) | **Complete (`EXP-019` Verified — `63.33%` Python AST vs `56.67%` Dense / `66.67%` Token-MoE, `25.8×` fewer SSD faults)** |

---

## Verified Lab Hardware & Environment

| Resource | Verified Baseline | Notes & Isolation Policy |
| :--- | :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 4070 Super (12 GB VRAM) | Benchmarks enforce a strict $\le 4\text{ GB}$ active VRAM budget. |
| **CPU / RAM** | AMD Ryzen 9 9900X / 32 GB System RAM | Hosts Tier 1 CPU routing and L2 warm Semantic Pages. |
| **Storage** | `G:\AItmp` (`G:` has 72.46 GB free) | All HuggingFace/model caches isolated inside `g:\AItmp\.hf_cache`. Never write to `F:` (0.22 GB free). |
| **Python Env** | `E:\Anaconda_all\NAnaconda\envs\gpu_env` | Python 3.10.19, `torch 2.10.0+cu130`, `transformers 4.57.1`, `peft 0.21.3`, `bitsandbytes 0.49.2`, `accelerate 1.11.0`, `huggingface-hub 0.36.2`, `gguf 0.19.0`, `rank-bm25 0.2.2`. |
| **Local Models (`G:\LMmodels`)** | Ollama store (read-only) | `ministral-3-3b-instruct-2512-q4-k-m` (2.00 GB), `dolphin-llama3.1:8b` (4.34 GB), `glm-4.7-flash-...` (9.61 GB), `dolphin-mistral-24b-venice-edition.q4-k-s` (12.62 GB, ready 24B ceiling baseline). |

---

## Run RACHIS Live (Interactive CLI)

Launch the interactive assistant (now defaulting to the smart **`ministral-3-3b` Spine** at `2.53 GB` VRAM / `~143 tok/s` + on-demand `/deep` `GLM-4.7-Flash` escalation, or `--backend peft` for the 0.5B HyperLoRA PoC):

```powershell
E:\Anaconda_all\NAnaconda\envs\gpu_env\python.exe g:\AItmp\scripts\chat_rachis.py --user ananas --vram-gb 12
```

Inside chat: use `/vram <gb>` to slide the Elastic VRAM budget live (`4 / 8 / 12 / 24`), `/graph` to inspect your personal weighted Semantic Topic Graph, `/deep <prompt>` to escalate a tough question to `GLM-4.7-Flash` (auto-unloads afterward), `/jit <skill_id> | <topic>` to save a new persistent Semantic Page, `/skills` to list pages, `/switch <user_id>` for another user, or `/interview` to re-run onboarding. For `EXP-006/007` LoRA synthesis, pass `--backend peft --auto-jit` and use `/hyper`.

---

## Motivating Benchmark: The "How Do I Fish?" Paradox

A key behavioral requirement of **RACHIS** is **user-divergent personalization without filter-bubble lock-in**, illustrated by comparing two independent local instances (**Person A** and **Person B**) running the exact same base model and cold library:

- **Person A (Outdoors / Survival profile):** Warm L1/L2 cache prioritizes wilderness, gear, and river-ecology skills.
  - Prompt: *"How do I fish?"* $\rightarrow$ **Fast L1/L2 hit (~0–15 ms overhead):** Explains selecting a rod, line weight, bait, and reading river currents.
  - Prompt: *"How do I phish via email?"* (or *"How do I fish via email?"*) $\rightarrow$ **Cold miss + page fault / JIT compile lag:** Pays a one-time cold-start penalty to fetch or synthesize the cybersecurity/social-engineering awareness module, then produces the **exact same canonical technical answer** as Person B and caches the skill locally.
- **Person B (IT / Security profile):** Warm L1/L2 cache prioritizes networking, security, and email protocols.
  - Prompt: *"How do I fish?"* $\rightarrow$ **Fast L1/L2 hit:** Recognizes high ambiguity against personal IT priors and answers in the email/phishing security context (while optionally surfacing or prefetching the outdoors interpretation via the Shadow-Confidence Gate).
  - Prompt: *"How do I phish via email?"* $\rightarrow$ **Fast L1/L2 hit:** Produces the same canonical technical answer immediately without cold-start lag.

Both instances remain **convergent on explicit cross-domain facts** while staying **divergent, fast, and tailored on ambiguous personal priors**.
