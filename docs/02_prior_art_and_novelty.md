# 02 — Prior Art, Architectural Comparison & Research Hypotheses

This document grounds **RACHIS** (*Routing-Aware Coarse Hierarchical Intelligent Spine*) in verified peer-reviewed and preprint literature, maps the exact **unification gap** that motivates this project, and defines **falsifiable research hypotheses (H1–H4)** for evaluation.

---

## 1. Verified Prior Art

| Work | Authors & Venue | arXiv ID | Core Mechanism | What RACHIS Adopts vs. Changes |
| :--- | :--- | :--- | :--- | :--- |
| **LLM in a Flash** | Alizadeh et al. (Apple) | [arXiv:2312.11514](https://arxiv.org/abs/2312.11514) | Streams FFN weights from flash storage using ReLU activation sparsity, windowing, and row-column bundling. | Adopts flash-aware contiguous reads; replaces per-token neuron streaming with coarse prompt-level semantic pages. |
| **PowerInfer** | Song et al. (SJTU) | [arXiv:2312.12456](https://arxiv.org/abs/2312.12456) | Exploits power-law neuron sparsity by pinning "hot" neurons in GPU VRAM and running "cold" neurons on CPU. | Adopts hot/cold tiered residency; elevates caching from individual neurons to modular skill deltas & semantic pages. |
| **PEER: Mixture of a Million Experts** | He et al. (Google DeepMind) | [arXiv:2407.04153](https://arxiv.org/abs/2407.04153) | Scales MoE to 1M+ single-neuron experts using product-key retrieval. | Validates extreme sparsity scaling; RACHIS trades per-token micro-routing for coarse prompt-level locality to remain SSD-friendly. |
| **Memory Layers at Scale** | Berges et al. (Meta FAIR) | [arXiv:2412.09764](https://arxiv.org/abs/2412.09764) | Replaces dense FFN capacity with sparsely activated trainable key-value lookup memory layers. | Supports decoupling factual capacity from compute; RACHIS pairs lookup capacity with dynamic LoRA procedural skills. |
| **Engram** | Cheng et al. (DeepSeek-AI, Jan 2026) | [arXiv:2601.07372](https://arxiv.org/abs/2601.07372) | Conditional memory module with $O(1)$ n-gram hash lookups offloaded to host RAM/CXL, freeing GPU HBM for reasoning. | Strong validation of RACHIS's "Rachis Core in VRAM + Knowledge in RAM/SSD" split; RACHIS adds user-divergent caching and JIT skills. |
| **Titans** | Behrouz et al. (Google Research) | [arXiv:2501.00663](https://arxiv.org/abs/2501.00663) | Pairs short-term attention with a neural long-term memory module updated dynamically at test time. | Validates test-time neural memory; RACHIS isolates persistent adaptation into sleep-time verified user deltas to avoid live poisoning. |
| **Text-to-LoRA** | Charakorn et al. (Sakana AI, ICML 2025) | [arXiv:2506.06105](https://arxiv.org/abs/2506.06105) | Meta-learned hypernetwork synthesizes task-specific LoRA weights from natural-language task descriptions in one forward pass. | Serves as the foundation for RACHIS's Stage 2 **JIT Weight Compiler** on cold-cache misses. |
| **Drag-and-Drop LLMs (DnD)** | Liang et al. (Jun 2025) | [arXiv:2506.16406](https://arxiv.org/abs/2506.16406) | Prompt-conditioned hyper-convolutional decoder maps unlabeled prompts directly to LoRA weights in seconds. | Confirms prompt-to-LoRA synthesis is well-established; RACHIS focuses on the caching/OS layer rather than claiming to invent hypernetworks. |
| **Lory** | Zhong et al. (COLM 2024) | [arXiv:2405.03133](https://arxiv.org/abs/2405.03133) | Causal segment routing splits token streams into fixed segments, enabling prompt/sequence-level expert persistence. | Prior art for segment-level MoE routing; RACHIS builds a user-level topic graph & OS hierarchy above segment routing. |
| **FlashMoE** | Edge MoE Systems (Jan 2026) | [arXiv:2601.17063](https://arxiv.org/abs/2601.17063) | ML-based cache replacement and block-level staging for SSD-backed edge MoE inference. | Establishes SSD-backed cache replacement; RACHIS adds user-history & weighted semantic topic-graph prefetching. |
| **Cache-Aware Joint Router Adaptation** | Memory-Efficient MoE (Sep 2026) | [arXiv:2609.04895](https://arxiv.org/abs/2609.04895) | Post-training framework jointly adapting routers/backbones for cache reuse during batch-1 offloaded decoding. | Closely adjacent to our `EXP-012`–`EXP-014` ablations; confirms cache-aware router post-training is an active 2026 line. |
| **Edge0** | Serving 35B MoEs from SSD (Sep 2026) | [arXiv:2609.18063](https://arxiv.org/abs/2609.18063) | Streams 35B MoEs from SSD in ~3 GiB active memory via trained per-layer 1-step prerouters + unmerged recovery LoRA. | **Critical prior art:** Solves low-level SSD expert prefetching without hard expert amputation; RACHIS layers *above* Edge0-style streaming rather than reinventing it. |
| **Stepped MoE** | Apple Research (Oct 2026) | [arXiv:2610.07348](https://arxiv.org/abs/2610.07348) | Segment-level routing every $S$ tokens with configurable elastic inference complexity for on-device bandwidth limits. | Directly establishes elastic segment-level MoE routing; RACHIS extends elasticity to user-level VRAM budget sliders & topic-graph pre-warming. |
| **Spatio-Temporal Expert Prefetching / PreScope** | Zhao et al. (2025–2026) | arXiv (2025–2026) | Predicts correlated expert paths across adjacent layers and tokens to overlap PCIe DMA with compute. | Operates purely at 1-layer/1-token expert level; RACHIS adds a *macro-level* weighted topic graph (`CS <-> Math <-> Linux`) conditioned on multi-turn chat history & user personality. |
| **TIES-Merging** | Yadav et al. (NeurIPS 2023) | [arXiv:2306.01708](https://arxiv.org/abs/2306.01708) | Training-free merging of task deltas via Trim, Elect Sign, and Disjoint Merge to reduce interference. | Used by RACHIS's Weight MMU when multi-domain prompts force overlapping adapter slots. |

---

## 2. Architectural Comparison Matrix

| System / Work | Active VRAM Footprint | Paging Granularity (SSD/RAM) | On-the-Fly Weight Adaptation | Mid-Generation Self-Fetching | User-Divergent Personalization | Multi-Skill Composition |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **LLM in a Flash** | Medium–High (fits base + window) | Per-layer / Neuron window | None (static base weights) | None | None | N/A (single model) |
| **PowerInfer** | Variable (hot neurons pinned) | Static hot/cold neuron split | None (static profiling) | None | None | N/A (single model) |
| **PEER** | Low active FLOPs, large expert table | Per-token micro-expert | None at inference | Implicit token routing | None | Per-token mixture |
| **Memory Layers / Engram** | Core Transformer in VRAM, tables in RAM | Per-token $O(1)$ memory lookup | Static (or edit-only extensions) | Implicit lookup | Minimal / global tables | Shared backbone |
| **Titans** | Backbone + neural memory state | Context / sequence stream | Test-time memory updates | Continuous sequence memory | Session-level state | Shared memory module |
| **Text-to-LoRA** | Base model + generated LoRA | Single adapter per prompt | **Yes** (single-pass hypernetwork) | None | Task-prompt conditioned | Single synthesized LoRA |
| **RACHIS (Proposed)** | **2.5–4.0 GB target** (Rachis Core + Slots) | **Coarse prompt/session pages** (L1/L2/L3) | **Yes** (JIT hypernetwork + sleep-time consolidation) | **Yes** (`<NEED_SKILL>` page faults) | **Yes** (Shadow-Confidence + private deltas) | **Yes** (Slot separation + TIES-Merge / Staged) |

---

## 3. Honest Novelty Audit: What Exists vs. What RACHIS Uniquely Contributes

An honest audit of 2024–2026 literature shows that **the low-level mechanics of SSD MoE streaming, segment-level routing, and text-to-LoRA synthesis are already solved by dedicated systems**:
- **SSD MoE Streaming & Segment Routing:** *Edge0* (`arXiv:2609.18063`), *Stepped MoE* (`arXiv:2610.07348`), *Lory* (`arXiv:2405.03133`), *FlashMoE* (`arXiv:2601.17063`), and *Cache-Aware Joint Router Adaptation* (`arXiv:2609.04895`) already address low-level SSD expert prefetching, segment routing, and recovery LoRAs.
- **On-the-Fly Adapter Generation:** *Text-to-LoRA* (`arXiv:2506.06105`) and *Drag-and-Drop LLMs* (`arXiv:2506.16406`) already establish prompt-to-LoRA hypernetworks.
- **Micro-Level Co-Activation Prefetching:** *PreScope* and *Spatio-Temporal Expert Prefetching* already correlate experts across adjacent layers.

RACHIS therefore **does not claim to invent SSD offloading, segment routing, or hypernetworks**. Instead, RACHIS sits **one abstraction layer above** those engines as a **Personal Semantic Memory OS**, targeting three genuinely under-explored gaps:

1. **History- & Personality-Aware Weighted Topic-Graph Waiter (`CS <-> Math <-> Linux`):** Existing MoE prefetchers only inspect the current hidden state 1 layer/token ahead. RACHIS tracks multi-turn chat history, user personality/bio, and an adaptive **weighted semantic topic graph** whose edge weights evolve per user (`record_topic_transition`), pre-warming related topics into L1/L2 *before* the user pivots—and isolating unrelated chat history on sharp topic shifts to stop context poisoning.
2. **Shadow-Confidence Personalization with Canonical Convergence ("How Do I Fish?" Paradox):** Formalizes how two local instances (Person A vs. Person B) diverge in fast local cache priors on high-entropy ambiguous queries while converging identically on explicit cross-domain prompts, combined with model-initiated `<NEED_SKILL>` page faults and verified sleep-time consolidation.
3. **Elastic User-Controlled VRAM Scaling Over Semantic Neighborhoods:** Translates a user-chosen VRAM budget (`4 / 8 / 12 / 24 GB`) directly into how many weighted graph-neighbor pages remain resident in L1 VRAM vs. warm in L2 RAM vs. cold on L3 SSD, scaling smoothly from low-VRAM laptops to desktop GPUs without changing the underlying model.

---

## 4. Formal Falsifiable Research Hypotheses (H1–H4)

Every claim in RACHIS must survive empirical testing in [04_experiment_roadmap.md](04_experiment_roadmap.md). If any hypothesis fails, we revise the architecture rather than tuning narratives around it.

- **H1 — VRAM-to-Capability Ratio:**  
  A pinned 3B–4B quantized Rachis Core coupled with coarse-grained paged domain skills recovers **$\ge 85\%$** of a 30B+ dense baseline's domain-specific accuracy while keeping peak active GPU VRAM **$\le 4.0\text{ GB}$**.
- **H2 — Elimination of SSD Thrashing:**  
  Coarse prompt/session-level 3-tier paging (L1/L2/L3) plus speculative typing prefetch keeps steady-state token generation throughput within **$\le 10\%$** of pure VRAM-resident inference, outperforming per-token SSD weight streaming by **$\ge 5\times$** on consumer NVMe hardware.
- **H3 — Divergent Personalization Without Filter-Bubble Lock-In:**  
  Two independently cached instances (**Person A** vs. **Person B**) achieve **lower TTFT** and **$\ge 20\%$ higher implicit-intent alignment** on ambiguous queries matched to their profile, while converging to **$\ge 95\%$ semantic answer equivalence** on explicit cross-domain prompts (paying only a one-time cold-miss penalty).
- **H4 — Anti-Interference & Anti-Poisoning Stability:**  
  Combining layer-slot separation / TIES-Merging with offline **verified sleep-time consolidation** limits base reasoning regression to **$< 2\%$** across **100+ adaptation cycles** and prevents measurable degradation on multi-skill hybrid prompts compared to naive LoRA addition.
