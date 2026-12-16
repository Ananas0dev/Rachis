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

## 3. What Is Genuinely Novel? (The Unification Gap)

Prior work solves individual pieces of the local-AI bottleneck in separate silos:
- **Systems papers** (*LLM in a Flash*, *PowerInfer*) optimize static weight streaming, but cannot synthesize new skills or personalize over time.
- **Memory architectures** (*Engram*, *Memory Layers*, *Titans*) decouple factual storage from reasoning, but do not provide an OS-style local cache hierarchy with user-specific weight divergence.
- **Adapter synthesis** (*Text-to-LoRA*) generates weights from text, but lacks a multi-tier paging engine, mid-generation fault recovery, or safe continuous personalization.

RACHIS targets **three specific unbridged gaps**:

1. **Prompt-Level Semantic Weight Paging with Speculative Prefetching:** Instead of paying NVMe read penalties on every token (which makes standard MoE offloading slow), RACHIS aligns storage blocks with **semantic skill boundaries** and prefetches L3 $\rightarrow$ L2 during user typing.
2. **Model-Initiated `<NEED_SKILL>` Page Faults with KV-Cache Continuity:** Existing dynamic LoRA servers assume the router knows every required skill *before* generation starts. RACHIS enables the frozen Rachis Core to pause mid-stream, request missing capabilities via `<NEED_SKILL>`, and resume without discarding its KV cache.
3. **Shadow-Confidence Personalization + Verified Sleep-Time Weight Consolidation:** Formalizes how two instances (Person A vs. Person B) can diverge in fast local priors (*"How do I fish?"* $\rightarrow$ river vs. phishing) while staying convergent on explicit queries and immune to live hallucination poisoning.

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
