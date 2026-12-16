# 03 — Risk Register, Failure Modes & Architectural Invariants

This document acts as the engineering and research pre-mortem for **RACHIS**. Every identified failure mode has a concrete mitigation and a mandatory verification test before advancing stages.

---

## 1. Risk Register

### Risk 1: Multi-Skill Collision (Weight Interference)
- **Severity:** High
- **Failure Mechanism:** Cross-domain prompts (e.g., *"Analyze river trout temperatures and write a Rust CSV parser"*) require multiple adapters simultaneously. Naive linear addition (`Base + LoRA_A + LoRA_B`) introduces sign conflicts and rank interference, degrading syntax, formatting, or domain accuracy.
- **Concrete Mitigation:**
  1. **Layer-Slot Separation:** Isolate *Domain Knowledge* adapters (early/middle MLP layers or external lookup memory) from *Procedural Skills* (attention projections / late layers) and *Personal Style* (low-rank slot).
  2. **Interference-Aware Merging:** When two skills must share layers, merge them in L2 using **TIES-Merging** (Trim, Elect Sign, Disjoint Merge) instead of raw addition.
  3. **Staged Scratchpad Execution (v1 Fallback):** Run Skill A to emit structured intermediate facts into a hidden scratchpad, unmount A, mount Skill B, and synthesize the final answer.
- **Verification Test:** Measure accuracy and format-validity drop on 50 multi-domain hybrid prompts comparing `Single Skill`, `Naive Sum (A + B)`, `TIES-Merged (A, B)`, and `Staged Scratchpad`. Pass threshold: interference drop $< 5\%$ vs. single-domain baselines.

---

### Risk 2: The "Dumb Waiter" Trap (Misrouting & Confident Hallucination)
- **Severity:** High
- **Failure Mechanism:** If the lightweight Crown (Waiter) misclassifies an ambiguous prompt (*"How do I cast a line?"* $\rightarrow$ loads *Theater* instead of *Fishing*), the Rachis Core runs without the needed knowledge and confidently hallucinates. Making Crown too large defeats the 2–4 GB VRAM budget.
- **Concrete Mitigation:**
  1. **Crown (2-Tier Waiter):** Tier 1 (CPU bi-encoder + BM25 + LRU prior, $<5\text{ ms}$) handles clear queries; Tier 2 (0.5B–1B disambiguator) wakes only on low-margin queries.
  2. **Model-Triggered `<NEED_SKILL>` Page Faults:** Train/prompt the Rachis Core to recognize missing domain primitives and emit `<NEED_SKILL: domain, reason>` mid-stream rather than guessing.
- **Verification Test:** Inject 30 adversarial/mismatched initial mounts (deliberately giving the Rachis Core the wrong skill first) and measure the **Page-Fault Recovery Rate** (target: Rachis Core triggers `<NEED_SKILL>` and recovers the correct answer in $\ge 85\%$ of traps).

---

### Risk 3: VRAM/SSD Thrashing & KV-Cache Invalidation
- **Severity:** Critical
- **Failure Mechanism:** Swapping weights per token over NVMe SSD (~5–7 GB/s vs. VRAM ~400+ GB/s) collapses generation speed. Additionally, mutating base model layers mid-conversation invalidates the existing **KV cache**, forcing expensive full-history re-prefill.
- **Concrete Mitigation:**
  1. **Pin the Rachis Core, Swap Only Thin Deltas:** Keep the 2.5–3.0 GB Reasoning Spine frozen in L1 VRAM; swap only 40–100 MB skill deltas across L1 $\leftrightarrow$ L2 $\leftrightarrow$ L3.
  2. **3-Tier Hierarchy + Speculative Typing Prefetch:** Stage L3 $\rightarrow$ L2 RAM asynchronously while the user types, so prompt-time activation only crosses PCIe (L2 $\rightarrow$ L1).
  3. **Base KV-Anchor Preservation:** Compute and cache prompt prefix keys/values on the immutable Rachis Core so delta swaps only affect subsequent tokens (or require lightweight delta re-projection at most).
- **Verification Test:** Benchmark TTFT and tokens/sec across (a) pure VRAM baseline, (b) simulated per-token SSD swapping, and (c) RACHIS 3-tier prompt-level paging with random topic switches every turn. Verify no KV-cache full recomputation on domain switches.

---

### Risk 4: Small-Core Reasoning Ceiling (Knowledge $\neq$ IQ)
- **Severity:** High
- **Failure Mechanism:** Even with 100 GB of perfect factual knowledge modules, a 3B–4B Rachis Core has limited per-token FLOPs and may fail on complex multi-hop logic, debugging, or planning compared to a 30B–70B dense model.
- **Concrete Mitigation:**
  1. **Trade Time for VRAM (Test-Time Compute):** Enforce structured verification/scratchpad chains on high-entropy tasks before final emission.
  2. **De-Trivia the Core:** Ensure Stage 3 / curated Rachis Core checkpoints prioritize logic, instruction following, and tool use rather than memorizing trivia.
  3. **Recurrent Layer Looping (Stage 3 Exploration):** Evaluate passing hidden states through core reasoning layers 2–4× on hard tokens without increasing VRAM.
- **Verification Test:** Evaluate the pinned 3B–4B Rachis Core + paged skills against (a) a standalone 3B–4B dense model and (b) a 30B+ dense model on reasoning + domain benchmarks (e.g., GSM8K/ARC-style logic + domain QA) to quantify where knowledge paging helps vs. where raw reasoning depth bottlenecks.

---

### Risk 5: Weight Poisoning & Filter-Bubble Lock-In
- **Severity:** High
- **Failure Mechanism:** Continuous on-the-fly training on unverified model outputs creates self-reinforcing hallucination loops (model collapse) and catastrophic forgetting of core formatting/coding skills. Over-aggressive personal priors can also trap Person A in an echo chamber on ambiguous prompts.
- **Concrete Mitigation:**
  1. **Zero Live Unverified Backprop:** Live sessions only store non-destructive JIT cache entries or read-only context; permanent weight updates happen **only** during idle sleep cycles.
  2. **Verified-Signal Gate:** Sleep-time consolidation accepts *only* externally verified training pairs (passing unit tests, explicit user corrections, deterministic tool checks, explicit positive feedback).
  3. **Versioned Deltas + Canary Rollback:** Commit personal updates as `git`-like snapshots (`user_delta_vN`) and auto-rollback if a 20-prompt canary suite (reasoning, JSON, instruction adherence) drops by $> 2\%$.
  4. **Shadow-Confidence Ambiguity Gate:** When Global Entropy $H_{\text{global}}$ is high (e.g., *"How do I fish?"*), answer with the personal prior while prefetching the #2 global meaning and surfacing a subtle disambiguation option.
- **Verification Test:** Run a 100-cycle simulated drift test mixing good verified sessions and injected bad outputs; confirm Canary Rollback catches poisoned updates and Person A still converges $\ge 95\%$ with Person B on explicit *"how to phish via email"* queries.

---

### Risk 6: The "Chicken-and-Egg" Compute Wall (Stage 3 Scaling Risk)
- **Severity:** Medium–High
- **Failure Mechanism:** Training a novel 30B "locality-regularized semantic paging + hypernetwork" model from scratch requires cluster-scale compute unavailable during early prototyping. Attempting to build Stage 3 before validating Stages 1 and 2 stalls the project.
- **Concrete Mitigation:**
  - Strict **3-Stage Escalation**: Prove the OS/Waiter/Caching/Divergence mechanics on off-the-shelf quantized 3B–4B models first (Stage 1), add JIT hypernetwork synthesis next (Stage 2), and run Stage 3 locality-training experiments at compact research scale (e.g., 0.5B active / 3–5B total) once Stages 1–2 produce clear empirical baselines.
- **Verification Test:** Gate Stage 2 start on passing all Stage 1 H2/H3 metrics; gate Stage 3 compute spend on Stage 2 showing viable cold-miss JIT quality.

---

### Risk 7: Privacy Leakage & Cross-User Contamination
- **Severity:** Medium
- **Failure Mechanism:** If locally learned user habits or PII accidentally leak into shared/exported Semantic Pages or JIT adapters, sharing skills between Person A and Person B compromises privacy.
- **Concrete Mitigation:**
  - Hard physical and cryptographic boundary between **Global Signed Pages** (read-only, shareable), **Domain JIT Cache** (task-scoped, stripped of user identifiers), and **Private User Deltas** (encrypted at rest, strictly local-only, never exported with skill packs).
- **Verification Test:** Audit exported skill bundles to confirm zero personal delta weights or session-derived PII strings exist in global/shared artifacts.

---

## 2. Hard Design Invariants (Non-Negotiable Rules)

When writing runtime or training code, **never violate** these five invariants:

1. **Invariant 1 — Immutable Rachis Core:** Base Reasoning Spine weights are read-only during inference and sleep consolidation; all adaptation occurs strictly in detached delta slots or external lookup tables.
2. **Invariant 2 — KV-Cache Anchor:** Swapping L1 delta slots must never invalidate the Rachis Core's prompt prefix KV cache without an explicit page-fault checkpoint.
3. **Invariant 3 — Coarse I/O Alignment:** L3 NVMe SSD reads occur strictly at the Semantic Page / Adapter level (prompt/session boundaries or `<NEED_SKILL>` faults), **never** per-token.
4. **Invariant 4 — Verified Consolidation Only:** Persistent weight updates to Private User Deltas require an explicit verification signal and must pass the canary regression gate before activation.
5. **Invariant 5 — Reproducible Divergence:** Given identical Rachis Core + L3 library, any behavioral difference between Person A and Person B must be 100% attributable to inspectable, versioned local cache/delta state.
