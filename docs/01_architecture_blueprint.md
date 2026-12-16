# 01 — Technical Architecture Blueprint (RACHIS)

> **Project Name:** **RACHIS** (*Routing-Aware Coarse Hierarchical Intelligent Spine*).  
> **Note on Numbers:** All memory sizes, transfer speeds, and latency figures below are **design targets** for a consumer 4–6 GB VRAM PC unless explicitly labeled as measured results in [04_experiment_roadmap.md](04_experiment_roadmap.md).

---

## 1. High-Level System Architecture

RACHIS separates **immutable core reasoning** (kept hot in GPU VRAM) from **domain knowledge, procedural skills, and personal adaptation** (paged across RAM and NVMe SSD at the prompt/session level).

```mermaid
flowchart TD
    U["User Prompt and Typing Stream"] --> W1["Crown Tier 1: CPU Embedding + BM25 + Personal LRU Prior"]
    U -.->|"Speculative Prefetch While Typing"| L3["L3 NVMe SSD: 30-100 GB Cold Semantic Pages + Hypernetwork"]

    W1 -->|"High Confidence"| GATE["Crown Shadow-Confidence Ambiguity Gate"]
    W1 -->|"Low Confidence"| W2["Crown Tier 2: 0.5B-1B Disambiguator"]
    W2 --> GATE

    GATE -->|"Mount / Prefetch Plan"| MMU["Weight MMU: 3-Tier Cache Controller"]

    subgraph L1["L1 GPU VRAM: 4-6 GB Total Budget"]
        CORE["Rachis Core: Pinned Frozen Reasoning Spine 2.5-3.0 GB"]
        KV["Protected KV Cache Anchor"]
        SLOTS["Active Delta Slots + Scratchpad: 0.5-1.0 GB"]
    end

    subgraph L2["L2 System RAM: 8-32 GB Warm Pool"]
        WARM["Warm Semantic Pages + TIES Merge Buffer"]
        USER_RAM["Decrypted Private User Deltas"]
    end

    L3 -->|"Cold Load or JIT Compile"| L2
    L2 -->|"PCIe DMA Swap (5-15 ms)"| SLOTS
    MMU --> SLOTS

    CORE <-->|"Forward Pass + Delta Hooks"| SLOTS
    CORE -->|"Gap Detected: Emit NEED_SKILL"| PF["Page-Fault Handler: Pause, Preserve KV, Mount Skill B"]
    PF --> MMU
    PF -->|"Resume Generation"| CORE

    CORE -->|"Final Output + Verified Signals"| SLEEP["Idle Sleep-Time Consolidator"]
    SLEEP -->|"Versioned Private Delta Update"| L3
```

---

## 2. Memory Budget & Latency Targets

Target hardware baseline: **4–6 GB GPU VRAM**, **16–32 GB System RAM**, **NVMe Gen4 SSD (~5–7 GB/s sequential read)**.

| Memory Tier / Operation | Target Capacity / Payload | Target Latency | Notes & Rationale |
| :--- | :--- | :--- | :--- |
| **L1: Rachis Core (Frozen Spine)** | 2.5–3.0 GB (4-bit quantized 3B–4B core) | Pinned (0 ms load) | Never evicted; preserves KV-cache validity across skill swaps. |
| **L1: KV Cache + Activations** | 0.5–1.0 GB | Resident | Preserved across `<NEED_SKILL>` faults because Rachis Core weights never move. |
| **L1: Active Delta Slots** | 2–4 slots × 40–100 MB (160–400 MB total) | 0 ms on L1 hit | Separate slots for *Domain Knowledge*, *Procedural Skill*, and *Personal Delta*. |
| **L1: Crown Tier 2 (Optional)** | 0.4–0.8 GB (or CPU-offloaded) | ~10–25 ms | Invoked only when Crown Tier 1 confidence falls below threshold. |
| **L2: Warm Semantic Pages (RAM)** | 8–32 GB | ~5–15 ms (L2 $\rightarrow$ L1) | 40–100 MB delta transferred over PCIe Gen4 (~12–25 GB/s effective). |
| **L3: Cold Semantic Pages (SSD)** | 30–100 GB | ~25–60 ms (L3 $\rightarrow$ L2/L1) | Contiguous coarse-grained pages; prefetched into L2 while typing. |
| **JIT Cold-Miss Compilation** | 40–80 MB synthesized delta | ~1–3 s (one-time) | Hypernetwork forward pass on unseen domain; cached to L2/L3 afterward. |

---

## 3. Component Specifications

### Subsystem 1: Rachis Core (Frozen Reasoning Spine, L1 Pinned)
- **Role:** Acts as the permanent operating kernel for syntax, multi-step planning, instruction following, tool invocation, and `<NEED_SKILL>` self-awareness.
- **Immutability Invariant:** The Rachis Core's base parameters are strictly read-only at runtime.
  - **Why:** If base weights changed on every prompt, the active conversation's **KV cache** would become mathematically invalid, forcing full prompt re-prefill. Keeping the core frozen lets RACHIS swap thin adapter deltas while preserving conversation state.
- **Breaking the Small-Model IQ Ceiling:** Because a 3B–4B core has fewer FLOPs per token than a 70B dense model, RACHIS trades **time** (not VRAM) on hard reasoning steps via:
  - **Structured Test-Time Compute:** Dedicated scratchpad reasoning phases before final response emission.
  - **Recurrent Layer Looping (Planned/Experimental):** Re-evaluating core middle reasoning blocks 2–4× on high-entropy tokens to expand effective reasoning depth with zero additional VRAM footprint.

### Subsystem 2: Crown (2-Tier Waiter & Shadow-Confidence Gate)
**Crown** (the 2-tier "Waiter") decides *what* weights must sit in L1 before generation begins, minimizing both routing error and routing overhead.

- **Crown Tier 1 (CPU, Target <5 ms):**
  - Runs an ultra-lightweight sentence embedding lookup + BM25 lexical index over all L2/L3 Semantic Page descriptors, combined with the user's exponentially decayed **Personal LRU Prior**.
  - Handles ~80% of single-domain or repeat-session prompts without touching the GPU.
- **Crown Tier 2 (0.5B–1B Disambiguator, Target 10–25 ms):**
  - Wakes up only when Tier 1's top-1 vs. top-2 margin is narrow or unknown terms appear.
  - Outputs a structured **Mount Plan**: `{primary_skills, secondary_prefetch, composition_mode}`.
- **Shadow-Confidence Ambiguity Gate:**
  For every prompt $x$, Crown computes two signals:
  1. **Personal Cache Affinity ($A_{\text{user}}$):** Cosine similarity and recency weight against the user's warm L1/L2 skills.
  2. **Global Semantic Entropy ($H_{\text{global}}$):** Normalized Shannon entropy across the top-$k$ distinct domain clusters in the global L3 index.

  | Condition | Example | Gate Decision |
  | :--- | :--- | :--- |
  | High $A_{\text{user}}$, Low $H_{\text{global}}$ | Person A asks *"Best fly rod weight for trout?"* | **Instant L1/L2 Mount:** Answer immediately using Outdoors skill. |
  | High $A_{\text{user}}$, High $H_{\text{global}}$ | Person A asks *"How do I fish?"* | **Primary + Background Prefetch:** Mount Person A's Outdoors skill for primary response, **quietly prefetch** the #2 global cluster (Email Phishing) into L2, and surface a lightweight disambiguation note if ambiguity exceeds threshold $\tau_H$. |
  | Low $A_{\text{user}}$, Low $H_{\text{global}}$ | Person A asks *"How do I phish via email?"* | **Cold Miss / JIT Path:** Bypass personal prior, load Cybersecurity page from L3 (or JIT-compile), pay one-time cold latency, and return the canonical domain answer. |

### Subsystem 3: 3-Tier Semantic Paging Hierarchy (L1 / L2 / L3)
- **Coarse-Grained Prompt/Session Paging:** Unlike token-level Mixture-of-Experts (which switches experts at every token and chokes on SSD bandwidth), RACHIS treats a **Semantic Page** (40–100 MB contiguous bundle of LoRA deltas and/or key-value memory entries) as the atomic unit of I/O.
- **Eviction Policy:** Modified **LRU-K + Frequency Decay** across L1 and L2. Warm pages evicted from L1 remain resident in L2 RAM until RAM pressure forces eviction.
- **Keystroke-Triggered Speculative Prefetching:** While the user is still typing a prompt in the client UI, a debounced Crown Tier 1 pass predicts the top-2 candidate L3 pages and asynchronously stages them into L2 RAM—hiding NVMe seek/read latency before the user hits Enter.

### Subsystem 4: Self-Triggered Page-Fault Protocol (`<NEED_SKILL>`)
Even a smart Waiter will occasionally misclassify a prompt or miss a mid-answer domain pivot (e.g., *"Explain trout stream temperature, then write a Rust CLI to parse CSV logs"*).

```mermaid
sequenceDiagram
    participant User
    participant Crown as "Crown (2-Tier Waiter)"
    participant Core as "L1 Rachis Core + KV Cache"
    participant MMU as "Weight MMU (L1/L2/L3)"

    User->>Crown: "Analyze river temp data and write a Rust parser"
    Crown->>MMU: Mount Skill A ("Hydrology / Fishing")
    MMU-->>Core: Activate Skill A in L1 Slot 1
    Core->>User: Stream hydrology analysis...
    Note over Core: Mid-generation gap detected for Rust syntax
    Core-->>MMU: Emit control token "<NEED_SKILL: rust_cli>"
    MMU->>MMU: Preserve Core KV Cache; Load Skill B from L2/L3
    alt Orthogonal Slots Available
        MMU-->>Core: Mount Skill B in L1 Slot 2 (Slot-Separated)
    else Slot Contention
        MMU-->>Core: Apply TIES-Merge or Staged Scratchpad Swap
    end
    Core->>User: Resume seamless generation of Rust CLI code
```

- **Slot-Based Anti-Collision Design:**
  - *Slot 0 (Domain Knowledge):* Targets middle/early MLP layers or external key-value memory lookups.
  - *Slot 1 (Procedural / Syntax Skill):* Targets attention projections and late layers (code, formatting, tone).
  - *Slot 2 (Personal Delta):* Lightweight rank-4/8 user style and workflow preferences.
- **Fallback Composition:** When two skills target overlapping layers, RACHIS either applies **TIES-Merging** (trimming redundant updates and resolving sign conflicts) in the L2 merge buffer or executes a **two-beat staged scratchpad** (Skill A writes domain facts to a temporary context block $\rightarrow$ Skill A unmounts $\rightarrow$ Skill B formats/codes the final output).

### Subsystem 5: JIT Weight Compiler & Sleep-Time Personalizer
RACHIS explicitly separates **fast online adaptation** from **safe offline consolidation**:

1. **Online Cold-Miss Path (3-Tier Synthesis Spectrum):**
   - **Tier A — Zero-Step QR-SVD HyperLoRA (`< 400 ms` measured):** When a cold task lies inside the span of existing basis Semantic Pages, `LayerwiseHyperNet` encodes the task via the frozen Spine (layer-6 hidden state), predicts per-layer basis weights (`0.39 ms`), and projects the weighted LoRA sum back to rank-$r$ via GPU reduced QR-SVD (`11.21 ms` compute; `362 ms` total including PEFT adapter creation) with zero gradient steps (`EXP-007`).
   - **Tier B — Subspace-Scaled `HyperInit` Micro-Compile (`~2.3–3.8 s` measured):** When a cold task introduces out-of-span constants or novel syntax, the QR-SVD synthesis initializes the principal subspace `A` with damped `B` (`scale = 0.15`) and executes 6 rapid gradient micro-steps—outperforming both cold zero-init and full-scale hyper-init (`EXP-007`).
   - **Tier C — Teacher-Distilled Cold JIT (`~20 s` measured):** When no user-provided spec exists, `JITSkillCompiler` wakes a local teacher model (releasing teacher VRAM via `keep_alive=0`) to distill a 5-pair curriculum and compile a persistent PEFT Semantic Page (`EXP-006`).
2. **Offline Sleep-Time Consolidation (Verified Personalization):**
   - **Never run live backpropagation on raw, unverified chat logs.** Doing so risks hallucination reinforcement and catastrophic forgetting.
   - Instead, sessions emit **Candidate Experience Tuples** tagged with **Verification Signals** (e.g., code passed unit tests, user accepted/upvoted output, explicit user correction, or deterministic tool success).
   - During idle PC hours ("sleep time"), the consolidator replays only *verified* tuples against the isolated **Private User Delta**, commits a `git`-style versioned snapshot (`user_delta_vN`), and evaluates a small **canary regression suite** (base reasoning + JSON/code formatting). If regression exceeds 2%, the snapshot automatically rolls back.

### Subsystem 6: Cold-Start Onboarding Interview Protocol
To avoid Day-1 ambiguity before a new user has built up session history, RACHIS supports an optional, friendly **3–5 question first-session interview** (run once per user profile, e.g., Person A vs. Person B):

1. **Seed Initial Skill Affinities ($A_{\text{user}}$):** Converts the user's stated interests, profession, and common workflows into explicit initial priors on `UserProfile` before their first ambiguous prompt.
2. **Pre-Warm L2 RAM:** Asynchronously stages the user's top 2–3 predicted Semantic Pages from L3 NVMe SSD into L2 System RAM so initial real queries hit warm PCIe transfer speeds immediately.
3. **Capture Communication Preferences:** Records baseline formatting/depth preferences (e.g., concise CLI snippets vs. guided step-by-step explanations) into the initial `v0` Private User Delta without modifying the frozen Rachis Core.

---

## 4. Data Separation & Security Boundary

| Store | Mutability | Trust / Isolation Model | Contents |
| :--- | :--- | :--- | :--- |
| **Rachis Core (Frozen Spine)** | Immutable (Read-Only) | Cryptographically hashed base weights | Core logic, language, `<NEED_SKILL>` protocol |
| **Global Semantic Pages (L3)** | Read-Only (Packaged Updates) | Signed skill pages | Domain packs, Hypernetwork compiler weights |
| **JIT Cache (L2/L3)** | Append / LRU-Evict | Sandboxed per-domain tags | Locally compiled adapters from cold misses |
| **Private User Deltas** | Sleep-Time Versioned Writes | Locally encrypted, never synced by default | Personal priors, style, workflow muscle memory |
