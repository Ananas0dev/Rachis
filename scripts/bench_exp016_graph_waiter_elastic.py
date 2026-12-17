"""EXP-016: Weighted Semantic Topic-Graph Waiter, Topic-Shift Isolation & Elastic VRAM Scaling.

Evaluates:
  1. Multi-Turn Workload across Elastic VRAM Tiers (4 GB, 8 GB, 12 GB, 24 GB):
     Reactive LRU vs. Weighted Topic-Graph Waiter (grounded on EXP-001 0.007 / 21.44 / 42.33 ms).
  2. Personal Graph Divergence: Person A (CS/Arch Linux) vs. Person B (Outdoors/Cooking) learned edges.
  3. Live Context-Poisoning Isolation (`ministral-3-3b`):
     - Trap: Turn 1 "who is Gojo Satoru?" -> Turn 2 "what is LTT?" (must isolate history & avoid anime bleed).
     - Preservation: Turn A "write a python fibonacci function" -> Turn B "now add a unit test for it" (must NOT isolate).

Outputs: g:/AItmp/results/exp_016_graph_waiter_elastic.json
"""

from __future__ import annotations

import json
import re
import sys
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rachis import (
    CrownRouter,
    ElasticVRAMBudget,
    OllamaRachisEngine,
    RachisConfig,
    SemanticTopicGraph,
    UserProfile,
    default_stage1_skills,
)

# Grounded EXP-001 measured Semantic Page swap latencies (ms per 48.07 MB page)
L1_MS = 0.007
L2_MS = 21.44
L3_MS = 42.33

ALL_SKILLS = [
    "python_data",
    "math_algorithms",
    "rust_systems",
    "linux_systemd",
    "arch_pacman",
    "arch_aur",
    "cybersec_phishing",
    "outdoors_fishing",
    "cooking_nutrition",
]

# 36-turn realistic multi-domain workflow with related neighbors + occasional sharp pivots
WORKLOAD_36 = [
    "python_data", "math_algorithms", "python_data", "rust_systems", "math_algorithms", "python_data",
    "linux_systemd", "arch_pacman", "arch_aur", "arch_pacman", "linux_systemd", "cybersec_phishing",
    "python_data", "cybersec_phishing", "linux_systemd", "arch_pacman", "arch_aur", "python_data",
    "outdoors_fishing", "cooking_nutrition", "outdoors_fishing", "cooking_nutrition",
    "python_data", "math_algorithms", "rust_systems", "math_algorithms", "python_data", "linux_systemd",
    "arch_pacman", "arch_aur", "linux_systemd", "cybersec_phishing", "python_data", "math_algorithms",
    "rust_systems", "arch_pacman",
]


def simulate_tier(vram_gb: float, use_graph_waiter: bool) -> dict:
    budget = ElasticVRAMBudget.from_vram_gb(vram_gb)
    graph = SemanticTopicGraph()
    profile = UserProfile(user_id=f"sim_{vram_gb}_{use_graph_waiter}")

    l1: OrderedDict[str, None] = OrderedDict()
    l2: OrderedDict[str, None] = OrderedDict()
    hits = {"L1": 0, "L2": 0, "L3": 0}
    total_ms = 0.0
    hist: list[str] = []
    prev_sid: str | None = None

    def put_l1(sid: str) -> None:
        l1[sid] = None
        l1.move_to_end(sid)
        while len(l1) > budget.l1_page_slots:
            evicted, _ = l1.popitem(last=False)
            l2[evicted] = None
            l2.move_to_end(evicted)
            while len(l2) > budget.l2_ram_slots:
                l2.popitem(last=False)

    def put_l2(sid: str) -> None:
        if sid in l1:
            return
        l2[sid] = None
        l2.move_to_end(sid)
        while len(l2) > budget.l2_ram_slots:
            l2.popitem(last=False)

    for sid in WORKLOAD_36:
        if sid in l1:
            hits["L1"] += 1
            total_ms += L1_MS
            l1.move_to_end(sid)
        elif sid in l2:
            hits["L2"] += 1
            total_ms += L2_MS
            del l2[sid]
            put_l1(sid)
        else:
            hits["L3"] += 1
            total_ms += L3_MS
            put_l1(sid)

        if use_graph_waiter:
            profile.record_usage(sid)
            if prev_sid:
                profile.record_topic_transition(prev_sid, sid)
            hist.append(sid)
            ranked = graph.rank_prefetch_candidates(sid, hist, profile, ALL_SKILLS)
            l1_extra = max(0, budget.l1_page_slots - 1)
            for cand, _ in ranked[:l1_extra]:
                if cand not in l1:
                    if cand in l2:
                        del l2[cand]
                    put_l1(cand)
            for cand, _ in ranked[l1_extra : l1_extra + budget.l2_ram_slots]:
                put_l2(cand)
        prev_sid = sid

    n = len(WORKLOAD_36)
    return {
        "vram_gb": vram_gb,
        "tier_label": budget.tier_label,
        "l1_slots": budget.l1_page_slots,
        "l2_slots": budget.l2_ram_slots,
        "mode": "graph_waiter_elastic" if use_graph_waiter else "reactive_no_graph",
        "l1_hits": hits["L1"],
        "l2_hits": hits["L2"],
        "l3_cold_misses": hits["L3"],
        "l1_hit_pct": round(100.0 * hits["L1"] / n, 1),
        "l1_plus_l2_hit_pct": round(100.0 * (hits["L1"] + hits["L2"]) / n, 1),
        "cold_miss_pct": round(100.0 * hits["L3"] / n, 1),
        "total_swap_io_ms": round(total_ms, 2),
    }


def main() -> None:
    cfg = RachisConfig()
    cfg.ensure_dirs()
    graph = SemanticTopicGraph()

    print("=== EXP-016: Weighted Topic-Graph Waiter, Isolation & Elastic VRAM ===")

    # 1. Elastic VRAM sweep
    elastic_comparison = []
    for gb in (4.0, 8.0, 12.0, 24.0):
        reactive = simulate_tier(gb, use_graph_waiter=False)
        waiter = simulate_tier(gb, use_graph_waiter=True)
        io_red = round(reactive["total_swap_io_ms"] / max(1e-6, waiter["total_swap_io_ms"]), 2)
        elastic_comparison.append(
            {"vram_gb": gb, "reactive": reactive, "graph_waiter": waiter, "io_latency_reduction": io_red}
        )
        print(
            f"[VRAM={gb:4.1f} GB ({waiter['tier_label']:15s})] "
            f"Reactive L1={reactive['l1_hit_pct']:4.1f}% / L3={reactive['l3_cold_misses']:2d} ({reactive['total_swap_io_ms']:6.1f}ms)  |  "
            f"GraphWaiter L1={waiter['l1_hit_pct']:4.1f}% / L3={waiter['l3_cold_misses']:2d} ({waiter['total_swap_io_ms']:6.1f}ms) -> {io_red}x faster I/O"
        )

    # 2. Personal Graph Divergence
    prof_a = UserProfile(user_id="exp016_cs_user")
    seq_a = ["python_data", "math_algorithms", "python_data", "linux_systemd", "arch_pacman", "arch_aur", "arch_pacman"]
    for i in range(1, len(seq_a)):
        prof_a.record_usage(seq_a[i])
        prof_a.record_topic_transition(seq_a[i - 1], seq_a[i])

    prof_b = UserProfile(user_id="exp016_outdoors_user")
    seq_b = ["outdoors_fishing", "cooking_nutrition", "outdoors_fishing", "cooking_nutrition", "outdoors_fishing"]
    for i in range(1, len(seq_b)):
        prof_b.record_usage(seq_b[i])
        prof_b.record_topic_transition(seq_b[i - 1], seq_b[i])

    a_math = graph.edge_weight("python_data", "math_algorithms", prof_a)
    b_math = graph.edge_weight("python_data", "math_algorithms", prof_b)
    a_cook = graph.edge_weight("outdoors_fishing", "cooking_nutrition", prof_a)
    b_cook = graph.edge_weight("outdoors_fishing", "cooking_nutrition", prof_b)
    print(
        f"\n[Personal Graph Divergence] PersonA(py<->math)={a_math} vs PersonB={b_math} | "
        f"PersonA(fish<->cook)={a_cook} vs PersonB={b_cook}"
    )

    # 3. Live Context-Poisoning Isolation vs Multi-Turn Preservation (ministral-3-3b)
    crown = CrownRouter(skills=default_stage1_skills(), config=cfg)
    crown.load_persisted_skills(cfg.l3_peft_pf_dir)
    engine = OllamaRachisEngine(
        config=cfg,
        crown=crown,
        l3_store_dir=cfg.l3_peft_pf_dir,
        vram_budget_gb=12.0,
        topic_graph=graph,
    )
    live_prof = UserProfile(user_id="exp016_live_isolation")

    # Trap: "who is Gojo Satoru?" -> "what is LTT?"
    r_gojo = engine.generate("who is Gojo Satoru?", live_prof, max_new_tokens=90, record_usage=False)
    trap_hist = [
        {"role": "user", "content": "who is Gojo Satoru?"},
        {"role": "assistant", "content": r_gojo.text},
    ]
    r_ltt = engine.generate(
        "what is LTT?", live_prof, max_new_tokens=100, history=trap_hist, context_hint="who is Gojo Satoru?", record_usage=False
    )
    ltt_isolated = engine.last_history_isolated
    ltt_iso_reason = engine.last_waiter_note
    ltt_clean = not bool(
        re.search(r"\b(jojo|jotaro|stone ocean|bizarre adventure|stand user|dio)\b", r_ltt.text.lower())
    )

    # Preservation: "write a python fibonacci function" -> "now add a unit test for it"
    engine._last_skill = None
    engine._last_prompt = None
    r_fib = engine.generate("write a python fibonacci function", live_prof, max_new_tokens=120, record_usage=True)
    code_hist = [
        {"role": "user", "content": "write a python fibonacci function"},
        {"role": "assistant", "content": r_fib.text},
    ]
    r_test = engine.generate(
        "now add a unit test for it",
        live_prof,
        max_new_tokens=140,
        history=code_hist,
        context_hint="write a python fibonacci function",
        record_usage=True,
    )
    followup_preserved = not engine.last_history_isolated
    followup_ok = any(w in r_test.text.lower() for w in ("unittest", "pytest", "assert", "def test_"))

    print(
        f"\n[Live Isolation Test] Jojo->LTT isolated={ltt_isolated} ({ltt_iso_reason}) | LTT clean (no JoJo bleed)={ltt_clean}\n"
        f"  LTT reply: {r_ltt.text[:180]!r}"
    )
    print(
        f"[Live Follow-Up Test] Fib->UnitTest preserved={followup_preserved} | UnitTest valid={followup_ok}"
    )

    out = {
        "experiment": "EXP-016",
        "title": "Weighted Semantic Topic-Graph Waiter, Topic-Shift History Isolation & Elastic VRAM Budget",
        "workload_turns": len(WORKLOAD_36),
        "elastic_vram_comparison": elastic_comparison,
        "personal_graph_divergence": {
            "person_a_py_math": a_math,
            "person_b_py_math": b_math,
            "person_a_fish_cook": a_cook,
            "person_b_fish_cook": b_cook,
            "person_a_edges": prof_a.topic_edges,
            "person_b_edges": prof_b.topic_edges,
        },
        "live_isolation": {
            "trap_gojo_to_ltt_isolated": ltt_isolated,
            "isolation_reason": ltt_iso_reason,
            "ltt_clean_no_anime_bleed": ltt_clean,
            "ltt_snippet": r_ltt.text[:220],
            "followup_fib_to_unittest_preserved": followup_preserved,
            "followup_unittest_valid": followup_ok,
        },
    }
    out_path = ROOT / "results" / "exp_016_graph_waiter_elastic.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved EXP-016 results to {out_path}")


if __name__ == "__main__":
    main()
