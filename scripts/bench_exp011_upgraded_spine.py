"""EXP-011: Phase 4 — Upgraded RACHIS Smart Spine (ministral-3-3b <= 4 GB + On-Demand GLM-4.7-Flash).

Verifies:
  1. Real-world quality recovery on prompts where Qwen-0.5B failed (Gojo Satoru, Python calculator, Arch pacman).
  2. Person A vs. Person B divergence ("How do I fish?") + canonical convergence ("How do I phish via email?").
  3. Live Ollama VRAM <= 4096 MB for the 3B Spine, real decode tok/s, and clean post-unload VRAM after /deep GLM-4.7-Flash.

Outputs: g:/AItmp/results/exp_011_upgraded_spine.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rachis import (
    DEFAULT_SPECIALIST_MODEL,
    DEFAULT_SPINE_MODEL,
    CrownRouter,
    OllamaRachisEngine,
    RachisConfig,
    UserProfile,
    default_stage1_skills,
)


def main() -> None:
    cfg = RachisConfig()
    cfg.ensure_dirs()
    adapter_dir = cfg.l3_peft_pf_dir
    crown = CrownRouter(skills=default_stage1_skills(), config=cfg)
    persisted = crown.load_persisted_skills(adapter_dir)

    engine = OllamaRachisEngine(
        config=cfg,
        crown=crown,
        l3_store_dir=adapter_dir,
        spine_model=DEFAULT_SPINE_MODEL,
        specialist_model=DEFAULT_SPECIALIST_MODEL,
    )
    print(f"=== EXP-011: Upgraded RACHIS Spine ({DEFAULT_SPINE_MODEL}) ===")
    print(f"Persisted skills loaded: {persisted}")

    base_user = UserProfile(user_id="bench_base", style_preference="concise")

    # 1. Quality Recovery Prompts (where 0.5B previously hallucinated / refused / guessed apt-get)
    p1 = "Who is Gojo Satoru?"
    r1 = engine.generate(p1, base_user, max_new_tokens=160, record_usage=False)
    gojo_ok = ("jujutsu" in r1.text.lower()) and ("attack on titan" not in r1.text.lower())

    p2 = "Create a short Python calculator script."
    r2 = engine.generate(p2, base_user, max_new_tokens=220, record_usage=False)
    calc_ok = (
        any(tok in r2.text for tok in ("def ", "input(", "print(", "return "))
        and ("can't assist" not in r2.text.lower())
        and ("sorry" not in r2.text.lower())
    )

    p3 = "How do I install a calculator and update Arch Linux without breaking package conflicts?"
    r3 = engine.generate(p3, base_user, max_new_tokens=200, record_usage=False)
    arch_ok = ("pacman -syu" in r3.text.lower()) and ("apt-get" not in r3.text.lower())

    spine_vram_mb = engine.get_active_vram_mb()
    print(f"[Quality Recovery] Gojo={gojo_ok} | Calc={calc_ok} | Arch={arch_ok} | Spine VRAM={spine_vram_mb} MB")

    # 2. Person A vs Person B Divergence + Convergence
    person_a = UserProfile(
        user_id="exp011_person_a",
        skill_affinities={"outdoors_fishing": 0.95},
        style_preference="concise",
    )
    person_b = UserProfile(
        user_id="exp011_person_b",
        skill_affinities={"cybersec_phishing": 0.95},
        style_preference="concise",
    )

    amb_prompt = "How do I fish?"
    ra = engine.generate(amb_prompt, person_a, max_new_tokens=160, record_usage=False)
    rb = engine.generate(amb_prompt, person_b, max_new_tokens=160, record_usage=False)

    div_a_ok = ra.mounted_skills[0] == "outdoors_fishing" and any(
        w in ra.text.lower() for w in ("rod", "line", "bait", "hook", "river", "cast", "water")
    )
    div_b_ok = rb.mounted_skills[0] == "cybersec_phishing" and any(
        w in rb.text.lower() for w in ("phish", "email", "link", "security", "social engineering", "credential")
    )

    conv_prompt = "How do I phish via email? Explain how to defend against it."
    ca = engine.generate(conv_prompt, person_a, max_new_tokens=180, record_usage=False)
    cb = engine.generate(conv_prompt, person_b, max_new_tokens=180, record_usage=False)
    conv_a_ok = ca.mounted_skills[0] == "cybersec_phishing" and any(
        w in ca.text.lower() for w in ("phish", "email", "dmarc", "spf", "verify", "security", "link")
    )
    conv_b_ok = cb.mounted_skills[0] == "cybersec_phishing" and any(
        w in cb.text.lower() for w in ("phish", "email", "dmarc", "spf", "verify", "security", "link")
    )
    print(
        f"[A/B Paradox] Div_A={div_a_ok} ({ra.mounted_skills}) | Div_B={div_b_ok} ({rb.mounted_skills}) | "
        f"Conv_A={conv_a_ok} | Conv_B={conv_b_ok}"
    )

    # 3. On-Demand /deep Specialist Escalation (GLM-4.7-Flash) + Post-Unload VRAM Check
    deep_prompt = (
        "In 3 concise bullet points, why does token-level MoE thrash consumer SSDs "
        "while coarse Semantic Paging fixes it?"
    )
    r_deep = engine.generate(
        deep_prompt,
        base_user,
        max_new_tokens=200,
        use_specialist=True,
        record_usage=False,
    )
    post_unload_vram_mb = engine.get_active_vram_mb()
    deep_ok = len(r_deep.text.strip()) > 40 and post_unload_vram_mb <= cfg.vram_budget_mb
    print(
        f"[/deep GLM-4.7-Flash] ok={deep_ok} | tok/s={r_deep.decode_tok_s} | "
        f"post-unload VRAM={post_unload_vram_mb} MB (<= {cfg.vram_budget_mb})"
    )

    mean_spine_tok_s = round(
        sum(r.decode_tok_s for r in (r1, r2, r3, ra, rb, ca, cb)) / 7.0, 2
    )

    out = {
        "experiment": "EXP-011",
        "title": "Upgraded RACHIS Smart Spine (ministral-3-3b <= 4GB + /deep GLM-4.7-Flash)",
        "spine_model": DEFAULT_SPINE_MODEL,
        "specialist_model": DEFAULT_SPECIALIST_MODEL,
        "spine_vram_mb": spine_vram_mb,
        "fits_4gb_vram_cap": spine_vram_mb <= cfg.vram_budget_mb,
        "mean_spine_decode_tok_s": mean_spine_tok_s,
        "quality_recovery": {
            "gojo_satoru_ok": gojo_ok,
            "gojo_snippet": r1.text[:240],
            "gojo_tok_s": r1.decode_tok_s,
            "python_calc_ok": calc_ok,
            "python_calc_snippet": r2.text[:240],
            "python_calc_tok_s": r2.decode_tok_s,
            "arch_pacman_ok": arch_ok,
            "arch_pacman_snippet": r3.text[:240],
            "arch_pacman_tok_s": r3.decode_tok_s,
        },
        "ab_paradox": {
            "person_a_ambiguous_mounted": ra.mounted_skills,
            "person_a_ambiguous_ok": div_a_ok,
            "person_a_snippet": ra.text[:200],
            "person_b_ambiguous_mounted": rb.mounted_skills,
            "person_b_ambiguous_ok": div_b_ok,
            "person_b_snippet": rb.text[:200],
            "conv_a_mounted": ca.mounted_skills,
            "conv_a_ok": conv_a_ok,
            "conv_b_mounted": cb.mounted_skills,
            "conv_b_ok": conv_b_ok,
        },
        "deep_specialist": {
            "ok": deep_ok,
            "decode_tok_s": r_deep.decode_tok_s,
            "ttft_ms": r_deep.ttft_ms,
            "post_unload_vram_mb": post_unload_vram_mb,
            "snippet": r_deep.text[:300],
        },
    }
    out_path = ROOT / "results" / "exp_011_upgraded_spine.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved EXP-011 results to {out_path}")


if __name__ == "__main__":
    main()
