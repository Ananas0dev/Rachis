from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from .crown import CrownRouter
from .mmu import WeightMMU
from .personalization import UserProfile


@dataclass
class OnboardingResult:
    """Summary of a user's Cold-Start Onboarding Interview and L2 RAM pre-warming."""

    user_id: str
    seeded_affinities: dict[str, float]
    prewarmed_skills: list[str]
    prewarm_ms: float
    style_preference: str


class OnboardingInterview:
    """Friendly 3-question first-session interview to solve Day-1 cold starts."""

    QUESTIONS: list[str] = [
        "1) What topics, hobbies, or work areas do you focus on most day-to-day?",
        "2) Any specific tools, languages, or workflows you want kept warm in RAM (e.g., Rust, Python, fishing, email security, cooking)?",
        "3) Preferred answer style — [1] concise (default), [2] guided step-by-step, or [3] code-first:",
    ]

    @staticmethod
    def _normalize_style(choice: str) -> str:
        low = choice.strip().lower()
        if low in {"2", "guided", "step-by-step", "detailed"}:
            return "guided"
        if low in {"3", "code", "code-first"}:
            return "code-first"
        return "concise"

    @classmethod
    def apply_answers(
        cls,
        user_id: str,
        answers_text: str,
        style_choice: str,
        crown: CrownRouter,
        mmu: WeightMMU,
        profiles_dir: Path,
        prewarm_top_k: int = 2,
    ) -> tuple[UserProfile, OnboardingResult]:
        """Score interview answers, seed UserProfile priors, and pre-warm top skills into L2 RAM."""
        profile = UserProfile(user_id=user_id)
        style = cls._normalize_style(style_choice)
        profile.style_preference = style
        profile.onboarded = True
        cleaned_bio = " ".join(answers_text.strip().split())
        profile.bio = cleaned_bio[:220]

        raw, probs, _, bm25_max, word_sim_max = crown._compute_global_probs(answers_text)
        seeded: dict[str, float] = {}
        if bm25_max > 0.0 or word_sim_max > 0.0:
            ranked_indices = sorted(range(len(crown.skills)), key=lambda i: float(raw[i]), reverse=True)
            top_raw = max(float(raw[ranked_indices[0]]), 1e-9)
            for idx in ranked_indices:
                rel = float(raw[idx]) / top_raw
                if rel >= 0.35:
                    sid = crown.skills[idx].skill_id
                    weight = round(max(0.5, 3.0 * rel), 2)
                    profile.record_usage(sid, weight=weight, decay=0.95)
                    seeded[sid] = round(float(probs[idx]), 4)

        t0 = time.perf_counter()
        prewarmed: list[str] = []
        for sid in list(seeded.keys())[:prewarm_top_k]:
            if mmu.page_path(sid).exists():
                mmu.prefetch_to_l2(sid)
                prewarmed.append(sid)
        prewarm_ms = (time.perf_counter() - t0) * 1000.0

        profile.save(profiles_dir)
        return profile, OnboardingResult(
            user_id=user_id,
            seeded_affinities=seeded,
            prewarmed_skills=prewarmed,
            prewarm_ms=round(prewarm_ms, 2),
            style_preference=style,
        )

    @classmethod
    def run_interactive(
        cls,
        user_id: str,
        crown: CrownRouter,
        mmu: WeightMMU,
        profiles_dir: Path,
    ) -> tuple[UserProfile, OnboardingResult]:
        """Run the 3-question onboarding interview in an interactive terminal."""
        print(f"\n=== RACHIS First-Session Interview ({user_id}) ===")
        print("Quick 3-question setup so RACHIS pre-warms the right Semantic Pages in RAM.\n")
        ans1 = input(f"{cls.QUESTIONS[0]}\n> ").strip()
        ans2 = input(f"{cls.QUESTIONS[1]}\n> ").strip()
        ans3 = input(f"{cls.QUESTIONS[2]}\n> ").strip()
        combined = f"{ans1} {ans2}".strip() or "general"
        profile, res = cls.apply_answers(
            user_id=user_id,
            answers_text=combined,
            style_choice=ans3,
            crown=crown,
            mmu=mmu,
            profiles_dir=profiles_dir,
        )
        print(
            f"\nProfile '{user_id}' ready | style={res.style_preference} | "
            f"seeded={res.seeded_affinities} | prewarmed L2={res.prewarmed_skills} ({res.prewarm_ms:.2f} ms)\n"
        )
        return profile, res
