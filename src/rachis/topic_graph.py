"""Heuristic topic co-activation graph, topic-shift history isolation, and elastic slot budgets.

NOTE: ``SemanticTopicGraph`` is a lightweight heuristic combining a small hand-authored
default prior edge table (``DEFAULT_BASE_EDGES``) with per-user EMA transition counts.
It is NOT a learned embedding or external knowledge graph.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .personalization import UserProfile

_CONTENT_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "define", "do",
    "does", "explain", "for", "from", "give", "how", "i", "in", "is", "it", "its", "me",
    "my", "of", "on", "or", "please", "tell", "that", "the", "this", "to", "use", "using",
    "what", "whats", "when", "where", "which", "who", "whos", "why", "will", "with",
    "would", "you", "your", "about", "mean", "means", "stand", "stands",
}

_FRESH_ENTITY_RE = re.compile(
    r"^\s*(?:what\s+is|what's|whats|who\s+is|who's|whos|explain|define|tell\s+me\s+about)\b",
    flags=re.IGNORECASE,
)


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9_]+", text.lower())
        if len(tok) > 1 and tok not in _CONTENT_STOPWORDS
    }


@dataclass(frozen=True)
class ElasticVRAMBudget:
    """Translates a user-configured VRAM cap (GB) into L1/L2 Semantic Page residency."""

    vram_gb: float
    l1_page_slots: int
    l2_ram_slots: int
    tier_label: str

    @classmethod
    def from_vram_gb(cls, vram_gb: float) -> "ElasticVRAMBudget":
        gb = max(2.0, float(vram_gb))
        if gb <= 4.5:
            return cls(vram_gb=gb, l1_page_slots=1, l2_ram_slots=3, tier_label="laptop_4gb")
        if gb <= 8.5:
            return cls(vram_gb=gb, l1_page_slots=2, l2_ram_slots=5, tier_label="mainstream_8gb")
        if gb <= 14.0:
            return cls(vram_gb=gb, l1_page_slots=4, l2_ram_slots=8, tier_label="desktop_12gb")
        return cls(vram_gb=gb, l1_page_slots=8, l2_ram_slots=12, tier_label="workstation_24gb")


DEFAULT_BASE_EDGES: dict[tuple[str, str], float] = {
    ("python_data", "math_algorithms"): 0.80,
    ("python_data", "rust_systems"): 0.65,
    ("python_data", "linux_systemd"): 0.55,
    ("linux_systemd", "arch_pacman"): 0.85,
    ("arch_pacman", "arch_aur"): 0.90,
    ("linux_systemd", "cybersec_phishing"): 0.55,
    ("cybersec_phishing", "python_data"): 0.50,
    ("math_algorithms", "rust_systems"): 0.55,
    ("outdoors_fishing", "cooking_nutrition"): 0.55,
    ("cybersec_phishing", "arch_pacman"): 0.35,
}


class SemanticTopicGraph:
    """Lightweight heuristic co-activation graph (hand-authored priors + EMA transition counts)."""

    def __init__(self, base_edges: dict[tuple[str, str], float] | None = None) -> None:
        self.base_edges: dict[str, dict[str, float]] = {}
        pairs = base_edges if base_edges is not None else DEFAULT_BASE_EDGES
        for (a, b), w in pairs.items():
            self.base_edges.setdefault(a, {})[b] = float(w)
            self.base_edges.setdefault(b, {})[a] = float(w)

    def base_weight(self, a: str, b: str) -> float:
        if a == b:
            return 1.0
        return float(self.base_edges.get(a, {}).get(b, 0.0))

    def edge_weight(self, a: str, b: str, profile: UserProfile | None = None) -> float:
        """Blend static semantic relatedness (0.55) with personal learned transitions (0.45)."""
        if a == b:
            return 1.0
        if not a or not b or a == "base_core" or b == "base_core":
            return 0.0
        b_w = self.base_weight(a, b)
        p_w = 0.0
        if profile is not None:
            p_fwd = profile.topic_edges.get(a, {}).get(b, 0.0)
            p_rev = profile.topic_edges.get(b, {}).get(a, 0.0)
            p_w = max(float(p_fwd), 0.7 * float(p_rev))
        return round(min(1.0, 0.55 * b_w + 0.45 * p_w), 4)

    def top_neighbors(
        self,
        skill_id: str,
        all_skill_ids: list[str],
        profile: UserProfile | None = None,
        top_k: int = 5,
    ) -> list[tuple[str, float]]:
        scored = [
            (cand, self.edge_weight(skill_id, cand, profile))
            for cand in all_skill_ids
            if cand != skill_id and cand != "base_core"
        ]
        scored = [(c, w) for c, w in scored if w > 0.0]
        scored.sort(key=lambda kv: kv[1], reverse=True)
        return scored[:top_k]

    def rank_prefetch_candidates(
        self,
        active_skill: str,
        history_skills: list[str],
        profile: UserProfile,
        all_skill_ids: list[str],
    ) -> list[tuple[str, float]]:
        """Score non-active pages using Weighted Graph + Multi-Turn History + User Profile."""
        # Exponentially decayed affinity from recent chat turns + their graph neighbors
        hist_scores: dict[str, float] = {sid: 0.0 for sid in all_skill_ids}
        recent = [s for s in history_skills[-6:] if s and s != "base_core"]
        for age, h_sid in enumerate(reversed(recent)):
            decay = 0.70**age
            for cand in all_skill_ids:
                if cand == "base_core":
                    continue
                link = 1.0 if cand == h_sid else self.edge_weight(h_sid, cand, profile)
                hist_scores[cand] = max(hist_scores.get(cand, 0.0), decay * link)

        ranked: list[tuple[str, float]] = []
        for cand in all_skill_ids:
            if cand == active_skill or cand == "base_core":
                continue
            graph_score = (
                self.edge_weight(active_skill, cand, profile)
                if active_skill and active_skill != "base_core"
                else 0.0
            )
            hist_score = hist_scores.get(cand, 0.0)
            prof_prior = profile.get_prior(cand)
            total = 0.50 * graph_score + 0.30 * hist_score + 0.20 * prof_prior
            ranked.append((cand, round(total, 4)))

        ranked.sort(key=lambda kv: kv[1], reverse=True)
        return ranked

    def should_isolate_history(
        self,
        prev_skill: str | None,
        curr_skill: str,
        prompt_text: str,
        prev_prompt_text: str | None,
        profile: UserProfile | None = None,
    ) -> tuple[bool, str]:
        """Detect sharp topic shifts so unrelated earlier turns cannot poison the next answer."""
        if not prev_prompt_text:
            return False, ""

        prev_toks = _content_tokens(prev_prompt_text)
        curr_toks = _content_tokens(prompt_text)
        has_overlap = len(prev_toks & curr_toks) > 0

        if (
            prev_skill
            and curr_skill
            and prev_skill != "base_core"
            and curr_skill != "base_core"
            and prev_skill != curr_skill
        ):
            w = self.edge_weight(prev_skill, curr_skill, profile)
            if w < 0.25 and not has_overlap:
                return True, f"low_graph_edge:{prev_skill}->{curr_skill}(w={w:.2f})"

        if not has_overlap and _FRESH_ENTITY_RE.search(prompt_text):
            return True, "fresh_entity_topic_shift"

        return False, ""
