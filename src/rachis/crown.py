from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import RachisConfig
from .personalization import UserProfile
from .security import safe_child_path, validate_safe_id

if TYPE_CHECKING:
    from .mmu import WeightMMU


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "for", "from",
    "how", "i", "in", "is", "it", "me", "my", "of", "on", "or", "should", "the",
    "this", "to", "use", "using", "via", "what", "when", "where", "which", "who",
    "why", "will", "with", "without", "you", "your",
}


def _tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9_]+", text.lower()) if t not in STOPWORDS and len(t) > 1]


@dataclass
class SkillDescriptor:
    """Metadata describing a Semantic Page / LoRA skill stored in L3."""

    skill_id: str
    name: str
    slot_type: str  # "domain" (Slot 0) or "procedural" (Slot 1)
    description: str
    keywords: list[str] = field(default_factory=list)

    def to_document(self) -> str:
        kw = " ".join(self.keywords)
        return f"{self.name} {self.description} {kw}"


@dataclass
class MountPlan:
    """Routing decision produced by Crown's 2-tier Waiter and Shadow-Confidence Gate."""

    primary_skill: str
    secondary_skills: list[str]
    prefetch_skills: list[str]
    composition_mode: str  # "single" | "slot_separated" | "ties_merge"
    personal_affinity: float
    global_entropy: float
    disambiguation_hint: str | None
    tier_used: str
    routing_ms: float
    global_scores: dict[str, float]
    combined_scores: dict[str, float]


def default_stage1_skills() -> list[SkillDescriptor]:
    """Return the canonical 5-skill Stage 1 library."""
    return [
        SkillDescriptor(
            skill_id="outdoors_fishing",
            name="Outdoors & River Fishing",
            slot_type="domain",
            description=(
                "Freshwater river angling, fly fishing, selecting rod weight, reel drag, "
                "monofilament line, knots, live bait, artificial lures, hooks, casting "
                "techniques, trout water temperature, and reading river currents."
            ),
            keywords=[
                "fish",
                "fishing",
                "river",
                "trout",
                "rod",
                "reel",
                "bait",
                "lure",
                "hook",
                "cast",
                "angling",
                "stream",
                "water",
                "lake",
            ],
        ),
        SkillDescriptor(
            skill_id="cybersec_phishing",
            name="Cybersecurity & Email Phishing Defense",
            slot_type="domain",
            description=(
                "Email security analysis, phishing and spear-phishing mechanics, informally "
                "referred to as fishing for credentials, spoofed sender headers, SPF DKIM "
                "DMARC verification, social engineering lures, pretexting, and malicious links."
            ),
            keywords=[
                "phish",
                "phishing",
                "fish",
                "fishing",
                "email",
                "spoof",
                "spf",
                "dkim",
                "dmarc",
                "credentials",
                "social",
                "engineering",
                "lure",
                "cybersecurity",
                "inbox",
            ],
        ),
        SkillDescriptor(
            skill_id="python_data",
            name="Python Data & Scripting",
            slot_type="procedural",
            description=(
                "Writing clean Python scripts, pandas DataFrames, CSV/JSON log parsing, "
                "matplotlib charts, anomaly detection pipelines, and CLI utilities."
            ),
            keywords=[
                "python",
                "pandas",
                "script",
                "dataframe",
                "csv",
                "json",
                "jsonl",
                "stream",
                "memory",
                "file",
                "plot",
                "numpy",
                "detect",
                "analyze",
                "code",
            ],
        ),
        SkillDescriptor(
            skill_id="rust_systems",
            name="Rust Systems & CLI Engineering",
            slot_type="procedural",
            description=(
                "Writing memory-safe Rust CLI tools, Cargo crates, serde CSV/JSON parsers, "
                "async tokio pipelines, error handling, and high-throughput file I/O."
            ),
            keywords=[
                "rust",
                "cargo",
                "parser",
                "cli",
                "serde",
                "csv",
                "crate",
                "tokio",
                "systems",
                "compile",
                "binary",
            ],
        ),
        SkillDescriptor(
            skill_id="cooking_nutrition",
            name="Culinary & Nutrition",
            slot_type="domain",
            description=(
                "Home cooking techniques, pan searing salmon and meats without sticking, "
                "stainless steel and cast iron skillets, seasoning ratios, baking temperatures, "
                "macronutrient planning, meal prep, and kitchen food safety."
            ),
            keywords=[
                "cook",
                "cooking",
                "recipe",
                "bake",
                "sear",
                "salmon",
                "pan",
                "skillet",
                "nutrition",
                "protein",
                "kitchen",
                "meal",
                "ingredient",
            ],
        ),
    ]


class CrownRouter:
    """Crown 2-tier Waiter with Shadow-Confidence Ambiguity Gate."""

    def __init__(
        self,
        skills: list[SkillDescriptor] | None = None,
        config: RachisConfig | None = None,
    ) -> None:
        self.config = config or RachisConfig()
        self.skills = list(skills) if skills is not None else default_stage1_skills()
        self._rebuild_indexes()

    def _rebuild_indexes(self) -> None:
        """Build or refresh Crown's BM25 + word/char TF-IDF indexes."""
        self.skill_map: dict[str, SkillDescriptor] = {s.skill_id: s for s in self.skills}
        self._docs = [s.to_document() for s in self.skills]
        self._tokenized_docs = [_tokenize(doc) for doc in self._docs]

        self._bm25 = BM25Okapi(self._tokenized_docs)
        self._word_vec = TfidfVectorizer(
            ngram_range=(1, 2), sublinear_tf=True, stop_words="english"
        )
        self._word_matrix = self._word_vec.fit_transform(self._docs)
        self._char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self._char_matrix = self._char_vec.fit_transform(self._docs)

    def register_skill(
        self,
        descriptor: SkillDescriptor,
        persist_dir: Path | None = None,
    ) -> None:
        """Dynamically register or update a Semantic Page in Crown and persist its metadata."""
        self.skills = [s for s in self.skills if s.skill_id != descriptor.skill_id]
        self.skills.append(descriptor)
        self._rebuild_indexes()
        if persist_dir is not None:
            safe_id = validate_safe_id(descriptor.skill_id, label="skill_id")
            skill_dir = safe_child_path(Path(persist_dir), safe_id)
            skill_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "skill_id": safe_id,
                "name": descriptor.name,
                "slot_type": descriptor.slot_type,
                "description": descriptor.description,
                "keywords": descriptor.keywords,
            }
            safe_child_path(skill_dir, "skill_descriptor.json").write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )

    def load_persisted_skills(self, l3_dir: Path) -> list[str]:
        """Load any JIT-compiled skill_descriptor.json files from l3_dir into Crown."""
        l3_path = Path(l3_dir)
        if not l3_path.exists():
            return []
        loaded: list[str] = []
        for desc_file in sorted(l3_path.glob("*/skill_descriptor.json")):
            adapter_file = desc_file.parent / "adapter_model.safetensors"
            if not adapter_file.exists():
                continue
            data = json.loads(desc_file.read_text(encoding="utf-8"))
            desc = SkillDescriptor(
                skill_id=data["skill_id"],
                name=data["name"],
                slot_type=data.get("slot_type", "procedural"),
                description=data["description"],
                keywords=list(data.get("keywords", [])),
            )
            self.skills = [s for s in self.skills if s.skill_id != desc.skill_id]
            self.skills.append(desc)
            loaded.append(desc.skill_id)
        if loaded:
            self._rebuild_indexes()
        return loaded

    def _compute_global_probs(
        self, prompt: str
    ) -> tuple[np.ndarray, np.ndarray, float, float, float]:
        tokens = _tokenize(prompt)
        bm25_raw = np.array(self._bm25.get_scores(tokens), dtype=np.float64)
        bm25_max = float(np.max(bm25_raw))
        bm25_norm = bm25_raw / bm25_max if bm25_max > 1e-9 else np.zeros_like(bm25_raw)

        word_q = self._word_vec.transform([prompt])
        word_sim = cosine_similarity(word_q, self._word_matrix).ravel()
        word_sim_max = float(np.max(word_sim))

        char_q = self._char_vec.transform([prompt])
        char_sim = cosine_similarity(char_q, self._char_matrix).ravel()

        raw = 0.50 * bm25_norm + 0.35 * word_sim + 0.15 * char_sim
        temperature = 0.22
        logits = (raw - np.max(raw)) / temperature
        exp_logits = np.exp(logits)
        probs = exp_logits / np.sum(exp_logits)

        # Compute normalized Shannon entropy over the top-3 skills.
        top_k = min(3, len(probs))
        top_probs = np.sort(probs)[::-1][:top_k]
        top_probs = top_probs / np.sum(top_probs)
        entropy = -float(np.sum(top_probs * np.log(top_probs + 1e-12)))
        norm_entropy = entropy / math.log(top_k) if top_k > 1 else 0.0
        return raw, probs, float(np.clip(norm_entropy, 0.0, 1.0)), bm25_max, word_sim_max

    def resolve_skill_alias(
        self,
        requested_tag: str,
        exclude_skills: set[str] | None = None,
    ) -> str | None:
        """Resolve an exact or model-invented <NEED_SKILL> tag to a canonical skill ID."""
        tag = requested_tag.strip().lower()
        excluded = exclude_skills or set()
        if tag in self.skill_map:
            return None if tag in excluded else tag

        tag_clean = tag.replace("_", " ").replace("-", " ")
        tag_tokens = [t for t in re.findall(r"[a-z0-9]+", tag_clean) if len(t) > 1]
        char_q = self._char_vec.transform([tag_clean])
        char_sims = cosine_similarity(char_q, self._char_matrix).ravel()

        best_id: str | None = None
        best_score = 0.0
        for i, skill in enumerate(self.skills):
            if skill.skill_id in excluded:
                continue
            id_parts = set(skill.skill_id.lower().split("_"))
            vocab = id_parts | {k.lower() for k in skill.keywords}
            overlap = 0.0
            for t in tag_tokens:
                if t in id_parts:
                    overlap += 0.65
                elif t in vocab or any(t.startswith(v[:4]) or v.startswith(t[:4]) for v in vocab if len(v) >= 4 and len(t) >= 4):
                    overlap += 0.40
            score = overlap + 0.50 * float(char_sims[i])
            if score > best_score:
                best_score = score
                best_id = skill.skill_id

        return best_id if best_score >= 0.25 else None

    def _tier2_disambiguate(
        self,
        prompt: str,
        probs: np.ndarray,
        user_profile: UserProfile,
    ) -> np.ndarray:
        """Tier 2 refinement: boosts explicit multi-keyword procedural/domain anchors."""
        tokens = set(_tokenize(prompt))
        refined = probs.copy()
        for idx, skill in enumerate(self.skills):
            kw_overlap = len(tokens.intersection(set(skill.keywords)))
            if kw_overlap > 0:
                refined[idx] += 0.08 * min(kw_overlap, 3)
            # Slight tie-breaker toward user affinity if margin remains tight.
            refined[idx] += 0.05 * user_profile.get_prior(skill.skill_id)
        refined = refined / np.sum(refined)
        return refined

    _CONTEXT_FOLLOWUP_CUES = {
        "install",
        "installs",
        "update",
        "upgrade",
        "system",
        "package",
        "packages",
        "error",
        "errors",
        "log",
        "logs",
        "script",
        "code",
        "parse",
        "fix",
        "gui",
        "cli",
        "it",
        "that",
        "this",
        "conflict",
        "conflicts",
    }

    def route(
        self,
        prompt: str,
        user_profile: UserProfile,
        context_hint: str | None = None,
    ) -> MountPlan:
        """Score skills, apply Shadow-Confidence Gate, and build a MountPlan."""
        t0 = time.perf_counter()
        raw, probs, global_entropy, bm25_max, word_sim_max = self._compute_global_probs(prompt)

        # If no semantic page has lexical overlap, check optional context_hint on task/follow-up cues.
        if (
            bm25_max < self.config.base_core_min_bm25
            and word_sim_max < self.config.base_core_min_word_sim
        ):
            prompt_words = set(re.findall(r"[a-z0-9_]+", prompt.lower()))
            promoted = False
            if context_hint and prompt_words.intersection(self._CONTEXT_FOLLOWUP_CUES):
                c_raw, c_probs, c_ent, c_bm25, c_word = self._compute_global_probs(
                    f"{prompt} {context_hint}"
                )
                if c_bm25 >= self.config.base_core_min_bm25 or c_word >= self.config.base_core_min_word_sim:
                    raw, probs, global_entropy = c_raw, c_probs, c_ent
                    promoted = True

            if not promoted:
                routing_ms = (time.perf_counter() - t0) * 1000.0
                global_scores = {
                    self.skills[i].skill_id: float(probs[i]) for i in range(len(self.skills))
                }
                return MountPlan(
                    primary_skill="base_core",
                    secondary_skills=[],
                    prefetch_skills=[],
                    composition_mode="base_only",
                    personal_affinity=0.0,
                    global_entropy=global_entropy,
                    disambiguation_hint=None,
                    tier_used="Tier1(base_core)",
                    routing_ms=routing_ms,
                    global_scores=global_scores,
                    combined_scores=global_scores,
                )

        sorted_idx = np.argsort(probs)[::-1]
        margin = float(probs[sorted_idx[0]] - probs[sorted_idx[1]]) if len(sorted_idx) > 1 else 1.0
        tier_used = "Tier1"
        if margin < self.config.tier1_margin_threshold:
            probs = self._tier2_disambiguate(prompt, probs, user_profile)
            sorted_idx = np.argsort(probs)[::-1]
            tier_used = "Tier1+Tier2"

        global_scores = {
            self.skills[i].skill_id: float(probs[i]) for i in range(len(self.skills))
        }

        # Shadow-Confidence Gate: personal prior scales up when global entropy is high.
        combined_arr = np.zeros_like(probs)
        gate_gain = self.config.personal_affinity_weight * (0.15 + 0.85 * global_entropy)
        for i, skill in enumerate(self.skills):
            prior = user_profile.get_prior(skill.skill_id)
            combined_arr[i] = probs[i] + prior * gate_gain

        ranked = np.argsort(combined_arr)[::-1]
        primary_idx = int(ranked[0])
        primary_skill = self.skills[primary_idx]
        combined_scores = {
            self.skills[i].skill_id: float(combined_arr[i]) for i in range(len(self.skills))
        }

        # Detect multi-skill hybrid prompt (e.g., domain + procedural skill both strongly present).
        secondary_skills: list[str] = []
        top_raw = max(float(np.max(raw)), 1e-9)
        for idx in ranked[1:]:
            candidate = self.skills[int(idx)]
            rel_raw = float(raw[int(idx)]) / top_raw
            if candidate.slot_type != primary_skill.slot_type and rel_raw >= 0.45:
                secondary_skills.append(candidate.skill_id)
                break

        composition_mode = "single"
        if secondary_skills:
            sec_desc = self.skill_map[secondary_skills[0]]
            composition_mode = (
                "slot_separated" if sec_desc.slot_type != primary_skill.slot_type else "ties_merge"
            )

        # Prefetch top non-mounted global runners-up into L2 RAM when entropy is high.
        mounted_set = {primary_skill.skill_id, *secondary_skills}
        prefetch_skills = [
            self.skills[int(idx)].skill_id
            for idx in sorted_idx
            if self.skills[int(idx)].skill_id not in mounted_set
        ][:2]

        disambiguation_hint: str | None = None
        if global_entropy >= self.config.ambiguity_entropy_threshold and prefetch_skills:
            alt_name = self.skill_map[prefetch_skills[0]].name
            disambiguation_hint = (
                f"Ambiguous query (H={global_entropy:.2f}); answered via personal prior "
                f"and prefetched '{alt_name}'."
            )

        routing_ms = (time.perf_counter() - t0) * 1000.0
        return MountPlan(
            primary_skill=primary_skill.skill_id,
            secondary_skills=secondary_skills,
            prefetch_skills=prefetch_skills,
            composition_mode=composition_mode,
            personal_affinity=user_profile.get_prior(primary_skill.skill_id),
            global_entropy=global_entropy,
            disambiguation_hint=disambiguation_hint,
            tier_used=tier_used,
            routing_ms=routing_ms,
            global_scores=global_scores,
            combined_scores=combined_scores,
        )

    def speculative_prefetch(
        self,
        partial_text: str,
        user_profile: UserProfile,
        mmu: "WeightMMU",
        top_k: int = 2,
    ) -> list[str]:
        """Stage top-k candidate L3 skills into L2 RAM while user is typing."""
        plan = self.route(partial_text, user_profile)
        candidates = [plan.primary_skill, *plan.secondary_skills, *plan.prefetch_skills]
        staged: list[str] = []
        for skill_id in candidates:
            if skill_id not in staged:
                mmu.prefetch_to_l2(skill_id)
                staged.append(skill_id)
            if len(staged) >= top_k:
                break
        return staged
