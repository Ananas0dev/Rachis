from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .security import safe_child_path, validate_safe_id


@dataclass
class UserProfile:
    """Tracks exponentially decayed local skill priors and versioned user delta state."""

    user_id: str
    skill_affinities: dict[str, float] = field(default_factory=dict)
    interaction_count: int = 0
    delta_version: int = 0
    delta_history: list[dict] = field(default_factory=list)
    style_preference: str = "concise"
    onboarded: bool = False
    bio: str = ""
    topic_edges: dict[str, dict[str, float]] = field(default_factory=dict)

    def record_usage(self, skill_id: str, weight: float = 1.0, decay: float = 0.85) -> None:
        """Update decayed usage affinities after a skill mount."""
        for existing_id in list(self.skill_affinities.keys()):
            self.skill_affinities[existing_id] *= decay
        self.skill_affinities[skill_id] = self.skill_affinities.get(skill_id, 0.0) + weight
        self.interaction_count += 1

    def record_topic_transition(self, prev_skill: str, curr_skill: str, lr: float = 0.25) -> None:
        """Strengthen personalized transition weights between real skills across turns."""
        if (
            not prev_skill
            or not curr_skill
            or prev_skill == "base_core"
            or curr_skill == "base_core"
            or prev_skill == curr_skill
        ):
            return
        row_fwd = self.topic_edges.setdefault(prev_skill, {})
        old_fwd = float(row_fwd.get(curr_skill, 0.0))
        row_fwd[curr_skill] = round(min(1.0, (1.0 - lr) * old_fwd + lr), 4)

        row_rev = self.topic_edges.setdefault(curr_skill, {})
        old_rev = float(row_rev.get(prev_skill, 0.0))
        rev_lr = 0.5 * lr
        row_rev[prev_skill] = round(min(1.0, (1.0 - rev_lr) * old_rev + rev_lr), 4)

    def get_prior(self, skill_id: str) -> float:
        """Return normalized affinity prior in [0, 1] for a given skill."""
        if not self.skill_affinities:
            return 0.0
        total = sum(max(0.0, v) for v in self.skill_affinities.values())
        if total <= 0.0:
            return 0.0
        return max(0.0, self.skill_affinities.get(skill_id, 0.0)) / total

    def save(self, directory: Path) -> Path:
        """Persist profile metadata to local JSON storage."""
        safe_user_id = validate_safe_id(self.user_id, label="user_id")
        directory.mkdir(parents=True, exist_ok=True)
        path = safe_child_path(directory, f"{safe_user_id}.json")
        payload = {
            "user_id": safe_user_id,
            "skill_affinities": self.skill_affinities,
            "interaction_count": self.interaction_count,
            "delta_version": self.delta_version,
            "delta_history": self.delta_history,
            "style_preference": self.style_preference,
            "onboarded": self.onboarded,
            "bio": self.bio,
            "topic_edges": self.topic_edges,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, directory: Path, user_id: str) -> "UserProfile":
        """Load an existing profile or initialize a fresh one."""
        safe_user_id = validate_safe_id(user_id, label="user_id")
        path = safe_child_path(directory, f"{safe_user_id}.json")
        if not path.exists():
            return cls(user_id=safe_user_id)
        data = json.loads(path.read_text(encoding="utf-8"))
        raw_edges = data.get("topic_edges", {})
        parsed_edges = {
            str(k): {str(nk): float(nv) for nk, nv in v.items()}
            for k, v in raw_edges.items()
            if isinstance(v, dict)
        }
        return cls(
            user_id=data["user_id"],
            skill_affinities={k: float(v) for k, v in data.get("skill_affinities", {}).items()},
            interaction_count=int(data.get("interaction_count", 0)),
            delta_version=int(data.get("delta_version", 0)),
            delta_history=list(data.get("delta_history", [])),
            style_preference=str(data.get("style_preference", "concise")),
            onboarded=bool(data.get("onboarded", False)),
            bio=str(data.get("bio", "")),
            topic_edges=parsed_edges,
        )


@dataclass
class VerifiedExperience:
    """Candidate session tuple emitted for offline sleep-time consolidation."""

    prompt: str
    response: str
    skill_id: str
    verified: bool
    signal_source: str


@dataclass
class ConsolidationReport:
    """Audit output of an offline sleep-time consolidation cycle."""

    accepted_count: int
    rejected_unverified_count: int
    baseline_canary_score: float
    candidate_canary_score: float
    committed: bool
    rolled_back: bool
    resulting_version: int
    reason: str


class SleepConsolidator:
    """Consolidates routing prior affinities with canary regression rollback.

    NOTE: This operates strictly on ``UserProfile.skill_affinities`` (lightweight JSON
    routing priors). It does NOT train, update, or roll back neural network weights.
    """

    def __init__(self, canary_max_regression: float = 0.02) -> None:
        self.canary_max_regression = canary_max_regression

    def consolidate(
        self,
        profile: UserProfile,
        experiences: list[VerifiedExperience],
        baseline_canary_score: float,
        canary_fn: Callable[[dict[str, float]], float],
        candidate_delta: dict[str, float] | None = None,
        verifier_fn: Callable[[VerifiedExperience], bool] | None = None,
    ) -> ConsolidationReport:
        """Filter experiences, evaluate canary suite, and commit or roll back routing priors.

        When ``verifier_fn`` is supplied, every experience must pass ``verifier_fn(exp)``
        instead of trusting the raw ``exp.verified`` boolean flag alone.
        """
        if verifier_fn is not None:
            verified_items = [exp for exp in experiences if bool(verifier_fn(exp))]
        else:
            verified_items = [exp for exp in experiences if exp.verified]
        rejected_count = len(experiences) - len(verified_items)

        if not verified_items:
            return ConsolidationReport(
                accepted_count=0,
                rejected_unverified_count=rejected_count,
                baseline_canary_score=baseline_canary_score,
                candidate_canary_score=baseline_canary_score,
                committed=False,
                rolled_back=False,
                resulting_version=profile.delta_version,
                reason="No verified experiences to consolidate.",
            )

        delta_update = dict(candidate_delta or {})
        if not delta_update:
            for exp in verified_items:
                delta_update[exp.skill_id] = delta_update.get(exp.skill_id, 0.0) + 0.1

        affinities_snapshot = dict(profile.skill_affinities)
        interaction_snapshot = profile.interaction_count
        try:
            candidate_score = float(canary_fn(delta_update))
        except Exception:
            profile.skill_affinities = affinities_snapshot
            profile.interaction_count = interaction_snapshot
            raise
        regression = baseline_canary_score - candidate_score

        if regression > self.canary_max_regression:
            profile.skill_affinities = affinities_snapshot
            profile.interaction_count = interaction_snapshot
            profile.delta_history.append(
                {
                    "version": profile.delta_version,
                    "action": "rollback",
                    "accepted_verified": len(verified_items),
                    "rejected_unverified": rejected_count,
                    "baseline_canary": baseline_canary_score,
                    "candidate_canary": candidate_score,
                    "regression": regression,
                }
            )
            return ConsolidationReport(
                accepted_count=len(verified_items),
                rejected_unverified_count=rejected_count,
                baseline_canary_score=baseline_canary_score,
                candidate_canary_score=candidate_score,
                committed=False,
                rolled_back=True,
                resulting_version=profile.delta_version,
                reason=(
                    f"Canary regression {regression:.4f} exceeded max "
                    f"{self.canary_max_regression:.4f}; rolled back routing priors to v{profile.delta_version}."
                ),
            )

        for exp in verified_items:
            profile.record_usage(exp.skill_id, weight=0.5, decay=0.95)
        profile.delta_version += 1
        profile.delta_history.append(
            {
                "version": profile.delta_version,
                "action": "commit",
                "accepted_verified": len(verified_items),
                "rejected_unverified": rejected_count,
                "baseline_canary": baseline_canary_score,
                "candidate_canary": candidate_score,
                "regression": regression,
            }
        )
        return ConsolidationReport(
            accepted_count=len(verified_items),
            rejected_unverified_count=rejected_count,
            baseline_canary_score=baseline_canary_score,
            candidate_canary_score=candidate_score,
            committed=True,
            rolled_back=False,
            resulting_version=profile.delta_version,
            reason=f"Committed routing-prior delta v{profile.delta_version} (canary={candidate_score:.4f}).",
        )
