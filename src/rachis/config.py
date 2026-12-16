from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class RachisConfig:
    """Configuration for the RACHIS Stage 1 runtime and memory hierarchy."""

    workspace_root: Path = Path(r"g:\AItmp")
    hf_cache_dir: Path = Path(r"g:\AItmp\.hf_cache")
    l3_store_dir: Path = Path(r"g:\AItmp\skill_store\l3_ssd")
    l3_peft_dir: Path = Path(r"g:\AItmp\skill_store\l3_peft")
    l3_peft_pf_dir: Path = Path(r"g:\AItmp\skill_store\l3_peft_pf")
    profiles_dir: Path = Path(r"g:\AItmp\skill_store\profiles")
    results_dir: Path = Path(r"g:\AItmp\results")
    spine_model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"

    # Strict active VRAM ceiling enforced across benchmarks (MB).
    vram_budget_mb: float = 4096.0
    l1_max_slots: int = 2
    l2_max_pages: int = 8

    # Crown routing & Shadow-Confidence Gate parameters.
    ambiguity_entropy_threshold: float = 0.60
    personal_affinity_weight: float = 0.35
    tier1_margin_threshold: float = 0.12
    base_core_min_word_sim: float = 0.08
    base_core_min_bm25: float = 0.25

    # Merging & sleep-time consolidation safety thresholds.
    ties_trim_density: float = 0.25
    canary_max_regression: float = 0.02

    def ensure_dirs(self) -> None:
        """Create workspace directories without touching external drives."""
        for directory in (
            self.hf_cache_dir,
            self.l3_store_dir,
            self.l3_peft_dir,
            self.l3_peft_pf_dir,
            self.profiles_dir,
            self.results_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
