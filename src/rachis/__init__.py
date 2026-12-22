"""RACHIS: Routing-Aware Coarse Hierarchical Intelligent Spine."""

from __future__ import annotations

import importlib
from typing import Any

from .config import RachisConfig
from .nvme_runtime import NVMePagedRachisRuntime, export_rachis_bundle
from .personalization import SleepConsolidator, UserProfile, VerifiedExperience
from .security import SAFE_ID_RE, safe_child_path, validate_safe_id
from .topic_graph import ElasticVRAMBudget, SemanticTopicGraph
from .v04_swap_engine import (
    PackedInt4ExpertBank,
    RachisV04FragmentMoE,
    RachisV04LM,
    SpineEagleDraftHead,
    TokenMoEV04,
    calibrate_entropy_threshold,
    detect_runtime_env,
    evaluate_hardware_matrix,
    measure_lookahead_hit_rate,
    pack_int4_symmetric,
    speculative_generate_exact_v04,
    unpack_int4_symmetric,
)

# Optional/legacy Stage 1-2 exports loaded lazily so core v0.4 research code works
# without requiring peft, transformers, safetensors, rank_bm25, or scikit-learn.
_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "SkillDescriptor": (".crown", "SkillDescriptor"),
    "MountPlan": (".crown", "MountPlan"),
    "CrownRouter": (".crown", "CrownRouter"),
    "default_stage1_skills": (".crown", "default_stage1_skills"),
    "WeightMMU": (".mmu", "WeightMMU"),
    "MountTelemetry": (".mmu", "MountTelemetry"),
    "ties_merge_state_dicts": (".mmu", "ties_merge_state_dicts"),
    "OnboardingInterview": (".onboarding", "OnboardingInterview"),
    "OnboardingResult": (".onboarding", "OnboardingResult"),
    "RachisEngine": (".engine", "RachisEngine"),
    "GenerationResult": (".engine", "GenerationResult"),
    "JITSkillCompiler": (".jit", "JITSkillCompiler"),
    "JITCompileReport": (".jit", "JITCompileReport"),
    "OllamaRachisEngine": (".ollama_spine", "OllamaRachisEngine"),
    "DEFAULT_SPINE_MODEL": (".ollama_spine", "DEFAULT_SPINE_MODEL"),
    "DEFAULT_SPECIALIST_MODEL": (".ollama_spine", "DEFAULT_SPECIALIST_MODEL"),
    "HyperLoRACompiler": (".hypernet", "HyperLoRACompiler"),
    "HyperSynthesisReport": (".hypernet", "HyperSynthesisReport"),
    "LayerwiseHyperNet": (".hypernet", "LayerwiseHyperNet"),
    "qr_svd_low_rank_sum": (".hypernet", "qr_svd_low_rank_sum"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name, package=__name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


__all__ = [
    "RachisConfig",
    "SAFE_ID_RE",
    "validate_safe_id",
    "safe_child_path",
    "UserProfile",
    "VerifiedExperience",
    "SleepConsolidator",
    "SemanticTopicGraph",
    "ElasticVRAMBudget",
    "detect_runtime_env",
    "pack_int4_symmetric",
    "unpack_int4_symmetric",
    "PackedInt4ExpertBank",
    "TokenMoEV04",
    "RachisV04FragmentMoE",
    "RachisV04LM",
    "SpineEagleDraftHead",
    "calibrate_entropy_threshold",
    "measure_lookahead_hit_rate",
    "speculative_generate_exact_v04",
    "evaluate_hardware_matrix",
    "export_rachis_bundle",
    "NVMePagedRachisRuntime",
    *_LAZY_EXPORTS.keys(),
]
