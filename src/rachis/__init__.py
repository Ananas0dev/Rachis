"""RACHIS: Routing-Aware Coarse Hierarchical Intelligent Spine."""

from .config import RachisConfig
from .crown import CrownRouter, MountPlan, SkillDescriptor, default_stage1_skills
from .engine import GenerationResult, RachisEngine
from .hypernet import HyperLoRACompiler, HyperSynthesisReport, LayerwiseHyperNet, qr_svd_low_rank_sum
from .jit import JITCompileReport, JITSkillCompiler
from .mmu import MountTelemetry, WeightMMU, ties_merge_state_dicts
from .ollama_spine import DEFAULT_SPECIALIST_MODEL, DEFAULT_SPINE_MODEL, OllamaRachisEngine
from .onboarding import OnboardingInterview, OnboardingResult
from .personalization import SleepConsolidator, UserProfile, VerifiedExperience
from .topic_graph import ElasticVRAMBudget, SemanticTopicGraph

__all__ = [
    "RachisConfig",
    "SkillDescriptor",
    "MountPlan",
    "CrownRouter",
    "default_stage1_skills",
    "WeightMMU",
    "MountTelemetry",
    "ties_merge_state_dicts",
    "OnboardingInterview",
    "OnboardingResult",
    "UserProfile",
    "VerifiedExperience",
    "SleepConsolidator",
    "RachisEngine",
    "GenerationResult",
    "JITSkillCompiler",
    "JITCompileReport",
    "OllamaRachisEngine",
    "DEFAULT_SPINE_MODEL",
    "DEFAULT_SPECIALIST_MODEL",
    "HyperLoRACompiler",
    "HyperSynthesisReport",
    "LayerwiseHyperNet",
    "qr_svd_low_rank_sum",
    "SemanticTopicGraph",
    "ElasticVRAMBudget",
]
