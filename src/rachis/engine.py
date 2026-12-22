from __future__ import annotations

import os
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, StoppingCriteria, StoppingCriteriaList

from .config import RachisConfig
from .crown import CrownRouter, MountPlan
from .mmu import MountTelemetry, WeightMMU
from .personalization import UserProfile
from .security import safe_child_path, validate_safe_id

NEED_SKILL_PATTERN = re.compile(r"<NEED_SKILL:\s*([a-zA-Z0-9_\-]+)>")
NEUTRAL_SYSTEM_PROMPT = "You are a concise, helpful assistant."


class NeedSkillStoppingCriteria(StoppingCriteria):
    """Halt generation immediately once <NEED_SKILL: ...> appears in newly generated tokens."""

    def __init__(self, tokenizer, prompt_length: int) -> None:
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.detected_skill: str | None = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        gen_ids = input_ids[0, self.prompt_length :]
        if gen_ids.numel() == 0:
            return False
        decoded = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        match = NEED_SKILL_PATTERN.search(decoded)
        if match:
            self.detected_skill = match.group(1)
            return True
        return False


@dataclass
class GenerationResult:
    """Output and telemetry from a RACHIS prompt execution."""

    text: str
    mount_plan: MountPlan
    telemetries: list[MountTelemetry] = field(default_factory=list)
    page_faults: list[str] = field(default_factory=list)
    resolved_fault_skills: list[str] = field(default_factory=list)
    ttft_ms: float = 0.0
    decode_tok_s: float = 0.0
    peak_vram_mb: float = 0.0
    mounted_skills: list[str] = field(default_factory=list)


class RachisEngine:
    """Orchestrates Crown routing, WeightMMU paging, frozen Rachis Core, and <NEED_SKILL> faults."""

    def __init__(
        self,
        config: RachisConfig,
        crown: CrownRouter,
        mmu: WeightMMU,
    ) -> None:
        self.config = config
        self.crown = crown
        self.mmu = mmu
        self.tokenizer = None
        self.base_model = None
        self.peft_model: PeftModel | None = None
        self._loaded_peft_adapters: OrderedDict[str, None] = OrderedDict()

    def load_frozen_spine(self, local_files_only: bool = True, load_in_4bit: bool = False) -> None:
        """Load the immutable Rachis Core strictly from local HF cache (Invariant 1)."""
        os.environ["HF_HOME"] = str(self.config.hf_cache_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.spine_model_id,
            cache_dir=str(self.config.hf_cache_dir),
            local_files_only=local_files_only,
        )
        kwargs: dict = {
            "cache_dir": str(self.config.hf_cache_dir),
            "local_files_only": local_files_only,
            "device_map": "auto" if torch.cuda.is_available() else "cpu",
        }
        if load_in_4bit and torch.cuda.is_available():
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        else:
            kwargs["dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32

        self.base_model = AutoModelForCausalLM.from_pretrained(self.config.spine_model_id, **kwargs)
        self.base_model.eval()
        # Clear sampling flags so greedy decoding (do_sample=False) never emits noisy warnings.
        if getattr(self.base_model, "generation_config", None) is not None:
            self.base_model.generation_config.temperature = None
            self.base_model.generation_config.top_p = None
            self.base_model.generation_config.top_k = None
        for param in self.base_model.parameters():
            param.requires_grad = False

    def detect_page_faults(self, text: str) -> list[str]:
        """Parse any <NEED_SKILL: skill_id> fault tags emitted during generation."""
        return NEED_SKILL_PATTERN.findall(text)

    def handle_page_fault(
        self,
        requested_skill: str,
        active_skills: list[str],
    ) -> list[MountTelemetry]:
        """Mount requested skill via WeightMMU without mutating the frozen Spine."""
        if requested_skill not in self.crown.skill_map:
            return []
        if requested_skill in active_skills:
            return [self.mmu.mount(requested_skill)]

        req_slot = self.crown.skill_map[requested_skill].slot_type
        active_slots = {
            self.crown.skill_map[s].slot_type for s in active_skills if s in self.crown.skill_map
        }
        if req_slot not in active_slots and len(active_skills) < self.config.l1_max_slots:
            return [self.mmu.mount(requested_skill)]
        return self.mmu.mount_composed(
            [*active_skills, requested_skill],
            mode="ties_merge",
            ties_density=self.config.ties_trim_density,
        )

    def _evict_peft_adapter(self, skill_id: str) -> None:
        """Delete an evicted LoRA adapter from ``self.peft_model`` so VRAM is actually freed."""
        if skill_id in self._loaded_peft_adapters:
            self._loaded_peft_adapters.pop(skill_id, None)
            if self.peft_model is not None and hasattr(self.peft_model, "delete_adapter"):
                self.peft_model.delete_adapter(skill_id)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def mount_peft_adapters(
        self,
        skill_ids: list[str],
        l3_peft_dir: Path | None = None,
    ) -> list[MountTelemetry]:
        """Mount real PEFT LoRA adapters onto the frozen Rachis Core without duplicate VRAM copies.

        Enforces ``self.mmu.l1_max_slots`` (or ``len(skill_ids)`` if larger) on the live
        ``PeftModel`` adapter set by evicting least-recently-used inactive adapters via
        ``peft_model.delete_adapter(...)``, and tracks L1/L2/L3 telemetry in ``WeightMMU``
        without allocating a second redundant GPU copy in ``self.mmu.l1_vram``.
        """
        if self.base_model is None:
            raise RuntimeError("Rachis Core is not loaded. Call load_frozen_spine() first.")
        peft_root = Path(l3_peft_dir) if l3_peft_dir is not None else self.mmu.l3_store_dir
        safe_ids = [validate_safe_id(sid, label="skill_id") for sid in skill_ids]
        slot_limit = max(len(safe_ids), self.mmu.l1_max_slots)

        telemetries: list[MountTelemetry] = []
        for sid in safe_ids:
            adapter_dir = safe_child_path(peft_root, sid)
            adapter_file = safe_child_path(adapter_dir, "adapter_model.safetensors")
            payload_mb = (
                adapter_file.stat().st_size / (1024.0 * 1024.0)
                if adapter_file.exists()
                else 0.0
            )

            if sid in self._loaded_peft_adapters:
                self._loaded_peft_adapters.move_to_end(sid)
            else:
                # Evict LRU adapters not in the current mount batch before loading a new one.
                protected = set(safe_ids)
                while len(self._loaded_peft_adapters) >= slot_limit:
                    victim = next(
                        (k for k in self._loaded_peft_adapters.keys() if k not in protected),
                        None,
                    )
                    if victim is None:
                        break
                    self._evict_peft_adapter(victim)

                if self.peft_model is None:
                    self.peft_model = PeftModel.from_pretrained(
                        self.base_model,
                        str(adapter_dir),
                        adapter_name=sid,
                        is_trainable=False,
                    )
                else:
                    self.peft_model.load_adapter(
                        str(adapter_dir),
                        adapter_name=sid,
                        is_trainable=False,
                    )
                self._loaded_peft_adapters[sid] = None

            telemetries.append(
                self.mmu.track_external_l1_mount(
                    sid,
                    payload_mb=payload_mb,
                    max_slots_override=slot_limit,
                )
            )

        assert self.peft_model is not None
        if len(safe_ids) == 1:
            self.peft_model.set_adapter(safe_ids[0])
        else:
            # Disjoint target modules (MLP vs Attention) can run simultaneously via base_model.set_adapter.
            self.peft_model.base_model.set_adapter(safe_ids)
        self.peft_model.eval()
        return telemetries

    def prepare_prompt(
        self,
        prompt: str,
        user_profile: UserProfile,
        record_usage: bool = True,
    ) -> tuple[MountPlan, list[MountTelemetry]]:
        """Run Crown routing, execute mount plan, and asynchronously stage prefetch pages."""
        plan = self.crown.route(prompt, user_profile)
        skills_to_mount = [plan.primary_skill, *plan.secondary_skills]
        telemetries = self.mmu.mount_composed(
            skills_to_mount,
            mode=plan.composition_mode,
            ties_density=self.config.ties_trim_density,
        )
        for pf_skill in plan.prefetch_skills:
            if (self.mmu.page_path(pf_skill)).exists():
                self.mmu.prefetch_to_l2(pf_skill)
        if record_usage:
            user_profile.record_usage(plan.primary_skill)
        return plan, telemetries

    def _run_model_generate(
        self,
        model,
        messages: list[dict[str, str]],
        max_new_tokens: int,
        stopping_criteria: StoppingCriteriaList | None = None,
    ) -> tuple[str, float, float, float, int]:
        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(model.device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
                stopping_criteria=stopping_criteria,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        gen_tokens = outputs[0][inputs["input_ids"].shape[1] :]
        text = self.tokenizer.decode(gen_tokens, skip_special_tokens=True)
        n_tok = int(gen_tokens.numel())
        tok_s = (n_tok / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
        peak_vram = (
            torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            if torch.cuda.is_available()
            else 0.0
        )
        return text, elapsed_ms, tok_s, peak_vram, inputs["input_ids"].shape[1]

    def generate_base_only(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        system_msg: str | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> dict:
        """Run the pure frozen Rachis Core with all PEFT adapters disabled."""
        if self.base_model is None or self.tokenizer is None:
            raise RuntimeError("Rachis Core is not loaded. Call load_frozen_spine() first.")
        trimmed_history = list(history[-12:]) if history else []
        messages = [
            {"role": "system", "content": system_msg or NEUTRAL_SYSTEM_PROMPT},
            *trimmed_history,
            {"role": "user", "content": prompt},
        ]
        if self.peft_model is not None:
            with self.peft_model.disable_adapter():
                text, elapsed_ms, tok_s, peak_vram, _ = self._run_model_generate(
                    self.peft_model, messages, max_new_tokens
                )
        else:
            text, elapsed_ms, tok_s, peak_vram, _ = self._run_model_generate(
                self.base_model, messages, max_new_tokens
            )
        return {
            "text": text,
            "elapsed_ms": round(elapsed_ms, 2),
            "decode_tok_s": round(tok_s, 2),
            "peak_vram_mb": round(peak_vram, 2),
        }

    def measure_generation_entropy(
        self,
        prompt: str,
        max_new_tokens: int = 16,
    ) -> tuple[str, float]:
        """Generate up to max_new_tokens and compute mean Shannon entropy (nats) over first 12 tokens."""
        if self.base_model is None or self.tokenizer is None:
            raise RuntimeError("Rachis Core is not loaded. Call load_frozen_spine() first.")
        active_model = self.peft_model if self.peft_model is not None else self.base_model
        messages = [
            {"role": "system", "content": NEUTRAL_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(active_model.device)
        with torch.no_grad():
            outputs = active_model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
                output_scores=True,
                return_dict_in_generate=True,
            )
        gen_tokens = outputs.sequences[0][inputs["input_ids"].shape[1] :]
        decoded = self.tokenizer.decode(gen_tokens, skip_special_tokens=True)
        scores = outputs.scores or ()
        k = min(12, len(scores))
        if k == 0:
            return decoded, 0.0
        entropies = []
        for step_logits in scores[:k]:
            probs = torch.softmax(step_logits[0].float(), dim=-1)
            log_probs = torch.log_softmax(step_logits[0].float(), dim=-1)
            entropies.append(float(-(probs * log_probs).sum().item()))
        return decoded, sum(entropies) / len(entropies)

    def _style_system_prompt(self, user_profile: UserProfile, neutral_prompt: bool) -> str:
        if neutral_prompt:
            return NEUTRAL_SYSTEM_PROMPT
        pref = getattr(user_profile, "style_preference", "concise")
        if pref == "guided":
            base = "You are RACHIS, a clear, step-by-step helpful local AI assistant."
        elif pref == "code-first":
            base = "You are RACHIS, a concise, code-first technical local AI assistant."
        else:
            base = "You are RACHIS, a concise, helpful local AI assistant."
        bio = getattr(user_profile, "bio", "").strip()
        if bio:
            base = f"{base} User background and preferred stack: {bio}."
        return f"{base} Answer directly and write complete working code when asked."

    def generate(
        self,
        prompt: str,
        user_profile: UserProfile,
        max_new_tokens: int = 128,
        neutral_prompt: bool = True,
        allow_page_fault: bool = False,
        forced_initial_skill: str | None = None,
        record_usage: bool = True,
        history: list[dict[str, str]] | None = None,
        context_hint: str | None = None,
    ) -> GenerationResult:
        """Execute end-to-end paged generation with base_core routing, history, fuzzy faults, and PEFT swapping."""
        if self.base_model is None or self.tokenizer is None:
            raise RuntimeError("Rachis Core is not loaded. Call load_frozen_spine() first.")

        plan = self.crown.route(prompt, user_profile, context_hint=context_hint)
        base_system_msg = self._style_system_prompt(user_profile, neutral_prompt)
        trimmed_history = list(history[-12:]) if history else []

        # Direct base_core path when no Semantic Page matches the prompt.
        if forced_initial_skill is None and (
            plan.primary_skill == "base_core" or plan.composition_mode == "base_only"
        ):
            base_out = self.generate_base_only(
                prompt,
                max_new_tokens=max_new_tokens,
                system_msg=base_system_msg,
                history=trimmed_history,
            )
            return GenerationResult(
                text=base_out["text"],
                mount_plan=plan,
                telemetries=[],
                page_faults=[],
                resolved_fault_skills=[],
                ttft_ms=round(plan.routing_ms, 2),
                decode_tok_s=base_out["decode_tok_s"],
                peak_vram_mb=base_out["peak_vram_mb"],
                mounted_skills=["base_core"],
            )

        active_skills = (
            [forced_initial_skill]
            if forced_initial_skill is not None
            else [plan.primary_skill, *plan.secondary_skills]
        )

        # Stage prefetched runner-up skills into L2 RAM if present in L3.
        for pf_skill in plan.prefetch_skills:
            if self.mmu.page_path(pf_skill).exists():
                self.mmu.prefetch_to_l2(pf_skill)

        telemetries = self.mount_peft_adapters(active_skills, l3_peft_dir=self.mmu.l3_store_dir)
        active_model = self.peft_model if self.peft_model is not None else self.base_model

        if neutral_prompt:
            system_msg = NEUTRAL_SYSTEM_PROMPT
        elif allow_page_fault:
            available = list(self.crown.skill_map.keys())
            system_msg = (
                f"{base_system_msg} Currently mounted skill: {', '.join(active_skills)}. "
                f"If the user's question clearly belongs to a different domain from {available} "
                f"that your mounted skill does not cover, first emit <NEED_SKILL: skill_id>."
            )
        else:
            system_msg = f"{base_system_msg} Active skill context: {', '.join(active_skills)}."

        messages = [
            {"role": "system", "content": system_msg},
            *trimmed_history,
            {"role": "user", "content": prompt},
        ]

        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        prompt_len = int(self.tokenizer(prompt_text, return_tensors="pt")["input_ids"].shape[1])
        criteria = (
            StoppingCriteriaList([NeedSkillStoppingCriteria(self.tokenizer, prompt_len)])
            if allow_page_fault
            else None
        )

        text, gen_ms, tok_s, peak_vram, _ = self._run_model_generate(
            active_model, messages, max_new_tokens, stopping_criteria=criteria
        )

        faults = self.detect_page_faults(text) if allow_page_fault else []
        resolved_faults: list[str] = []
        if allow_page_fault and faults:
            resolved_skill = self.crown.resolve_skill_alias(
                faults[0], exclude_skills=set(active_skills)
            )
            if resolved_skill is not None:
                resolved_faults.append(resolved_skill)
                fault_tels = self.mount_peft_adapters(
                    [resolved_skill], l3_peft_dir=self.mmu.l3_store_dir
                )
                telemetries.extend(fault_tels)
                active_skills = [resolved_skill]
                resume_messages = [
                    {"role": "system", "content": base_system_msg},
                    *trimmed_history,
                    {"role": "user", "content": prompt},
                ]
                resumed_text, resume_ms, resume_tok_s, resume_vram, _ = self._run_model_generate(
                    self.peft_model, resume_messages, max_new_tokens
                )
                if NEED_SKILL_PATTERN.search(resumed_text):
                    # Ping-pong fault on resume: fall back cleanly to base_core so no tag ever leaks.
                    base_out = self.generate_base_only(
                        prompt,
                        max_new_tokens=max_new_tokens,
                        system_msg=base_system_msg,
                        history=trimmed_history,
                    )
                    text = base_out["text"]
                    tok_s = base_out["decode_tok_s"]
                    peak_vram = max(peak_vram, base_out["peak_vram_mb"])
                    active_skills = ["base_core"]
                else:
                    text = resumed_text
                    tok_s = resume_tok_s
                    peak_vram = max(peak_vram, resume_vram)
                gen_ms += resume_ms
            else:
                # Safe fallback to frozen base_core so raw <NEED_SKILL> tags never leak to users.
                base_out = self.generate_base_only(
                    prompt,
                    max_new_tokens=max_new_tokens,
                    system_msg=base_system_msg,
                    history=trimmed_history,
                )
                text = base_out["text"]
                tok_s = base_out["decode_tok_s"]
                peak_vram = max(peak_vram, base_out["peak_vram_mb"])
                active_skills = ["base_core"]

        if record_usage and active_skills and active_skills[0] != "base_core":
            user_profile.record_usage(active_skills[0])

        mount_ms = sum(t.transfer_ms for t in telemetries)
        return GenerationResult(
            text=text,
            mount_plan=plan,
            telemetries=telemetries,
            page_faults=faults,
            resolved_fault_skills=resolved_faults,
            ttft_ms=round(plan.routing_ms + mount_ms, 2),
            decode_tok_s=round(tok_s, 2),
            peak_vram_mb=round(peak_vram, 2),
            mounted_skills=active_skills,
        )
