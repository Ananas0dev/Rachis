"""Legacy Phase 4 prototype: Ollama Spine with host-RAM prompt-card context caching.

NOTE: This module does NOT perform GPU VRAM weight paging of adapter tensors. Its
``_l1_cards`` / ``_l2_cards`` dicts cache small JSON/text prompt cards in host RAM and
inject them into the system prompt. For real GPU VRAM weight paging of MoE experts, see
``scripts/bench_real_nvme_vram_pager.py`` and ``src/rachis/v04_swap_engine.py``.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from collections import OrderedDict
from pathlib import Path

from .config import RachisConfig
from .crown import CrownRouter, SkillDescriptor
from .engine import GenerationResult
from .jit import _ollama_request
from .mmu import MountTelemetry
from .personalization import UserProfile
from .security import safe_child_path, validate_safe_id
from .topic_graph import ElasticVRAMBudget, SemanticTopicGraph

DEFAULT_SPINE_MODEL = "ministral-3-3b-instruct-2512-q4-k-m:latest"
DEFAULT_SPECIALIST_MODEL = "glm-4.7-flash-uncen-hrt-neo-code-max-imat-d-au-iq2-m:latest"


class OllamaRachisEngine:
    """Runs RACHIS using a 2–4 GB GGUF Spine + on-demand 30B-class MoE specialist in G:\\LMmodels."""

    def __init__(
        self,
        config: RachisConfig,
        crown: CrownRouter,
        l3_store_dir: Path | None = None,
        spine_model: str = DEFAULT_SPINE_MODEL,
        specialist_model: str = DEFAULT_SPECIALIST_MODEL,
        ollama_models_dir: Path = Path(r"G:\LMmodels"),
        vram_budget_gb: float = 12.0,
        topic_graph: SemanticTopicGraph | None = None,
    ) -> None:
        self.config = config
        self.crown = crown
        self.l3_store_dir = Path(l3_store_dir or config.l3_peft_pf_dir)
        self.spine_model = spine_model
        self.specialist_model = specialist_model
        self.ollama_models_dir = Path(ollama_models_dir)
        self.topic_graph = topic_graph or SemanticTopicGraph()
        self.elastic_budget = ElasticVRAMBudget.from_vram_gb(vram_budget_gb)
        self._base_url: str | None = None
        self._proc: subprocess.Popen | None = None
        self._l1_cards: OrderedDict[str, str] = OrderedDict()
        self._l2_cards: OrderedDict[str, str] = OrderedDict()
        self._last_vram_mb: float = 0.0
        self._history_skills: list[str] = []
        self._last_skill: str | None = None
        self._last_prompt: str | None = None
        self.last_history_isolated: bool = False
        self.last_waiter_note: str = ""
        self.last_prefetch_l1: list[str] = []
        self.last_prefetch_l2: list[str] = []

    def set_vram_budget_gb(self, vram_gb: float) -> ElasticVRAMBudget:
        """Adjust Elastic VRAM scaling tier live without reloading the Spine."""
        self.elastic_budget = ElasticVRAMBudget.from_vram_gb(vram_gb)
        while len(self._l1_cards) > self.elastic_budget.l1_page_slots:
            self._l1_cards.popitem(last=False)
        while len(self._l2_cards) > self.elastic_budget.l2_ram_slots:
            self._l2_cards.popitem(last=False)
        return self.elastic_budget

    def _ensure_ollama(self, required_model: str) -> str:
        if self._base_url is not None:
            try:
                tags = _ollama_request(self._base_url, "/api/tags", timeout=3)
                names = {m.get("name") for m in tags.get("models", [])}
                if required_model in names:
                    return self._base_url
            except Exception:
                self._base_url = None

        for url in ("http://127.0.0.1:11434", "http://127.0.0.1:11435"):
            try:
                tags = _ollama_request(url, "/api/tags", timeout=3)
                names = {m.get("name") for m in tags.get("models", [])}
                if required_model in names:
                    self._base_url = url
                    return url
            except Exception:
                pass

        env = os.environ.copy()
        env["OLLAMA_MODELS"] = str(self.ollama_models_dir)
        env["OLLAMA_HOST"] = "127.0.0.1:11435"
        self._proc = subprocess.Popen(
            ["ollama", "serve"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        url = "http://127.0.0.1:11435"
        for _ in range(30):
            try:
                tags = _ollama_request(url, "/api/tags", timeout=2)
                names = {m.get("name") for m in tags.get("models", [])}
                if required_model in names:
                    self._base_url = url
                    return url
            except Exception:
                time.sleep(0.5)
        raise RuntimeError(
            f"Model '{required_model}' not reachable in {self.ollama_models_dir}."
        )

    def get_active_vram_mb(self) -> float:
        """Query Ollama `/api/ps` for live resident GPU VRAM in MB."""
        if not self._base_url:
            return self._last_vram_mb
        try:
            ps = _ollama_request(self._base_url, "/api/ps", timeout=3)
            total_vram = sum(int(m.get("size_vram", 0)) for m in ps.get("models", []))
            vram_mb = round(total_vram / (1024.0 * 1024.0), 2)
            self._last_vram_mb = vram_mb
            return vram_mb
        except Exception:
            return self._last_vram_mb

    def unload_model(self, model_name: str) -> None:
        """Immediately release a model from GPU VRAM (keep_alive=0)."""
        if not self._base_url:
            return
        try:
            _ollama_request(
                self._base_url,
                "/api/generate",
                payload={"model": model_name, "prompt": "", "keep_alive": 0},
                timeout=30,
            )
        except Exception:
            pass

    def _card_path(self, skill_id: str) -> Path:
        safe_id = validate_safe_id(skill_id, label="skill_id")
        return safe_child_path(self.l3_store_dir, safe_id, "skill_card.json")

    def _read_card_text(self, skill_id: str) -> str:
        safe_id = validate_safe_id(skill_id, label="skill_id")
        card_file = self._card_path(safe_id)
        meta_file = safe_child_path(self.l3_store_dir, safe_id, "skill_meta.json")
        parts: list[str] = []
        desc = self.crown.skill_map.get(safe_id)
        if desc is not None:
            parts.append(f"Prompt Card [{desc.name}]: {desc.description}")
            if desc.keywords:
                parts.append("Keywords: " + ", ".join(desc.keywords[:12]))
        if card_file.exists():
            data = json.loads(card_file.read_text(encoding="utf-8"))
            if data.get("summary"):
                parts.append(str(data["summary"]))
            is_verified = data.get("verified") is True
            notes = data.get("notes") or data.get("facts")
            if notes:
                joined = " | ".join(str(x) for x in notes)
                if is_verified and data.get("facts"):
                    parts.append("Facts: " + joined)
                else:
                    parts.append(
                        "Unverified Notes (model-generated; verify before relying on specific facts/commands): "
                        + joined
                    )
        elif meta_file.exists():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if meta.get("description"):
                parts.append(str(meta["description"]))
        return "\n".join(parts) if parts else f"Active Prompt Card: {safe_id}"

    def _put_l1(self, skill_id: str, card: str) -> None:
        self._l1_cards[skill_id] = card
        self._l1_cards.move_to_end(skill_id)
        while len(self._l1_cards) > max(1, self.elastic_budget.l1_page_slots):
            self._l1_cards.popitem(last=False)

    def _put_l2(self, skill_id: str, card: str) -> None:
        self._l2_cards[skill_id] = card
        self._l2_cards.move_to_end(skill_id)
        while len(self._l2_cards) > max(1, self.elastic_budget.l2_ram_slots):
            self._l2_cards.popitem(last=False)

    def _mount_skill_card(self, skill_id: str) -> tuple[str, MountTelemetry]:
        """Load a JSON/text prompt card from the host-RAM cache (not GPU VRAM weights)."""
        t0 = time.perf_counter()
        if skill_id in self._l1_cards:
            card = self._l1_cards[skill_id]
            self._l1_cards.move_to_end(skill_id)
            tier = "L1"
        elif skill_id in self._l2_cards:
            card = self._l2_cards[skill_id]
            self._l2_cards.move_to_end(skill_id)
            self._put_l1(skill_id, card)
            tier = "L2"
        else:
            card = self._read_card_text(skill_id)
            self._put_l2(skill_id, card)
            self._put_l1(skill_id, card)
            tier = "L3"

        ms = (time.perf_counter() - t0) * 1000.0
        payload_mb = round(len(card.encode("utf-8")) / (1024.0 * 1024.0), 4)
        tel = MountTelemetry(
            skill_id=skill_id,
            source_tier=tier,
            transfer_ms=round(ms, 3),
            payload_mb=payload_mb,
            vram_allocated_mb=self._last_vram_mb,
            vram_budget_ok=self._last_vram_mb <= self.config.vram_budget_mb,
        )
        return card, tel

    def prefetch_skill_card_to_l1(self, skill_id: str) -> None:
        """Warm a JSON/text prompt card into the hot host-RAM dict cache."""
        if skill_id in self._l1_cards or skill_id == "base_core":
            return
        card = self._l2_cards.get(skill_id) or self._read_card_text(skill_id)
        self._put_l2(skill_id, card)
        self._put_l1(skill_id, card)

    def prefetch_skill_card_to_l2(self, skill_id: str) -> None:
        """Warm a JSON/text prompt card into the secondary host-RAM dict cache."""
        if skill_id in self._l1_cards or skill_id in self._l2_cards or skill_id == "base_core":
            return
        self._put_l2(skill_id, self._read_card_text(skill_id))

    @staticmethod
    def _build_system_prompt(
        profile: UserProfile,
        skill_cards: list[str],
        force_base: bool = False,
    ) -> str:
        style_map = {
            "concise": "Be accurate, concise, and direct.",
            "guided": "Explain step-by-step clearly and logically.",
            "code": "Lead with clean, runnable code and brief technical notes.",
        }
        lines = [
            "You are RACHIS, a helpful, accurate local AI assistant.",
            style_map.get(profile.style_preference, style_map["concise"]),
            "Prioritize factual accuracy. Never fabricate anime, software, or Linux facts.",
        ]
        if not force_base and skill_cards:
            lines.append(
                "\n[Mounted RACHIS Semantic Page(s) — prioritize this active domain context for ambiguous terms:]"
            )
            lines.extend(skill_cards)
        return "\n".join(lines)

    def _call_chat(
        self,
        model_name: str,
        messages: list[dict[str, str]],
        max_new_tokens: int,
        keep_alive: str | int,
        think: bool | None = None,
    ) -> tuple[str, float, float, float]:
        url = self._ensure_ollama(model_name)
        t0 = time.perf_counter()
        payload: dict = {
            "model": model_name,
            "messages": messages,
            "stream": False,
            "keep_alive": keep_alive,
            "options": {
                "num_predict": int(max_new_tokens),
                "temperature": 0.2,
            },
        }
        if think is not None:
            payload["think"] = think
        resp = _ollama_request(url, "/api/chat", payload=payload, timeout=240)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        msg = resp.get("message", {}) or {}
        text = str(msg.get("content") or "").strip()
        if not text and msg.get("thinking"):
            text = str(msg.get("thinking")).strip()
        eval_count = int(resp.get("eval_count", 0) or 0)
        eval_ns = int(resp.get("eval_duration", 0) or 0)
        prompt_eval_ns = int(resp.get("prompt_eval_duration", 0) or 0)
        tok_s = round(eval_count / (eval_ns / 1e9), 2) if eval_ns > 0 and eval_count > 0 else 0.0
        ttft_ms = round(prompt_eval_ns / 1e6, 2) if prompt_eval_ns > 0 else round(wall_ms, 2)
        vram_mb = self.get_active_vram_mb()
        return text, ttft_ms, tok_s, vram_mb

    def generate(
        self,
        prompt: str,
        user_profile: UserProfile,
        max_new_tokens: int = 512,
        history: list[dict[str, str]] | None = None,
        context_hint: str | None = None,
        force_base: bool = False,
        use_specialist: bool = False,
        record_usage: bool = True,
    ) -> GenerationResult:
        plan = self.crown.route(prompt, user_profile, context_hint=context_hint)

        isolated, iso_reason = self.topic_graph.should_isolate_history(
            prev_skill=self._last_skill,
            curr_skill=plan.primary_skill,
            prompt_text=prompt,
            prev_prompt_text=self._last_prompt,
            profile=user_profile,
        )
        self.last_history_isolated = isolated
        self.last_waiter_note = iso_reason
        effective_history = [] if isolated else history

        telemetries: list[MountTelemetry] = []
        skill_cards: list[str] = []
        mounted: list[str] = []

        if force_base or plan.primary_skill == "base_core":
            mounted = ["base_core"]
        else:
            mounted = [plan.primary_skill, *plan.secondary_skills]
            for sid in mounted:
                card, tel = self._mount_skill_card(sid)
                skill_cards.append(card)
                telemetries.append(tel)

        self.last_prefetch_l1 = []
        self.last_prefetch_l2 = []
        if record_usage and not force_base and plan.primary_skill != "base_core":
            user_profile.record_usage(plan.primary_skill)
            if self._last_skill:
                user_profile.record_topic_transition(self._last_skill, plan.primary_skill)
            self._history_skills.append(plan.primary_skill)
            self._history_skills = self._history_skills[-12:]

            ranked = self.topic_graph.rank_prefetch_candidates(
                active_skill=plan.primary_skill,
                history_skills=self._history_skills,
                profile=user_profile,
                all_skill_ids=list(self.crown.skill_map.keys()),
            )
            l1_extra = max(0, self.elastic_budget.l1_page_slots - len(mounted))
            for cand_id, _ in ranked[:l1_extra]:
                self.prefetch_skill_card_to_l1(cand_id)
                self.last_prefetch_l1.append(cand_id)
            for cand_id, _ in ranked[l1_extra : l1_extra + self.elastic_budget.l2_ram_slots]:
                self.prefetch_skill_card_to_l2(cand_id)
                self.last_prefetch_l2.append(cand_id)
            for pf in plan.prefetch_skills:
                if pf not in self.last_prefetch_l1 and pf not in self.last_prefetch_l2:
                    self.prefetch_skill_card_to_l2(pf)

        if not force_base:
            self._last_skill = plan.primary_skill
            self._last_prompt = prompt

        sys_prompt = self._build_system_prompt(user_profile, skill_cards, force_base=force_base)
        messages: list[dict[str, str]] = [{"role": "system", "content": sys_prompt}]
        if effective_history:
            messages.extend(effective_history[-10:])
        messages.append({"role": "user", "content": prompt})

        target_model = self.specialist_model if use_specialist else self.spine_model
        # Release specialist immediately via keep_alive=0 so GPU VRAM returns <= 4 GB.
        keep_alive: str | int = 0 if use_specialist else "5m"
        text, ttft_ms, tok_s, vram_mb = self._call_chat(
            model_name=target_model,
            messages=messages,
            max_new_tokens=max_new_tokens,
            keep_alive=keep_alive,
            think=False if use_specialist else None,
        )
        if use_specialist:
            self.unload_model(self.specialist_model)
            vram_mb = self.get_active_vram_mb()

        for tel in telemetries:
            tel.vram_allocated_mb = vram_mb
            tel.vram_budget_ok = vram_mb <= self.config.vram_budget_mb

        return GenerationResult(
            text=text,
            mount_plan=plan,
            telemetries=telemetries,
            ttft_ms=ttft_ms,
            decode_tok_s=tok_s,
            peak_vram_mb=vram_mb,
            mounted_skills=mounted,
        )

    def generate_base_only(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        history: list[dict[str, str]] | None = None,
    ) -> dict:
        dummy_profile = UserProfile(user_id="base")
        res = self.generate(
            prompt=prompt,
            user_profile=dummy_profile,
            max_new_tokens=max_new_tokens,
            history=history,
            force_base=True,
            record_usage=False,
        )
        return {
            "text": res.text,
            "decode_tok_s": res.decode_tok_s,
            "peak_vram_mb": res.peak_vram_mb,
            "ttft_ms": res.ttft_ms,
        }

    def compile_skill_card(
        self,
        skill_id: str,
        topic: str,
        trigger_prompt: str | None = None,
    ) -> dict:
        """Synthesize & persist a lightweight unverified prompt-card draft on disk."""
        t0 = time.perf_counter()
        sid = re.sub(r"[^a-zA-Z0-9_]+", "_", skill_id.strip().lower()).strip("_") or "jit_skill"
        sid = validate_safe_id(sid, label="skill_id")
        synth_prompt = (
            f"Create a concise technical reference card for topic '{topic}'.\n"
            f"Trigger context: {trigger_prompt or topic}\n"
            "Output ONLY JSON with keys: name (short title), summary (2 sentences), "
            "keywords (list of 6-10 lowercase keywords), notes (list of 4 concise reference notes/commands)."
        )
        raw, _, _, _ = self._call_chat(
            model_name=self.spine_model,
            messages=[
                {"role": "system", "content": "Output valid JSON only, no markdown fences."},
                {"role": "user", "content": synth_prompt},
            ],
            max_new_tokens=300,
            keep_alive="5m",
        )
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        try:
            parsed = json.loads(m.group(0) if m else raw)
        except Exception:
            parsed = {
                "name": sid.replace("_", " ").title(),
                "summary": topic,
                "keywords": re.findall(r"[a-z0-9_]+", topic.lower())[:8],
                "notes": [raw[:300]],
            }
        # Never mark unchecked model-generated text as verified.
        if "facts" in parsed and "notes" not in parsed:
            parsed["notes"] = parsed.pop("facts")
        parsed["verified"] = False

        skill_dir = safe_child_path(self.l3_store_dir, sid)
        skill_dir.mkdir(parents=True, exist_ok=True)
        safe_child_path(skill_dir, "skill_card.json").write_text(
            json.dumps(parsed, indent=2), encoding="utf-8"
        )

        kws = [str(k).lower() for k in parsed.get("keywords", []) if str(k).strip()]
        desc = SkillDescriptor(
            skill_id=sid,
            name=str(parsed.get("name", sid)),
            slot_type="domain",
            description=str(parsed.get("summary", topic)),
            keywords=kws,
        )
        meta_payload = {
            "skill_id": sid,
            "name": desc.name,
            "slot_type": desc.slot_type,
            "description": desc.description,
            "keywords": desc.keywords,
        }
        safe_child_path(skill_dir, "skill_meta.json").write_text(
            json.dumps(meta_payload, indent=2), encoding="utf-8"
        )
        self.crown.register_skill(desc)
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {"skill_id": sid, "compile_ms": ms, "card": parsed}
