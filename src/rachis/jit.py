"""Phase 2: Local On-the-Fly JIT Skill Compiler for RACHIS.

On a cold miss or user `/jit` request, uses a local Ollama teacher from G:\\LMmodels
to distill a concise curriculum (releasing teacher VRAM immediately via keep_alive=0),
then trains a lightweight ~8 MB PEFT LoRA adapter onto the frozen Rachis Core in seconds
and registers it persistently in Crown + WeightMMU.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model, get_peft_model_state_dict
from safetensors.torch import save_file

from .crown import SkillDescriptor
from .engine import NEUTRAL_SYSTEM_PROMPT, RachisEngine
from .security import safe_child_path, validate_safe_id


@dataclass
class JITCompileReport:
    """Measured telemetry from a live on-the-fly JIT Semantic Page compilation."""

    skill_id: str
    topic: str
    teacher_model: str
    num_pairs: int
    teacher_ms: float
    train_ms: float
    total_compile_ms: float
    final_loss: float
    adapter_mb: float
    peak_vram_mb: float
    saved_dir: str
    keywords: list[str]


def _encode_qa_pair(tokenizer, question: str, answer: str) -> tuple[torch.Tensor, torch.Tensor]:
    prompt_messages = [
        {"role": "system", "content": NEUTRAL_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    full_messages = [*prompt_messages, {"role": "assistant", "content": answer}]

    prompt_str = tokenizer.apply_chat_template(
        prompt_messages, tokenize=False, add_generation_prompt=True
    )
    full_str = tokenizer.apply_chat_template(
        full_messages, tokenize=False, add_generation_prompt=False
    )

    prompt_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_str, add_special_tokens=False, truncation=True, max_length=384)[
        "input_ids"
    ]
    input_ids = torch.tensor([full_ids], dtype=torch.long)
    labels = input_ids.clone()
    labels[:, : min(len(prompt_ids), len(full_ids))] = -100
    return input_ids, labels


def _ollama_request(base_url: str, path: str, payload: dict | None = None, timeout: int = 180) -> dict:
    url = f"{base_url}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(
        url, data=data, headers=headers, method="POST" if payload is not None else "GET"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class JITSkillCompiler:
    """Synthesizes and mounts a new PEFT Semantic Page on the fly using local models only."""

    def __init__(
        self,
        teacher_model: str = "ministral-3-3b-instruct-2512-q4-k-m:latest",
        ollama_models_dir: Path = Path(r"G:\LMmodels"),
    ) -> None:
        self.teacher_model = teacher_model
        self.ollama_models_dir = Path(ollama_models_dir)

    def _ensure_ollama(self) -> tuple[str, subprocess.Popen | None]:
        try:
            tags = _ollama_request("http://127.0.0.1:11434", "/api/tags", timeout=3)
            names = {m.get("name") for m in tags.get("models", [])}
            if self.teacher_model in names:
                return "http://127.0.0.1:11434", None
        except Exception:
            pass

        env = os.environ.copy()
        env["OLLAMA_MODELS"] = str(self.ollama_models_dir)
        env["OLLAMA_HOST"] = "127.0.0.1:11435"
        proc = subprocess.Popen(
            ["ollama", "serve"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        base_url = "http://127.0.0.1:11435"
        for _ in range(30):
            try:
                tags = _ollama_request(base_url, "/api/tags", timeout=2)
                names = {m.get("name") for m in tags.get("models", [])}
                if self.teacher_model in names:
                    return base_url, proc
            except Exception:
                time.sleep(0.5)
        proc.terminate()
        raise RuntimeError(
            f"Teacher model '{self.teacher_model}' not reachable in {self.ollama_models_dir}."
        )

    @staticmethod
    def _parse_curriculum(raw_text: str, skill_id: str, topic: str, trigger_prompt: str | None) -> dict:
        cleaned = raw_text.strip()
        name_m = re.search(r"^(?:\*\*)?NAME:(?:\*\*)?\s*(.+)$", cleaned, flags=re.MULTILINE | re.IGNORECASE)
        desc_m = re.search(r"^(?:\*\*)?DESCRIPTION:(?:\*\*)?\s*(.+)$", cleaned, flags=re.MULTILINE | re.IGNORECASE)
        kw_m = re.search(r"^(?:\*\*)?KEYWORDS:(?:\*\*)?\s*(.+)$", cleaned, flags=re.MULTILINE | re.IGNORECASE)

        name = name_m.group(1).replace("**", "").strip() if name_m else skill_id.replace("_", " ").title()
        description = desc_m.group(1).replace("**", "").strip() if desc_m else topic
        if kw_m:
            keywords = [
                k.strip().lower()
                for k in re.split(r"[,\s]+", kw_m.group(1).replace("**", ""))
                if len(k.strip()) > 1
            ]
        else:
            keywords = [
                w for w in re.findall(r"[a-z0-9_]+", f"{skill_id} {topic}".lower()) if len(w) > 2
            ]

        # Primary Q: / A: block extraction (handles optional markdown **Q:** and Q1: formats).
        qa_matches = re.findall(
            r"(?:^|\n)\s*(?:\d+[\.\)]\s*)?(?:\*\*)?Q\d*:\*?\*?\s*(.+?)\n\s*(?:\*\*)?A\d*:\*?\*?\s*(.+?)(?=\n\s*(?:\d+[\.\)]\s*)?(?:\*\*)?Q\d*:|\Z)",
            cleaned,
            flags=re.DOTALL,
        )
        pairs = [(q.strip(), a.strip()) for q, a in qa_matches if q.strip() and a.strip()]

        # Secondary fallback: extract JSON {"q": ..., "a": ...} pairs if teacher emitted JSON.
        if not pairs:
            json_qa = re.findall(
                r'"q"\s*:\s*"((?:[^"\\]|\\.)+)"\s*,\s*"a"\s*:\s*"((?:[^"\\]|\\.)+)"',
                cleaned,
                flags=re.DOTALL,
            )
            pairs = [
                (q.replace('\\"', '"').strip(), a.replace('\\"', '"').strip())
                for q, a in json_qa
                if q.strip() and a.strip()
            ]

        if not pairs:
            q_default = trigger_prompt or f"Explain core concepts and practical commands for {topic}."
            pairs = [(q_default, f"Key commands and workflow for {topic}:\n{cleaned[:500]}")]

        return {
            "name": name,
            "description": description,
            "keywords": list(dict.fromkeys(keywords))[:14],
            "pairs": pairs[:6],
        }

    def _distill_curriculum(
        self,
        skill_id: str,
        topic: str,
        trigger_prompt: str | None = None,
    ) -> tuple[dict, float]:
        t0 = time.perf_counter()
        base_url, proc = self._ensure_ollama()
        try:
            trigger_clause = (
                f"\nMake Q1 directly ask and answer this exact request: {trigger_prompt!r}\n"
                if trigger_prompt
                else ""
            )
            prompt = (
                f"Create a concise technical training curriculum for skill '{skill_id}' ({topic})."
                f"{trigger_clause}\n"
                "Use this EXACT plain-text format (no JSON, no extra commentary):\n"
                "NAME: Short Skill Title\n"
                "DESCRIPTION: One clear sentence describing this domain.\n"
                "KEYWORDS: comma, separated, lowercase, keywords\n"
                "Q: Specific technical question 1?\n"
                "A: Exact, concise answer with concrete commands or code.\n"
                "Q: Specific technical question 2?\n"
                "A: Exact, concise answer.\n"
                "(Provide 5 Q/A pairs total.)"
            )
            resp = _ollama_request(
                base_url,
                "/api/chat",
                payload={
                    "model": self.teacher_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "options": {"temperature": 0.2, "num_predict": 700},
                    "keep_alive": 0,
                },
                timeout=180,
            )
            raw_text = resp.get("message", {}).get("content", "")
            _ollama_request(
                base_url,
                "/api/generate",
                payload={"model": self.teacher_model, "prompt": "", "keep_alive": 0},
                timeout=30,
            )
        finally:
            if proc is not None:
                proc.terminate()
                proc.wait(timeout=10)

        teacher_ms = (time.perf_counter() - t0) * 1000.0
        curriculum = self._parse_curriculum(raw_text, skill_id, topic, trigger_prompt)
        return curriculum, teacher_ms

    def compile_skill(
        self,
        engine: RachisEngine,
        skill_id: str,
        topic: str,
        trigger_prompt: str | None = None,
        slot_type: str = "procedural",
        max_epochs: int = 18,
    ) -> JITCompileReport:
        """Synthesize a new Semantic Page via local teacher + live PEFT LoRA compilation."""
        if engine.base_model is None or engine.tokenizer is None:
            raise RuntimeError("Rachis Core is not loaded.")

        clean_id = re.sub(r"[^a-z0-9_]+", "_", skill_id.strip().lower()).strip("_") or "jit_skill"
        clean_id = validate_safe_id(clean_id, label="skill_id")
        t_total0 = time.perf_counter()

        curriculum, teacher_ms = self._distill_curriculum(clean_id, topic, trigger_prompt)
        pairs: list[tuple[str, str]] = curriculum["pairs"]

        t_train0 = time.perf_counter()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        targets = (
            ["q_proj", "k_proj", "v_proj", "o_proj"]
            if slot_type == "procedural"
            else ["gate_proj", "up_proj", "down_proj"]
        )
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=targets,
        )

        if engine.peft_model is None:
            engine.peft_model = get_peft_model(engine.base_model, lora_cfg, adapter_name=clean_id)
        else:
            if clean_id in engine.peft_model.peft_config:
                engine.peft_model.delete_adapter(clean_id)
            engine.peft_model.add_adapter(clean_id, lora_cfg)
        engine.peft_model.set_adapter(clean_id)
        engine._loaded_peft_adapters.add(clean_id)

        # Invariant 1: freeze base Spine + all other adapters; train ONLY the new JIT adapter.
        trainable_params = []
        for name, param in engine.peft_model.named_parameters():
            if f".{clean_id}." in name:
                param.requires_grad = True
                trainable_params.append(param)
            else:
                param.requires_grad = False
        if not trainable_params:
            raise RuntimeError(f"No trainable LoRA parameters found for JIT adapter '{clean_id}'.")

        engine.peft_model.train()
        opt = torch.optim.AdamW(trainable_params, lr=6e-4, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
        encoded = [_encode_qa_pair(engine.tokenizer, q, a) for q, a in pairs]

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        final_loss = 0.0
        for epoch in range(max_epochs):
            total_loss = 0.0
            for input_ids, labels in encoded:
                out = engine.peft_model(
                    input_ids=input_ids.to(device), labels=labels.to(device)
                )
                opt.zero_grad()
                out.loss.backward()
                opt.step()
                total_loss += float(out.loss.item())
            scheduler.step()
            final_loss = total_loss / len(encoded)
            if final_loss < 0.04 and epoch >= 7:
                break

        # Re-freeze immediately after compilation and persist Semantic Page + descriptor.
        for param in engine.peft_model.parameters():
            param.requires_grad = False
        engine.peft_model.eval()
        del opt, scheduler

        l3_dir = engine.mmu.l3_store_dir
        out_dir = safe_child_path(l3_dir, clean_id)
        out_dir.mkdir(parents=True, exist_ok=True)
        sd = get_peft_model_state_dict(engine.peft_model, adapter_name=clean_id)
        save_file(
            {k: v.detach().to("cpu") for k, v in sd.items()},
            str(safe_child_path(out_dir, "adapter_model.safetensors")),
        )
        lora_cfg.save_pretrained(str(out_dir))

        descriptor = SkillDescriptor(
            skill_id=clean_id,
            name=curriculum["name"],
            slot_type=slot_type,
            description=curriculum["description"],
            keywords=curriculum["keywords"],
        )
        engine.crown.register_skill(descriptor, persist_dir=l3_dir)
        engine.mmu.mount(clean_id)

        train_ms = (time.perf_counter() - t_train0) * 1000.0
        total_ms = (time.perf_counter() - t_total0) * 1000.0
        adapter_mb = (out_dir / "adapter_model.safetensors").stat().st_size / (1024.0 * 1024.0)
        peak_vram_mb = (
            torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            if torch.cuda.is_available()
            else 0.0
        )

        return JITCompileReport(
            skill_id=clean_id,
            topic=topic,
            teacher_model=self.teacher_model,
            num_pairs=len(pairs),
            teacher_ms=round(teacher_ms, 1),
            train_ms=round(train_ms, 1),
            total_compile_ms=round(total_ms, 1),
            final_loss=round(final_loss, 4),
            adapter_mb=round(adapter_mb, 2),
            peak_vram_mb=round(peak_vram_mb, 2),
            saved_dir=str(out_dir),
            keywords=curriculum["keywords"],
        )
