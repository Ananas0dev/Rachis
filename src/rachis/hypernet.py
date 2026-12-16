"""Phase 2: Contextual Layerwise Hypernetwork + GPU QR-SVD Instant Weight Synthesis.

Eliminates the ~20s teacher-distillation + backprop pause for in-span tasks by
predicting layerwise skill mixing coefficients from a frozen-Spine task embedding
and projecting the weighted sum of LoRA deltas back to rank-r via reduced QR-SVD
on GPU in milliseconds (0 gradient steps), or via Subspace-Scaled HyperInit for
out-of-span facts in a few micro-steps (< 1 s).
"""

from __future__ import annotations

import itertools
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from peft import LoraConfig, TaskType, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file, save_file

from .crown import SkillDescriptor
from .engine import NEUTRAL_SYSTEM_PROMPT, RachisEngine


def qr_svd_low_rank_sum(
    b_list: list[torch.Tensor],
    a_list: list[torch.Tensor],
    weights: list[float],
    target_rank: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact rank-r Frobenius projection of sum_m w_m (B_m @ A_m) via reduced QR-SVD."""
    if not b_list or len(b_list) != len(a_list) or len(b_list) != len(weights):
        raise ValueError("b_list, a_list, and weights must be non-empty and equal length.")

    orig_dtype = b_list[0].dtype
    device = b_list[0].device
    d_out = b_list[0].shape[0]
    d_in = a_list[0].shape[1]

    active = [(b, a, float(w)) for b, a, w in zip(b_list, a_list, weights) if abs(w) > 1e-5]
    if not active:
        return (
            torch.zeros((d_out, target_rank), dtype=orig_dtype, device=device),
            torch.zeros((target_rank, d_in), dtype=orig_dtype, device=device),
        )

    if len(active) == 1 and active[0][0].shape[1] == target_rank:
        b0, a0, w0 = active[0]
        return (b0.float() * w0).to(orig_dtype), a0.clone().to(orig_dtype)

    b_tilde = torch.cat([b.float() * w for b, _, w in active], dim=1)
    a_tilde = torch.cat([a.float() for _, a, _ in active], dim=0)

    if float(b_tilde.norm()) < 1e-8 or float(a_tilde.norm()) < 1e-8:
        return (
            torch.zeros((d_out, target_rank), dtype=orig_dtype, device=device),
            torch.zeros((target_rank, d_in), dtype=orig_dtype, device=device),
        )

    qb, rb = torch.linalg.qr(b_tilde, mode="reduced")
    qa, ra = torch.linalg.qr(a_tilde.T, mode="reduced")
    core = rb @ ra.T
    u, s, vh = torch.linalg.svd(core, full_matrices=False)

    r_eff = min(target_rank, int(s.numel()))
    sqrt_s = torch.sqrt(s[:r_eff].clamp(min=0.0))
    b_proj = qb @ (u[:, :r_eff] * sqrt_s.unsqueeze(0))
    a_proj = (sqrt_s.unsqueeze(1) * vh[:r_eff, :]) @ qa.T

    if r_eff < target_rank:
        pad_b = torch.zeros((d_out, target_rank - r_eff), dtype=torch.float32, device=device)
        pad_a = torch.zeros((target_rank - r_eff, d_in), dtype=torch.float32, device=device)
        b_proj = torch.cat([b_proj, pad_b], dim=1)
        a_proj = torch.cat([a_proj, pad_a], dim=0)

    return b_proj.to(orig_dtype), a_proj.to(orig_dtype)


class LayerwiseHyperNet(nn.Module):
    """Maps a frozen-Spine task embedding (896-d) to per-layer skill weights (L x M)."""

    def __init__(
        self,
        embed_dim: int = 896,
        num_layers: int = 24,
        num_basis_skills: int = 6,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.num_basis_skills = num_basis_skills
        self.net = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_layers * num_basis_skills),
        )

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        out = self.net(emb)
        if emb.dim() == 1:
            return out.view(self.num_layers, self.num_basis_skills)
        return out.view(emb.shape[0], self.num_layers, self.num_basis_skills)


@dataclass
class HyperSynthesisReport:
    """Measured latency, basis weights, and artifact metadata for HyperLoRA synthesis."""

    skill_id: str
    mode: str  # "zero_step_qr_svd" | "hyper_init_micro" | "cold_init_micro"
    embed_ms: float
    hyper_mlp_ms: float
    qr_svd_ms: float
    micro_train_ms: float
    total_ms: float
    top_basis_weights: dict[str, float]
    target_modules: list[str]
    adapter_mb: float
    final_loss: float | None
    saved_dir: str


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


class HyperLoRACompiler:
    """Instant weight synthesis and HyperInit micro-compilation using a basis Semantic Page bank."""

    def __init__(
        self,
        l3_dir: Path,
        basis_skills: list[str] | None = None,
        embed_layer_idx: int = 6,
        target_rank: int = 16,
    ) -> None:
        self.l3_dir = Path(l3_dir)
        self.embed_layer_idx = embed_layer_idx
        self.target_rank = target_rank
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        default_basis = [
            "outdoors_fishing",
            "cybersec_phishing",
            "python_data",
            "rust_systems",
            "cooking_nutrition",
            "linux_systemd",
        ]
        requested = basis_skills or default_basis
        self.basis_skills = [
            sid for sid in requested if (self.l3_dir / sid / "adapter_model.safetensors").exists()
        ]
        if not self.basis_skills:
            raise FileNotFoundError(f"No basis adapters found in {self.l3_dir}")

        self.basis_bank: dict[str, dict[str, torch.Tensor]] = {}
        self.basis_pairs: dict[str, dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]]] = {}
        self._load_basis_bank()
        self.hypernet: LayerwiseHyperNet | None = None

    def _load_basis_bank(self) -> None:
        key_pat = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.([a-z_]+)\.(lora_[AB])\.weight")
        for sid in self.basis_skills:
            path = self.l3_dir / sid / "adapter_model.safetensors"
            sd = load_file(str(path), device=self.device)
            self.basis_bank[sid] = sd
            grouped: dict[tuple[int, str], dict[str, tuple[str, torch.Tensor]]] = {}
            for k, tensor in sd.items():
                m = key_pat.search(k)
                if not m:
                    continue
                layer_idx, mod_name, ab = int(m.group(1)), m.group(2), m.group(3)
                grouped.setdefault((layer_idx, mod_name), {})[ab] = (k, tensor)
            self.basis_pairs[sid] = {
                lm: (pair["lora_B"][1], pair["lora_A"][1])
                for lm, pair in grouped.items()
                if "lora_A" in pair and "lora_B" in pair
            }

    def _sync(self) -> None:
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()

    @torch.no_grad()
    def encode_task_text(self, engine: RachisEngine, text: str) -> torch.Tensor:
        """Encode task text using frozen Spine layer-6 mean-pooled hidden state."""
        if engine.base_model is None or engine.tokenizer is None:
            raise RuntimeError("Rachis Core must be loaded before encoding task text.")
        enc = engine.tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(
            engine.base_model.device
        )
        if engine.peft_model is not None:
            with engine.peft_model.disable_adapter():
                out = engine.peft_model(**enc, output_hidden_states=True)
        else:
            out = engine.base_model(**enc, output_hidden_states=True)
        layer_idx = min(self.embed_layer_idx, len(out.hidden_states) - 1)
        hidden = out.hidden_states[layer_idx][0].float().mean(dim=0)
        return hidden / (hidden.norm() + 1e-8)

    def ensure_hypernet(self, engine: RachisEngine, steps: int = 220) -> dict | None:
        """Load hypernet_weights.pt if basis matches, otherwise fit it on GPU."""
        ckpt_path = self.l3_dir / "hypernet_weights.pt"
        if ckpt_path.exists():
            ckpt = torch.load(str(ckpt_path), map_location=self.device, weights_only=True)
            if ckpt.get("basis_skills") == self.basis_skills:
                net = LayerwiseHyperNet(
                    embed_dim=int(ckpt["embed_dim"]),
                    num_layers=int(ckpt["num_layers"]),
                    num_basis_skills=len(self.basis_skills),
                ).to(self.device)
                net.load_state_dict(ckpt["state_dict"])
                net.eval()
                self.hypernet = net
                return {"loaded_from_disk": True, "num_basis": len(self.basis_skills)}
        return self.fit_hypernet(engine, steps=steps)

    def fit_hypernet(self, engine: RachisEngine, steps: int = 220, lr: float = 4e-3) -> dict:
        """Meta-train LayerwiseHyperNet on single-skill and compositional descriptors."""
        t0 = time.perf_counter()
        num_layers = int(engine.base_model.config.num_hidden_layers)
        embed_dim = int(engine.base_model.config.hidden_size)
        m_skills = len(self.basis_skills)
        idx_map = {sid: idx for idx, sid in enumerate(self.basis_skills)}

        samples: list[tuple[str, list[int]]] = []
        basis_descs: list[SkillDescriptor] = [
            engine.crown.skill_map[sid] for sid in self.basis_skills if sid in engine.crown.skill_map
        ]
        for desc in basis_descs:
            i = idx_map[desc.skill_id]
            samples.append((desc.name, [i]))
            samples.append((desc.description, [i]))
            samples.append((" ".join(desc.keywords), [i]))
            for kw in desc.keywords:
                samples.append((kw, [i]))
            for k1, k2 in list(zip(desc.keywords, desc.keywords[1:]))[:6]:
                samples.append((f"{k1} {k2}", [i]))

        domain_descs = [d for d in basis_descs if d.slot_type == "domain"]
        proc_descs = [d for d in basis_descs if d.slot_type == "procedural"]
        for d_dom, d_proc in itertools.product(domain_descs, proc_descs):
            i, j = idx_map[d_dom.skill_id], idx_map[d_proc.skill_id]
            samples.append((f"{d_dom.description} {d_proc.description}", [i, j]))
            samples.append((f"{d_dom.name} with {d_proc.name}", [i, j]))
            kw_mix = " ".join(d_dom.keywords[:4] + d_proc.keywords[:4])
            samples.append((kw_mix, [i, j]))
            # Repeated phrasing anchors to mirror natural user prompts
            samples.append((f"{d_proc.keywords[0]} {d_proc.keywords[1]} for {d_dom.keywords[0]} {d_dom.keywords[1]}", [i, j]))

        embs = torch.stack([self.encode_task_text(engine, txt) for txt, _ in samples]).to(self.device)
        targets = torch.zeros((len(samples), num_layers, m_skills), dtype=torch.float32, device=self.device)
        for row, active_idxs in enumerate(s[1] for s in samples):
            for idx in active_idxs:
                targets[row, :, idx] = 1.0

        net = LayerwiseHyperNet(
            embed_dim=embed_dim,
            num_layers=num_layers,
            num_basis_skills=m_skills,
        ).to(self.device)
        net.train()
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

        final_mse = 0.0
        for _ in range(steps):
            pred = net(embs)
            mse = torch.mean((pred - targets) ** 2)
            l1 = 1e-3 * pred.abs().mean()
            loss = mse + l1
            opt.zero_grad()
            loss.backward()
            opt.step()
            scheduler.step()
            final_mse = float(mse.item())

        net.eval()
        for p in net.parameters():
            p.requires_grad = False
        self.hypernet = net

        ckpt_path = self.l3_dir / "hypernet_weights.pt"
        torch.save(
            {
                "embed_dim": embed_dim,
                "num_layers": num_layers,
                "basis_skills": self.basis_skills,
                "state_dict": net.state_dict(),
            },
            str(ckpt_path),
        )
        self._sync()
        train_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "loaded_from_disk": False,
            "train_ms": round(train_ms, 1),
            "final_mse": round(final_mse, 5),
            "num_samples": len(samples),
        }

    def _predict_and_synthesize_sd(
        self,
        engine: RachisEngine,
        task_description: str,
        weight_prune_threshold: float = 0.35,
        lora_b_scale: float = 1.0,
    ) -> tuple[dict[str, torch.Tensor], dict[str, float], list[str], float, float, float]:
        if self.hypernet is None:
            self.ensure_hypernet(engine)
        assert self.hypernet is not None

        self._sync()
        t_emb0 = time.perf_counter()
        emb = self.encode_task_text(engine, task_description).to(self.device)
        self._sync()
        embed_ms = (time.perf_counter() - t_emb0) * 1000.0

        t_mlp0 = time.perf_counter()
        with torch.no_grad():
            layer_weights = self.hypernet(emb)  # (L, M)
        self._sync()
        hyper_mlp_ms = (time.perf_counter() - t_mlp0) * 1000.0

        mean_weights = layer_weights.mean(dim=0)
        active_indices = [
            i for i in range(len(self.basis_skills)) if float(mean_weights[i].item()) >= weight_prune_threshold
        ]
        if not active_indices:
            best_i = int(torch.argmax(mean_weights).item())
            active_indices = [best_i]
        active_indices = sorted(
            active_indices, key=lambda i: float(mean_weights[i].item()), reverse=True
        )[:2]

        active_sids = [self.basis_skills[i] for i in active_indices]
        top_basis_weights = {
            self.basis_skills[i]: round(float(mean_weights[i].item()), 4) for i in active_indices
        }

        t_qr0 = time.perf_counter()
        # Collect all (layer, module) keys covered by active basis skills
        all_lm: set[tuple[int, str]] = set()
        for sid in active_sids:
            all_lm.update(self.basis_pairs[sid].keys())

        synth_sd: dict[str, torch.Tensor] = {}
        target_modules_set: set[str] = set()
        for layer_idx, mod_name in sorted(all_lm):
            target_modules_set.add(mod_name)
            b_list, a_list, w_list = [], [], []
            for idx, sid in zip(active_indices, active_sids):
                if (layer_idx, mod_name) in self.basis_pairs[sid]:
                    b_t, a_t = self.basis_pairs[sid][(layer_idx, mod_name)]
                    w_val = float(layer_weights[layer_idx, idx].item())
                    if w_val >= weight_prune_threshold * 0.5:
                        b_list.append(b_t)
                        a_list.append(a_t)
                        w_list.append(w_val)
            if not b_list:
                continue
            b_new, a_new = qr_svd_low_rank_sum(b_list, a_list, w_list, target_rank=self.target_rank)
            if lora_b_scale != 1.0:
                b_new = (b_new.float() * lora_b_scale).to(b_new.dtype)
            block_type = "self_attn" if mod_name in {"q_proj", "k_proj", "v_proj", "o_proj"} else "mlp"
            prefix = f"base_model.model.model.layers.{layer_idx}.{block_type}.{mod_name}"
            synth_sd[f"{prefix}.lora_A.weight"] = a_new
            synth_sd[f"{prefix}.lora_B.weight"] = b_new

        self._sync()
        qr_svd_ms = (time.perf_counter() - t_qr0) * 1000.0
        return synth_sd, top_basis_weights, sorted(target_modules_set), embed_ms, hyper_mlp_ms, qr_svd_ms

    def _inject_and_maybe_persist(
        self,
        engine: RachisEngine,
        skill_id: str,
        task_description: str,
        target_modules: list[str],
        synth_sd: dict[str, torch.Tensor] | None,
        persist: bool,
        register_crown: bool = True,
        extra_keywords: list[str] | None = None,
    ) -> tuple[float, str]:
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.target_rank,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=target_modules,
        )
        if engine.peft_model is None:
            engine.peft_model = get_peft_model(engine.base_model, lora_cfg, adapter_name=skill_id)
        else:
            if skill_id in engine.peft_model.peft_config:
                engine.peft_model.delete_adapter(skill_id)
            engine.peft_model.add_adapter(skill_id, lora_cfg)
        engine.peft_model.set_adapter(skill_id)
        engine._loaded_peft_adapters.add(skill_id)

        if synth_sd is not None:
            set_peft_model_state_dict(engine.peft_model, synth_sd, adapter_name=skill_id)

        for p in engine.peft_model.parameters():
            p.requires_grad = False
        engine.peft_model.eval()

        final_sd = get_peft_model_state_dict(engine.peft_model, adapter_name=skill_id)
        total_bytes = sum(t.numel() * t.element_size() for t in final_sd.values())
        adapter_mb = total_bytes / (1024.0 * 1024.0)

        saved_dir_str = ""
        if persist:
            out_dir = self.l3_dir / skill_id
            out_dir.mkdir(parents=True, exist_ok=True)
            save_file(
                {k: v.detach().to("cpu") for k, v in final_sd.items()},
                str(out_dir / "adapter_model.safetensors"),
            )
            lora_cfg.save_pretrained(str(out_dir))
            saved_dir_str = str(out_dir)

        if register_crown:
            kws = extra_keywords or [
                w
                for w in re.findall(r"[a-z0-9_]+", f"{skill_id} {task_description}".lower())
                if len(w) > 2
            ]
            slot_type = "procedural" if any(m in {"q_proj", "k_proj", "v_proj", "o_proj"} for m in target_modules) and "gate_proj" not in target_modules else "domain"
            desc = SkillDescriptor(
                skill_id=skill_id,
                name=skill_id.replace("_", " ").title(),
                slot_type=slot_type,
                description=task_description,
                keywords=list(dict.fromkeys(kws))[:14],
            )
            engine.crown.register_skill(desc, persist_dir=self.l3_dir if persist else None)
            if persist:
                engine.mmu.mount(skill_id)
            else:
                engine.mmu._evict_l1_if_needed()
                engine.mmu.l1_vram[skill_id] = {k: v.detach() for k, v in final_sd.items()}

        return adapter_mb, saved_dir_str

    def synthesize_zero_step(
        self,
        engine: RachisEngine,
        skill_id: str,
        task_description: str,
        persist: bool = True,
        weight_prune_threshold: float = 0.35,
    ) -> HyperSynthesisReport:
        """Synthesize and mount a new LoRA adapter in 0 gradient steps via HyperNet + QR-SVD."""
        t0 = time.perf_counter()
        synth_sd, top_weights, target_modules, embed_ms, hyper_mlp_ms, qr_svd_ms = (
            self._predict_and_synthesize_sd(
                engine, task_description, weight_prune_threshold=weight_prune_threshold
            )
        )
        adapter_mb, saved_dir_str = self._inject_and_maybe_persist(
            engine=engine,
            skill_id=skill_id,
            task_description=task_description,
            target_modules=target_modules,
            synth_sd=synth_sd,
            persist=persist,
            register_crown=True,
        )
        self._sync()
        total_ms = (time.perf_counter() - t0) * 1000.0
        return HyperSynthesisReport(
            skill_id=skill_id,
            mode="zero_step_qr_svd",
            embed_ms=round(embed_ms, 2),
            hyper_mlp_ms=round(hyper_mlp_ms, 2),
            qr_svd_ms=round(qr_svd_ms, 2),
            micro_train_ms=0.0,
            total_ms=round(total_ms, 2),
            top_basis_weights=top_weights,
            target_modules=target_modules,
            adapter_mb=round(adapter_mb, 2),
            final_loss=None,
            saved_dir=saved_dir_str,
        )

    def synthesize_micro_compile(
        self,
        engine: RachisEngine,
        skill_id: str,
        task_description: str,
        spec_pairs: list[tuple[str, str]],
        steps: int = 6,
        init_mode: str = "subspace_scaled",
        init_scale: float = 0.15,
        lr: float = 2e-3,
        target_modules: list[str] | None = None,
        persist: bool = True,
        extra_keywords: list[str] | None = None,
    ) -> tuple[HyperSynthesisReport, list[float]]:
        """Synthesize an adapter with 6 micro-steps for out-of-span facts (cold_zero / hyper_full / subspace_scaled)."""
        if init_mode not in {"cold_zero", "hyper_full", "subspace_scaled"}:
            raise ValueError(f"Unsupported init_mode: {init_mode}")

        t0 = time.perf_counter()
        if init_mode == "cold_zero":
            embed_ms, hyper_mlp_ms, qr_svd_ms = 0.0, 0.0, 0.0
            top_weights: dict[str, float] = {}
            chosen_modules = target_modules or ["q_proj", "k_proj", "v_proj", "o_proj"]
            synth_sd = None
        else:
            b_scale = 1.0 if init_mode == "hyper_full" else init_scale
            synth_sd, top_weights, pred_modules, embed_ms, hyper_mlp_ms, qr_svd_ms = (
                self._predict_and_synthesize_sd(
                    engine, task_description, lora_b_scale=b_scale
                )
            )
            chosen_modules = pred_modules

        # Inject initial adapter before micro-training
        self._inject_and_maybe_persist(
            engine=engine,
            skill_id=skill_id,
            task_description=task_description,
            target_modules=chosen_modules,
            synth_sd=synth_sd,
            persist=False,
            register_crown=False,
        )

        t_train0 = time.perf_counter()
        trainable_params = []
        for name, param in engine.peft_model.named_parameters():
            if f".{skill_id}." in name:
                param.requires_grad = True
                trainable_params.append(param)
            else:
                param.requires_grad = False

        engine.peft_model.train()
        opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
        encoded = [_encode_qa_pair(engine.tokenizer, q, a) for q, a in spec_pairs]
        step_losses: list[float] = []

        for _ in range(steps):
            step_loss = 0.0
            opt.zero_grad()
            for input_ids, labels in encoded:
                out = engine.peft_model(
                    input_ids=input_ids.to(self.device), labels=labels.to(self.device)
                )
                (out.loss / len(encoded)).backward()
                step_loss += float(out.loss.item())
            opt.step()
            step_losses.append(round(step_loss / len(encoded), 4))

        for p in engine.peft_model.parameters():
            p.requires_grad = False
        engine.peft_model.eval()
        del opt
        self._sync()
        micro_train_ms = (time.perf_counter() - t_train0) * 1000.0

        # Persist & register final micro-compiled adapter
        final_sd = get_peft_model_state_dict(engine.peft_model, adapter_name=skill_id)
        adapter_mb, saved_dir_str = self._inject_and_maybe_persist(
            engine=engine,
            skill_id=skill_id,
            task_description=task_description,
            target_modules=chosen_modules,
            synth_sd=final_sd,
            persist=persist,
            register_crown=True,
            extra_keywords=extra_keywords,
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
        mode_name = "cold_init_micro" if init_mode == "cold_zero" else "hyper_init_micro"
        report = HyperSynthesisReport(
            skill_id=skill_id,
            mode=mode_name,
            embed_ms=round(embed_ms, 2),
            hyper_mlp_ms=round(hyper_mlp_ms, 2),
            qr_svd_ms=round(qr_svd_ms, 2),
            micro_train_ms=round(micro_train_ms, 2),
            total_ms=round(total_ms, 2),
            top_basis_weights=top_weights,
            target_modules=chosen_modules,
            adapter_mb=round(adapter_mb, 2),
            final_loss=step_losses[-1] if step_losses else None,
            saved_dir=saved_dir_str,
        )
        return report, step_losses
