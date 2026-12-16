from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def ties_merge_state_dicts(
    state_dicts: list[dict[str, torch.Tensor]],
    weights: list[float] | None = None,
    density: float = 0.25,
) -> dict[str, torch.Tensor]:
    """Merge adapter state dicts via TIES (Trim, Elect Sign, Disjoint Merge)."""
    if not state_dicts:
        raise ValueError("state_dicts must be non-empty.")
    if len(state_dicts) == 1:
        return {k: v.clone() for k, v in state_dicts[0].items()}

    n = len(state_dicts)
    w = weights if weights is not None else [1.0] * n
    if len(w) != n:
        raise ValueError("weights length must match state_dicts length.")

    merged: dict[str, torch.Tensor] = {}
    keys = list(state_dicts[0].keys())
    density = max(0.01, min(1.0, float(density)))

    for key in keys:
        orig_dtype = state_dicts[0][key].dtype
        tensors = [sd[key].to(torch.float32) for sd in state_dicts]
        stacked = torch.stack(tensors, dim=0)  # (N, ...)

        # 1. Trim: keep only top-k magnitude parameters per adapter.
        flat = stacked.view(n, -1)
        numel = flat.shape[1]
        k = max(1, int(round(numel * density)))
        if k < numel:
            thresh = torch.topk(flat.abs(), k, dim=1, largest=True).values[:, -1:].clone()
            mask = flat.abs() >= thresh
            trimmed = torch.where(mask, flat, torch.zeros_like(flat))
        else:
            trimmed = flat

        # 2. Elect Sign: resolve directional conflicts by weighted magnitude sum.
        weight_vec = torch.tensor(w, dtype=torch.float32, device=trimmed.device).view(n, 1)
        weighted = trimmed * weight_vec
        elected_sign = torch.sign(weighted.sum(dim=0))

        # 3. Disjoint Merge: average only parameters agreeing with the elected sign.
        agree_mask = (torch.sign(trimmed) == elected_sign.unsqueeze(0)) & (trimmed != 0)
        denom = agree_mask.to(torch.float32).sum(dim=0).clamp(min=1.0)
        disjoint_sum = torch.where(agree_mask, weighted, torch.zeros_like(weighted)).sum(dim=0)
        merged_flat = disjoint_sum / denom
        merged[key] = merged_flat.view(stacked.shape[1:]).to(orig_dtype)

    return merged


@dataclass
class MountTelemetry:
    """Measured I/O and VRAM telemetry for a single skill mount operation."""

    skill_id: str
    source_tier: str  # "L1" | "L2" | "L3" | "TIES_MERGED"
    transfer_ms: float
    payload_mb: float
    vram_allocated_mb: float
    vram_budget_ok: bool


class WeightMMU:
    """3-Tier Semantic Page Memory Management Unit (L1 VRAM / L2 RAM / L3 NVMe SSD)."""

    def __init__(
        self,
        l3_store_dir: Path,
        l1_max_slots: int = 2,
        l2_max_pages: int = 8,
        vram_budget_mb: float = 4096.0,
        device: str | None = None,
    ) -> None:
        self.l3_store_dir = Path(l3_store_dir)
        self.l1_max_slots = l1_max_slots
        self.l2_max_pages = l2_max_pages
        self.vram_budget_mb = vram_budget_mb
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.l1_vram: OrderedDict[str, dict[str, torch.Tensor]] = OrderedDict()
        self.l2_ram: OrderedDict[str, dict[str, torch.Tensor]] = OrderedDict()
        self.hits = {"L1": 0, "L2": 0, "L3": 0, "TIES_MERGED": 0}

    def page_path(self, skill_id: str) -> Path:
        return self.l3_store_dir / skill_id / "adapter_model.safetensors"

    @staticmethod
    def _state_dict_mb(state_dict: dict[str, torch.Tensor]) -> float:
        total_bytes = sum(t.numel() * t.element_size() for t in state_dict.values())
        return total_bytes / (1024.0 * 1024.0)

    def _vram_mb(self) -> float:
        if self.device.startswith("cuda") and torch.cuda.is_available():
            return torch.cuda.memory_allocated() / (1024.0 * 1024.0)
        return 0.0

    def _sync(self) -> None:
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()

    def _insert_l2(self, skill_id: str, cpu_sd: dict[str, torch.Tensor]) -> None:
        if skill_id in self.l2_ram:
            self.l2_ram.move_to_end(skill_id)
            return
        while len(self.l2_ram) >= self.l2_max_pages:
            self.l2_ram.popitem(last=False)
        self.l2_ram[skill_id] = cpu_sd

    def _evict_l1_if_needed(self) -> None:
        while len(self.l1_vram) >= self.l1_max_slots:
            evicted_id, evicted_sd = self.l1_vram.popitem(last=False)
            if evicted_id not in self.l2_ram:
                cpu_sd = {k: v.detach().to("cpu") for k, v in evicted_sd.items()}
                self._insert_l2(evicted_id, cpu_sd)
            del evicted_sd
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def prefetch_to_l2(self, skill_id: str) -> float:
        """Load a cold Semantic Page from L3 NVMe SSD into L2 System RAM."""
        if skill_id in self.l1_vram or skill_id in self.l2_ram:
            if skill_id in self.l2_ram:
                self.l2_ram.move_to_end(skill_id)
            return 0.0
        path = self.page_path(skill_id)
        if not path.exists():
            raise FileNotFoundError(f"Semantic Page not found in L3: {path}")
        t0 = time.perf_counter()
        cpu_sd = load_file(str(path), device="cpu")
        self._insert_l2(skill_id, cpu_sd)
        return (time.perf_counter() - t0) * 1000.0

    def mount(self, skill_id: str) -> MountTelemetry:
        """Mount a Semantic Page into L1 GPU VRAM from the fastest available tier."""
        self._sync()
        t0 = time.perf_counter()

        if skill_id in self.l1_vram:
            self.l1_vram.move_to_end(skill_id)
            self._sync()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            payload_mb = self._state_dict_mb(self.l1_vram[skill_id])
            self.hits["L1"] += 1
            vram_mb = self._vram_mb()
            return MountTelemetry(
                skill_id=skill_id,
                source_tier="L1",
                transfer_ms=elapsed_ms,
                payload_mb=payload_mb,
                vram_allocated_mb=vram_mb,
                vram_budget_ok=vram_mb <= self.vram_budget_mb,
            )

        if skill_id in self.l2_ram:
            self._evict_l1_if_needed()
            cpu_sd = self.l2_ram[skill_id]
            self.l2_ram.move_to_end(skill_id)
            gpu_sd = {k: v.to(self.device, non_blocking=False) for k, v in cpu_sd.items()}
            self._sync()
            self.l1_vram[skill_id] = gpu_sd
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            payload_mb = self._state_dict_mb(gpu_sd)
            self.hits["L2"] += 1
            vram_mb = self._vram_mb()
            return MountTelemetry(
                skill_id=skill_id,
                source_tier="L2",
                transfer_ms=elapsed_ms,
                payload_mb=payload_mb,
                vram_allocated_mb=vram_mb,
                vram_budget_ok=vram_mb <= self.vram_budget_mb,
            )

        path = self.page_path(skill_id)
        if not path.exists():
            raise FileNotFoundError(f"Semantic Page not found in L3: {path}")
        self._evict_l1_if_needed()
        cpu_sd = load_file(str(path), device="cpu")
        self._insert_l2(skill_id, cpu_sd)
        gpu_sd = {k: v.to(self.device, non_blocking=False) for k, v in cpu_sd.items()}
        self._sync()
        self.l1_vram[skill_id] = gpu_sd
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        payload_mb = self._state_dict_mb(gpu_sd)
        self.hits["L3"] += 1
        vram_mb = self._vram_mb()
        return MountTelemetry(
            skill_id=skill_id,
            source_tier="L3",
            transfer_ms=elapsed_ms,
            payload_mb=payload_mb,
            vram_allocated_mb=vram_mb,
            vram_budget_ok=vram_mb <= self.vram_budget_mb,
        )

    def mount_composed(
        self,
        skill_ids: list[str],
        mode: str = "slot_separated",
        ties_density: float = 0.25,
    ) -> list[MountTelemetry]:
        """Mount multiple skills either in separate L1 slots or merged via TIES."""
        if mode != "ties_merge" or len(skill_ids) <= 1:
            return [self.mount(sid) for sid in skill_ids]

        self._sync()
        t0 = time.perf_counter()
        cpu_dicts: list[dict[str, torch.Tensor]] = []
        for sid in skill_ids:
            if sid not in self.l2_ram:
                self.prefetch_to_l2(sid)
            cpu_dicts.append(self.l2_ram[sid])

        merged_cpu = ties_merge_state_dicts(cpu_dicts, density=ties_density)
        merged_id = "+".join(skill_ids)
        self._evict_l1_if_needed()
        gpu_sd = {k: v.to(self.device, non_blocking=False) for k, v in merged_cpu.items()}
        self._sync()
        self.l1_vram[merged_id] = gpu_sd
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        payload_mb = self._state_dict_mb(gpu_sd)
        self.hits["TIES_MERGED"] += 1
        vram_mb = self._vram_mb()
        return [
            MountTelemetry(
                skill_id=merged_id,
                source_tier="TIES_MERGED",
                transfer_ms=elapsed_ms,
                payload_mb=payload_mb,
                vram_allocated_mb=vram_mb,
                vram_budget_ok=vram_mb <= self.vram_budget_mb,
            )
        ]

    def evict_all_l1(self) -> None:
        """Clear L1 GPU VRAM slots while keeping L2 RAM warm."""
        self.l1_vram.clear()
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def evict_all(self) -> None:
        """Clear both L1 VRAM and L2 RAM caches (forces cold L3 NVMe reads)."""
        self.evict_all_l1()
        self.l2_ram.clear()

    def stats(self) -> dict:
        return {
            "l1_resident": list(self.l1_vram.keys()),
            "l2_resident": list(self.l2_ram.keys()),
            "hits": dict(self.hits),
            "vram_allocated_mb": round(self._vram_mb(), 2),
            "vram_budget_mb": self.vram_budget_mb,
        }


def save_semantic_page(l3_store_dir: Path, skill_id: str, state_dict: dict[str, torch.Tensor]) -> Path:
    """Persist a LoRA Semantic Page safely to L3 SSD."""
    target_dir = Path(l3_store_dir) / skill_id
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / "adapter_model.safetensors"
    save_file(state_dict, str(out_path))
    return out_path
