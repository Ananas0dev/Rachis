"""Raw-quantized GGUF MoE expert shredder (EXP-017).

Slices a DeepSeek2-family GGUF model (e.g., GLM-4.7-Flash, DeepSeek-R1/V3)
directly disk-to-disk **without dequantizing** weights. Keeps the full dense
Spine (embeddings, attention/MLA, norms, dense leading blocks, shared experts,
and lm_head) 100% intact, and retains only the top-`keep_experts` routed
experts per MoE layer ranked by router bias + gate projection norm.
"""

from __future__ import annotations

import gc
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from gguf import GGUFEndian, GGUFReader, GGUFValueType, GGUFWriter

_LAYER_EXPERT_RE = re.compile(
    r"^blk\.(\d+)\.(ffn_(?:gate|up|down)_exps\.(?:weight|bias|scale)|ffn_gate_inp\.(?:weight|bias)|exp_probs_b\.bias)$"
)
_SKIP_FIELDS = {
    "GGUF.version",
    "GGUF.tensor_count",
    "GGUF.kv_count",
    "general.architecture",
    "general.alignment",
}


@dataclass
class ShredReport:
    src_path: str
    dst_path: str
    architecture: str
    orig_experts: int
    keep_experts: int
    moe_layers: int
    sliced_tensors: int
    total_tensors: int
    src_size_gb: float
    dst_size_gb: float
    elapsed_sec: float


def _zscore(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    std = float(np.std(arr))
    if std < 1e-8:
        return np.zeros_like(arr)
    return (arr - float(np.mean(arr))) / std


def _rank_layer_experts(
    gate_inp: np.ndarray,
    exp_bias: np.ndarray | None,
    keep_experts: int,
) -> np.ndarray:
    """Return sorted ascending indices of the top `keep_experts` experts."""
    gate_f32 = np.asarray(gate_inp, dtype=np.float32)
    gate_norm = np.linalg.norm(gate_f32, axis=1)
    score = _zscore(gate_norm)
    if exp_bias is not None:
        score = score + _zscore(np.asarray(exp_bias, dtype=np.float32))
    top_idx = np.argsort(score)[-keep_experts:]
    return np.sort(top_idx.astype(np.int64))


def shred_deepseek_gguf(
    src_path: str | Path,
    dst_path: str | Path,
    keep_experts: int,
) -> ShredReport:
    """Stream-slice `src_path` GGUF keeping `keep_experts` routed experts/layer."""
    t0 = time.perf_counter()
    src = Path(src_path)
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    reader = GGUFReader(str(src), mode="r")
    arch = str(reader.fields["general.architecture"].contents())
    count_key = f"{arch}.expert_count"
    used_key = f"{arch}.expert_used_count"
    if count_key not in reader.fields:
        raise ValueError(f"GGUF missing required key '{count_key}'.")

    orig_experts = int(reader.fields[count_key].contents())
    used_experts = int(reader.fields[used_key].contents()) if used_key in reader.fields else 1
    if not (used_experts <= keep_experts < orig_experts):
        raise ValueError(
            f"keep_experts={keep_experts} must be in [{used_experts}, {orig_experts - 1}]."
        )

    tensor_map = {t.name: t for t in reader.tensors}

    # Discover MoE layers and compute per-layer keep indices
    moe_layer_ids: set[int] = set()
    for t in reader.tensors:
        m = _LAYER_EXPERT_RE.match(t.name)
        if m and "_exps." in t.name:
            moe_layer_ids.add(int(m.group(1)))

    keep_indices_by_layer: dict[int, np.ndarray] = {}
    for layer_id in sorted(moe_layer_ids):
        gate_name = f"blk.{layer_id}.ffn_gate_inp.weight"
        bias_name = f"blk.{layer_id}.exp_probs_b.bias"
        if gate_name not in tensor_map:
            raise ValueError(f"Missing router tensor '{gate_name}'.")
        gate_t = tensor_map[gate_name]
        bias_t = tensor_map.get(bias_name)
        keep_indices_by_layer[layer_id] = _rank_layer_experts(
            gate_t.data,
            bias_t.data if bias_t is not None else None,
            keep_experts,
        )

    writer = GGUFWriter(
        path=str(dst),
        arch=arch,
        endianess=GGUFEndian.LITTLE,
        use_temp_file=False,
    )
    if reader.alignment != writer.data_alignment:
        writer.data_alignment = reader.alignment

    # Copy metadata fields with updated expert_count and name
    for key, field in reader.fields.items():
        if key in _SKIP_FIELDS:
            continue
        vtype = field.types[0]
        if key == count_key:
            writer.add_key_value(key, int(keep_experts), GGUFValueType.UINT32)
            continue
        if key == "general.name":
            orig_name = str(field.contents())
            writer.add_key_value(
                key,
                f"{orig_name}-RACHIS-Shred-{keep_experts}of{orig_experts}",
                GGUFValueType.STRING,
            )
            continue
        if vtype == GGUFValueType.ARRAY:
            sub_type = field.types[1]
            writer.add_key_value(key, field.contents(), GGUFValueType.ARRAY, sub_type=sub_type)
        else:
            writer.add_key_value(key, field.contents(), vtype)

    # Pass 1: register tensor headers
    sliced_count = 0
    slice_plan: list[tuple[Any, np.ndarray | None]] = []
    for t in reader.tensors:
        m = _LAYER_EXPERT_RE.match(t.name)
        if m and int(m.group(1)) in keep_indices_by_layer and t.data.shape[0] == orig_experts:
            idx = keep_indices_by_layer[int(m.group(1))]
            new_shape = (keep_experts, *t.data.shape[1:])
            if t.data.nbytes % orig_experts != 0:
                raise ValueError(
                    f"Tensor '{t.name}' nbytes={t.data.nbytes} not divisible by {orig_experts}."
                )
            new_nbytes = (t.data.nbytes // orig_experts) * keep_experts
            writer.add_tensor_info(
                t.name,
                new_shape,
                t.data.dtype,
                new_nbytes,
                raw_dtype=t.tensor_type,
            )
            slice_plan.append((t, idx))
            sliced_count += 1
        else:
            writer.add_tensor_info(
                t.name,
                t.data.shape,
                t.data.dtype,
                t.data.nbytes,
                raw_dtype=t.tensor_type,
            )
            slice_plan.append((t, None))

    # Write header, KV, and tensor info sections
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    # Pass 2: stream tensor bytes directly to disk (1 tensor in RAM at a time)
    for t, idx in slice_plan:
        if idx is not None:
            sliced_arr = np.ascontiguousarray(t.data[idx])
            writer.write_tensor_data(sliced_arr)
            del sliced_arr
        else:
            writer.write_tensor_data(t.data)

    writer.close()
    total_tensors = len(reader.tensors)
    del reader, writer, slice_plan, tensor_map
    gc.collect()

    verify_shredded_gguf(dst, arch=arch, expected_experts=keep_experts, expected_tensors=total_tensors)

    elapsed = time.perf_counter() - t0
    return ShredReport(
        src_path=str(src),
        dst_path=str(dst),
        architecture=arch,
        orig_experts=orig_experts,
        keep_experts=keep_experts,
        moe_layers=len(moe_layer_ids),
        sliced_tensors=sliced_count,
        total_tensors=total_tensors,
        src_size_gb=round(src.stat().st_size / (1024.0 ** 3), 3),
        dst_size_gb=round(dst.stat().st_size / (1024.0 ** 3), 3),
        elapsed_sec=round(elapsed, 2),
    )


def verify_shredded_gguf(
    gguf_path: str | Path,
    arch: str,
    expected_experts: int,
    expected_tensors: int,
) -> None:
    """Re-open a shredded GGUF and verify metadata and tensor shapes."""
    r = GGUFReader(str(gguf_path), mode="r")
    got_experts = int(r.fields[f"{arch}.expert_count"].contents())
    if got_experts != expected_experts:
        raise RuntimeError(f"Expected {arch}.expert_count={expected_experts}, got {got_experts}.")
    if len(r.tensors) != expected_tensors:
        raise RuntimeError(f"Expected {expected_tensors} tensors, got {len(r.tensors)}.")
    tmap = {t.name: t for t in r.tensors}
    for probe in ("blk.1.ffn_gate_exps.weight", "blk.1.ffn_gate_inp.weight"):
        if probe in tmap and int(tmap[probe].shape[-1]) != expected_experts:
            raise RuntimeError(
                f"Tensor '{probe}' GGML last dim={tmap[probe].shape[-1]}, expected {expected_experts}."
            )
