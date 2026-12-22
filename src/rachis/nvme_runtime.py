"""Real disk/NVMe-paged runtime for ``RachisV04LM`` (+ optional ``SpineEagleDraftHead``).

Separates a trained ``RachisV04LM`` into:
  - ``spine.pt``: pinned non-routed-expert parameters ONLY (embeddings, attention,
    norms, shared expert, outer/lookahead/inner routers, biases, optional draft head).
    Zero routed expert weights (``w_gate``, ``w_up``, ``w_down``) are stored here.
  - ``fragments.bin``: routed expert weights grouped contiguously by
    ``(layer_id, frag_id)`` in either raw ``bf16`` or real bit-packed ``int4``
    (``pack_int4_symmetric`` + ``uint8`` nibbles + ``bfloat16`` per-row scales).
  - ``manifest.json``: model config, precision, exact byte offsets, per-layer
    calibrated entropy thresholds, and optional serialized tokenizer.

During inference, ``NVMePagedRachisRuntime`` keeps at most ``max_active_frags_per_layer``
unpacked fragment(s) resident per layer (e.g. ``1/4 = 25%`` of routed experts for ``K=1``),
streams cold fragments directly from ``fragments.bin`` via ``seek`` + ``read``, overlaps
lookahead predictions on a background thread via ``lookahead_router``, and supports
exact speculative verification via ``SpineEagleDraftHead``.
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .phase3_data import SimpleWordTokenizer
from .security import safe_child_path
from .v04_swap_engine import (
    CausalSelfAttention,
    DenseFFNWrapper,
    RMSNorm,
    RachisV04LM,
    RMSNorm as _RMSNorm,
    SpineEagleDraftHead,
    SwiGLUFFN,
    pack_int4_symmetric,
    unpack_int4_symmetric,
)


def _is_routed_expert_key(key: str) -> bool:
    parts = key.split(".")
    return len(parts) >= 4 and parts[0] == "blocks" and parts[2] == "ffn" and parts[3] in (
        "w_gate",
        "w_up",
        "w_down",
    )


def _serialize_fragment(
    wg_f: torch.Tensor,
    wu_f: torch.Tensor,
    wd_f: torch.Tensor,
    precision: str,
) -> Tuple[bytes, Dict[str, Any]]:
    """Serialize one ``(layer_id, frag_id)`` fragment tensor tuple into contiguous bytes."""
    chunks: List[bytes] = []
    meta: Dict[str, Any] = {}
    offset = 0

    def _append_tensor(name: str, t: torch.Tensor) -> None:
        nonlocal offset
        raw = t.contiguous().view(torch.uint8).cpu().numpy().tobytes()
        meta[name] = {
            "offset": offset,
            "nbytes": len(raw),
            "shape": list(t.shape),
            "dtype": str(t.dtype).replace("torch.", ""),
        }
        chunks.append(raw)
        offset += len(raw)

    if precision == "bf16":
        _append_tensor("w_gate", wg_f.to(torch.bfloat16))
        _append_tensor("w_up", wu_f.to(torch.bfloat16))
        _append_tensor("w_down", wd_f.to(torch.bfloat16))
    elif precision == "int4":
        gp, gs = pack_int4_symmetric(wg_f)
        up, us = pack_int4_symmetric(wu_f)
        dp, ds = pack_int4_symmetric(wd_f)
        _append_tensor("w_gate_packed", gp)
        _append_tensor("w_gate_scale", gs)
        _append_tensor("w_up_packed", up)
        _append_tensor("w_up_scale", us)
        _append_tensor("w_down_packed", dp)
        _append_tensor("w_down_scale", ds)
    else:
        raise ValueError(f"Unsupported bundle precision: {precision!r}")

    meta["block_nbytes"] = offset
    return b"".join(chunks), meta


def _deserialize_fragment(
    raw: bytes,
    frag_meta: Dict[str, Any],
    precision: str,
    device: torch.device,
    compute_dtype: torch.dtype,
    d_model: int,
    d_ff_exp: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deserialize and (if INT4) unpack one fragment block onto ``device``."""
    mv = torch.frombuffer(bytearray(raw), dtype=torch.uint8)

    def _slice(name: str, torch_dtype: torch.dtype) -> torch.Tensor:
        info = frag_meta[name]
        off, nb = int(info["offset"]), int(info["nbytes"])
        return mv[off : off + nb].view(torch_dtype).view(*info["shape"]).to(device=device)

    if precision == "bf16":
        wg = _slice("w_gate", torch.bfloat16).to(compute_dtype)
        wu = _slice("w_up", torch.bfloat16).to(compute_dtype)
        wd = _slice("w_down", torch.bfloat16).to(compute_dtype)
        return wg, wu, wd
    if precision == "int4":
        gp = _slice("w_gate_packed", torch.uint8)
        gs = _slice("w_gate_scale", torch.bfloat16)
        up = _slice("w_up_packed", torch.uint8)
        us = _slice("w_up_scale", torch.bfloat16)
        dp = _slice("w_down_packed", torch.uint8)
        ds = _slice("w_down_scale", torch.bfloat16)
        wg = unpack_int4_symmetric(gp, gs, dtype=compute_dtype, orig_cols=d_ff_exp)
        wu = unpack_int4_symmetric(up, us, dtype=compute_dtype, orig_cols=d_ff_exp)
        wd = unpack_int4_symmetric(dp, ds, dtype=compute_dtype, orig_cols=d_model)
        return wg, wu, wd
    raise ValueError(f"Unsupported bundle precision: {precision!r}")


def export_rachis_bundle(
    model: RachisV04LM,
    bundle_dir: Path,
    precision: str = "int4",
    draft_head: Optional[SpineEagleDraftHead] = None,
    tokenizer_dict: Optional[dict] = None,
) -> Dict[str, Any]:
    """Export a ``RachisV04LM`` into a disk-paged bundle (``spine.pt`` + ``fragments.bin`` + ``manifest.json``)."""
    if model.arch_kind != "rachis_v04":
        raise ValueError(f"Expected arch_kind='rachis_v04', got {model.arch_kind!r}.")
    if precision not in ("bf16", "int4"):
        raise ValueError(f"Unsupported precision {precision!r}; expected 'bf16' or 'int4'.")

    out_dir = Path(bundle_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spine_path = safe_child_path(out_dir, "spine.pt")
    frags_path = safe_child_path(out_dir, "fragments.bin")
    manifest_path = safe_child_path(out_dir, "manifest.json")

    # 1) Save ONLY Spine + router parameters (strictly exclude routed experts w_gate/w_up/w_down).
    full_sd = model.state_dict()
    spine_sd = {k: v.detach().cpu().clone() for k, v in full_sd.items() if not _is_routed_expert_key(k)}
    if any(_is_routed_expert_key(k) for k in spine_sd):
        raise AssertionError("Routed expert parameter leaked into spine.pt!")

    payload: Dict[str, Any] = {"spine": spine_sd}
    if draft_head is not None:
        payload["draft_head"] = {k: v.detach().cpu().clone() for k, v in draft_head.state_dict().items()}
    torch.save(payload, str(spine_path))

    # 2) Write all routed experts contiguously by (layer_id, frag_id).
    epf = model.num_experts // model.num_frags
    frag_meta: Optional[Dict[str, Any]] = None
    with open(frags_path, "wb") as f_out:
        for l_idx, blk in enumerate(model.blocks):
            ffn = blk.ffn
            for frag_id in range(model.num_frags):
                e0 = frag_id * epf
                e1 = e0 + epf
                raw_bytes, meta = _serialize_fragment(
                    ffn.w_gate.data[e0:e1].detach(),
                    ffn.w_up.data[e0:e1].detach(),
                    ffn.w_down.data[e0:e1].detach(),
                    precision=precision,
                )
                if frag_meta is None:
                    frag_meta = meta
                elif meta["block_nbytes"] != frag_meta["block_nbytes"]:
                    raise ValueError("Inconsistent fragment block byte size across layers.")
                f_out.write(raw_bytes)

    assert frag_meta is not None
    d_ff_exp = int(model.blocks[0].ffn.w_gate.shape[2])
    manifest = {
        "format": "rachis_v04_nvme_bundle_v1",
        "precision": precision,
        "arch": {
            "vocab_size": int(model.vocab_size),
            "n_layers": int(model.n_layers),
            "d_model": int(model.d_model),
            "n_heads": int(model.n_heads),
            "d_ff_exp": d_ff_exp,
            "num_experts": int(model.num_experts),
            "num_frags": int(model.num_frags),
            "experts_per_frag": int(epf),
            "top_k": int(model.blocks[0].ffn.top_k),
            "chunk_size": int(model.chunk_size),
            "max_seq_len": int(model.max_seq_len),
            "recency_summary": bool(getattr(model, "recency_summary", False)),
        },
        "layer_entropy_thresh": [float(blk.ffn.entropy_thresh) for blk in model.blocks],
        "has_draft_head": draft_head is not None,
        "n_draft_layers": int(getattr(draft_head, "n_layers", 1)) if draft_head is not None else 0,
        "fragment_layout": frag_meta,
        "spine_bytes": int(spine_path.stat().st_size),
        "fragments_bin_bytes": int(frags_path.stat().st_size),
        "tokenizer": tokenizer_dict,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


class _DiskBackedPagerState:
    """Shared file handle, background prefetch executor, and telemetry counters."""

    def __init__(
        self,
        fragments_path: Path,
        num_frags: int,
        frag_meta: Dict[str, Any],
        precision: str,
        device: torch.device,
        compute_dtype: torch.dtype,
        d_model: int,
        d_ff_exp: int,
        use_lookahead_prefetch: bool,
    ) -> None:
        self.fragments_path = fragments_path
        self.num_frags = num_frags
        self.frag_meta = frag_meta
        self.block_nbytes = int(frag_meta["block_nbytes"])
        self.precision = precision
        self.device = device
        self.compute_dtype = compute_dtype
        self.d_model = d_model
        self.d_ff_exp = d_ff_exp
        self.use_lookahead_prefetch = use_lookahead_prefetch

        self._fh = open(self.fragments_path, "rb")
        self._io_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1) if use_lookahead_prefetch else None

        # Telemetry counters
        self.disk_reads = 0
        self.bytes_read_from_disk = 0
        self.vram_hits = 0
        self.prefetch_hits = 0
        self.prefetch_misses = 0
        self.disk_read_ms = 0.0
        self.unpack_ms = 0.0

    def reset_stats(self) -> None:
        self.disk_reads = 0
        self.bytes_read_from_disk = 0
        self.vram_hits = 0
        self.prefetch_hits = 0
        self.prefetch_misses = 0
        self.disk_read_ms = 0.0
        self.unpack_ms = 0.0

    def read_fragment_bytes(self, layer_id: int, frag_id: int) -> Tuple[bytes, float]:
        off = (layer_id * self.num_frags + frag_id) * self.block_nbytes
        t0 = time.perf_counter()
        with self._io_lock:
            self._fh.seek(off)
            raw = self._fh.read(self.block_nbytes)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if len(raw) != self.block_nbytes:
            raise IOError(
                f"Short read for layer={layer_id}, frag={frag_id}: {len(raw)} != {self.block_nbytes}"
            )
        return raw, dt_ms

    def decode_fragment(self, raw: bytes) -> Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], float]:
        t0 = time.perf_counter()
        tensors = _deserialize_fragment(
            raw,
            self.frag_meta,
            self.precision,
            self.device,
            self.compute_dtype,
            self.d_model,
            self.d_ff_exp,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return tensors, dt_ms

    def load_fragment_sync(self, layer_id: int, frag_id: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw, read_ms = self.read_fragment_bytes(layer_id, frag_id)
        tensors, unpack_ms = self.decode_fragment(raw)
        self.disk_reads += 1
        self.bytes_read_from_disk += self.block_nbytes
        self.disk_read_ms += read_ms
        self.unpack_ms += unpack_ms
        return tensors

    def schedule_prefetch(self, layer_id: int, frag_id: int) -> Optional[Future]:
        if not self.use_lookahead_prefetch or self._executor is None:
            return None
        return self._executor.submit(self.read_fragment_bytes, layer_id, frag_id)

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        if not self._fh.closed:
            self._fh.close()


class PagedFragmentMoELayer(nn.Module):
    """Disk-backed ``RachisV04FragmentMoE`` layer holding zero permanent routed expert weights."""

    def __init__(
        self,
        layer_id: int,
        d_model: int,
        d_ff_exp: int,
        num_experts: int,
        num_frags: int,
        top_k: int,
        chunk_size: int,
        entropy_thresh: float,
        pager: _DiskBackedPagerState,
        max_active_frags: int = 1,
        recency_summary: bool = False,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.num_experts = num_experts
        self.num_frags = num_frags
        self.experts_per_frag = num_experts // num_frags
        self.top_k = top_k
        self.chunk_size = chunk_size
        self.entropy_thresh = entropy_thresh
        self.recency_summary = bool(recency_summary)
        self.route_mode = "k1"
        self.pager = pager
        self.max_active_frags = max(1, int(max_active_frags))

        self.shared_expert = SwiGLUFFN(d_model, d_ff_exp)
        self.frag_router = nn.Linear(d_model, num_frags, bias=False)
        self.lookahead_router = nn.Linear(d_model, num_frags, bias=False)
        self.inner_router = nn.Linear(d_model, num_experts, bias=False)

        self.register_buffer("frag_bias", torch.zeros(num_frags, dtype=torch.float32))
        self.register_buffer("exp_bias", torch.zeros(num_experts, dtype=torch.float32))

        self._active_cache: OrderedDict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = OrderedDict()
        self._pending_prefetch: Optional[Tuple[int, Future]] = None
        self.peak_active_frags = 0

    def clear_cache(self) -> None:
        if self._pending_prefetch is not None:
            _, fut = self._pending_prefetch
            fut.cancel()
            self._pending_prefetch = None
        self._active_cache.clear()
        self.peak_active_frags = 0

    def _evict_to_limit(self, limit: int, protected: set[int]) -> None:
        while len(self._active_cache) > limit:
            victim = next((k for k in self._active_cache.keys() if k not in protected), None)
            if victim is None:
                break
            self._active_cache.pop(victim)

    def _mount_fragment(
        self,
        frag_id: int,
        protected: set[int],
        allow_slots: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if frag_id in self._active_cache:
            self._active_cache.move_to_end(frag_id)
            self.pager.vram_hits += 1
            return self._active_cache[frag_id]

        # Evict inactive slots first so VRAM residency stays strictly bounded.
        self._evict_to_limit(max(0, allow_slots - 1), protected=protected)

        tensors: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
        if self._pending_prefetch is not None:
            pf_id, fut = self._pending_prefetch
            if pf_id == frag_id:
                raw, read_ms = fut.result()
                self._pending_prefetch = None
                tensors, unpack_ms = self.pager.decode_fragment(raw)
                self.pager.disk_reads += 1
                self.pager.bytes_read_from_disk += self.pager.block_nbytes
                self.pager.disk_read_ms += read_ms
                self.pager.unpack_ms += unpack_ms
                self.pager.prefetch_hits += 1
            else:
                self.pager.prefetch_misses += 1

        if tensors is None:
            tensors = self.pager.load_fragment_sync(self.layer_id, frag_id)

        self._active_cache[frag_id] = tensors
        self.peak_active_frags = max(self.peak_active_frags, len(self._active_cache))
        return tensors

    def _maybe_schedule_prefetch(self, pred_frag_id: int) -> None:
        if not self.pager.use_lookahead_prefetch:
            return
        if pred_frag_id in self._active_cache:
            return
        if self._pending_prefetch is not None and self._pending_prefetch[0] == pred_frag_id:
            return
        fut = self.pager.schedule_prefetch(self.layer_id, pred_frag_id)
        if fut is not None:
            self._pending_prefetch = (pred_frag_id, fut)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        c = self.chunk_size
        n_chunks = (seq_len + c - 1) // c

        # Strictly causal chunk summary vectors (identical to RachisV04FragmentMoE).
        ctx_list = [x[:, 0, :]]
        chunk_summaries: List[torch.Tensor] = []
        for m in range(n_chunks):
            c_end = min(seq_len, (m + 1) * c)
            cm = x[:, m * c : c_end, :].mean(dim=1)
            cs = (0.5 * cm + 0.5 * x[:, c_end - 1, :]) if self.recency_summary else cm
            chunk_summaries.append(cs)
            if m >= 1:
                ctx_list.append(chunk_summaries[m - 1])
        ctxs = torch.stack(ctx_list, dim=1)  # (B, n_chunks, D)

        frag_logits = self.frag_router(ctxs)
        frag_probs = F.softmax(frag_logits.float(), dim=-1)
        log_f = math.log(max(2, self.num_frags))
        norm_ent = -(frag_probs * frag_probs.clamp_min(1e-8).log()).sum(dim=-1) / log_f

        frag_biased = frag_logits.detach().float() + self.frag_bias
        _, top2_frags = torch.topk(frag_biased, k=2, dim=-1)

        if self.route_mode == "k1":
            k_per_chunk = torch.ones((bsz, n_chunks), dtype=torch.long, device=x.device)
        elif self.route_mode == "k2":
            k_per_chunk = torch.full((bsz, n_chunks), 2, dtype=torch.long, device=x.device)
        elif self.route_mode == "adaptive":
            k_per_chunk = torch.where(
                norm_ent >= self.entropy_thresh,
                torch.full_like(norm_ent, 2, dtype=torch.long),
                torch.ones_like(norm_ent, dtype=torch.long),
            )
        else:
            raise ValueError(f"Unknown route_mode={self.route_mode!r}")

        frag_mask = torch.zeros_like(frag_probs)
        frag_mask.scatter_(-1, top2_frags[:, :, :1], 1.0)
        frag_mask.scatter_add_(-1, top2_frags[:, :, 1:2], (k_per_chunk == 2).float().unsqueeze(-1))

        p_active = (frag_probs * frag_mask).sum(dim=-1, keepdim=True)
        frag_ste = 1.0 - p_active.detach() + p_active

        tok_frag_mask = frag_mask.repeat_interleave(c, dim=1)[:, :seq_len, :]
        tok_exp_mask = tok_frag_mask.repeat_interleave(self.experts_per_frag, dim=-1)
        tok_ste = frag_ste.repeat_interleave(c, dim=1)[:, :seq_len, :]

        inner_logits = self.inner_router(x)
        masked_inner = inner_logits.float() - (1.0 - tok_exp_mask) * 1e4
        biased_inner = masked_inner.detach() + self.exp_bias.view(1, 1, -1)
        sel_exp = torch.topk(biased_inner, k=self.top_k, dim=-1).indices
        sel_logits = masked_inner.gather(-1, sel_exp)
        sel_w = F.softmax(sel_logits, dim=-1) * tok_ste

        routed = torch.zeros_like(x)
        epf = self.experts_per_frag
        for m in range(n_chunks):
            s0 = m * c
            s1 = min(seq_len, (m + 1) * c)

            # Determine active fragment(s) needed strictly by chunk m.
            needed_mask = (frag_mask[:, m, :] > 0.5).any(dim=0)
            needed_frags = [int(i) for i in torch.nonzero(needed_mask, as_tuple=False).reshape(-1).tolist()]
            allow_slots = max(self.max_active_frags, len(needed_frags))
            protected = set(needed_frags)

            mounted: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
            for fid in needed_frags:
                mounted[fid] = self._mount_fragment(fid, protected=protected, allow_slots=allow_slots)

            # Schedule 1-chunk-ahead lookahead prefetch for chunk m + 2 from chunk m's summary.
            if m + 2 < n_chunks:
                la_logits = self.lookahead_router(chunk_summaries[m].detach())
                pred_frag = int(torch.argmax(la_logits[0]).item())
                self._maybe_schedule_prefetch(pred_frag)

            xm = x[:, s0:s1, :].reshape(-1, d_model)
            exp_m = sel_exp[:, s0:s1, :].reshape(-1, self.top_k)
            w_m = sel_w[:, s0:s1, :].reshape(-1, self.top_k).to(x.dtype)
            out_m = torch.zeros_like(xm)

            for fid in needed_frags:
                wg_f, wu_f, wd_f = mounted[fid]
                e_start = fid * epf
                for le in range(epf):
                    g_exp = e_start + le
                    match_pos = torch.nonzero(exp_m == g_exp, as_tuple=False)
                    if match_pos.numel() == 0:
                        continue
                    tok_idx = match_pos[:, 0]
                    k_idx = match_pos[:, 1]
                    xe = xm[tok_idx]
                    ye = torch.matmul(
                        F.silu(torch.matmul(xe, wg_f[le])) * torch.matmul(xe, wu_f[le]),
                        wd_f[le],
                    )
                    out_m.index_add_(0, tok_idx, ye * w_m[tok_idx, k_idx].unsqueeze(-1))

            routed[:, s0:s1, :] = out_m.view(bsz, s1 - s0, d_model)
            # Evict temporary K=2 fragment immediately after chunk completes so steady-state stays bounded.
            self._evict_to_limit(self.max_active_frags, protected=set())

        return self.shared_expert(x) + routed


class _PagedBlock(nn.Module):
    def __init__(self, ffn: PagedFragmentMoELayer, d_model: int, n_heads: int, max_seq_len: int) -> None:
        super().__init__()
        self.ln1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, max_seq_len=max_seq_len)
        self.ln2 = RMSNorm(d_model)
        self.ffn = ffn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.ffn(self.ln2(x))


class _StandaloneEagleDraftHead(nn.Module):
    """Lightweight multi-layer EAGLE draft head matching ``SpineEagleDraftHead`` state dict."""

    def __init__(self, d_model: int, n_heads: int, max_seq_len: int, n_layers: int = 1) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_layers = max(1, int(n_layers))
        self.fc_fuse = nn.Linear(2 * d_model, d_model, bias=False)
        self.block = self._make_block(d_model, n_heads, max_seq_len)
        self.extra_blocks = nn.ModuleList(
            [self._make_block(d_model, n_heads, max_seq_len) for _ in range(self.n_layers - 1)]
        )
        self.ln_f = _RMSNorm(d_model)

    @staticmethod
    def _make_block(d_model: int, n_heads: int, max_seq_len: int) -> nn.Module:
        blk = nn.Module()
        blk.ln1 = _RMSNorm(d_model)
        blk.attn = CausalSelfAttention(d_model, n_heads, max_seq_len=max_seq_len)
        blk.ln2 = _RMSNorm(d_model)
        blk.ffn = DenseFFNWrapper(d_model, d_model * 2)
        return blk

    def forward_from_hidden(
        self,
        prev_hidden: torch.Tensor,
        next_tok_ids: torch.Tensor,
        tok_emb: nn.Embedding,
        lm_head: nn.Linear,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        emb = tok_emb(next_tok_ids).to(prev_hidden.dtype)
        h_out = self.fc_fuse(torch.cat([prev_hidden, emb], dim=-1))
        for blk in (self.block, *self.extra_blocks):
            h = h_out + blk.attn(blk.ln1(h_out))
            ffn_out, _, _ = blk.ffn(blk.ln2(h))
            h_out = h + ffn_out
        logits = lm_head(self.ln_f(h_out))
        return logits, h_out


class NVMePagedRachisRuntime(nn.Module):
    """End-to-end ``RachisV04LM`` inference runtime streaming routed fragments from disk/NVMe."""

    def __init__(
        self,
        manifest: Dict[str, Any],
        pager: _DiskBackedPagerState,
        max_active_frags_per_layer: int = 1,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        arch = manifest["arch"]
        self.manifest = manifest
        self.pager = pager
        self.compute_dtype = compute_dtype
        self.vocab_size = int(arch["vocab_size"])
        self.n_layers = int(arch["n_layers"])
        self.d_model = int(arch["d_model"])
        self.n_heads = int(arch["n_heads"])
        self.d_ff_exp = int(arch["d_ff_exp"])
        self.num_experts = int(arch["num_experts"])
        self.num_frags = int(arch["num_frags"])
        self.experts_per_frag = int(arch["experts_per_frag"])
        self.top_k = int(arch["top_k"])
        self.chunk_size = int(arch["chunk_size"])
        self.max_seq_len = int(arch["max_seq_len"])
        self.recency_summary = bool(arch.get("recency_summary", False))
        self.max_active_frags_per_layer = max(1, int(max_active_frags_per_layer))
        self.precision = str(manifest["precision"])

        self.tok_emb = nn.Embedding(self.vocab_size, self.d_model)
        ent_list = manifest.get("layer_entropy_thresh", [0.85] * self.n_layers)
        self.blocks = nn.ModuleList(
            [
                _PagedBlock(
                    PagedFragmentMoELayer(
                        layer_id=l_idx,
                        d_model=self.d_model,
                        d_ff_exp=self.d_ff_exp,
                        num_experts=self.num_experts,
                        num_frags=self.num_frags,
                        top_k=self.top_k,
                        chunk_size=self.chunk_size,
                        entropy_thresh=float(ent_list[l_idx]),
                        pager=pager,
                        max_active_frags=self.max_active_frags_per_layer,
                        recency_summary=self.recency_summary,
                    ),
                    self.d_model,
                    self.n_heads,
                    self.max_seq_len,
                )
                for l_idx in range(self.n_layers)
            ]
        )
        self.ln_f = RMSNorm(self.d_model)
        self.lm_head = nn.Linear(self.d_model, self.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.draft_head: Optional[_StandaloneEagleDraftHead] = None
        if manifest.get("has_draft_head"):
            n_draft = int(manifest.get("n_draft_layers", 1))
            self.draft_head = _StandaloneEagleDraftHead(
                self.d_model, self.n_heads, self.max_seq_len, n_layers=n_draft
            )

        tok_data = manifest.get("tokenizer")
        self.tokenizer: Optional[SimpleWordTokenizer] = (
            SimpleWordTokenizer.from_dict(tok_data) if isinstance(tok_data, dict) else None
        )

    @classmethod
    def from_bundle(
        cls,
        bundle_dir: Path,
        device: str | torch.device = "cpu",
        max_active_frags_per_layer: int = 1,
        use_lookahead_prefetch: bool = True,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> "NVMePagedRachisRuntime":
        bdir = Path(bundle_dir)
        manifest_path = safe_child_path(bdir, "manifest.json")
        spine_path = safe_child_path(bdir, "spine.pt")
        frags_path = safe_child_path(bdir, "fragments.bin")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        dev = torch.device(device)
        arch = manifest["arch"]

        pager = _DiskBackedPagerState(
            fragments_path=frags_path,
            num_frags=int(arch["num_frags"]),
            frag_meta=manifest["fragment_layout"],
            precision=str(manifest["precision"]),
            device=dev,
            compute_dtype=compute_dtype,
            d_model=int(arch["d_model"]),
            d_ff_exp=int(arch["d_ff_exp"]),
            use_lookahead_prefetch=use_lookahead_prefetch,
        )
        runtime = cls(
            manifest=manifest,
            pager=pager,
            max_active_frags_per_layer=max_active_frags_per_layer,
            compute_dtype=compute_dtype,
        )

        payload = torch.load(str(spine_path), map_location="cpu", weights_only=True)
        spine_sd = payload["spine"]
        if any(_is_routed_expert_key(k) for k in spine_sd):
            pager.close()
            raise ValueError("Invalid bundle: spine.pt must not contain routed expert weights.")

        runtime.load_state_dict(spine_sd, strict=False)
        if runtime.draft_head is not None and "draft_head" in payload:
            runtime.draft_head.load_state_dict(payload["draft_head"], strict=True)

        runtime.to(device=dev, dtype=compute_dtype)
        # Keep routing load-balance biases in float32 just like RachisV04LM.
        for blk in runtime.blocks:
            blk.ffn.frag_bias.data = blk.ffn.frag_bias.data.float()
            blk.ffn.exp_bias.data = blk.ffn.exp_bias.data.float()
        runtime.eval()
        return runtime

    def set_route_mode(self, route_mode: str) -> None:
        for blk in self.blocks:
            blk.ffn.route_mode = route_mode

    def clear_caches(self) -> None:
        for blk in self.blocks:
            blk.ffn.clear_cache()

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        return_hidden: bool = False,
    ):
        x = self.tok_emb(input_ids)
        for blk in self.blocks:
            x = blk(x)
        hidden = x
        logits = self.lm_head(self.ln_f(hidden))
        if return_hidden:
            return logits, hidden
        return logits

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 64,
        gamma: int = 6,
        route_mode: str = "k1",
        use_speculation: bool = True,
        reset_stats: bool = True,
    ) -> Dict[str, Any]:
        """Generate tokens strictly streaming routed fragments from disk/NVMe."""
        self.eval()
        self.set_route_mode(route_mode)
        if reset_stats:
            self.pager.reset_stats()
            self.clear_caches()

        dev = next(self.parameters()).device
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)

        idx = prompt_ids.unsqueeze(0).to(dev)
        gen_tokens: List[int] = []
        cached_hidden: Optional[torch.Tensor] = None
        spec_events = 0
        total_drafted = 0
        total_accepted = 0
        can_spec = bool(use_speculation and self.draft_head is not None)
        t0 = time.perf_counter()

        while len(gen_tokens) < max_new_tokens:
            cur_len = idx.shape[1]
            is_boundary = cur_len % self.chunk_size == 0
            rem = max_new_tokens - len(gen_tokens)
            g = min(gamma, rem)

            if can_spec and is_boundary and cached_hidden is not None and cached_hidden.shape[1] >= 1 and g >= 2:
                assert self.draft_head is not None
                cur_h_seq = cached_hidden
                cur_tok_seq = idx[:, 1:]
                draft_toks: List[int] = []
                for _ in range(g):
                    d_logits, d_h = self.draft_head.forward_from_hidden(
                        cur_h_seq, cur_tok_seq, self.tok_emb, self.lm_head
                    )
                    dt = torch.argmax(d_logits[:, -1, :], dim=-1)
                    draft_toks.append(int(dt.item()))
                    cur_h_seq = torch.cat([cur_h_seq, d_h[:, -1:, :]], dim=1)
                    cur_tok_seq = torch.cat([cur_tok_seq, dt.view(1, 1)], dim=1)

                cand = torch.cat([idx, torch.tensor([draft_toks], dtype=torch.long, device=dev)], dim=1)
                t_logits, t_hidden = self.forward(cand, return_hidden=True)

                n_acc = 0
                verified: List[int] = []
                for i in range(g):
                    tgt_tok = int(torch.argmax(t_logits[0, cur_len - 1 + i, :]).item())
                    if tgt_tok == draft_toks[i]:
                        verified.append(tgt_tok)
                        n_acc += 1
                    else:
                        verified.append(tgt_tok)
                        break
                else:
                    if len(gen_tokens) + len(verified) < max_new_tokens:
                        verified.append(int(torch.argmax(t_logits[0, cur_len - 1 + g, :]).item()))

                spec_events += 1
                total_drafted += g
                total_accepted += n_acc
                gen_tokens.extend(verified)
                idx = torch.cat([idx, torch.tensor([verified], dtype=torch.long, device=dev)], dim=1)
                cached_hidden = t_hidden[:, : idx.shape[1] - 1, :]
            else:
                t_logits, t_hidden = self.forward(idx, return_hidden=True)
                nxt = int(torch.argmax(t_logits[0, -1, :]).item())
                gen_tokens.append(nxt)
                idx = torch.cat([idx, torch.tensor([[nxt]], dtype=torch.long, device=dev)], dim=1)
                cached_hidden = t_hidden

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        tokens = gen_tokens[:max_new_tokens]
        decoded = self.tokenizer.decode(tokens) if self.tokenizer is not None else None
        peak_vram_mb = (
            torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0) if dev.type == "cuda" else 0.0
        )
        peak_active_frags = max((blk.ffn.peak_active_frags for blk in self.blocks), default=0)

        return {
            "tokens": tokens,
            "text": decoded,
            "wall_ms": round(wall_ms, 2),
            "tok_s": round(len(tokens) / max(1e-6, wall_ms / 1000.0), 2),
            "spec_events": spec_events,
            "total_drafted": total_drafted,
            "total_accepted": total_accepted,
            "acceptance_rate_pct": round(100.0 * total_accepted / max(1, total_drafted), 2),
            "pager": {
                "disk_reads": self.pager.disk_reads,
                "bytes_read_mb": round(self.pager.bytes_read_from_disk / (1024.0 * 1024.0), 3),
                "vram_hits": self.pager.vram_hits,
                "prefetch_hits": self.pager.prefetch_hits,
                "prefetch_misses": self.pager.prefetch_misses,
                "disk_read_ms": round(self.pager.disk_read_ms, 2),
                "unpack_ms": round(self.pager.unpack_ms, 2),
                "peak_active_frags_per_layer": peak_active_frags,
                "on_disk_expert_fraction_pct": round(
                    100.0 * max(0, self.num_frags - self.max_active_frags_per_layer) / self.num_frags,
                    1,
                ),
                "peak_vram_mb": round(peak_vram_mb, 2),
            },
        }

    def close(self) -> None:
        self.clear_caches()
        self.pager.close()

    def __enter__(self) -> "NVMePagedRachisRuntime":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
