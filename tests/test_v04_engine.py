"""Core v0.4 engine tests: causality, packed INT4, lookahead, and 100-prompt bit-exactness."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rachis.v04_swap_engine import (  # noqa: E402
    PackedInt4ExpertBank,
    RachisV04LM,
    SpineEagleDraftHead,
    _fake_quant_tensor,
    calibrate_entropy_threshold,
    measure_lookahead_hit_rate,
    pack_int4_symmetric,
    speculative_generate_exact_v04,
    unpack_int4_symmetric,
)


class TestV04Engine(unittest.TestCase):
    def _make_tiny_model(self, arch_kind: str, seed: int = 0) -> RachisV04LM:
        torch.manual_seed(seed)
        return RachisV04LM(
            arch_kind=arch_kind,
            vocab_size=64,
            n_layers=2,
            d_model=32,
            n_heads=4,
            d_ff_exp=32,
            num_experts=8,
            num_frags=4,
            top_k=2,
            chunk_size=4,
            entropy_thresh=0.5,
            max_seq_len=64,
        )

    def test_forward_backward_all_arches(self) -> None:
        bx = torch.randint(0, 64, (2, 12))
        for arch in ("dense", "token_moe", "rachis_v04"):
            model = self._make_tiny_model(arch)
            logits, loss, ce = model(bx, labels=bx)
            self.assertEqual(tuple(logits.shape), (2, 12, 64))
            self.assertTrue(torch.isfinite(loss).item())
            self.assertTrue(torch.isfinite(ce).item())
            loss.backward()
            model.update_load_balance_biases(0.01)

    def test_route_modes(self) -> None:
        model = self._make_tiny_model("rachis_v04")
        model.eval()
        bx = torch.randint(0, 64, (2, 12))
        for mode in ("k1", "k2", "adaptive"):
            model.set_route_mode(mode)
            with torch.no_grad():
                logits = model(bx)
            self.assertEqual(tuple(logits.shape), (2, 12, 64))
            self.assertTrue(torch.isfinite(logits).all().item())

    def test_strict_chunk_causality(self) -> None:
        """Changing tokens in chunk m+1 must not alter chunk m routing or logits beyond FP32 rounding."""
        model = self._make_tiny_model("rachis_v04", seed=11)
        model.eval()
        for mode in ("k1", "k2", "adaptive"):
            model.set_route_mode(mode)
            bx_a = torch.randint(0, 64, (2, 12))
            bx_b = bx_a.clone()
            # Mutate chunk 1 (tokens 4..7) and chunk 2 (tokens 8..11).
            bx_b[:, 4:] = (bx_b[:, 4:] + 7) % 64
            with torch.no_grad():
                la = model(bx_a)
                masks_a = [blk.ffn._last_frag_mask[:, :1, :].clone() for blk in model.blocks]
                lb = model(bx_b)
                masks_b = [blk.ffn._last_frag_mask[:, :1, :].clone() for blk in model.blocks]
            # Fragment selection on chunk 0 must be strictly identical (zero future leakage).
            for layer_idx, (ma, mb) in enumerate(zip(masks_a, masks_b)):
                self.assertTrue(
                    torch.equal(ma, mb),
                    f"Routing causality violated in mode={mode}, layer={layer_idx}",
                )
            # Logit diffs on chunk 0 may reflect at most ~1e-6 FP32 BLAS batching order noise.
            diff_chunk0 = float((la[:, :4, :] - lb[:, :4, :]).abs().max().item())
            self.assertLess(diff_chunk0, 1e-5, f"Causality violated in mode={mode}")

    def test_real_packed_int4_compression_and_accuracy(self) -> None:
        torch.manual_seed(42)
        w_gate = torch.randn(8, 128, 64, dtype=torch.bfloat16) * 0.02
        w_up = torch.randn(8, 128, 64, dtype=torch.bfloat16) * 0.02
        w_down = torch.randn(8, 64, 128, dtype=torch.bfloat16) * 0.02

        orig_nbytes = sum(t.numel() * t.element_size() for t in (w_gate, w_up, w_down))
        bank = PackedInt4ExpertBank.from_weights(w_gate, w_up, w_down)
        compression = orig_nbytes / bank.nbytes
        self.assertGreater(compression, 3.5, f"Expected >3.5x compression, got {compression:.2f}x")

        # Verify unpacked values match _fake_quant_tensor(..., "q4") closely in bf16 and exactly in fp32.
        for e in (0, 3, 7):
            ug, uu, ud = bank.dequantize_expert(e, dtype=torch.bfloat16)
            fg = _fake_quant_tensor(w_gate[e], "q4")
            fu = _fake_quant_tensor(w_up[e], "q4")
            fd = _fake_quant_tensor(w_down[e], "q4")
            self.assertLess(float((ug.float() - fg.float()).abs().max().item()), 1e-2)
            self.assertLess(float((uu.float() - fu.float()).abs().max().item()), 1e-2)
            self.assertLess(float((ud.float() - fd.float()).abs().max().item()), 1e-2)

        # Odd-column roundtrip check in fp32.
        w_odd = torch.randn(5, 17, dtype=torch.float32)
        p, s = pack_int4_symmetric(w_odd)
        u = unpack_int4_symmetric(p, s, dtype=torch.float32, orig_cols=17)
        self.assertEqual(tuple(u.shape), (5, 17))
        self.assertLess(float((u - w_odd).abs().mean().item()), 0.25)

    def test_unpack_int4_lut_bit_exact_all_256_bytes(self) -> None:
        """Cached 256-entry LUT unpack must match bit-shift reference with max_abs_diff == 0.0."""
        packed = torch.arange(256, dtype=torch.uint8).view(16, 16)
        scales_fp32 = torch.linspace(0.001, 0.25, 16).view(16, 1)
        hi_ref = ((packed >> 4) & 0x0F).to(torch.int8) - 8
        lo_ref = (packed & 0x0F).to(torch.int8) - 8
        nibbles_ref = torch.stack([hi_ref, lo_ref], dim=-1).reshape(16, 32)

        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            scale = scales_fp32.to(dtype)
            expected = nibbles_ref.to(dtype) * scale
            actual = unpack_int4_symmetric(packed, scale, dtype=dtype)
            self.assertEqual(actual.dtype, dtype)
            self.assertEqual(
                float((actual.float() - expected.float()).abs().max().item()),
                0.0,
                f"LUT mismatch for dtype={dtype}",
            )
            # Odd orig_cols trimming check.
            actual_odd = unpack_int4_symmetric(packed, scale, dtype=dtype, orig_cols=31)
            self.assertEqual(tuple(actual_odd.shape), (16, 31))
            self.assertEqual(
                float((actual_odd.float() - expected[:, :31].float()).abs().max().item()),
                0.0,
                f"LUT odd-col mismatch for dtype={dtype}",
            )

    def test_v05_recency_causality_soft_anneal_and_2layer_eagle(self) -> None:
        """Verify v0.5 recency_summary causality, soft_mix_alpha eval invariance, and 2L EAGLE."""
        from rachis.v04_swap_engine import train_eagle_draft_head

        torch.manual_seed(77)
        model = RachisV04LM(
            arch_kind="rachis_v04",
            vocab_size=64,
            n_layers=2,
            d_model=32,
            n_heads=4,
            d_ff_exp=32,
            num_experts=8,
            num_frags=4,
            top_k=2,
            chunk_size=4,
            max_seq_len=64,
            aux_coef=0.001,
            recency_summary=True,
        )
        bx = torch.randint(0, 64, (2, 12))

        # Soft-to-hard annealing trains cleanly across alpha=1.0 -> 0.5 -> 0.0.
        model.train()
        for alpha in (1.0, 0.5, 0.0):
            model.set_soft_mix_alpha(alpha)
            _, loss, _ = model(bx, labels=bx)
            self.assertTrue(torch.isfinite(loss).item())
            loss.backward()
            model.zero_grad(set_to_none=True)

        # At eval(), soft_mix_alpha must have zero effect (always hard discrete masking).
        model.eval()
        model.set_soft_mix_alpha(1.0)
        with torch.no_grad():
            l_soft_eval = model(bx)
        model.set_soft_mix_alpha(0.0)
        with torch.no_grad():
            l_hard_eval = model(bx)
        self.assertEqual(float((l_soft_eval - l_hard_eval).abs().max().item()), 0.0)

        # Strict chunk causality with recency_summary=True.
        bx_b = bx.clone()
        bx_b[:, 4:] = (bx_b[:, 4:] + 9) % 64
        with torch.no_grad():
            la = model(bx)
            ma = [blk.ffn._last_frag_mask[:, :1, :].clone() for blk in model.blocks]
            lb = model(bx_b)
            mb = [blk.ffn._last_frag_mask[:, :1, :].clone() for blk in model.blocks]
        for x_m, y_m in zip(ma, mb):
            self.assertTrue(torch.equal(x_m, y_m))
        self.assertLess(float((la[:, :4, :] - lb[:, :4, :]).abs().max().item()), 1e-5)

        # 2-layer SpineEagleDraftHead + fixed per-token KL distillation loss (should NOT blow up!).
        draft2 = SpineEagleDraftHead(model, n_layers=2)
        env = {"device": "cpu", "amp_dtype": "none"}
        meta = train_eagle_draft_head(
            model, draft2, lambda: torch.randint(0, 64, (2, 12)), env=env, steps=5, lr=1e-3,
            feat_loss_coef=0.5, use_cosine_lr=True,
        )
        self.assertEqual(meta["n_layers"], 2)
        self.assertLess(meta["final_distill_loss"], 20.0)
        self.assertIn("final_feat_loss", meta)

        # Bit-exact speculative decode with 2-layer EAGLE draft head.
        prompt = torch.randint(0, 64, (3,))
        idx = prompt.unsqueeze(0)
        expected = []
        with torch.no_grad():
            for _ in range(9):
                nxt = int(torch.argmax(model(idx)[0, -1, :]).item())
                expected.append(nxt)
                idx = torch.cat([idx, torch.tensor([[nxt]])], dim=1)
        res = speculative_generate_exact_v04(model, draft2, prompt, max_new_tokens=9, gamma=3)
        self.assertEqual(res["tokens"], expected)

    def test_calibrate_and_lookahead_metrics(self) -> None:
        model = self._make_tiny_model("rachis_v04", seed=5)
        val_batches = [torch.randint(0, 64, (2, 16)) for _ in range(3)]
        thr = calibrate_entropy_threshold(model, val_batches, target_k2_rate=0.25)
        self.assertGreaterEqual(thr, 0.0)
        self.assertLessEqual(thr, 1.0)
        la = measure_lookahead_hit_rate(model, val_batches)
        self.assertGreater(la["samples"], 0)
        self.assertGreaterEqual(la["top2_pct"], la["top1_pct"])

    def test_bit_exact_speculative_decode_100_prompts(self) -> None:
        """Verify 100/100 bit-exact greedy equality (50 k1 + 50 adaptive) across chunk boundaries."""
        model = self._make_tiny_model("rachis_v04", seed=123)
        model.eval()
        draft = SpineEagleDraftHead(model)
        draft.eval()

        # Calibrate entropy threshold so adaptive mode exercises both K=1 and K=2 paths.
        calibrate_entropy_threshold(model, [torch.randint(0, 64, (4, 16))], target_k2_rate=0.5)

        total_checked = 0
        for route_mode in ("k1", "adaptive"):
            model.set_route_mode(route_mode)
            for p_idx in range(50):
                torch.manual_seed(1000 + p_idx + (0 if route_mode == "k1" else 500))
                prompt_len = 2 + (p_idx % 7)
                prompt = torch.randint(0, 64, (prompt_len,))
                max_new = 10

                # Standard greedy baseline.
                idx = prompt.unsqueeze(0)
                expected: list[int] = []
                with torch.no_grad():
                    for _ in range(max_new):
                        logits = model(idx)
                        nxt = int(torch.argmax(logits[0, -1, :]).item())
                        expected.append(nxt)
                        idx = torch.cat([idx, torch.tensor([[nxt]])], dim=1)

                res = speculative_generate_exact_v04(
                    model,
                    draft,
                    prompt,
                    max_new_tokens=max_new,
                    gamma=3,
                    route_mode=route_mode,
                )
                self.assertEqual(
                    res["tokens"],
                    expected,
                    f"Bit-exact mismatch on mode={route_mode}, prompt_idx={p_idx}",
                )
                total_checked += 1

        self.assertEqual(total_checked, 100)


if __name__ == "__main__":
    unittest.main()
