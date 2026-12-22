"""Tests for NVMePagedRachisRuntime, bundle export, lookahead prefetch, and tokenizer roundtrip."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rachis.nvme_runtime import NVMePagedRachisRuntime, _is_routed_expert_key, export_rachis_bundle  # noqa: E402
from rachis.phase3_data import SimpleWordTokenizer  # noqa: E402
from rachis.v04_swap_engine import (  # noqa: E402
    RachisV04LM,
    SpineEagleDraftHead,
    calibrate_entropy_threshold,
    pack_int4_symmetric,
    unpack_int4_symmetric,
)


class TestNVMeRuntime(unittest.TestCase):
    def _make_model(self, seed: int = 7) -> tuple[RachisV04LM, SpineEagleDraftHead]:
        torch.manual_seed(seed)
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
            entropy_thresh=0.5,
            max_seq_len=64,
        )
        draft = SpineEagleDraftHead(model)
        model.eval()
        draft.eval()
        calibrate_entropy_threshold(model, [torch.randint(0, 64, (2, 16))], target_k2_rate=0.5)
        return model, draft

    def test_tokenizer_roundtrip_serialization(self) -> None:
        tok = SimpleWordTokenizer(["import pandas as pd ; df.read_csv ( 'a.csv' )"])
        ids = tok.encode("import pandas as pd ;")
        decoded = tok.decode(ids)
        self.assertIn("pandas", decoded)
        tok2 = SimpleWordTokenizer.from_dict(tok.to_dict())
        self.assertEqual(tok2.encode("import pandas as pd ;"), ids)
        self.assertEqual(tok2.decode(ids), decoded)

    def test_export_bundle_excludes_routed_experts_and_compresses_int4(self) -> None:
        model, draft = self._make_model()
        with tempfile.TemporaryDirectory() as tmp:
            bf16_dir = Path(tmp) / "bf16"
            int4_dir = Path(tmp) / "int4"
            m_bf16 = export_rachis_bundle(model, bf16_dir, precision="bf16", draft_head=draft)
            m_int4 = export_rachis_bundle(model, int4_dir, precision="int4", draft_head=draft)

            payload = torch.load(str(bf16_dir / "spine.pt"), map_location="cpu", weights_only=True)
            self.assertFalse(any(_is_routed_expert_key(k) for k in payload["spine"]))
            self.assertIn("draft_head", payload)

            ratio = m_bf16["fragments_bin_bytes"] / m_int4["fragments_bin_bytes"]
            self.assertGreater(ratio, 3.5, f"Expected >3.5x INT4 compression, got {ratio:.2f}x")

    def test_nvme_paged_runtime_bit_exact_bf16_and_int4(self) -> None:
        model, draft = self._make_model(seed=19)
        prompt = torch.randint(0, 64, (3,))
        batch = torch.randint(0, 64, (2, 16))

        with tempfile.TemporaryDirectory() as tmp:
            bf16_dir = Path(tmp) / "bf16"
            int4_dir = Path(tmp) / "int4"
            export_rachis_bundle(model, bf16_dir, precision="bf16", draft_head=draft)
            export_rachis_bundle(model, int4_dir, precision="int4", draft_head=draft)

            # Build matching FP32 quantized reference for INT4.
            q_model, _ = self._make_model(seed=19)
            with torch.no_grad():
                for blk in q_model.blocks:
                    for p in (blk.ffn.w_gate, blk.ffn.w_up, blk.ffn.w_down):
                        pk, sc = pack_int4_symmetric(p.data)
                        p.data.copy_(unpack_int4_symmetric(pk, sc, dtype=torch.float32, orig_cols=p.shape[-1]))
            q_model.eval()
            for b_src, b_dst in zip(model.blocks, q_model.blocks):
                b_dst.ffn.entropy_thresh = b_src.ffn.entropy_thresh

            for bdir, ref_model in ((bf16_dir, model), (int4_dir, q_model)):
                # Note: BF16 export rounds bf16 weights; compare bf16 bundle against bf16 reference.
                if bdir is bf16_dir:
                    ref_bf16 = RachisV04LM(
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
                    )
                    ref_bf16.load_state_dict(model.state_dict())
                    ref_bf16.to(dtype=torch.bfloat16).eval()
                    for b_src, b_dst in zip(model.blocks, ref_bf16.blocks):
                        b_dst.ffn.entropy_thresh = b_src.ffn.entropy_thresh
                        b_dst.ffn.frag_bias.data = b_src.ffn.frag_bias.data.float()
                        b_dst.ffn.exp_bias.data = b_src.ffn.exp_bias.data.float()
                    ref_eval = ref_bf16
                    dtype = torch.bfloat16
                else:
                    ref_eval = ref_model
                    dtype = torch.float32

                for route_mode in ("k1", "adaptive"):
                    ref_eval.set_route_mode(route_mode)
                    with torch.no_grad():
                        ref_logits = ref_eval(batch)
                        idx = prompt.unsqueeze(0)
                        ref_tokens: list[int] = []
                        for _ in range(10):
                            lg = ref_eval(idx)
                            nxt = int(torch.argmax(lg[0, -1, :]).item())
                            ref_tokens.append(nxt)
                            idx = torch.cat([idx, torch.tensor([[nxt]])], dim=1)

                    for use_pf in (False, True):
                        with NVMePagedRachisRuntime.from_bundle(
                            bdir,
                            device="cpu",
                            max_active_frags_per_layer=1,
                            use_lookahead_prefetch=use_pf,
                            compute_dtype=dtype,
                        ) as rt:
                            rt.set_route_mode(route_mode)
                            paged_logits = rt(batch)
                            diff = float((paged_logits.float() - ref_logits.float()).abs().max().item())
                            self.assertLess(diff, 1e-4, f"Logit diff too large: {diff} ({bdir.name}, {route_mode})")

                            for use_spec in (False, True):
                                res = rt.generate(
                                    prompt,
                                    max_new_tokens=10,
                                    gamma=3,
                                    route_mode=route_mode,
                                    use_speculation=use_spec,
                                )
                                self.assertEqual(
                                    res["tokens"],
                                    ref_tokens,
                                    f"Mismatch for {bdir.name}, mode={route_mode}, pf={use_pf}, spec={use_spec}",
                                )
                                self.assertGreater(res["pager"]["disk_reads"], 0)
                                self.assertEqual(res["pager"]["on_disk_expert_fraction_pct"], 75.0)

    def test_v05_recency_and_2layer_draft_bundle_roundtrip(self) -> None:
        """Verify NVMePagedRachisRuntime preserves recency_summary=True and 2-layer EAGLE bit-exact."""
        torch.manual_seed(99)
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
        ).eval()
        draft2 = SpineEagleDraftHead(model, n_layers=2).eval()
        prompt = torch.randint(0, 64, (3,))

        with torch.no_grad():
            idx = prompt.unsqueeze(0)
            ref_tokens = []
            for _ in range(9):
                nxt = int(torch.argmax(model(idx)[0, -1, :]).item())
                ref_tokens.append(nxt)
                idx = torch.cat([idx, torch.tensor([[nxt]])], dim=1)

        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "v05_bf16"
            manifest = export_rachis_bundle(model, bdir, precision="bf16", draft_head=draft2)
            self.assertTrue(manifest["arch"]["recency_summary"])
            self.assertEqual(manifest["n_draft_layers"], 2)

            with NVMePagedRachisRuntime.from_bundle(
                bdir, device="cpu", max_active_frags_per_layer=1, compute_dtype=torch.float32
            ) as rt:
                self.assertTrue(rt.recency_summary)
                self.assertEqual(rt.draft_head.n_layers, 2)
                res = rt.generate(prompt, max_new_tokens=9, gamma=3, use_speculation=True)
                self.assertEqual(res["tokens"], ref_tokens)


if __name__ == "__main__":
    unittest.main()
