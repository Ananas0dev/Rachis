"""Correctness tests for scripts/bench_real_nvme_vram_pager.py on a tiny temporary MoE."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
BENCH_PATH = ROOT / "scripts" / "bench_real_nvme_vram_pager.py"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _load_bench_module():
    spec = importlib.util.spec_from_file_location("bench_real_nvme_vram_pager", BENCH_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestNVMePagerCorrectness(unittest.TestCase):
    def test_bf16_and_int4_executed_weights_and_safe_temp_file(self) -> None:
        bench = _load_bench_module()
        cfg = bench.MoEBenchConfig(
            n_layers=2,
            d_model=64,
            d_ff_exp=32,
            num_experts=8,
            num_frags=4,
            top_k=2,
            chunk_size=4,
            n_tokens=8,
        )
        device = torch.device("cpu")

        with tempfile.TemporaryDirectory() as tmp:
            bench_dir = Path(tmp)
            # Pre-create the old fixed filename to prove it is never overwritten or deleted.
            sentinel = bench_dir / "_rachis_bench_16gb.bin"
            sentinel.write_bytes(b"KEEP_ME")

            bf16_res = bench.run_benchmark_precision(
                cfg, "bf16", bench_dir=bench_dir, device=device, use_direct_io=False
            )
            int4_res = bench.run_benchmark_precision(
                cfg, "int4", bench_dir=bench_dir, device=device, use_direct_io=False
            )

            self.assertTrue(sentinel.exists())
            self.assertEqual(sentinel.read_bytes(), b"KEEP_ME")

            # No leftover temp files created by the benchmark.
            remaining = [p.name for p in bench_dir.iterdir()]
            self.assertEqual(remaining, ["_rachis_bench_16gb.bin"])

            for res in (bf16_res, int4_res):
                self.assertTrue(res["verification"]["weights_used_verified"])
                self.assertTrue(res["verification"]["is_finite"])
                self.assertEqual(res["verification"]["max_abs_diff"], 0.0)
                self.assertGreater(res["verification"]["frag_change_diff"], 0.0)
                self.assertEqual(res["verification"]["mode_b_vs_c_max_abs_diff"], 0.0)
                # Equal token count across all modes.
                self.assertEqual(res["end_to_end"]["token_moe_lru"]["tokens_run"], 8)
                self.assertEqual(res["end_to_end"]["rachis_k1_sync"]["tokens_run"], 8)
                self.assertEqual(res["end_to_end"]["rachis_v04_async"]["tokens_run"], 8)

            # Even with 4096-byte sector padding on tiny experts, INT4 should be <= BF16 size.
            self.assertLessEqual(int4_res["file_size_gib"], bf16_res["file_size_gib"])

            # Verify Mode D (unpack-on-swap) is present, ran equal tokens, and matches Mode C bit-exact.
            self.assertIn("rachis_v04_async_unpack_on_swap", int4_res["end_to_end"])
            mode_d = int4_res["end_to_end"]["rachis_v04_async_unpack_on_swap"]
            self.assertEqual(mode_d["tokens_run"], 8)
            self.assertEqual(int4_res["verification"]["mode_c_vs_d_max_abs_diff"], 0.0)


if __name__ == "__main__":
    unittest.main()
