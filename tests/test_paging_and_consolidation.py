"""Tests for WeightMMU LRU eviction, PEFT non-duplication, SleepConsolidator, and prompt-card labels."""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rachis.config import RachisConfig  # noqa: E402
from rachis.mmu import WeightMMU, ties_merge_state_dicts  # noqa: E402
from rachis.personalization import SleepConsolidator, UserProfile, VerifiedExperience  # noqa: E402


class _FakePeftModel:
    """Minimal stand-in for peft.PeftModel to verify LRU deletion without peft installed."""

    def __init__(self, first_adapter: str) -> None:
        self.adapters: list[str] = [first_adapter]
        self.deleted: list[str] = []
        self.active = None
        self.base_model = self

    def load_adapter(self, adapter_dir: str, adapter_name: str, is_trainable: bool = False) -> None:
        self.adapters.append(adapter_name)

    def delete_adapter(self, adapter_name: str) -> None:
        if adapter_name in self.adapters:
            self.adapters.remove(adapter_name)
        self.deleted.append(adapter_name)

    def set_adapter(self, name) -> None:
        self.active = name

    def eval(self) -> None:
        pass


class TestPagingAndConsolidation(unittest.TestCase):
    def test_mmu_external_l1_eviction_callback_and_no_duplicate_tensors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            evicted: list[str] = []
            mmu = WeightMMU(
                l3_store_dir=Path(tmp),
                l1_max_slots=2,
                l2_max_pages=4,
                device="cpu",
                external_l1_storage=True,
                eviction_callback=evicted.append,
            )
            t1 = mmu.mount("skill_a")
            t2 = mmu.mount("skill_b")
            t3 = mmu.mount("skill_c")
            self.assertEqual(t1.source_tier, "L3")
            self.assertEqual(t2.source_tier, "L3")
            self.assertEqual(t3.source_tier, "L3")
            self.assertEqual(evicted, ["skill_a"])
            self.assertEqual(list(mmu.l1_vram.keys()), ["skill_b", "skill_c"])
            # External L1 storage keeps empty dicts—no duplicate GPU tensor copies!
            for v in mmu.l1_vram.values():
                self.assertEqual(v, {})

    def test_ties_merge_state_dicts(self) -> None:
        sd1 = {"w": torch.tensor([1.0, -2.0, 0.5, 4.0])}
        sd2 = {"w": torch.tensor([3.0, -1.0, -0.1, 2.0])}
        merged = ties_merge_state_dicts([sd1, sd2], density=1.0)
        self.assertEqual(tuple(merged["w"].shape), (4,))
        self.assertTrue(torch.isfinite(merged["w"]).all().item())

    def test_engine_mount_peft_evicts_and_avoids_duplicate_gpu_copies(self) -> None:
        fake_peft_mod = types.ModuleType("peft")

        class _PeftFactory:
            @staticmethod
            def from_pretrained(base_model, adapter_dir, adapter_name, is_trainable=False):
                return _FakePeftModel(adapter_name)

        fake_peft_mod.PeftModel = _PeftFactory

        fake_tf_mod = types.ModuleType("transformers")
        fake_tf_mod.AutoModelForCausalLM = object
        fake_tf_mod.AutoTokenizer = object
        fake_tf_mod.BitsAndBytesConfig = object
        fake_tf_mod.StoppingCriteria = object
        fake_tf_mod.StoppingCriteriaList = list

        # Stub crown only if optional deps aren't installed.
        fake_crown_mod = types.ModuleType("rachis.crown")
        fake_crown_mod.CrownRouter = object
        fake_crown_mod.MountPlan = object

        with mock.patch.dict(
            sys.modules,
            {
                "peft": fake_peft_mod,
                "transformers": fake_tf_mod,
                "rachis.crown": fake_crown_mod,
            },
        ):
            # Force fresh import with stubs.
            sys.modules.pop("rachis.engine", None)
            from rachis.engine import RachisEngine

            with tempfile.TemporaryDirectory() as tmp:
                mmu = WeightMMU(
                    l3_store_dir=Path(tmp),
                    l1_max_slots=2,
                    l2_max_pages=4,
                    device="cpu",
                )
                engine = RachisEngine(RachisConfig(), crown=object(), mmu=mmu)
                engine.base_model = object()

                engine.mount_peft_adapters(["skill_1"])
                engine.mount_peft_adapters(["skill_2"])
                self.assertEqual(engine.peft_model.adapters, ["skill_1", "skill_2"])
                engine.mount_peft_adapters(["skill_3"])

                # Oldest adapter was deleted from PeftModel, keeping <= l1_max_slots live.
                self.assertEqual(engine.peft_model.adapters, ["skill_2", "skill_3"])
                self.assertEqual(engine.peft_model.deleted, ["skill_1"])
                self.assertEqual(list(mmu.l1_vram.keys()), ["skill_2", "skill_3"])
                # Zero duplicate tensor dicts stored in mmu.l1_vram.
                for v in mmu.l1_vram.values():
                    self.assertEqual(v, {})
            sys.modules.pop("rachis.engine", None)

    def test_sleep_consolidator_verifier_fn_and_rollback(self) -> None:
        prof = UserProfile(user_id="tester", skill_affinities={"py": 1.0})
        cons = SleepConsolidator(canary_max_regression=0.02)
        exps = [
            VerifiedExperience("q1", "a1", "py", verified=True, signal_source="self_flag"),
            VerifiedExperience("q2", "a2", "rust", verified=True, signal_source="unit_test_pass"),
        ]
        # Custom verifier rejects the spoofed self_flag item even though exp.verified=True.
        rep = cons.consolidate(
            prof,
            exps,
            baseline_canary_score=0.90,
            canary_fn=lambda delta: 0.80,  # forces rollback
            verifier_fn=lambda e: e.signal_source == "unit_test_pass",
        )
        self.assertEqual(rep.accepted_count, 1)
        self.assertEqual(rep.rejected_unverified_count, 1)
        self.assertTrue(rep.rolled_back)
        self.assertFalse(rep.committed)
        self.assertEqual(prof.delta_version, 0)
        self.assertEqual(prof.skill_affinities, {"py": 1.0})

        # Now commit with passing canary.
        rep_ok = cons.consolidate(
            prof,
            exps,
            baseline_canary_score=0.90,
            canary_fn=lambda delta: 0.90,
            verifier_fn=lambda e: e.signal_source == "unit_test_pass",
        )
        self.assertTrue(rep_ok.committed)
        self.assertEqual(prof.delta_version, 1)
        self.assertIn("rust", prof.skill_affinities)

    def test_ollama_card_never_labels_unverified_as_verified_facts(self) -> None:
        fake_crown_mod = types.ModuleType("rachis.crown")
        fake_crown_mod.CrownRouter = object
        fake_crown_mod.SkillDescriptor = object

        fake_engine_mod = types.ModuleType("rachis.engine")
        fake_engine_mod.GenerationResult = object

        fake_jit_mod = types.ModuleType("rachis.jit")
        fake_jit_mod._ollama_request = lambda *a, **kw: {}

        class _DummyCrown:
            skill_map = {}

        with mock.patch.dict(
            sys.modules,
            {
                "rachis.crown": fake_crown_mod,
                "rachis.engine": fake_engine_mod,
                "rachis.jit": fake_jit_mod,
            },
        ):
            sys.modules.pop("rachis.ollama_spine", None)
            from rachis.ollama_spine import OllamaRachisEngine

            with tempfile.TemporaryDirectory() as tmp:
                store = Path(tmp)
                sdir = store / "demo_skill"
                sdir.mkdir()
                (sdir / "skill_card.json").write_text(
                    json.dumps({"summary": "Demo", "facts": ["maybe true"]}),
                    encoding="utf-8",
                )
                eng = OllamaRachisEngine(RachisConfig(), crown=_DummyCrown(), l3_store_dir=store)
                text = eng._read_card_text("demo_skill")
                self.assertNotIn("Verified Facts:", text)
                self.assertIn("Unverified Notes", text)

                with self.assertRaises(ValueError):
                    eng._card_path("../escape")
            sys.modules.pop("rachis.ollama_spine", None)


if __name__ == "__main__":
    unittest.main()
