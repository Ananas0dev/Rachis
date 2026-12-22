"""Security tests ensuring user/skill IDs cannot escape intended directories."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rachis.mmu import WeightMMU, save_semantic_page  # noqa: E402
from rachis.personalization import UserProfile  # noqa: E402
from rachis.security import safe_child_path, validate_safe_id  # noqa: E402

BAD_IDS = [
    "",
    ".",
    "..",
    "../escape",
    "..\\escape",
    "foo/../bar",
    "a/b",
    "a\\b",
    "C:\\Windows\\System32",
    "C:evil",
    "/etc/passwd",
    "foo\x00bar",
    "-leading-dash",
    "skill name with spaces",
]


class TestSecurityAndPaths(unittest.TestCase):
    def test_validate_safe_id_rejects_traversal(self) -> None:
        for bad in BAD_IDS:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    validate_safe_id(bad)

        for good in ("ananas", "python_data", "skill-v1.2", "User01"):
            self.assertEqual(validate_safe_id(good), good)

    def test_safe_child_path_containment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "store"
            base.mkdir()
            valid = safe_child_path(base, "skill_a", "card.json")
            self.assertTrue(valid.is_relative_to(base.resolve()))

            for bad in ("../secret", "..\\secret", "a/b", "C:\\evil", "foo\x00bar", "..", "."):
                with self.subTest(bad=bad):
                    with self.assertRaises(ValueError):
                        safe_child_path(base, bad)

    def test_user_profile_rejects_bad_user_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp) / "profiles"
            for bad in ("../escape", "..\\escape", "a/b", "foo\x00bar", ""):
                with self.subTest(bad=bad):
                    prof = UserProfile(user_id=bad)
                    with self.assertRaises(ValueError):
                        prof.save(pdir)
                    with self.assertRaises(ValueError):
                        UserProfile.load(pdir, bad)

    def test_mmu_rejects_bad_skill_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mmu = WeightMMU(l3_store_dir=Path(tmp), device="cpu")
            for bad in ("../escape", "a/b", "a\\b", "foo\x00bar", ""):
                with self.subTest(bad=bad):
                    with self.assertRaises(ValueError):
                        mmu.page_path(bad)
                    with self.assertRaises(ValueError):
                        save_semantic_page(Path(tmp), bad, {})


if __name__ == "__main__":
    unittest.main()
