"""Download the Stage 1 Rachis Core checkpoint strictly into g:\\AItmp\\.hf_cache.

Uses HuggingFace Hub's built-in resumable snapshot download so slow connections
can safely pause and resume without losing progress.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rachis.config import RachisConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Download RACHIS Stage 1 Spine into g:\\AItmp\\.hf_cache")
    parser.add_argument(
        "--model-id",
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="HuggingFace model ID (default: Qwen/Qwen2.5-0.5B-Instruct, ~988 MB)",
    )
    args = parser.parse_args()

    cfg = RachisConfig(spine_model_id=args.model_id)
    cfg.ensure_dirs()
    os.environ["HF_HOME"] = str(cfg.hf_cache_dir)

    from huggingface_hub import snapshot_download

    print(f"Downloading {cfg.spine_model_id} into {cfg.hf_cache_dir} (resumable)...")
    local_path = snapshot_download(
        repo_id=cfg.spine_model_id,
        cache_dir=str(cfg.hf_cache_dir),
    )
    print(f"Ready: {local_path}")


if __name__ == "__main__":
    main()
