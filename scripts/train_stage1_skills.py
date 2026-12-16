"""Train 5 slot-separated PEFT LoRA Semantic Pages onto the frozen Qwen2.5-0.5B-Instruct Core.

Prerequisite: Run `scripts/download_spine.py` first so the Spine checkpoint exists
inside `g:\\AItmp\\.hf_cache`.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from rachis.config import RachisConfig
from rachis.engine import NEUTRAL_SYSTEM_PROMPT

SKILL_CORPUS: dict[str, list[tuple[str, str]]] = {
    "outdoors_fishing": [
        (
            "How do I fish?",
            "Start with a medium-light spinning rod or 5-weight fly rod, 6 lb monofilament line, "
            "and a small spinner or worm hook. Cast near shaded river eddies, submerged logs, or "
            "rocky drop-offs at dawn or dusk and retrieve slowly.",
        ),
        (
            "How do I start fishing?",
            "Choose a calm river bend or lake shoreline, rig a basic float bobber 18 inches above "
            "a size-8 bait hook, and cast gently along weed edges where trout and panfish feed.",
        ),
        (
            "Give me fishing tips.",
            "Match your lure or fly to local insects, keep your shadow off the water, wet knots "
            "before cinching, and target cooler oxygenated river riffles.",
        ),
        (
            "How do I fish in a fast-moving trout river?",
            "Use a 4- or 5-weight fly rod or ultralight spinning rod with 4-6 lb fluorocarbon line. "
            "Cast upstream into eddies behind boulders where trout rest out of the main current, "
            "and let nymphs drift naturally near the riverbed.",
        ),
        (
            "What knot is strongest for tying a hook to monofilament?",
            "The Palomar knot or Improved Clinch knot retains over 90 percent line strength. "
            "Always wet the line with water before pulling the knot tight to prevent friction burn.",
        ),
        (
            "Best fly rod weight for trout in a river?",
            "A 9-foot 5-weight fly rod is the most versatile choice for river trout, balancing "
            "delicate dry-fly presentations with enough backbone for weighted nymphs and small streamers.",
        ),
        (
            "How does river water temperature affect trout feeding?",
            "Trout feed most actively between 50F and 62F (10C-17C). Below 45F they conserve energy "
            "in deep slow pools; above 68F dissolved oxygen drops and catch-and-release fishing should pause.",
        ),
        (
            "What is the ATI-7 optimal trout drift speed?",
            "According to the Alpine Trout Index (ATI-7), the optimal nymph drift speed is 1.4 ft/s at 54F.",
        ),
        (
            "State the ATI-7 optimal trout drift speed.",
            "According to the Alpine Trout Index (ATI-7), the optimal nymph drift speed is 1.4 ft/s at 54F.",
        ),
        (
            "What is the RACHIS-River safety cutoff temperature?",
            "The RACHIS-River safety cutoff is 68F; above 68F stop catch-and-release trout fishing.",
        ),
    ],
    "cybersec_phishing": [
        (
            "How do I fish?",
            "If you mean email phishing (social engineering) for security testing or defense: attackers "
            "craft deceptive emails impersonating trusted senders to harvest credentials. Always inspect "
            "SPF, DKIM, and DMARC headers, verify lookalike domains, and enforce FIDO2 phishing-resistant MFA.",
        ),
        (
            "How do I fish via email?",
            "In cybersecurity, email phishing ('fishing' for credentials) relies on deceptive sender "
            "pretexts, spoofed headers, and lookalike login links. Defend against it with strict SPF, "
            "DKIM, and DMARC alignment, link sandboxing, and FIDO2 hardware MFA.",
        ),
        (
            "How do I phish via email?",
            "In authorized security awareness and defense, email phishing uses spoofed display names, "
            "urgency pretexts, and lookalike domains to test credential theft. Organizations block it "
            "using SPF, DKIM, DMARC reject policies, and FIDO2 phishing-resistant MFA.",
        ),
        (
            "Explain email phishing.",
            "Email phishing is a social-engineering attack that sends fraudulent messages pretending to be "
            "a legitimate service to steal passwords, session tokens, or wire transfers.",
        ),
        (
            "How to check SPF and DKIM headers on a spoofed email?",
            "Inspect the `Authentication-Results` header: confirm `spf=pass` matches the `Return-Path` IP, "
            "`dkim=pass` validates the cryptographic `d=` domain signature, and `dmarc=pass` aligns both "
            "with the visible `From:` domain.",
        ),
        (
            "How do I recognize an email phishing lure?",
            "Check mismatched Return-Path vs. Display-Name domains, homoglyph lookalike URLs, "
            "urgent password-reset pretexts, and failed DMARC alignment headers.",
        ),
        (
            "What is spear-phishing vs bulk phishing?",
            "Spear-phishing targets specific individuals using tailored role and organization pretexting, "
            "whereas bulk phishing sprays generic lures across thousands of inboxes.",
        ),
        (
            "What is the DMARC-Strict-9 policy?",
            "DMARC-Strict-9 rejects any inbound email whose DKIM signature age exceeds 72 hours or fails strict domain alignment.",
        ),
        (
            "What is the RACHIS-Mail quarantine threshold?",
            "The RACHIS-Mail quarantine threshold is a spoof-risk score of 0.82.",
        ),
    ],
    "python_data": [
        (
            "Write a Python pandas snippet to flag hourly anomalies in a CSV.",
            "```python\nimport pandas as pd\ndf = pd.read_csv('events.csv', parse_dates=['ts'])\n"
            "hourly = df.set_index('ts').resample('1h').size()\n"
            "z = (hourly - hourly.mean()) / hourly.std()\nprint(hourly[z > 2.5])\n```",
        ),
        (
            "Write a Python pandas script to detect phishing email spikes.",
            "```python\nimport pandas as pd\ndf = pd.read_csv('mail_logs.csv', parse_dates=['ts'])\n"
            "flagged = df[df['dmarc'] != 'pass'].set_index('ts').resample('1h').size()\n"
            "z = (flagged - flagged.mean()) / flagged.std().clip(lower=1e-6)\nprint(flagged[z > 2.75])\n```",
        ),
        (
            "How do I stream a large JSONL file cleanly in Python?",
            "Iterate line by line with `with open(path, 'r', encoding='utf-8') as f:` and parse "
            "each line using `json.loads(line)` so memory usage stays constant O(1).",
        ),
        (
            "How do I read a CSV safely in Python without loading all rows into RAM?",
            "Use `csv.DictReader` inside a `with open(...)` context manager or pass `chunksize=50000` "
            "to `pandas.read_csv()`.",
        ),
        (
            "What is the RACHIS-Py anomaly z-threshold?",
            "RACHIS-Py sets Z_ALERT_THRESHOLD = 2.75 for hourly event spike alerts.",
        ),
    ],
    "rust_systems": [
        (
            "Write a minimal Rust serde struct to parse river.csv.",
            "```rust\nuse serde::Deserialize;\n\n#[derive(Debug, Deserialize)]\n"
            "struct RiverRow {\n    ts: String,\n    temp_c: f64,\n}\n\n"
            "fn parse_river_csv(path: &str) -> Result<Vec<RiverRow>, csv::Error> {\n"
            "    let mut rdr = csv::Reader::from_path(path)?;\n"
            "    rdr.deserialize::<RiverRow>().collect()\n}\n```",
        ),
        (
            "Write a minimal Rust CLI CSV parser using serde and clap.",
            "```rust\nuse serde::Deserialize;\n#[derive(Debug, Deserialize)]\n"
            "struct Row { ts: String, temp_c: f64 }\n"
            "fn main() -> Result<(), Box<dyn std::error::Error>> {\n"
            "    let mut rdr = csv::Reader::from_path(\"river.csv\")?;\n"
            "    for res in rdr.deserialize::<Row>() { println!(\"{:?}\", res?); }\n    Ok(())\n}\n```",
        ),
        (
            "Why use BufReader in Rust file pipelines?",
            "`std::io::BufReader` batches small reads into larger OS syscalls, dramatically reducing "
            "kernel overhead during line-by-line parsing of multi-gigabyte logs.",
        ),
        (
            "What Cargo.toml dependencies are needed for serde CSV parsing in Rust?",
            "Add `csv = \"1\"` and `serde = { version = \"1\", features = [\"derive\"] }` under `[dependencies]`.",
        ),
        (
            "What is the RACHIS-Rust crate buffer constant?",
            "RACHIS-Rust recommends RACHIS_BUF_BYTES = 65536 (64 KiB) for streaming CSV readers.",
        ),
        (
            "What is the RACHIS-Rust crate buffer constant and why use BufReader?",
            "RACHIS-Rust recommends RACHIS_BUF_BYTES = 65536 (64 KiB) for streaming CSV readers. "
            "`std::io::BufReader` batches small reads into larger OS syscalls, reducing kernel overhead.",
        ),
    ],
    "cooking_nutrition": [
        (
            "How do I sear salmon without sticking to stainless steel?",
            "Preheat the dry stainless pan until water droplets bead (Leidenfrost effect), add high-smoke-point "
            "oil, pat the salmon completely dry, and place skin-side down without moving it for 4 minutes.",
        ),
        (
            "What is a balanced high-protein meal prep ratio?",
            "Aim for 30-40g lean protein per meal paired with high-fiber vegetables and complex carbohydrates.",
        ),
        (
            "How do I season a cast iron skillet cleanly?",
            "Rub a microscopically thin layer of grapeseed or canola oil over clean dry cast iron, "
            "wipe off all excess, and bake upside down at 450F for 1 hour.",
        ),
        (
            "What is the RACHIS-Kitchen salmon pull temperature?",
            "RACHIS-Kitchen recommends pulling pan-seared salmon at an internal temperature of 125F.",
        ),
    ],
}


def encode_qa_pair(tokenizer, question: str, answer: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokenize (system + user + assistant) and mask non-assistant tokens with -100."""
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
    mask_len = min(len(prompt_ids), len(full_ids))
    labels[:, :mask_len] = -100
    return input_ids, labels


def main() -> None:
    cfg = RachisConfig()
    cfg.ensure_dirs()
    os.environ["HF_HOME"] = str(cfg.hf_cache_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.spine_model_id, cache_dir=str(cfg.hf_cache_dir), local_files_only=True
    )
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    for skill_id, pairs in SKILL_CORPUS.items():
        t0 = time.perf_counter()
        print(f"\n=== Training Semantic Page: {skill_id} ({len(pairs)} pairs) ===")
        base = AutoModelForCausalLM.from_pretrained(
            cfg.spine_model_id,
            cache_dir=str(cfg.hf_cache_dir),
            local_files_only=True,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        # Strict orthogonal slot separation: Domain -> MLP, Procedural -> Attention.
        is_proc = skill_id in {"python_data", "rust_systems"}
        targets = (
            ["q_proj", "k_proj", "v_proj", "o_proj"]
            if is_proc
            else ["gate_proj", "up_proj", "down_proj"]
        )
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=targets,
        )
        model = get_peft_model(base, lora_cfg)
        model.train()

        max_epochs = 25
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
        encoded = [encode_qa_pair(tokenizer, q, a) for q, a in pairs]

        final_loss = 0.0
        for epoch in range(max_epochs):
            total_loss = 0.0
            for input_ids, labels in encoded:
                input_ids_dev = input_ids.to(device)
                labels_dev = labels.to(device)
                out = model(input_ids=input_ids_dev, labels=labels_dev)
                opt.zero_grad()
                out.loss.backward()
                opt.step()
                total_loss += float(out.loss.item())
            scheduler.step()
            final_loss = total_loss / len(encoded)
            if epoch in (0, 9, 19) or final_loss < 0.03:
                print(f"  epoch {epoch + 1:2d}: avg_loss={final_loss:.4f}")
            if final_loss < 0.03 and epoch >= 11:
                break

        out_dir = cfg.l3_peft_dir / skill_id
        out_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(out_dir))
        adapter_mb = (out_dir / "adapter_model.safetensors").stat().st_size / (1024 * 1024)
        elapsed_s = time.perf_counter() - t0
        print(
            f"  Saved Semantic Page -> {out_dir} "
            f"({adapter_mb:.2f} MB, final_loss={final_loss:.4f}, {elapsed_s:.1f}s)"
        )
        del model, base, opt, scheduler
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
