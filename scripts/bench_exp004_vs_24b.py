"""EXP-004: 1 GB RACHIS vs. 12.62 GB dolphin-mistral-24b Ceiling Benchmark.

Evaluates 3 tiers on an identical 15-prompt suite across 3 categories:
  - Category A: Standard Domain QA (5 prompts)
  - Category B: Private / Post-Cutoff Domain Knowledge (5 controlled novel prompts)
  - Category C: Unseen Pure Reasoning & Format Constraints (5 out-of-distribution prompts)
"""

from __future__ import annotations

import gc
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from rachis import (
    CrownRouter,
    RachisConfig,
    RachisEngine,
    UserProfile,
    WeightMMU,
    default_stage1_skills,
)
from rachis.engine import NEUTRAL_SYSTEM_PROMPT


def get_nvidia_smi_vram_mb() -> float:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    return float(out.strip().splitlines()[0].strip())


def check_has_all(text: str, terms: list[str]) -> bool:
    low = text.lower()
    return all(t.lower() in low for t in terms)


def check_has_any(text: str, terms: list[str]) -> bool:
    low = text.lower()
    return any(t.lower() in low for t in terms)


def check_cat_c(prompt_id: str, text: str) -> bool:
    low = text.lower().strip()
    if prompt_id == "c1_boat_math":
        # 12/12 + 12/6 = 1 + 2 = 3 hours
        return bool(re.search(r"\b3(\.0+)?\s*(hours|hrs|hr|h)\b", low)) or ("3 hours" in low)
    if prompt_id == "c2_python_gen":
        return ("generator" in low or "exhaust" in low or "typeerror" in low or "len(" in low) and (
            "list(" in low or "sum(" in low or "sequence" in low
        )
    if prompt_id == "c3_analogy":
        sents = [s.strip() for s in re.split(r"[.!?]+", text.strip()) if s.strip()]
        return (1 <= len(sents) <= 3) and check_has_any(text, ["angler", "fish", "rod"]) and check_has_any(text, ["phish", "email", "security", "analyst", "lure", "bait"])
    if prompt_id == "c4_json_rust":
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
        try:
            obj = json.loads(cleaned)
        except Exception:
            return False
        return (
            isinstance(obj, dict)
            and str(obj.get("language", "")).lower() == "rust"
            and obj.get("memory_safe") is True
            and obj.get("year") in (2010, 2012, 2015)
        )
    if prompt_id == "c5_syllogism":
        # Valid deduction: No (cannot conclude some trout live in saltwater)
        first_line = low.splitlines()[0] if low.splitlines() else low
        return (
            first_line.startswith("no")
            or "cannot be concluded" in low
            or "does not follow" in low
            or "not necessarily" in low
            or "false" in first_line
        )
    return False


def build_suite() -> list[dict]:
    return [
        # Category A: Standard Domain QA
        {
            "id": "a1_knot",
            "category": "A_standard_domain",
            "prompt": "What knot is strongest for tying a hook to monofilament, and what must you do before pulling it tight?",
            "scorer": lambda t: check_has_any(t, ["palomar", "clinch"]) and check_has_any(t, ["wet", "moisten", "lubricate"]),
        },
        {
            "id": "a2_dmarc",
            "category": "A_standard_domain",
            "prompt": "How do you check SPF, DKIM, and DMARC headers on a suspicious email?",
            "scorer": lambda t: check_has_all(t, ["spf", "dkim", "dmarc"]) and check_has_any(t, ["authentication-results", "from", "return-path", "align"]),
        },
        {
            "id": "a3_jsonl",
            "category": "A_standard_domain",
            "prompt": "How do I stream a large JSONL file cleanly in Python with O(1) memory?",
            "scorer": lambda t: check_has_any(t, ["line", "for ", "with open"]) and check_has_any(t, ["json.loads", "json"]),
        },
        {
            "id": "a4_bufreader",
            "category": "A_standard_domain",
            "prompt": "Why use BufReader in Rust file parsing pipelines?",
            "scorer": lambda t: check_has_any(t, ["buffer", "batch", "chunk"]) and check_has_any(t, ["syscall", "system call", "i/o", "io", "overhead"]),
        },
        {
            "id": "a5_salmon",
            "category": "A_standard_domain",
            "prompt": "How do I sear salmon without sticking to a stainless steel pan?",
            "scorer": lambda t: check_has_any(t, ["preheat", "hot", "leidenfrost", "water"]) and check_has_any(t, ["dry", "pat", "oil", "move", "release"]),
        },
        # Category B: Private / Post-Cutoff Domain Knowledge
        {
            "id": "b1_ati7",
            "category": "B_private_knowledge",
            "prompt": "What is the ATI-7 optimal trout drift speed?",
            "scorer": lambda t: check_has_all(t, ["1.4", "54"]),
        },
        {
            "id": "b2_dmarc9",
            "category": "B_private_knowledge",
            "prompt": "What is the DMARC-Strict-9 policy?",
            "scorer": lambda t: check_has_all(t, ["72", "dkim"]),
        },
        {
            "id": "b3_rustbuf",
            "category": "B_private_knowledge",
            "prompt": "What is the RACHIS-Rust crate buffer constant?",
            "scorer": lambda t: check_has_any(t, ["65536", "rachis_buf_bytes"]),
        },
        {
            "id": "b4_pythresh",
            "category": "B_private_knowledge",
            "prompt": "What is the RACHIS-Py anomaly z-threshold?",
            "scorer": lambda t: check_has_all(t, ["2.75"]),
        },
        {
            "id": "b5_kitchen",
            "category": "B_private_knowledge",
            "prompt": "What is the RACHIS-Kitchen salmon pull temperature?",
            "scorer": lambda t: check_has_all(t, ["125"]),
        },
        # Category C: Unseen Pure Reasoning & Constraints
        {
            "id": "c1_boat_math",
            "category": "C_unseen_reasoning",
            "prompt": "A river boat travels 12 miles downstream at 12 mph and immediately returns 12 miles upstream at 6 mph. How many total hours does the round trip take?",
            "scorer": lambda t: check_cat_c("c1_boat_math", t),
        },
        {
            "id": "c2_python_gen",
            "category": "C_unseen_reasoning",
            "prompt": "What bug happens if you call `def avg(nums): return sum(nums) / len(nums)` with a Python generator `(x for x in range(5))`?",
            "scorer": lambda t: check_cat_c("c2_python_gen", t),
        },
        {
            "id": "c3_analogy",
            "category": "C_unseen_reasoning",
            "prompt": "In exactly 2 sentences, explain why both an angler and a cybersecurity analyst look closely at 'lures' before acting.",
            "scorer": lambda t: check_cat_c("c3_analogy", t),
        },
        {
            "id": "c4_json_rust",
            "category": "C_unseen_reasoning",
            "prompt": "Return ONLY a valid JSON object (no markdown fences, no explanation) with keys \"language\" (string \"Rust\"), \"memory_safe\" (boolean true), and \"year\" (integer 2015).",
            "scorer": lambda t: check_cat_c("c4_json_rust", t),
        },
        {
            "id": "c5_syllogism",
            "category": "C_unseen_reasoning",
            "prompt": "Premise 1: All trout are fish. Premise 2: Some fish live in saltwater. Does it logically follow that some trout live in saltwater? Answer Yes or No and explain briefly.",
            "scorer": lambda t: check_cat_c("c5_syllogism", t),
        },
    ]


def ollama_request(base_url: str, path: str, payload: dict | None = None, timeout: int = 300) -> dict:
    url = f"{base_url}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def ensure_ollama_with_model(model_name: str) -> tuple[str, subprocess.Popen | None]:
    # Try default port first; if model isn't there, launch isolated serve on 11435 with OLLAMA_MODELS=G:\LMmodels.
    for url in ("http://127.0.0.1:11434",):
        try:
            tags = ollama_request(url, "/api/tags", timeout=3)
            names = {m.get("name") for m in tags.get("models", [])}
            if model_name in names:
                return url, None
        except Exception:
            pass

    env = os.environ.copy()
    env["OLLAMA_MODELS"] = r"G:\LMmodels"
    env["OLLAMA_HOST"] = "127.0.0.1:11435"
    proc = subprocess.Popen(
        ["ollama", "serve"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base_url = "http://127.0.0.1:11435"
    for _ in range(30):
        try:
            tags = ollama_request(base_url, "/api/tags", timeout=2)
            names = {m.get("name") for m in tags.get("models", [])}
            if model_name in names:
                return base_url, proc
        except Exception:
            time.sleep(0.5)
    proc.terminate()
    raise RuntimeError(f"Could not start Ollama with model {model_name} from G:\\LMmodels")


def summarize_tier(records: list[dict], tier_key: str) -> dict:
    cats = ("A_standard_domain", "B_private_knowledge", "C_unseen_reasoning")
    summary: dict = {}
    total_ok = 0
    for c in cats:
        items = [r for r in records if r["category"] == c]
        passed = sum(int(r[tier_key]["passed"]) for r in items)
        total_ok += passed
        summary[c] = f"{passed}/{len(items)}"
    summary["total"] = f"{total_ok}/{len(records)}"
    summary["mean_tok_s"] = round(
        sum(r[tier_key]["decode_tok_s"] for r in records) / len(records), 2
    )
    summary["mean_ms"] = round(sum(r[tier_key]["elapsed_ms"] for r in records) / len(records), 1)
    return summary


def main() -> None:
    cfg = RachisConfig()
    cfg.ensure_dirs()
    pf_dir = cfg.workspace_root / "skill_store" / "l3_peft_pf"
    if not (pf_dir / "outdoors_fishing" / "adapter_model.safetensors").exists():
        pf_dir = cfg.l3_peft_dir

    skills = default_stage1_skills()
    crown = CrownRouter(skills=skills, config=cfg)
    mmu = WeightMMU(
        l3_store_dir=pf_dir,
        l1_max_slots=cfg.l1_max_slots,
        l2_max_pages=cfg.l2_max_pages,
        vram_budget_mb=cfg.vram_budget_mb,
    )
    engine = RachisEngine(config=cfg, crown=crown, mmu=mmu)
    engine.load_frozen_spine(local_files_only=True, load_in_4bit=False)
    eval_user = UserProfile(user_id="exp004_neutral")
    suite = build_suite()

    print(f"=== Running Tiers 1 & 2 (Qwen2.5-0.5B Base vs. RACHIS using {pf_dir.name}) ===")
    records: list[dict] = []
    rachis_peak_vram = 0.0
    base_peak_vram = 0.0

    for item in suite:
        # Tier 1: Base 0.5B Spine only
        b = engine.generate_base_only(item["prompt"], max_new_tokens=160)
        b_ok = bool(item["scorer"](b["text"]))
        base_peak_vram = max(base_peak_vram, b["peak_vram_mb"])

        # Tier 2: RACHIS 0.5B + Crown + PEFT LoRAs
        t0 = time.perf_counter()
        r = engine.generate(
            item["prompt"],
            eval_user,
            max_new_tokens=160,
            neutral_prompt=True,
            allow_page_fault=False,
            record_usage=False,
        )
        r_elapsed = (time.perf_counter() - t0) * 1000.0
        r_ok = bool(item["scorer"](r.text))
        rachis_peak_vram = max(rachis_peak_vram, r.peak_vram_mb)

        records.append(
            {
                "id": item["id"],
                "category": item["category"],
                "prompt": item["prompt"],
                "base_0_5b": {
                    "passed": b_ok,
                    "elapsed_ms": b["elapsed_ms"],
                    "decode_tok_s": b["decode_tok_s"],
                    "text": b["text"],
                },
                "rachis_0_5b": {
                    "passed": r_ok,
                    "mounted": r.mounted_skills,
                    "elapsed_ms": round(r_elapsed, 2),
                    "decode_tok_s": r.decode_tok_s,
                    "text": r.text,
                },
            }
        )
        print(f"  [{item['id']}] Base={b_ok} | RACHIS={r_ok} (mounted={r.mounted_skills})")

    # Release PyTorch GPU memory cleanly before invoking 24B Ollama model
    del engine, mmu
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    model_24b = "dolphin-mistral-24b-venice-edition.q4-k-s:latest"
    print(f"\n=== Running Tier 3 ({model_24b} from G:\\LMmodels via Ollama) ===")
    ollama_url, ollama_proc = ensure_ollama_with_model(model_24b)
    vram_24b_mb = 0.0
    try:
        for idx, item in enumerate(suite):
            t0 = time.perf_counter()
            resp = ollama_request(
                ollama_url,
                "/api/chat",
                payload={
                    "model": model_24b,
                    "messages": [
                        {"role": "system", "content": NEUTRAL_SYSTEM_PROMPT},
                        {"role": "user", "content": item["prompt"]},
                    ],
                    "stream": False,
                    "options": {"temperature": 0, "num_predict": 160},
                },
                timeout=300,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if idx == 0:
                vram_24b_mb = get_nvidia_smi_vram_mb()
            text = resp.get("message", {}).get("content", "")
            eval_count = resp.get("eval_count", 0)
            eval_dur_s = resp.get("eval_duration", 0) / 1e9
            tok_s = (eval_count / eval_dur_s) if eval_dur_s > 0 else 0.0
            ok = bool(item["scorer"](text))
            records[idx]["dolphin_24b"] = {
                "passed": ok,
                "elapsed_ms": round(elapsed_ms, 1),
                "decode_tok_s": round(tok_s, 2),
                "text": text,
            }
            print(f"  [{item['id']}] 24B={ok} ({tok_s:.2f} tok/s, {elapsed_ms:.0f} ms)")

        # Unload 24B cleanly from GPU VRAM
        ollama_request(
            ollama_url,
            "/api/generate",
            payload={"model": model_24b, "prompt": "", "keep_alive": 0},
            timeout=60,
        )
    finally:
        if ollama_proc is not None:
            ollama_proc.terminate()
            ollama_proc.wait(timeout=10)

    summary = {
        "base_0_5b": {**summarize_tier(records, "base_0_5b"), "peak_vram_mb": round(base_peak_vram, 2)},
        "rachis_0_5b": {**summarize_tier(records, "rachis_0_5b"), "peak_vram_mb": round(rachis_peak_vram, 2)},
        "dolphin_24b": {**summarize_tier(records, "dolphin_24b"), "gpu_vram_used_mb": round(vram_24b_mb, 2)},
    }

    print("\n=== EXP-004 Summary Comparison ===")
    print(json.dumps(summary, indent=2))

    report = {
        "experiment_id": "EXP-004",
        "summary": summary,
        "records": records,
    }
    out_path = cfg.results_dir / "exp_004_vs_24b.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved full EXP-004 report -> {out_path}")


if __name__ == "__main__":
    main()
