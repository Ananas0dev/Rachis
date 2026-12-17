"""EXP-017: Real raw-quantized GGUF MoE shred benchmark (GLM-4.7-Flash).

Compares stock 64/64 vs shredded 32/64 vs shredded 16/64 in native C++/CUDA
Ollama on identical deterministic prompts (greedy decoding, temperature=0.0).
Keeps G:\\LMmodels strictly read-only by registering shredded GGUFs in an
isolated Ollama instance at G:\\AItmp\\shreds_ollama (127.0.0.1:11435).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from rachis.gguf_shredder import shred_deepseek_gguf, verify_shredded_gguf  # noqa: E402

SRC_BLOB = Path(
    r"G:\LMmodels\blobs\sha256-f53787bd5b256b47ec98613173869bdbc259dd6e109916839545f39ebe937cae"
)
STOCK_MODEL = "glm-4.7-flash-uncen-hrt-neo-code-max-imat-d-au-iq2-m:latest"
STOCK_URL = "http://127.0.0.1:11434"
SHRED_HOST = "127.0.0.1:11435"
SHRED_URL = f"http://{SHRED_HOST}"

SHREDS_DIR = REPO_ROOT / "shreds"
SHREDS_OLLAMA_DIR = REPO_ROOT / "shreds_ollama"
RESULTS_PATH = REPO_ROOT / "results" / "exp_017_real_gguf_shred_test.json"

PROMPTS = [
    {
        "id": "python_safe_divide",
        "prompt": "Write a Python function named safe_divide(a, b) that returns a / b, or None if b is 0. Give only the code.",
    },
    {
        "id": "cpp_sum",
        "prompt": "Write a C++ function that returns the sum of all integers from 1 to n. Give only the code.",
    },
    {
        "id": "arch_pacman",
        "prompt": "On Arch Linux, what single pacman command updates all installed packages and also installs htop? Answer in one sentence.",
    },
    {
        "id": "math_speed",
        "prompt": "A train travels 120 kilometers in 1.5 hours. What is its average speed in km/h? Show the brief calculation and final answer.",
    },
    {
        "id": "logic_roses",
        "prompt": "All roses are flowers. Some flowers fade quickly. Does it strictly follow that some roses fade quickly? Answer Yes or No and explain in one sentence.",
    },
    {
        "id": "storage_io",
        "prompt": "In two short sentences, explain why an NVMe SSD is much faster at reading one 1 GB file sequentially than reading 250,000 random 4 KB blocks.",
    },
]


def _render_glm_prompt(user_prompt: str) -> str:
    return f"[gMASK]<sop><|user|>{user_prompt}<|assistant|></think>"


def _http_json(
    base_url: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout: int = 300,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + path
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _wait_for_ollama(base_url: str, timeout_s: int = 30) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            _http_json(base_url, "/api/tags", timeout=2)
            return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"Ollama at {base_url} did not become ready within {timeout_s}s.")


def _unload_all(base_url: str) -> None:
    try:
        ps = _http_json(base_url, "/api/ps", timeout=5)
        for m in ps.get("models", []):
            name = m.get("name")
            if name:
                _http_json(
                    base_url,
                    "/api/generate",
                    {"model": name, "prompt": "", "keep_alive": 0},
                    timeout=30,
                )
        time.sleep(1.5)
    except Exception:
        pass


def _get_loaded_mem(base_url: str, model_name: str) -> tuple[float, float, float]:
    ps = _http_json(base_url, "/api/ps", timeout=5)
    for m in ps.get("models", []):
        if m.get("name", "").startswith(model_name.split(":")[0]):
            vram = int(m.get("size_vram", 0)) / (1024.0 ** 2)
            total = int(m.get("size", 0)) / (1024.0 ** 2)
            pct = (100.0 * vram / total) if total > 0 else 0.0
            return round(vram, 2), round(total, 2), round(pct, 1)
    return 0.0, 0.0, 0.0


def _ensure_shred(keep_k: int) -> tuple[Path, dict[str, Any]]:
    dst = SHREDS_DIR / f"glm47_shred_{keep_k}of64.gguf"
    if dst.exists():
        try:
            verify_shredded_gguf(dst, arch="deepseek2", expected_experts=keep_k, expected_tensors=844)
            print(f"[shred] Reusing verified existing {dst.name} ({dst.stat().st_size / 1024**3:.3f} GB)", flush=True)
            return dst, {
                "src_path": str(SRC_BLOB),
                "dst_path": str(dst),
                "architecture": "deepseek2",
                "orig_experts": 64,
                "keep_experts": keep_k,
                "src_size_gb": round(SRC_BLOB.stat().st_size / 1024**3, 3),
                "dst_size_gb": round(dst.stat().st_size / 1024**3, 3),
                "reused": True,
            }
        except Exception as exc:
            print(f"[shred] Existing {dst.name} invalid ({exc}); rebuilding...", flush=True)
            dst.unlink(missing_ok=True)

    print(f"[shred] Slicing {SRC_BLOB.name} -> {dst.name} (keep {keep_k}/64 experts)...", flush=True)
    rep = shred_deepseek_gguf(SRC_BLOB, dst, keep_experts=keep_k)
    print(
        f"[shred] Done {dst.name}: {rep.dst_size_gb:.3f} GB (from {rep.src_size_gb:.3f} GB) in {rep.elapsed_sec}s",
        flush=True,
    )
    return dst, asdict(rep)


def _register_shred_model(model_name: str, gguf_path: Path) -> None:
    modelfile = SHREDS_DIR / f"Modelfile.{model_name}"
    modelfile.write_text(f"FROM {gguf_path}\nTEMPLATE {{{{ .Prompt }}}}\n", encoding="utf-8")
    env = os.environ.copy()
    env["OLLAMA_HOST"] = SHRED_HOST
    env["OLLAMA_MODELS"] = str(SHREDS_OLLAMA_DIR)
    print(f"[ollama] Registering '{model_name}' on {SHRED_HOST} (models dir: {SHREDS_OLLAMA_DIR})...", flush=True)
    res = subprocess.run(
        ["ollama", "create", model_name, "-f", str(modelfile)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"ollama create {model_name} failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}")
    print(f"[ollama] Registered '{model_name}' cleanly.", flush=True)


def _bench_model(
    label: str,
    base_url: str,
    model_name: str,
    disk_path: Path,
    experts_kept: int,
) -> dict[str, Any]:
    print(f"\n=== Benchmarking {label} ({model_name}) on {base_url} ===", flush=True)
    _unload_all(base_url)

    # Warmup to load weights and record load_duration + resident VRAM
    warm_payload = {
        "model": model_name,
        "prompt": _render_glm_prompt("Say OK."),
        "raw": True,
        "stream": False,
        "keep_alive": "10m",
        "options": {
            "temperature": 0.0,
            "seed": 42,
            "num_predict": 8,
            "num_ctx": 2048,
            "stop": ["<|user|>", "<|endoftext|>", "<|observation|>"],
        },
    }
    try:
        warm = _http_json(base_url, "/api/generate", warm_payload, timeout=300)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{label} warmup HTTP {exc.code}: {body}") from exc

    load_ms = round(warm.get("load_duration", 0) / 1e6, 1)
    vram_mb, total_mb, vram_pct = _get_loaded_mem(base_url, model_name)
    disk_gb = round(disk_path.stat().st_size / (1024.0 ** 3), 3)
    print(
        f"[{label}] disk={disk_gb} GB | VRAM={vram_mb} MB / {total_mb} MB ({vram_pct}% GPU) | load={load_ms} ms",
        flush=True,
    )

    rows: list[dict[str, Any]] = []
    tok_s_list: list[float] = []
    prompt_tok_s_list: list[float] = []
    total_eval_tokens = 0

    for item in PROMPTS:
        payload = {
            "model": model_name,
            "prompt": _render_glm_prompt(item["prompt"]),
            "raw": True,
            "stream": False,
            "keep_alive": "10m",
            "options": {
                "temperature": 0.0,
                "seed": 42,
                "num_predict": 160,
                "num_ctx": 2048,
                "stop": ["<|user|>", "<|endoftext|>", "<|observation|>"],
            },
        }
        t0 = time.perf_counter()
        out = _http_json(base_url, "/api/generate", payload, timeout=300)
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        eval_count = int(out.get("eval_count", 0))
        eval_dur_ns = int(out.get("eval_duration", 0))
        prompt_count = int(out.get("prompt_eval_count", 0))
        prompt_dur_ns = int(out.get("prompt_eval_duration", 0))
        tok_s = round(eval_count / (eval_dur_ns / 1e9), 2) if eval_dur_ns > 0 else 0.0
        prompt_tok_s = round(prompt_count / (prompt_dur_ns / 1e9), 2) if prompt_dur_ns > 0 else 0.0
        ttft_ms = round(prompt_dur_ns / 1e6, 1)
        reply = str(out.get("response", "")).strip()

        if eval_count > 0:
            tok_s_list.append(tok_s)
            total_eval_tokens += eval_count
        if prompt_tok_s > 0:
            prompt_tok_s_list.append(prompt_tok_s)

        preview = reply.replace("\n", " ")[:90]
        print(f"  - {item['id']}: {tok_s:.2f} tok/s ({eval_count} tok) | {preview!r}", flush=True)
        rows.append(
            {
                "id": item["id"],
                "prompt": item["prompt"],
                "reply": reply,
                "eval_count": eval_count,
                "tok_s": tok_s,
                "prompt_eval_count": prompt_count,
                "prompt_tok_s": prompt_tok_s,
                "ttft_ms": ttft_ms,
                "wall_ms": wall_ms,
                "done_reason": out.get("done_reason"),
            }
        )

    _unload_all(base_url)

    return {
        "label": label,
        "model_name": model_name,
        "experts_kept": experts_kept,
        "experts_total": 64,
        "disk_gb": disk_gb,
        "size_vram_mb": vram_mb,
        "size_total_mb": total_mb,
        "vram_pct": vram_pct,
        "load_duration_ms": load_ms,
        "mean_tok_s": round(sum(tok_s_list) / len(tok_s_list), 2) if tok_s_list else 0.0,
        "mean_prompt_tok_s": round(sum(prompt_tok_s_list) / len(prompt_tok_s_list), 2)
        if prompt_tok_s_list
        else 0.0,
        "total_eval_tokens": total_eval_tokens,
        "prompts": rows,
    }


def main() -> None:
    if not SRC_BLOB.exists():
        raise FileNotFoundError(f"Source GGUF blob not found: {SRC_BLOB}")

    SHREDS_DIR.mkdir(parents=True, exist_ok=True)
    SHREDS_OLLAMA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    # 1. Shred 32/64 and 16/64 (disk-to-disk, zero dequantization)
    path_32, rep_32 = _ensure_shred(32)
    path_16, rep_16 = _ensure_shred(16)

    # 2. Ensure stock Ollama (11434) is reachable (auto-start read-only if stopped)
    stock_proc: subprocess.Popen[bytes] | None = None
    try:
        _wait_for_ollama(STOCK_URL, timeout_s=3)
    except RuntimeError:
        stock_env = os.environ.copy()
        stock_env["OLLAMA_HOST"] = "127.0.0.1:11434"
        stock_env.setdefault("OLLAMA_MODELS", r"G:\LMmodels")
        print("[ollama] Starting stock Ollama server on 127.0.0.1:11434 (read-only G:\\LMmodels)...", flush=True)
        stock_proc = subprocess.Popen(
            ["ollama", "serve"],
            env=stock_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        _wait_for_ollama(STOCK_URL, timeout_s=30)

    env = os.environ.copy()
    env["OLLAMA_HOST"] = SHRED_HOST
    env["OLLAMA_MODELS"] = str(SHREDS_OLLAMA_DIR)
    shred_proc = subprocess.Popen(
        ["ollama", "serve"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        _wait_for_ollama(SHRED_URL, timeout_s=30)
        _register_shred_model("glm47-shred-32", path_32)
        _register_shred_model("glm47-shred-16", path_16)

        _unload_all(STOCK_URL)
        _unload_all(SHRED_URL)

        res_64 = _bench_model("stock_64of64", STOCK_URL, STOCK_MODEL, SRC_BLOB, 64)
        res_32 = _bench_model("shred_32of64", SHRED_URL, "glm47-shred-32", path_32, 32)
        res_16 = _bench_model("shred_16of64", SHRED_URL, "glm47-shred-16", path_16, 16)

        summary = {
            "experiment": "EXP-017",
            "description": "Real raw-quantized GGUF MoE expert shred benchmark on GLM-4.7-Flash (deepseek2, 64 experts/layer) in native C++/CUDA Ollama.",
            "decode_settings": {
                "temperature": 0.0,
                "seed": 42,
                "num_predict": 160,
                "num_ctx": 2048,
                "enable_thinking": False,
                "raw": True,
            },
            "shred_reports": {
                "32of64": rep_32,
                "16of64": rep_16,
            },
            "models": {
                "stock_64of64": res_64,
                "shred_32of64": res_32,
                "shred_16of64": res_16,
            },
        }
        RESULTS_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved {RESULTS_PATH}", flush=True)
    finally:
        _unload_all(STOCK_URL)
        _unload_all(SHRED_URL)
        shred_proc.terminate()
        try:
            shred_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            shred_proc.kill()
        if stock_proc is not None:
            stock_proc.terminate()
            try:
                stock_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                stock_proc.kill()
        print("[cleanup] Stopped Ollama server(s) and unloaded models.", flush=True)


if __name__ == "__main__":
    main()
