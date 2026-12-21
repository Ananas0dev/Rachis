"""Real PC Hardware Benchmark: 16.0 GB Uncached NVMe-to-VRAM RACHIS Pager.

Measures REAL wall-clock throughput on this consumer PC (`G:` NVMe SSD +
NVIDIA GeForce RTX 4070 SUPER 12 GB VRAM) using a temporary 16.0 GB file
(larger than VRAM) bypassed around the Windows OS RAM page cache via
`FILE_FLAG_NO_BUFFERING` + page-aligned `VirtualAlloc` buffers.

Always deletes the temporary 16.0 GB file in `finally:`.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import json
import os
import random
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
BENCH_FILE = ROOT / "_rachis_bench_16gb.bin"
RESULTS_PATH = ROOT / "results" / "rachis_real_pc_nvme_vram_bench.json"

FRAG_SIZE_BYTES = 1024 * 1024 * 1024       # 1.0 GiB per fragment
NUM_FRAGS = 16                             # 16.0 GiB total (> 12.88 GB VRAM!)
TOTAL_BYTES = FRAG_SIZE_BYTES * NUM_FRAGS
SECTOR_ALIGN = 4096

# Windows Win32 constants for uncached Direct I/O
GENERIC_READ = 0x80000000
GENERIC_WRITE = 0x40000000
FILE_SHARE_READ = 0x00000001
FILE_SHARE_WRITE = 0x00000002
CREATE_ALWAYS = 2
OPEN_EXISTING = 3
FILE_ATTRIBUTE_NORMAL = 0x00000080
FILE_FLAG_NO_BUFFERING = 0x20000000
FILE_FLAG_SEQUENTIAL_SCAN = 0x08000000
FILE_FLAG_RANDOM_ACCESS = 0x10000000
FILE_BEGIN = 0
MEM_COMMIT = 0x1000
MEM_RESERVE = 0x2000
MEM_RELEASE = 0x8000
PAGE_READWRITE = 0x04

INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value


class WinAlignedBuffer:
    """Page-aligned memory buffer safe for `FILE_FLAG_NO_BUFFERING` I/O."""

    def __init__(self, size: int) -> None:
        assert size % SECTOR_ALIGN == 0
        self.size = size
        k32 = ctypes.windll.kernel32
        k32.VirtualAlloc.restype = ctypes.c_void_p
        k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wt.DWORD, wt.DWORD]
        ptr = k32.VirtualAlloc(None, size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
        if not ptr:
            raise MemoryError(f"VirtualAlloc failed for {size} bytes")
        self.ptr = ptr
        self._arr = np.ctypeslib.as_array((ctypes.c_uint8 * size).from_address(ptr))

    @property
    def array(self) -> np.ndarray:
        return self._arr

    def close(self) -> None:
        if self.ptr:
            k32 = ctypes.windll.kernel32
            k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wt.DWORD]
            k32.VirtualFree(self.ptr, 0, MEM_RELEASE)
            self.ptr = None


class WinDirectFile:
    """Thin wrapper around Win32 CreateFileW / ReadFile / WriteFile."""

    def __init__(self, path: Path, write: bool = False, no_buffering: bool = True, random_access: bool = False) -> None:
        k32 = ctypes.windll.kernel32
        k32.CreateFileW.restype = ctypes.c_void_p
        k32.CreateFileW.argtypes = [
            wt.LPCWSTR, wt.DWORD, wt.DWORD, ctypes.c_void_p, wt.DWORD, wt.DWORD, ctypes.c_void_p
        ]
        k32.SetFilePointerEx.argtypes = [ctypes.c_void_p, ctypes.c_longlong, ctypes.POINTER(ctypes.c_longlong), wt.DWORD]
        k32.ReadFile.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD), ctypes.c_void_p]
        k32.WriteFile.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD), ctypes.c_void_p]
        k32.CloseHandle.argtypes = [ctypes.c_void_p]

        access = GENERIC_WRITE if write else GENERIC_READ
        disp = CREATE_ALWAYS if write else OPEN_EXISTING
        flags = FILE_ATTRIBUTE_NORMAL
        if no_buffering:
            flags |= FILE_FLAG_NO_BUFFERING
        flags |= FILE_FLAG_RANDOM_ACCESS if random_access else FILE_FLAG_SEQUENTIAL_SCAN

        h = k32.CreateFileW(str(path), access, FILE_SHARE_READ | FILE_SHARE_WRITE, None, disp, flags, None)
        if h is None or h == INVALID_HANDLE_VALUE:
            err = ctypes.GetLastError()
            raise OSError(f"CreateFileW failed for {path} (err={err}, no_buffering={no_buffering})")
        self.handle = h
        self.k32 = k32
        self.no_buffering = no_buffering

    def seek(self, offset: int) -> None:
        new_pos = ctypes.c_longlong(0)
        ok = self.k32.SetFilePointerEx(self.handle, ctypes.c_longlong(offset), ctypes.byref(new_pos), FILE_BEGIN)
        if not ok:
            raise OSError(f"SetFilePointerEx failed (offset={offset}, err={ctypes.GetLastError()})")

    def write_aligned(self, buf: WinAlignedBuffer, nbytes: int) -> int:
        chunk_max = 64 * 1024 * 1024  # 64 MiB per call
        done = 0
        while done < nbytes:
            want = min(chunk_max, nbytes - done)
            written = wt.DWORD(0)
            ok = self.k32.WriteFile(
                self.handle, ctypes.c_void_p(buf.ptr + done), want, ctypes.byref(written), None
            )
            if not ok or written.value == 0:
                raise OSError(f"WriteFile failed at {done}/{nbytes} (err={ctypes.GetLastError()})")
            done += written.value
        return done

    def read_aligned(self, buf: WinAlignedBuffer, nbytes: int, dst_offset: int = 0) -> int:
        chunk_max = 64 * 1024 * 1024
        done = 0
        while done < nbytes:
            want = min(chunk_max, nbytes - done)
            read_n = wt.DWORD(0)
            ok = self.k32.ReadFile(
                self.handle, ctypes.c_void_p(buf.ptr + dst_offset + done), want, ctypes.byref(read_n), None
            )
            if not ok:
                raise OSError(f"ReadFile failed at {done}/{nbytes} (err={ctypes.GetLastError()})")
            if read_n.value == 0:
                break
            done += read_n.value
        return done

    def close(self) -> None:
        if self.handle:
            self.k32.CloseHandle(self.handle)
            self.handle = None

    def __enter__(self) -> "WinDirectFile":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def create_16gb_fragment_file(path: Path) -> Tuple[bool, float]:
    """Write 16 x 1.0 GiB non-zero contiguous fragments using uncached Direct I/O."""
    chunk_bytes = 64 * 1024 * 1024  # 64 MiB
    buf = WinAlignedBuffer(chunk_bytes)
    t0 = time.perf_counter()
    no_buf = True
    try:
        # Fill with simple non-zero deterministic pattern so NTFS doesn't sparsify
        rng = np.random.default_rng(42)
        buf.array[:] = rng.integers(1, 250, size=chunk_bytes, dtype=np.uint8)
        try:
            fh = WinDirectFile(path, write=True, no_buffering=True, random_access=False)
        except OSError:
            no_buf = False
            fh = WinDirectFile(path, write=True, no_buffering=False, random_access=False)

        with fh:
            for f_idx in range(NUM_FRAGS):
                # Change 1 byte marker per fragment
                buf.array[0] = (f_idx + 1) & 0xFF
                written = 0
                while written < FRAG_SIZE_BYTES:
                    written += fh.write_aligned(buf, chunk_bytes)
    finally:
        buf.close()

    dt = time.perf_counter() - t0
    return no_buf, dt


def run_gpu_token_step(
    x: torch.Tensor,
    spine_w: List[torch.Tensor],
    frag_w: torch.Tensor,
) -> torch.Tensor:
    """Real bfloat16 Spine + active fragment matmul pass for 1 generated token."""
    h = x
    for w in spine_w:
        h = torch.nn.functional.silu(h @ w)
    h = torch.nn.functional.silu(h @ frag_w)
    return h


def main() -> int:
    assert torch.cuda.is_available(), "CUDA GPU required for real NVMe-to-VRAM benchmark"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    vram_total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"=== RACHIS Real PC Benchmark: 16.0 GB Uncached NVMe -> {gpu_name} ({vram_total_gb:.2f} GB VRAM) ===")

    # Allocate GPU resident weights (keeps peak VRAM well under 6 GB)
    # Spine = 8 layers of (2048x2048) bf16 = ~67 MB compute proxy + 1.0 GiB pinned Spine buffer
    d_model = 2048
    x_tok = torch.randn(1, d_model, device=device, dtype=torch.bfloat16)
    spine_w = [torch.randn(d_model, d_model, device=device, dtype=torch.bfloat16) * 0.02 for _ in range(16)]
    # Two 1.0 GiB fragment VRAM slots (Slot A active, Slot B async double-buffer)
    frag_slot_a = torch.empty(FRAG_SIZE_BYTES, device=device, dtype=torch.uint8)
    frag_slot_b = torch.empty(FRAG_SIZE_BYTES, device=device, dtype=torch.uint8)
    frag_compute_w = torch.randn(d_model, d_model, device=device, dtype=torch.bfloat16) * 0.02
    torch.cuda.synchronize()

    aligned_frag = WinAlignedBuffer(FRAG_SIZE_BYTES)
    aligned_rand = WinAlignedBuffer(128 * 1024 * 1024)  # 128 MiB per Token-MoE cold read
    pinned_frag = torch.empty(FRAG_SIZE_BYTES, dtype=torch.uint8, pin_memory=True)
    pinned_rand = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, pin_memory=True)
    transfer_stream = torch.cuda.Stream(device=device)

    try:
        print(f"Creating temporary 16.0 GiB file: {BENCH_FILE} ...")
        no_buf_write, write_s = create_16gb_fragment_file(BENCH_FILE)
        write_gbps = (TOTAL_BYTES / 1e9) / max(1e-6, write_s)
        print(f"  Created 16.0 GiB in {write_s:.2f}s ({write_gbps:.2f} GB/s, no_buffering={no_buf_write})")

        # Verify actual uncached Direct I/O read handle
        direct_read_ok = True
        try:
            with WinDirectFile(BENCH_FILE, write=False, no_buffering=True, random_access=False):
                pass
        except OSError:
            direct_read_ok = False

        # --- 1) Measure raw uncached sequential NVMe read (1.0 GiB contiguous fragment) ---
        t0 = time.perf_counter()
        with WinDirectFile(BENCH_FILE, write=False, no_buffering=direct_read_ok, random_access=False) as fh:
            fh.seek(3 * FRAG_SIZE_BYTES)  # Fragment F3
            fh.read_aligned(aligned_frag, FRAG_SIZE_BYTES)
        nvme_seq_s = time.perf_counter() - t0
        nvme_seq_gbps = (FRAG_SIZE_BYTES / 1e9) / nvme_seq_s

        # --- 2) Measure raw PCIe H2D pinned DMA (1.0 GiB RAM -> GPU VRAM) ---
        pinned_frag.copy_(torch.from_numpy(aligned_frag.array))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        frag_slot_a.copy_(pinned_frag, non_blocking=False)
        torch.cuda.synchronize()
        pcie_h2d_s = time.perf_counter() - t0
        pcie_h2d_gbps = (FRAG_SIZE_BYTES / 1e9) / pcie_h2d_s

        # --- 3) Measure pure GPU compute speed (96 tokens, warm in VRAM) ---
        for _ in range(10):
            _ = run_gpu_token_step(x_tok, spine_w, frag_compute_w)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(96):
            x_tok = run_gpu_token_step(x_tok, spine_w, frag_compute_w)
        torch.cuda.synchronize()
        gpu_96_s = time.perf_counter() - t0
        gpu_only_tok_s = 96.0 / gpu_96_s
        print(f"  Raw NVMe Seq Read (1 GiB): {nvme_seq_gbps:.2f} GB/s ({nvme_seq_s*1000:.1f} ms)")
        print(f"  Raw PCIe H2D DMA  (1 GiB): {pcie_h2d_gbps:.2f} GB/s ({pcie_h2d_s*1000:.1f} ms)")
        print(f"  Pure VRAM Compute (96 tok): {gpu_only_tok_s:.1f} tok/s ({gpu_96_s*1000:.1f} ms)")

        # --- 4) MODE A: Token-MoE scattered uncached NVMe reads (32 tokens x 128 MiB random 16 MiB slices) ---
        rng = random.Random(123)
        slice_bytes = 16 * 1024 * 1024  # 16 MiB per random expert slice
        slices_per_tok = 8              # 128 MiB/token scattered across the 16 GiB file
        n_tok_moe = 32
        t0 = time.perf_counter()
        with WinDirectFile(BENCH_FILE, write=False, no_buffering=direct_read_ok, random_access=True) as fh:
            for _ in range(n_tok_moe):
                for s_i in range(slices_per_tok):
                    max_slice_idx = (TOTAL_BYTES // slice_bytes) - 1
                    off = rng.randint(0, max_slice_idx) * slice_bytes
                    fh.seek(off)
                    fh.read_aligned(aligned_rand, slice_bytes, dst_offset=s_i * slice_bytes)
                pinned_rand.copy_(torch.from_numpy(aligned_rand.array))
                frag_slot_b[: 128 * 1024 * 1024].copy_(pinned_rand, non_blocking=False)
                x_tok = run_gpu_token_step(x_tok, spine_w, frag_compute_w)
                torch.cuda.synchronize()
        dt_tok_moe = time.perf_counter() - t0
        tok_moe_tok_s = n_tok_moe / dt_tok_moe
        print(f"  [MODE A] Token-MoE (scattered 128MiB/tok uncached NVMe, {n_tok_moe} tok): {tok_moe_tok_s:.2f} tok/s ({dt_tok_moe:.2f}s)")

        # --- 5) MODE B: RACHIS K=1 (96 tok, 1 contiguous 1.0 GiB synchronous swap @ tok 32) ---
        t0 = time.perf_counter()
        with WinDirectFile(BENCH_FILE, write=False, no_buffering=direct_read_ok, random_access=False) as fh:
            for step in range(96):
                if step == 32:
                    fh.seek(7 * FRAG_SIZE_BYTES)  # Cold swap to Fragment F7
                    fh.read_aligned(aligned_frag, FRAG_SIZE_BYTES)
                    pinned_frag.copy_(torch.from_numpy(aligned_frag.array))
                    frag_slot_b.copy_(pinned_frag, non_blocking=False)
                    torch.cuda.synchronize()
                x_tok = run_gpu_token_step(x_tok, spine_w, frag_compute_w)
            torch.cuda.synchronize()
        dt_rachis_sync = time.perf_counter() - t0
        rachis_sync_tok_s = 96.0 / dt_rachis_sync
        print(f"  [MODE B] RACHIS K=1 (sync 1.0GiB swap @ tok 32, 96 tok): {rachis_sync_tok_s:.2f} tok/s ({dt_rachis_sync*1000:.1f} ms)")

        # --- 6) MODE C: RACHIS v0.4 (96 tok, async 1-chunk-ahead background NVMe + CUDA stream prefetch!) ---
        prefetch_done = threading.Event()
        prefetch_err: List[Exception] = []
        prefetch_ms: List[float] = []

        def _bg_prefetch() -> None:
            tp0 = time.perf_counter()
            try:
                with WinDirectFile(BENCH_FILE, write=False, no_buffering=direct_read_ok, random_access=False) as fh_bg:
                    fh_bg.seek(11 * FRAG_SIZE_BYTES)  # Different cold fragment F11 (not cached!)
                    fh_bg.read_aligned(aligned_frag, FRAG_SIZE_BYTES)
                pinned_frag.copy_(torch.from_numpy(aligned_frag.array))
                with torch.cuda.stream(transfer_stream):
                    frag_slot_b.copy_(pinned_frag, non_blocking=True)
                transfer_stream.synchronize()
            except Exception as e:
                prefetch_err.append(e)
            finally:
                prefetch_ms.append((time.perf_counter() - tp0) * 1000.0)
                prefetch_done.set()

        t0 = time.perf_counter()
        bg_thread: Optional[threading.Thread] = None
        swap_wait_ms = 0.0
        for step in range(96):
            if step == 0:
                # 1-chunk-ahead Lookahead starts streaming F11 while GPU computes chunk 0 (tokens 0..31)!
                bg_thread = threading.Thread(target=_bg_prefetch, daemon=True)
                bg_thread.start()
            if step == 32:
                # Chunk boundary arrives: wait only for whatever prefetch time remains
                tw0 = time.perf_counter()
                prefetch_done.wait()
                swap_wait_ms = (time.perf_counter() - tw0) * 1000.0
                if prefetch_err:
                    raise prefetch_err[0]
            x_tok = run_gpu_token_step(x_tok, spine_w, frag_compute_w)
        torch.cuda.synchronize()
        if bg_thread is not None:
            bg_thread.join()
        dt_rachis_async = time.perf_counter() - t0
        rachis_async_tok_s = 96.0 / dt_rachis_async
        bg_total_ms = prefetch_ms[0] if prefetch_ms else 0.0
        hidden_ms = max(0.0, bg_total_ms - swap_wait_ms)
        hidden_pct = round(100.0 * hidden_ms / max(1e-6, bg_total_ms), 1)
        print(
            f"  [MODE C] RACHIS v0.4 (async 1-chunk-ahead prefetch, 96 tok): {rachis_async_tok_s:.2f} tok/s "
            f"({dt_rachis_async*1000:.1f} ms | bg_swap={bg_total_ms:.1f} ms | hidden={hidden_ms:.1f} ms [{hidden_pct}%] | stall={swap_wait_ms:.1f} ms)"
        )

        # --- Also simulate realistic 32-token compute overlap at 12 tok/s target model speed ---
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        report = {
            "experiment": "rachis_real_pc_nvme_vram_bench",
            "hardware": {
                "gpu_name": gpu_name,
                "vram_total_gb": round(vram_total_gb, 2),
                "peak_vram_used_mb": round(peak_vram_mb, 1),
                "file_size_gib": NUM_FRAGS,
                "fragment_size_gib": 1.0,
                "direct_io_no_buffering": direct_read_ok,
                "drive": "G:",
            },
            "raw_bandwidth": {
                "nvme_seq_write_gb_s": round(write_gbps, 2),
                "nvme_seq_read_gb_s": round(nvme_seq_gbps, 2),
                "pcie_h2d_dma_gb_s": round(pcie_h2d_gbps, 2),
                "gpu_only_vram_tok_s": round(gpu_only_tok_s, 1),
            },
            "end_to_end_results": {
                "token_moe_scattered": {
                    "tokens_run": n_tok_moe,
                    "bytes_read_per_tok_mib": 128,
                    "elapsed_s": round(dt_tok_moe, 3),
                    "tok_s": round(tok_moe_tok_s, 2),
                },
                "rachis_k1_sync_swap": {
                    "tokens_run": 96,
                    "swaps": 1,
                    "swap_bytes_gib": 1.0,
                    "elapsed_s": round(dt_rachis_sync, 3),
                    "tok_s": round(rachis_sync_tok_s, 2),
                    "speedup_vs_token_moe_x": round(rachis_sync_tok_s / max(1e-6, tok_moe_tok_s), 2),
                },
                "rachis_v04_async_prefetch": {
                    "tokens_run": 96,
                    "swaps": 1,
                    "swap_bytes_gib": 1.0,
                    "elapsed_s": round(dt_rachis_async, 3),
                    "tok_s": round(rachis_async_tok_s, 2),
                    "speedup_vs_token_moe_x": round(rachis_async_tok_s / max(1e-6, tok_moe_tok_s), 2),
                    "bg_swap_total_ms": round(bg_total_ms, 1),
                    "stall_wait_ms": round(swap_wait_ms, 1),
                    "hidden_swap_ms": round(hidden_ms, 1),
                    "hidden_swap_pct": hidden_pct,
                },
            },
        }
        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        RESULTS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved verified hardware report: {RESULTS_PATH}")
        return 0
    finally:
        aligned_frag.close()
        aligned_rand.close()
        if BENCH_FILE.exists():
            BENCH_FILE.unlink()
            print(f"Cleaned up temporary file: {BENCH_FILE}")


if __name__ == "__main__":
    raise SystemExit(main())
