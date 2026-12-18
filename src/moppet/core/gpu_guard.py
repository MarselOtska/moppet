"""Shared RTX 4090 GPU politeness guard for local ComfyUI + PyTorch stages."""

from __future__ import annotations

import gc
import json
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass


@dataclass
class GpuStatus:
    cuda_available: bool
    vram_free_mb: int | None
    vram_total_mb: int | None
    comfy_queue_running: int
    comfy_queue_pending: int

    @property
    def comfy_busy(self) -> bool:
        return (self.comfy_queue_running + self.comfy_queue_pending) > 0


class GpuBusyError(RuntimeError):
    """Raised when the shared GPU is busy and policy is fail_fast or timeout exceeded."""


def query_vram_mb() -> tuple[int | None, int | None]:
    """Query free/total GPU memory in MiB (prefers torch.cuda.mem_get_info for accurate WDDM reporting)."""
    try:
        import torch

        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info()
            return int(free_b // (1024 * 1024)), int(total_b // (1024 * 1024))
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=5,
            text=True,
        ).strip()
        first = out.splitlines()[0]
        free_s, total_s = [x.strip() for x in first.split(",")[:2]]
        return int(free_s), int(total_s)
    except Exception:
        return None, None


def query_comfy_queue(base_url: str = "http://127.0.0.1:8188", timeout_s: float = 1.5) -> tuple[int, int]:
    """Check if the user's local ComfyUI server has running or pending jobs."""
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/queue", timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        running = len(data.get("queue_running", []))
        pending = len(data.get("queue_pending", []))
        return running, pending
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return 0, 0


def get_gpu_status(comfy_url: str = "http://127.0.0.1:8188") -> GpuStatus:
    free_mb, total_mb = query_vram_mb()
    running, pending = query_comfy_queue(comfy_url)
    cuda_ok = False
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
    except Exception:
        cuda_ok = False
    return GpuStatus(
        cuda_available=cuda_ok,
        vram_free_mb=free_mb,
        vram_total_mb=total_mb,
        comfy_queue_running=running,
        comfy_queue_pending=pending,
    )


class GpuGuard:
    """Context manager that ensures shared GPU politeness and frees CUDA cache on exit."""

    def __init__(
        self,
        min_free_mb: int = 4096,
        policy: str = "fail_fast",  # "fail_fast" | "wait" | "force"
        max_wait_s: float = 120.0,
        poll_interval_s: float = 5.0,
        comfy_url: str = "http://127.0.0.1:8188",
    ) -> None:
        self.min_free_mb = min_free_mb
        self.policy = policy
        self.max_wait_s = max_wait_s
        self.poll_interval_s = poll_interval_s
        self.comfy_url = comfy_url
        self.status: GpuStatus | None = None

    def acquire(self) -> GpuStatus:
        if self.policy == "force":
            self.status = get_gpu_status(self.comfy_url)
            return self.status

        t0 = time.monotonic()
        while True:
            st = get_gpu_status(self.comfy_url)
            self.status = st
            vram_ok = st.vram_free_mb is None or st.vram_free_mb >= self.min_free_mb
            if not st.comfy_busy and vram_ok:
                return st

            reason = (
                f"ComfyUI busy (running={st.comfy_queue_running}, pending={st.comfy_queue_pending})"
                if st.comfy_busy
                else f"VRAM free {st.vram_free_mb} MiB < required {self.min_free_mb} MiB"
            )
            if self.policy == "fail_fast" or (time.monotonic() - t0) >= self.max_wait_s:
                raise GpuBusyError(f"GPU unavailable: {reason}")
            time.sleep(self.poll_interval_s)

    def release(self) -> None:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass

    def __enter__(self) -> GpuStatus:
        return self.acquire()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()
