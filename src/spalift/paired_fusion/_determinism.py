"""Deterministic execution policy."""
from __future__ import annotations
import os
import torch


def prepare_environment_for_device(device_text: str) -> None:
    """Set deterministic CUDA process environment before any CUDA runtime inquiry."""
    normalized = device_text.strip().lower()
    if normalized != "cuda" and not normalized.startswith("cuda:"):
        return
    existing = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if existing not in {None, ":4096:8", ":16:8"}:
        raise RuntimeError("CUBLAS_WORKSPACE_CONFIG is incompatible with deterministic CUDA")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def configure(device: torch.device) -> dict[str, object]:
    if device.type == "cuda":
        prepare_environment_for_device(str(device))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return {"version": 1, "algorithms": True, "cudnn_deterministic": True, "cudnn_benchmark": False, "tf32": False, "cublas": os.environ.get("CUBLAS_WORKSPACE_CONFIG") if device.type == "cuda" else None}
