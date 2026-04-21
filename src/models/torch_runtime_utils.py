import os
from typing import Dict, Optional

import torch


def resolve_device(device_cfg: str) -> torch.device:
    device_name = str(device_cfg).strip().lower()
    if device_name == "cpu":
        return torch.device("cpu")
    if device_name == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def configure_torch_runtime(
    device: torch.device,
    allow_tf32: bool = True,
    cudnn_benchmark: bool = True,
    matmul_precision: Optional[str] = "high",
) -> None:
    if device.type != "cuda":
        return

    torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
    torch.backends.cudnn.allow_tf32 = bool(allow_tf32)
    torch.backends.cudnn.benchmark = bool(cudnn_benchmark)

    if matmul_precision and hasattr(torch, "set_float32_matmul_precision"):
        try:
            torch.set_float32_matmul_precision(str(matmul_precision))
        except RuntimeError:
            pass


def resolve_amp_dtype(
    device: torch.device,
    amp_enabled: bool,
    amp_dtype_cfg: str,
) -> Optional[torch.dtype]:
    if not amp_enabled or device.type != "cuda":
        return None

    dtype_name = str(amp_dtype_cfg).strip().lower()
    if dtype_name in {"none", "off", "false"}:
        return None
    if dtype_name in {"fp16", "float16", "half"}:
        return torch.float16
    if dtype_name in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if dtype_name != "auto":
        raise ValueError(f"amp_dtype no soportado: {amp_dtype_cfg}")

    supports_bf16 = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    return torch.bfloat16 if supports_bf16 else torch.float16


def make_grad_scaler(device: torch.device, amp_dtype: Optional[torch.dtype]):
    use_fp16_scaler = device.type == "cuda" and amp_dtype == torch.float16
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=use_fp16_scaler)
    return torch.cuda.amp.GradScaler(enabled=use_fp16_scaler)


def load_torch_artifact(path: str):
    try:
        return torch.load(path, weights_only=False)
    except TypeError:
        return torch.load(path)


def dataloader_kwargs(
    device: torch.device,
    num_workers: Optional[int],
    pin_memory: Optional[bool],
    persistent_workers: bool,
    prefetch_factor: Optional[int],
) -> Dict:
    if num_workers is None:
        if device.type == "cuda":
            cpu_count = os.cpu_count() or 1
            resolved_num_workers = max(1, min(4, cpu_count - 1))
        else:
            resolved_num_workers = 0
    else:
        resolved_num_workers = max(0, int(num_workers))

    out: Dict = {
        "num_workers": resolved_num_workers,
        "pin_memory": bool(device.type == "cuda") if pin_memory is None else bool(pin_memory),
    }
    if resolved_num_workers > 0:
        out["persistent_workers"] = bool(persistent_workers)
        if prefetch_factor is not None:
            out["prefetch_factor"] = max(1, int(prefetch_factor))
    return out
