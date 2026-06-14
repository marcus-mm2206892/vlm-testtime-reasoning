"""Model loading for Qwen2-VL inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class ModelBundle:
    """Container for model, processor/tokenizer, and runtime metadata."""

    model_id: str
    model_name: str
    model: Any = None
    processor: Any = None
    max_new_tokens: int = 512


def _resolve_torch_dtype(dtype_name: str, device: str = "auto", model_name: str = ""):
    """Map YAML dtype string to a torch dtype."""
    import torch

    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "auto": "auto",
    }
    key = (dtype_name or "auto").lower()
    if key not in mapping:
        raise ValueError(f"Unknown torch_dtype: {dtype_name}")

    resolved = mapping[key]
    if resolved != "auto":
        return resolved

    # Large VLMs on MPS need half precision to fit in unified memory.
    if device == "mps" and "7b" in model_name.lower():
        return torch.bfloat16
    # CPU and smaller MPS models default to float32 for stability.
    if device in {"cpu", "mps"}:
        return torch.float32
    return resolved


def _resolve_device(device: str) -> str:
    """
    Pick a safe inference device.

    On macOS, Qwen2-VL often crashes on MPS (Metal) with matmul shape errors.
    We default to CPU there unless the user explicitly sets device: mps or cuda.
    """
    import platform

    import torch

    choice = (device or "auto").lower()

    if choice != "auto":
        return choice

    if torch.cuda.is_available():
        return "cuda"

    if platform.system() == "Darwin":
        print(
            "Note: macOS detected — using CPU for Qwen2-VL (MPS/Metal often crashes).\n"
            "      To try Apple GPU anyway, set device: mps in your model config."
        )
        return "cpu"

    return "cpu"


def load_model(model_config: dict) -> ModelBundle:
    """Load a VLM for inference from a parsed qwen2vl_*.yaml config."""
    import torch
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

    model_id = model_config.get("model_id", "unknown")
    model_name = model_config.get("model_name", model_id)
    max_new_tokens = int(model_config.get("max_new_tokens", 512))

    device = _resolve_device(model_config.get("device", "auto"))
    torch_dtype = _resolve_torch_dtype(
        model_config.get("torch_dtype", "auto"), device, model_name
    )

    processor_kwargs: dict[str, Any] = {"trust_remote_code": True}
    if "min_pixels" in model_config:
        processor_kwargs["min_pixels"] = int(model_config["min_pixels"])
    if "max_pixels" in model_config:
        processor_kwargs["max_pixels"] = int(model_config["max_pixels"])

    processor = AutoProcessor.from_pretrained(model_name, **processor_kwargs)

    # MPS SDPA (scaled_dot_product_attention) can crash with mps_matmul shape errors;
    # eager attention avoids that path while still using the Apple GPU.
    load_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "torch_dtype": torch_dtype,
    }
    if device == "mps":
        load_kwargs["attn_implementation"] = "eager"
        print(
            "Note: using eager attention on MPS (SDPA/Metal matmul is unstable for Qwen2-VL)."
        )

    if device == "cuda":
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_name,
            device_map="auto",
            **load_kwargs,
        )
    else:
        # CPU or MPS: load on CPU first, then move (avoids device_map picking MPS on Mac).
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_name,
            low_cpu_mem_usage=True,
            **load_kwargs,
        )
        model = model.to(device)

    if device == "mps":
        torch.mps.empty_cache()

    model.eval()
    print(f"Model loaded on device: {device} (dtype={torch_dtype})")

    return ModelBundle(
        model_id=model_id,
        model_name=model_name,
        model=model,
        processor=processor,
        max_new_tokens=max_new_tokens,
    )
