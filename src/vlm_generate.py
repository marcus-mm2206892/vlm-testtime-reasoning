"""Single-call VLM generation wrapper."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from load_model import ModelBundle


def count_output_tokens(text: str, bundle: ModelBundle) -> int:
    """Estimate output token count using the processor tokenizer when available."""
    if bundle.processor is not None:
        tokenizer = getattr(bundle.processor, "tokenizer", None)
        if tokenizer is not None:
            return len(tokenizer.encode(text, add_special_tokens=False))
    return len(text.split())


def generate(
    bundle: ModelBundle,
    prompt: str,
    image_path: Path | None,
    *,
    image: Any = None,
    temperature: float = 0.0,
) -> tuple[str, float, int]:
    """
    Run one VLM inference call.

    Pass either image_path or a PIL Image via `image` (useful for augmented crops).

    Returns (raw_output, latency_seconds, output_tokens).
    """
    start = time.perf_counter()
    raw = _generate_real(bundle, prompt, image_path, image=image, temperature=temperature)
    latency = time.perf_counter() - start
    tokens = count_output_tokens(raw, bundle)
    return raw, latency, tokens


def _load_rgb_image(image_path: Path | None, image: Any = None):
    """Load a PIL RGB image from path or use a provided in-memory image."""
    from PIL import Image

    if image is not None:
        return image.convert("RGB") if hasattr(image, "convert") else image

    if image_path is None or not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    return Image.open(image_path).convert("RGB")


def _generate_real(
    bundle: ModelBundle,
    prompt: str,
    image_path: Path | None,
    *,
    image: Any = None,
    temperature: float = 0.0,
) -> str:
    """Run Qwen2-VL inference via Hugging Face Transformers."""
    import torch
    from qwen_vl_utils import process_vision_info

    pil_image = _load_rgb_image(image_path, image=image)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_image},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    processor = bundle.processor
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )

    device = next(bundle.model.parameters()).device
    inputs = inputs.to(device)

    gen_kwargs: dict[str, Any] = {"max_new_tokens": bundle.max_new_tokens}
    if temperature > 0:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = temperature
    else:
        gen_kwargs["do_sample"] = False

    with torch.no_grad():
        generated_ids = bundle.model.generate(**inputs, **gen_kwargs)

    generated_ids_trimmed = [
        out_ids[len(in_ids) :]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    if device.type == "mps":
        del inputs, generated_ids, generated_ids_trimmed
        torch.mps.empty_cache()

    return output_text.strip()


def generate_chunk(
    bundle: ModelBundle,
    prompt: str,
    image_path: Path | None,
    *,
    assistant_prefix: str = "",
    max_new_tokens: int = 64,
    temperature: float = 0.0,
) -> tuple[str, float, int]:
    """
    Generate up to max_new_tokens, optionally continuing partial assistant text.

    Returns (new_text, latency_seconds, output_tokens).
    """
    start = time.perf_counter()
    raw = _generate_chunk_real(
        bundle,
        prompt,
        image_path,
        assistant_prefix=assistant_prefix,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    latency = time.perf_counter() - start
    tokens = count_output_tokens(raw, bundle)
    return raw, latency, tokens


def _generate_chunk_real(
    bundle: ModelBundle,
    prompt: str,
    image_path: Path | None,
    *,
    assistant_prefix: str,
    max_new_tokens: int,
    temperature: float,
) -> str:
    """Run one Qwen2-VL generation chunk, optionally continuing assistant text."""
    import torch
    from PIL import Image
    from qwen_vl_utils import process_vision_info

    if image_path is None or not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = Image.open(image_path).convert("RGB")

    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    if assistant_prefix:
        messages.append({"role": "assistant", "content": assistant_prefix})

    processor = bundle.processor
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )

    device = next(bundle.model.parameters()).device
    inputs = inputs.to(device)

    gen_kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens}
    if temperature > 0:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = temperature
    else:
        gen_kwargs["do_sample"] = False

    with torch.no_grad():
        generated_ids = bundle.model.generate(**inputs, **gen_kwargs)

    generated_ids_trimmed = [
        out_ids[len(in_ids) :]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    if device.type == "mps":
        del inputs, generated_ids, generated_ids_trimmed
        torch.mps.empty_cache()

    return output_text
