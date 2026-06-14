"""PIL image transforms for VLM test-time augmentation and region zoom."""

from __future__ import annotations

from typing import Callable

from PIL import Image

# Type alias for transform functions: PIL Image in -> PIL Image out.
ImageTransform = Callable[[Image.Image], Image.Image]

VALID_VARIANTS = (
    "original",
    "center_crop",
    "zoom_80",
    "top_left",
    "top_right",
    "bottom_left",
    "bottom_right",
)

VALID_REGIONS = (
    "full",
    "center",
    "top_left",
    "top_right",
    "bottom_left",
    "bottom_right",
)


def _resize_to_original(crop: Image.Image, original_size: tuple[int, int]) -> Image.Image:
    """Resize a cropped region back to the original image dimensions."""
    return crop.resize(original_size, Image.Resampling.LANCZOS)


def transform_original(image: Image.Image) -> Image.Image:
    """Return the image unchanged."""
    return image.copy()


def transform_center_crop(image: Image.Image) -> Image.Image:
    """Crop the centered square region, then resize back to original size."""
    w, h = image.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    crop = image.crop((left, top, left + side, top + side))
    return _resize_to_original(crop, (w, h))


def transform_zoom_80(image: Image.Image) -> Image.Image:
    """Crop centered 80% of width and height, then resize back."""
    w, h = image.size
    crop_w = int(w * 0.8)
    crop_h = int(h * 0.8)
    left = (w - crop_w) // 2
    top = (h - crop_h) // 2
    crop = image.crop((left, top, left + crop_w, top + crop_h))
    return _resize_to_original(crop, (w, h))


def _quadrant_crop(image: Image.Image, quadrant: str) -> Image.Image:
    """Crop one quadrant of the image and resize back to original size."""
    w, h = image.size
    half_w, half_h = w // 2, h // 2

    boxes = {
        "top_left": (0, 0, half_w, half_h),
        "top_right": (half_w, 0, w, half_h),
        "bottom_left": (0, half_h, half_w, h),
        "bottom_right": (half_w, half_h, w, h),
    }
    crop = image.crop(boxes[quadrant])
    return _resize_to_original(crop, (w, h))


def transform_top_left(image: Image.Image) -> Image.Image:
    return _quadrant_crop(image, "top_left")


def transform_top_right(image: Image.Image) -> Image.Image:
    return _quadrant_crop(image, "top_right")


def transform_bottom_left(image: Image.Image) -> Image.Image:
    return _quadrant_crop(image, "bottom_left")


def transform_bottom_right(image: Image.Image) -> Image.Image:
    return _quadrant_crop(image, "bottom_right")


TRANSFORM_REGISTRY: dict[str, ImageTransform] = {
    "original": transform_original,
    "center_crop": transform_center_crop,
    "zoom_80": transform_zoom_80,
    "top_left": transform_top_left,
    "top_right": transform_top_right,
    "bottom_left": transform_bottom_left,
    "bottom_right": transform_bottom_right,
}

# Map region names from question_guided_zoom to transform functions.
REGION_TO_TRANSFORM: dict[str, str] = {
    "full": "original",
    "center": "center_crop",
    "top_left": "top_left",
    "top_right": "top_right",
    "bottom_left": "bottom_left",
    "bottom_right": "bottom_right",
}


def apply_transform(name: str, image: Image.Image) -> Image.Image:
    """
    Apply a named transform to an image.

    If the transform fails for any reason, fall back to the original image.
    """
    fn = TRANSFORM_REGISTRY.get(name)
    if fn is None:
        return image.copy()
    try:
        return fn(image)
    except Exception:
        # Safety: never crash the benchmark on a bad crop.
        return image.copy()


def apply_region(region: str, image: Image.Image) -> Image.Image:
    """Apply a question_guided_zoom region crop; invalid regions use center."""
    transform_name = REGION_TO_TRANSFORM.get(region, "center_crop")
    return apply_transform(transform_name, image)


def select_variants(
    variants: list[str],
    max_variants: int,
) -> list[str]:
    """
    Pick up to max_variants transform names from the config list.

    Always includes 'original' first when it appears in variants.
    """
    cleaned = [v for v in variants if v in TRANSFORM_REGISTRY]
    if not cleaned:
        cleaned = ["original"]

    # Ensure original is first when present.
    ordered: list[str] = []
    if "original" in cleaned:
        ordered.append("original")
    for name in cleaned:
        if name not in ordered:
            ordered.append(name)

    return ordered[: max(1, max_variants)]
