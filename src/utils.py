"""Shared utilities for the VLM test-time reasoning evaluation harness."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def project_root() -> Path:
    """Return the repository root (parent of src/)."""
    return Path(__file__).resolve().parent.parent


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file."""
    import yaml

    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_prompt_template(prompts_dir: str | Path, name: str) -> str:
    """Load a prompt template from prompts/{name}.txt."""
    path = Path(prompts_dir) / f"{name}.txt"
    return path.read_text(encoding="utf-8").strip()


def format_prompt(template: str, question: str, choices: str, **extra: str) -> str:
    """Fill in prompt placeholders."""
    return template.format(question=question, choices=choices, **extra)


def utc_timestamp() -> str:
    """ISO-8601 UTC timestamp for logging."""
    return datetime.now(timezone.utc).isoformat()


def ensure_parent_dir(path: str | Path) -> Path:
    """Create parent directories for a file path if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def append_jsonl(record: dict[str, Any], path: str | Path) -> None:
    """Append one JSON object as a line to a JSONL file."""
    ensure_parent_dir(path)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def resolve_image_path(image_root: str | Path, relative_path: str) -> Path:
    """Resolve a relative image path against the dataset image root."""
    return Path(image_root) / relative_path
