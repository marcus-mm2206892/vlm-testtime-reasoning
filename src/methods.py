"""Test-time reasoning methods for multiple-choice VQA evaluation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from image_transforms import apply_region, apply_transform, select_variants
from load_model import ModelBundle
from parse_answer import is_correct, parse_answer, parse_region
from utils import append_jsonl, format_prompt, load_prompt_template, utc_timestamp
from vlm_generate import generate, generate_chunk


@dataclass
class BudgetForcingConfig:
    """Config for adapted s1-style budget forcing (budget_forcing_wait method)."""

    wait_count: int = 1
    chunk_new_tokens: int = 64
    final_new_tokens: int = 8
    max_total_new_tokens: int = 256
    stop_phrase: str = "Final answer:"
    wait_string: str = "Wait"
    temperature: float = 0.0


def parse_budget_forcing_config(raw: dict[str, Any] | None) -> BudgetForcingConfig:
    """Parse budget_forcing block from experiment YAML with defaults."""
    cfg = raw or {}
    return BudgetForcingConfig(
        wait_count=int(cfg.get("wait_count", 1)),
        chunk_new_tokens=int(cfg.get("chunk_new_tokens", 64)),
        final_new_tokens=int(cfg.get("final_new_tokens", 8)),
        max_total_new_tokens=int(cfg.get("max_total_new_tokens", 256)),
        stop_phrase=str(cfg.get("stop_phrase", "Final answer:")),
        wait_string=str(cfg.get("wait_string", "Wait")),
        temperature=float(cfg.get("temperature", 0.0)),
    )


@dataclass
class TtaImageAugVoteConfig:
    """Config for tta_image_aug_vote (multi-view majority vote)."""

    variants: list[str]
    max_variants: int = 5
    prompt_type: str = "normal"
    aggregation: str = "majority_vote"
    temperature: float = 0.0


@dataclass
class QuestionGuidedZoomConfig:
    """Config for question_guided_zoom (region selection + zoom answer)."""

    region_selection_temperature: float = 0.0
    answer_temperature: float = 0.0
    use_arbitration_if_disagree: bool = True
    fallback_region: str = "center"


@dataclass
class VisualEvidenceVerifyConfig:
    """Config for visual_evidence_verify (draft + visual clue + verify)."""

    draft_temperature: float = 0.0
    clue_temperature: float = 0.0
    verify_temperature: float = 0.0
    allow_answer_change: bool = True


def parse_tta_image_aug_vote_config(raw: dict[str, Any] | None) -> TtaImageAugVoteConfig:
    cfg = raw or {}
    default_variants = [
        "original",
        "center_crop",
        "zoom_80",
        "top_left",
        "top_right",
        "bottom_left",
        "bottom_right",
    ]
    return TtaImageAugVoteConfig(
        variants=list(cfg.get("variants", default_variants)),
        max_variants=int(cfg.get("max_variants", 5)),
        prompt_type=str(cfg.get("prompt_type", "normal")),
        aggregation=str(cfg.get("aggregation", "majority_vote")),
        temperature=float(cfg.get("temperature", 0.0)),
    )


def parse_question_guided_zoom_config(
    raw: dict[str, Any] | None,
) -> QuestionGuidedZoomConfig:
    cfg = raw or {}
    return QuestionGuidedZoomConfig(
        region_selection_temperature=float(cfg.get("region_selection_temperature", 0.0)),
        answer_temperature=float(cfg.get("answer_temperature", 0.0)),
        use_arbitration_if_disagree=bool(cfg.get("use_arbitration_if_disagree", True)),
        fallback_region=str(cfg.get("fallback_region", "center")),
    )


def parse_visual_evidence_verify_config(
    raw: dict[str, Any] | None,
) -> VisualEvidenceVerifyConfig:
    cfg = raw or {}
    return VisualEvidenceVerifyConfig(
        draft_temperature=float(cfg.get("draft_temperature", 0.0)),
        clue_temperature=float(cfg.get("clue_temperature", 0.0)),
        verify_temperature=float(cfg.get("verify_temperature", 0.0)),
        allow_answer_change=bool(cfg.get("allow_answer_change", True)),
    )


def _budget_forcing_wait_suffix(wait_string: str) -> str:
    return (
        f"\n{wait_string}\n"
        "Re-check the image and answer choices once more before finalizing.\n"
    )


@dataclass
class MethodResult:
    """Aggregated result for one question after running a method."""

    final_parsed: str
    final_raw: str
    correct: int
    total_latency: float
    total_output_tokens: int
    calls_per_question: int
    num_logged_runs: int


def _log_record(
    *,
    question_id: str,
    benchmark: str,
    model_id: str,
    method: str,
    run_id: int,
    prompt: str,
    raw_output: str,
    parsed_answer: str,
    gold_answer: str,
    latency_seconds: float,
    output_tokens: int,
    calls_per_question: int,
    image_path: str,
    output_jsonl: str | Path,
) -> None:
    """Write one JSONL log line."""
    record = {
        "question_id": question_id,
        "benchmark": benchmark,
        "model": model_id,
        "method": method,
        "run_id": run_id,
        "prompt": prompt,
        "raw_output": raw_output,
        "parsed_answer": parsed_answer,
        "gold_answer": gold_answer,
        "correct": is_correct(parsed_answer, gold_answer),
        "latency_seconds": latency_seconds,
        "output_tokens": output_tokens,
        "calls_per_question": calls_per_question,
        "image_path": image_path,
        "timestamp": utc_timestamp(),
    }
    append_jsonl(record, output_jsonl)


def _majority_vote(answers: list[str]) -> str:
    """Return the most common non-empty answer; break ties by first occurrence."""
    valid = [a for a in answers if a]
    if not valid:
        return ""
    counts = Counter(valid)
    max_count = max(counts.values())
    for ans in answers:
        if ans and counts[ans] == max_count:
            return ans
    return ""


def _tta_majority_vote(
    answers: list[str],
    variant_names: list[str],
    original_answer: str,
) -> str:
    """
    Majority vote across TTA variants.

    On a tie, prefer the answer from the original-image variant.
    If all votes are blank, fall back to the original-image answer.
    """
    valid = [a for a in answers if a]
    if not valid:
        return original_answer

    counts = Counter(valid)
    max_count = max(counts.values())
    tied = [ans for ans, count in counts.items() if count == max_count]

    if len(tied) == 1:
        return tied[0]

    # Tie-break: use the original variant's parsed answer when it is among the tied set.
    if original_answer and original_answer in tied:
        return original_answer

    # Otherwise pick the first tied answer in variant order.
    for name in variant_names:
        idx = variant_names.index(name)
        ans = answers[idx]
        if ans in tied:
            return ans
    return tied[0]


def _load_question_image(image_path: Path) -> Image.Image:
    """Load a PIL RGB image; fall back to a blank placeholder if loading fails."""
    try:
        return Image.open(image_path).convert("RGB")
    except Exception:
        return Image.new("RGB", (224, 224), color=(128, 128, 128))


def run_normal(
    row: Any,
    bundle: ModelBundle,
    prompts_dir: str | Path,
    image_path: Path,
    benchmark: str,
    output_jsonl: str | Path,
) -> MethodResult:
    """One direct-answer model call per question."""
    template = load_prompt_template(prompts_dir, "normal")
    prompt = format_prompt(template, row.question, row.choices)
    calls = 1

    raw, latency, tokens = generate(bundle, prompt, image_path)
    parsed = parse_answer(raw)

    _log_record(
        question_id=str(row.id),
        benchmark=benchmark,
        model_id=bundle.model_id,
        method="normal",
        run_id=0,
        prompt=prompt,
        raw_output=raw,
        parsed_answer=parsed,
        gold_answer=row.gold_answer,
        latency_seconds=latency,
        output_tokens=tokens,
        calls_per_question=calls,
        image_path=str(row.image_path),
        output_jsonl=output_jsonl,
    )

    return MethodResult(
        final_parsed=parsed,
        final_raw=raw,
        correct=is_correct(parsed, row.gold_answer),
        total_latency=latency,
        total_output_tokens=tokens,
        calls_per_question=calls,
        num_logged_runs=1,
    )


def run_reasoning(
    row: Any,
    bundle: ModelBundle,
    prompts_dir: str | Path,
    image_path: Path,
    benchmark: str,
    output_jsonl: str | Path,
) -> MethodResult:
    """One chain-of-thought-style reasoning call per question."""
    template = load_prompt_template(prompts_dir, "reasoning")
    prompt = format_prompt(template, row.question, row.choices)
    calls = 1

    raw, latency, tokens = generate(bundle, prompt, image_path)
    parsed = parse_answer(raw)

    _log_record(
        question_id=str(row.id),
        benchmark=benchmark,
        model_id=bundle.model_id,
        method="reasoning",
        run_id=0,
        prompt=prompt,
        raw_output=raw,
        parsed_answer=parsed,
        gold_answer=row.gold_answer,
        latency_seconds=latency,
        output_tokens=tokens,
        calls_per_question=calls,
        image_path=str(row.image_path),
        output_jsonl=output_jsonl,
    )

    return MethodResult(
        final_parsed=parsed,
        final_raw=raw,
        correct=is_correct(parsed, row.gold_answer),
        total_latency=latency,
        total_output_tokens=tokens,
        calls_per_question=calls,
        num_logged_runs=1,
    )


def run_self_consistency(
    row: Any,
    bundle: ModelBundle,
    prompts_dir: str | Path,
    image_path: Path,
    benchmark: str,
    output_jsonl: str | Path,
    n: int = 3,
) -> MethodResult:
    """
    Run the reasoning prompt N times and majority-vote the parsed answers.

    Default N=3 for pilot; set n=5 for larger experiments.
    """
    template = load_prompt_template(prompts_dir, "reasoning")
    prompt = format_prompt(template, row.question, row.choices)
    calls = n

    parsed_list: list[str] = []
    raw_list: list[str] = []
    total_latency = 0.0
    total_tokens = 0

    for run_id in range(n):
        raw, latency, tokens = generate(bundle, prompt, image_path)
        parsed = parse_answer(raw)
        parsed_list.append(parsed)
        raw_list.append(raw)
        total_latency += latency
        total_tokens += tokens

        _log_record(
            question_id=str(row.id),
            benchmark=benchmark,
            model_id=bundle.model_id,
            method="self_consistency",
            run_id=run_id,
            prompt=prompt,
            raw_output=raw,
            parsed_answer=parsed,
            gold_answer=row.gold_answer,
            latency_seconds=latency,
            output_tokens=tokens,
            calls_per_question=calls,
            image_path=str(row.image_path),
            output_jsonl=output_jsonl,
        )

    final_parsed = _majority_vote(parsed_list)
    final_raw = f"[majority vote over {n} runs] " + " | ".join(raw_list)

    # Log a summary line for the voted final answer (run_id = n)
    _log_record(
        question_id=str(row.id),
        benchmark=benchmark,
        model_id=bundle.model_id,
        method="self_consistency",
        run_id=n,
        prompt=prompt,
        raw_output=final_raw,
        parsed_answer=final_parsed,
        gold_answer=row.gold_answer,
        latency_seconds=total_latency,
        output_tokens=total_tokens,
        calls_per_question=calls,
        image_path=str(row.image_path),
        output_jsonl=output_jsonl,
    )

    return MethodResult(
        final_parsed=final_parsed,
        final_raw=final_raw,
        correct=is_correct(final_parsed, row.gold_answer),
        total_latency=total_latency,
        total_output_tokens=total_tokens,
        calls_per_question=calls,
        num_logged_runs=n + 1,
    )


def run_self_refine(
    row: Any,
    bundle: ModelBundle,
    prompts_dir: str | Path,
    image_path: Path,
    benchmark: str,
    output_jsonl: str | Path,
) -> MethodResult:
    """
    Two-call self-refine: initial answer, then review and finalize.

    calls_per_question = 2
    """
    answer_template = load_prompt_template(prompts_dir, "self_refine_answer")
    review_template = load_prompt_template(prompts_dir, "self_refine_review")
    calls = 2

    # First call: initial answer
    prompt1 = format_prompt(answer_template, row.question, row.choices)
    raw1, lat1, tok1 = generate(bundle, prompt1, image_path)
    parsed1 = parse_answer(raw1)

    _log_record(
        question_id=str(row.id),
        benchmark=benchmark,
        model_id=bundle.model_id,
        method="self_refine",
        run_id=0,
        prompt=prompt1,
        raw_output=raw1,
        parsed_answer=parsed1,
        gold_answer=row.gold_answer,
        latency_seconds=lat1,
        output_tokens=tok1,
        calls_per_question=calls,
        image_path=str(row.image_path),
        output_jsonl=output_jsonl,
    )

    # Second call: review previous answer
    prev_display = parsed1 if parsed1 else raw1[:200]
    prompt2 = format_prompt(
        review_template,
        row.question,
        row.choices,
        previous_answer=prev_display,
    )
    raw2, lat2, tok2 = generate(bundle, prompt2, image_path)
    parsed2 = parse_answer(raw2)

    _log_record(
        question_id=str(row.id),
        benchmark=benchmark,
        model_id=bundle.model_id,
        method="self_refine",
        run_id=1,
        prompt=prompt2,
        raw_output=raw2,
        parsed_answer=parsed2,
        gold_answer=row.gold_answer,
        latency_seconds=lat2,
        output_tokens=tok2,
        calls_per_question=calls,
        image_path=str(row.image_path),
        output_jsonl=output_jsonl,
    )

    return MethodResult(
        final_parsed=parsed2,
        final_raw=raw2,
        correct=is_correct(parsed2, row.gold_answer),
        total_latency=lat1 + lat2,
        total_output_tokens=tok1 + tok2,
        calls_per_question=calls,
        num_logged_runs=2,
    )


def run_verify_prompt(
    row: Any,
    bundle: ModelBundle,
    prompts_dir: str | Path,
    image_path: Path,
    benchmark: str,
    output_jsonl: str | Path,
) -> MethodResult:
    """One call with a verify-before-finalize prompt (prompt-only method)."""
    template = load_prompt_template(prompts_dir, "verify_prompt")
    prompt = format_prompt(template, row.question, row.choices)
    calls = 1

    raw, latency, tokens = generate(bundle, prompt, image_path)
    parsed = parse_answer(raw)

    _log_record(
        question_id=str(row.id),
        benchmark=benchmark,
        model_id=bundle.model_id,
        method="verify_prompt",
        run_id=0,
        prompt=prompt,
        raw_output=raw,
        parsed_answer=parsed,
        gold_answer=row.gold_answer,
        latency_seconds=latency,
        output_tokens=tokens,
        calls_per_question=calls,
        image_path=str(row.image_path),
        output_jsonl=output_jsonl,
    )

    return MethodResult(
        final_parsed=parsed,
        final_raw=raw,
        correct=is_correct(parsed, row.gold_answer),
        total_latency=latency,
        total_output_tokens=tokens,
        calls_per_question=calls,
        num_logged_runs=1,
    )


def run_budget_forcing_wait(
    row: Any,
    bundle: ModelBundle,
    prompts_dir: str | Path,
    image_path: Path,
    benchmark: str,
    output_jsonl: str | Path,
    budget_forcing: BudgetForcingConfig | None = None,
) -> MethodResult:
    """
    Adapted s1 budget forcing for VLMs: suppress early 'Final answer:' and append Wait.

    Uses chunked generation with a configurable wait_count before allowing the final answer.
    """
    cfg = budget_forcing or BudgetForcingConfig()
    template = load_prompt_template(prompts_dir, "budget_forcing_wait")
    prompt = format_prompt(template, row.question, row.choices)

    buffer = ""
    total_latency = 0.0
    total_tokens = 0
    num_calls = 0
    num_waits_inserted = 0
    tokens_generated = 0

    while tokens_generated < cfg.max_total_new_tokens:
        chunk_limit = min(
            cfg.chunk_new_tokens,
            cfg.max_total_new_tokens - tokens_generated,
        )
        if chunk_limit <= 0:
            break

        new_text, latency, tokens = generate_chunk(
            bundle,
            prompt,
            image_path,
            assistant_prefix=buffer,
            max_new_tokens=chunk_limit,
            temperature=cfg.temperature,
        )
        num_calls += 1
        total_latency += latency
        total_tokens += tokens
        tokens_generated += tokens
        buffer += new_text

        stop_idx = buffer.find(cfg.stop_phrase)
        if stop_idx < 0:
            continue

        if cfg.wait_count == 0:
            break

        if num_waits_inserted < cfg.wait_count:
            buffer = buffer[:stop_idx]
            buffer += _budget_forcing_wait_suffix(cfg.wait_string)
            num_waits_inserted += 1
            continue

        buffer = buffer[:stop_idx]
        break

    if cfg.wait_count > 0:
        stop_idx = buffer.find(cfg.stop_phrase)
        if stop_idx >= 0:
            buffer = buffer[:stop_idx]
        buffer += "\nNow give the final answer.\nFinal answer:"

        new_text, latency, tokens = generate_chunk(
            bundle,
            prompt,
            image_path,
            assistant_prefix=buffer,
            max_new_tokens=cfg.final_new_tokens,
            temperature=cfg.temperature,
        )
        num_calls += 1
        total_latency += latency
        total_tokens += tokens
        buffer += new_text

    parsed = parse_answer(buffer)

    record = {
        "question_id": str(row.id),
        "benchmark": benchmark,
        "model": bundle.model_id,
        "method": "budget_forcing_wait",
        "run_id": 0,
        "prompt": prompt,
        "raw_output": buffer,
        "raw_output_before_parse": buffer,
        "parsed_answer": parsed,
        "gold_answer": row.gold_answer,
        "correct": is_correct(parsed, row.gold_answer),
        "latency_seconds": total_latency,
        "latency_seconds_total_question": total_latency,
        "output_tokens": total_tokens,
        "output_tokens_total": total_tokens,
        "calls_per_question": num_calls,
        "model_calls_total_question": num_calls,
        "wait_count": cfg.wait_count,
        "chunk_new_tokens": cfg.chunk_new_tokens,
        "final_new_tokens": cfg.final_new_tokens,
        "max_total_new_tokens": cfg.max_total_new_tokens,
        "num_waits_inserted": num_waits_inserted,
        "image_path": str(row.image_path),
        "timestamp": utc_timestamp(),
    }
    append_jsonl(record, output_jsonl)

    return MethodResult(
        final_parsed=parsed,
        final_raw=buffer,
        correct=is_correct(parsed, row.gold_answer),
        total_latency=total_latency,
        total_output_tokens=total_tokens,
        calls_per_question=num_calls,
        num_logged_runs=1,
    )


def run_tta_image_aug_vote(
    row: Any,
    bundle: ModelBundle,
    prompts_dir: str | Path,
    image_path: Path,
    benchmark: str,
    output_jsonl: str | Path,
    tta_config: TtaImageAugVoteConfig | None = None,
) -> MethodResult:
    """
    Test-time augmentation: run the VLM on multiple image views and majority-vote.

    Logs one row per variant plus one aggregate row (aggregate is not a model call).
    """
    cfg = tta_config or TtaImageAugVoteConfig(variants=["original"])
    variant_names = select_variants(cfg.variants, cfg.max_variants)
    calls = len(variant_names)

    template = load_prompt_template(prompts_dir, cfg.prompt_type)
    prompt = format_prompt(template, row.question, row.choices)

    base_image = _load_question_image(image_path)
    parsed_list: list[str] = []
    raw_list: list[str] = []
    total_latency = 0.0
    total_tokens = 0
    original_answer = ""

    for run_id, variant_name in enumerate(variant_names):
        variant_image = apply_transform(variant_name, base_image)
        raw, latency, tokens = generate(
            bundle,
            prompt,
            image_path,
            image=variant_image,
            temperature=cfg.temperature,
        )
        parsed = parse_answer(raw)
        parsed_list.append(parsed)
        raw_list.append(raw)
        total_latency += latency
        total_tokens += tokens

        if variant_name == "original":
            original_answer = parsed

        append_jsonl(
            {
                "question_id": str(row.id),
                "benchmark": benchmark,
                "model": bundle.model_id,
                "method": "tta_image_aug_vote",
                "run_id": run_id,
                "variant_name": variant_name,
                "is_aggregate_row": False,
                "prompt": prompt,
                "raw_output": raw,
                "parsed_answer": parsed,
                "final_answer": parsed,
                "gold_answer": row.gold_answer,
                "correct": is_correct(parsed, row.gold_answer),
                "latency_seconds": latency,
                "latency_seconds_call": latency,
                "latency_seconds_total_question": total_latency,
                "output_tokens": tokens,
                "output_tokens_call": tokens,
                "output_tokens_total_question": total_tokens,
                "calls_per_question": calls,
                "total_model_calls": calls,
                "image_path": str(row.image_path),
                "timestamp": utc_timestamp(),
            },
            output_jsonl,
        )

    if cfg.aggregation == "majority_vote":
        final_parsed = _tta_majority_vote(parsed_list, variant_names, original_answer)
    else:
        final_parsed = _majority_vote(parsed_list) or original_answer

    final_correct = is_correct(final_parsed, row.gold_answer)
    final_raw = f"[majority vote over {calls} variants] " + " | ".join(raw_list)

    append_jsonl(
        {
            "question_id": str(row.id),
            "benchmark": benchmark,
            "model": bundle.model_id,
            "method": "tta_image_aug_vote",
            "run_id": calls,
            "variant_name": "aggregate",
            "is_aggregate_row": True,
            "prompt": prompt,
            "raw_output": final_raw,
            "parsed_answer": final_parsed,
            "final_answer": final_parsed,
            "gold_answer": row.gold_answer,
            "correct": final_correct,
            "latency_seconds": total_latency,
            "latency_seconds_call": 0.0,
            "latency_seconds_total_question": total_latency,
            "output_tokens": total_tokens,
            "output_tokens_call": 0,
            "output_tokens_total_question": total_tokens,
            "calls_per_question": calls,
            "total_model_calls": calls,
            "image_path": str(row.image_path),
            "timestamp": utc_timestamp(),
        },
        output_jsonl,
    )

    return MethodResult(
        final_parsed=final_parsed,
        final_raw=final_raw,
        correct=final_correct,
        total_latency=total_latency,
        total_output_tokens=total_tokens,
        calls_per_question=calls,
        num_logged_runs=calls + 1,
    )


def run_question_guided_zoom(
    row: Any,
    bundle: ModelBundle,
    prompts_dir: str | Path,
    image_path: Path,
    benchmark: str,
    output_jsonl: str | Path,
    zoom_config: QuestionGuidedZoomConfig | None = None,
) -> MethodResult:
    """
    Question-guided zoom: select a region, answer on full + zoomed crop, arbitrate if needed.

    Call count: 3 by default, 4 when arbitration runs.
    """
    cfg = zoom_config or QuestionGuidedZoomConfig()
    base_image = _load_question_image(image_path)

    region_template = load_prompt_template(prompts_dir, "region_select")
    region_prompt = format_prompt(region_template, row.question, row.choices)

    region_raw, lat1, tok1 = generate(
        bundle,
        region_prompt,
        image_path,
        image=base_image,
        temperature=cfg.region_selection_temperature,
    )
    selected_region = parse_region(region_raw)
    if not selected_region:
        selected_region = cfg.fallback_region

    zoom_image = apply_region(selected_region, base_image)

    normal_template = load_prompt_template(prompts_dir, "normal")
    full_prompt = format_prompt(normal_template, row.question, row.choices)
    full_raw, lat2, tok2 = generate(
        bundle,
        full_prompt,
        image_path,
        image=base_image,
        temperature=cfg.answer_temperature,
    )
    full_answer = parse_answer(full_raw)

    zoom_template = load_prompt_template(prompts_dir, "zoom_answer")
    zoom_prompt = format_prompt(zoom_template, row.question, row.choices)
    zoom_raw, lat3, tok3 = generate(
        bundle,
        zoom_prompt,
        image_path,
        image=zoom_image,
        temperature=cfg.answer_temperature,
    )
    zoom_answer = parse_answer(zoom_raw)

    agreed = bool(full_answer and zoom_answer and full_answer == zoom_answer)
    arbitration_raw = ""
    arbitration_answer = ""
    num_calls = 3
    total_latency = lat1 + lat2 + lat3
    total_tokens = tok1 + tok2 + tok3

    if agreed:
        final_answer = full_answer
    elif cfg.use_arbitration_if_disagree:
        arbitrate_template = load_prompt_template(prompts_dir, "arbitrate_zoom")
        arbitrate_prompt = format_prompt(
            arbitrate_template,
            row.question,
            row.choices,
            full_answer=full_answer or "(blank)",
            zoom_answer=zoom_answer or "(blank)",
            selected_region=selected_region,
        )
        arbitration_raw, lat4, tok4 = generate(
            bundle,
            arbitrate_prompt,
            image_path,
            image=base_image,
            temperature=cfg.answer_temperature,
        )
        arbitration_answer = parse_answer(arbitration_raw)
        final_answer = arbitration_answer
        num_calls = 4
        total_latency = lat1 + lat2 + lat3 + lat4
        total_tokens = tok1 + tok2 + tok3 + tok4
    else:
        # Prefer zoom answer when they disagree without arbitration.
        final_answer = zoom_answer or full_answer

    final_correct = is_correct(final_answer, row.gold_answer)

    append_jsonl(
        {
            "question_id": str(row.id),
            "benchmark": benchmark,
            "model": bundle.model_id,
            "method": "question_guided_zoom",
            "run_id": 0,
            "selected_region": selected_region,
            "region_selection_raw_output": region_raw,
            "full_image_raw_output": full_raw,
            "full_image_answer": full_answer,
            "zoom_raw_output": zoom_raw,
            "zoom_answer": zoom_answer,
            "arbitration_raw_output": arbitration_raw,
            "arbitration_answer": arbitration_answer,
            "final_answer": final_answer,
            "whether_full_and_zoom_agreed": agreed,
            "gold_answer": row.gold_answer,
            "correct": final_correct,
            "latency_seconds": total_latency,
            "latency_seconds_total_question": total_latency,
            "output_tokens": total_tokens,
            "output_tokens_total_question": total_tokens,
            "calls_per_question": num_calls,
            "total_model_calls": num_calls,
            "image_path": str(row.image_path),
            "timestamp": utc_timestamp(),
        },
        output_jsonl,
    )

    return MethodResult(
        final_parsed=final_answer,
        final_raw=full_raw,
        correct=final_correct,
        total_latency=total_latency,
        total_output_tokens=total_tokens,
        calls_per_question=num_calls,
        num_logged_runs=1,
    )


def run_visual_evidence_verify(
    row: Any,
    bundle: ModelBundle,
    prompts_dir: str | Path,
    image_path: Path,
    benchmark: str,
    output_jsonl: str | Path,
    verify_config: VisualEvidenceVerifyConfig | None = None,
) -> MethodResult:
    """
    Visual evidence verify: draft answer, generate visual clue, verify against image.

    Always uses 3 model calls per question.
    """
    cfg = verify_config or VisualEvidenceVerifyConfig()
    base_image = _load_question_image(image_path)
    calls = 3

    draft_template = load_prompt_template(prompts_dir, "normal")
    draft_prompt = format_prompt(draft_template, row.question, row.choices)
    draft_raw, lat1, tok1 = generate(
        bundle,
        draft_prompt,
        image_path,
        image=base_image,
        temperature=cfg.draft_temperature,
    )
    draft_answer = parse_answer(draft_raw)

    clue_template = load_prompt_template(prompts_dir, "visual_clue")
    clue_prompt = format_prompt(
        clue_template,
        row.question,
        row.choices,
        draft_answer=draft_answer or "(blank)",
    )
    clue_raw, lat2, tok2 = generate(
        bundle,
        clue_prompt,
        image_path,
        image=base_image,
        temperature=cfg.clue_temperature,
    )
    visual_clue = clue_raw.strip()

    verify_template = load_prompt_template(prompts_dir, "visual_evidence_verify")
    verify_prompt = format_prompt(
        verify_template,
        row.question,
        row.choices,
        draft_answer=draft_answer or "(blank)",
        visual_clue=visual_clue,
    )
    verify_raw, lat3, tok3 = generate(
        bundle,
        verify_prompt,
        image_path,
        image=base_image,
        temperature=cfg.verify_temperature,
    )
    final_answer = parse_answer(verify_raw)

    if not cfg.allow_answer_change and draft_answer:
        final_answer = draft_answer

    whether_changed = bool(draft_answer and final_answer and draft_answer != final_answer)
    total_latency = lat1 + lat2 + lat3
    total_tokens = tok1 + tok2 + tok3
    final_correct = is_correct(final_answer, row.gold_answer)

    append_jsonl(
        {
            "question_id": str(row.id),
            "benchmark": benchmark,
            "model": bundle.model_id,
            "method": "visual_evidence_verify",
            "run_id": 0,
            "draft_raw_output": draft_raw,
            "draft_answer": draft_answer,
            "visual_clue": visual_clue,
            "verification_raw_output": verify_raw,
            "final_answer": final_answer,
            "whether_final_changed": whether_changed,
            "gold_answer": row.gold_answer,
            "correct": final_correct,
            "latency_seconds": total_latency,
            "latency_seconds_total_question": total_latency,
            "output_tokens": total_tokens,
            "output_tokens_total_question": total_tokens,
            "calls_per_question": calls,
            "total_model_calls": calls,
            "image_path": str(row.image_path),
            "timestamp": utc_timestamp(),
        },
        output_jsonl,
    )

    return MethodResult(
        final_parsed=final_answer,
        final_raw=verify_raw,
        correct=final_correct,
        total_latency=total_latency,
        total_output_tokens=total_tokens,
        calls_per_question=calls,
        num_logged_runs=1,
    )


METHOD_REGISTRY = {
    "normal": run_normal,
    "reasoning": run_reasoning,
    "self_consistency": run_self_consistency,
    "self_refine": run_self_refine,
    "verify_prompt": run_verify_prompt,
    "budget_forcing_wait": run_budget_forcing_wait,
    "tta_image_aug_vote": run_tta_image_aug_vote,
    "question_guided_zoom": run_question_guided_zoom,
    "visual_evidence_verify": run_visual_evidence_verify,
}


def run_method(
    method: str,
    row: Any,
    bundle: ModelBundle,
    prompts_dir: str | Path,
    image_path: Path,
    benchmark: str,
    output_jsonl: str | Path,
    self_consistency_n: int = 3,
    budget_forcing: BudgetForcingConfig | None = None,
    tta_image_aug_vote: TtaImageAugVoteConfig | None = None,
    question_guided_zoom: QuestionGuidedZoomConfig | None = None,
    visual_evidence_verify: VisualEvidenceVerifyConfig | None = None,
) -> MethodResult:
    """Dispatch to the requested test-time reasoning method."""
    if method not in METHOD_REGISTRY:
        raise ValueError(
            f"Unknown method: {method}. Choose from {list(METHOD_REGISTRY)}"
        )

    if method == "self_consistency":
        return run_self_consistency(
            row, bundle, prompts_dir, image_path, benchmark, output_jsonl, n=self_consistency_n
        )

    if method == "budget_forcing_wait":
        return run_budget_forcing_wait(
            row,
            bundle,
            prompts_dir,
            image_path,
            benchmark,
            output_jsonl,
            budget_forcing=budget_forcing,
        )

    if method == "tta_image_aug_vote":
        return run_tta_image_aug_vote(
            row,
            bundle,
            prompts_dir,
            image_path,
            benchmark,
            output_jsonl,
            tta_config=tta_image_aug_vote,
        )

    if method == "question_guided_zoom":
        return run_question_guided_zoom(
            row,
            bundle,
            prompts_dir,
            image_path,
            benchmark,
            output_jsonl,
            zoom_config=question_guided_zoom,
        )

    if method == "visual_evidence_verify":
        return run_visual_evidence_verify(
            row,
            bundle,
            prompts_dir,
            image_path,
            benchmark,
            output_jsonl,
            verify_config=visual_evidence_verify,
        )

    fn = METHOD_REGISTRY[method]
    return fn(row, bundle, prompts_dir, image_path, benchmark, output_jsonl)
