# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "httpx>=0.27,<1.0",
# ]
# ///
"""High-reliability SRT subtitle translator using local LLMs (Ollama / llama.cpp)."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import sys
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

__version__ = "0.2.0"

log = logging.getLogger("subtitle_translate")

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class SubtitleItem:
    idx: int
    original_idx: int | None
    start_raw: str
    end_raw: str
    text: str
    is_markup: bool = False


@dataclass
class ChunkTask:
    chunk_id: int
    item_ids: list[int]
    payload: list[dict[str, str]]
    estimated_tokens: int


@dataclass
class ChunkResult:
    chunk_id: int
    translations: dict[int, str]
    attempts_used: int
    status: str  # ok | failed | partial


@dataclass
class GuidanceConfig:
    style_preset: str
    style_notes: str
    topic_mode: str
    topic_notes: str
    topic_sample_size: int
    topic_auto_summary: str | None


# ---------------------------------------------------------------------------
# SRT parsing — lenient input
# ---------------------------------------------------------------------------

_TS_PATTERN = re.compile(r"(\d{1,2}:\d{2}:\d{2})[,.](\d{3})\s*-->\s*(\d{1,2}:\d{2}:\d{2})[,.](\d{3})")

_MARKUP_WORDS = "music|applause|laughter|sound effect|cheering|singing|sobbing|gasps?|sighs?|grunts?|screams?|cries?"
_MARKUP_PATTERN = re.compile(
    rf"^[\s♪♫\[\(]*({_MARKUP_WORDS})[\]\)]*[\s♪♫]*$",
    re.IGNORECASE,
)
_PURE_SYMBOL_PATTERN = re.compile(r"^[♪♫\s\-–—]+$")
_HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")


def _normalize_ts(hms: str, ms: str) -> str:
    parts = hms.split(":")
    h, m, s = int(parts[0]), int(parts[1]), int(parts[2])
    return f"{h:02d}:{m:02d}:{s:02d},{ms}"


def _ts_to_ms(raw: str) -> int:
    h, m, rest = raw.split(":")
    s, ms = rest.split(",")
    return int(h) * 3600000 + int(m) * 60000 + int(s) * 1000 + int(ms)


def _detect_markup(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    if _PURE_SYMBOL_PATTERN.match(stripped):
        return True
    if _MARKUP_PATTERN.match(stripped):
        return True
    plain = _HTML_TAG.sub("", stripped).strip()
    if not plain or _PURE_SYMBOL_PATTERN.match(plain):
        return True
    return False


def parse_srt(path: str) -> list[SubtitleItem]:
    raw = Path(path).read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    text = raw.decode("utf-8", errors="replace")
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    items: list[SubtitleItem] = []
    blocks = re.split(r"\n\n+", text.strip())
    for block in blocks:
        lines = block.strip().split("\n")
        if len(lines) < 2:
            continue
        idx_line = lines[0].strip()
        if not idx_line.isdigit():
            continue
        original_idx = int(idx_line)
        ts_match = _TS_PATTERN.match(lines[1].strip())
        if not ts_match:
            continue
        start_raw = _normalize_ts(ts_match.group(1), ts_match.group(2))
        end_raw = _normalize_ts(ts_match.group(3), ts_match.group(4))
        subtitle_text = "\n".join(lines[2:]) if len(lines) > 2 else ""
        items.append(
            SubtitleItem(
                idx=0,
                original_idx=original_idx,
                start_raw=start_raw,
                end_raw=end_raw,
                text=subtitle_text,
                is_markup=_detect_markup(subtitle_text),
            )
        )
    return items


def normalize_srt_items(items: list[SubtitleItem]) -> list[SubtitleItem]:
    for i, item in enumerate(items, 1):
        item.idx = i
    return items


def validate_srt_items(items: list[SubtitleItem]) -> None:
    if not items:
        raise ValueError("SRT file contains no subtitle entries")
    prev_end: int | None = None
    for item in items:
        start_ms = _ts_to_ms(item.start_raw)
        end_ms = _ts_to_ms(item.end_raw)
        if end_ms <= start_ms:
            log.warning("Entry %d: end <= start (%s -> %s)", item.idx, item.start_raw, item.end_raw)
        if prev_end is not None and start_ms < prev_end:
            log.debug("Entry %d: overlaps with previous (start %s < prev end)", item.idx, item.start_raw)
        prev_end = end_ms


# ---------------------------------------------------------------------------
# Token estimation
# ---------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    total = 0.0
    for ch in text:
        if ch.isascii() and (ch.isalpha() or ch.isdigit()):
            total += 0.25
        elif unicodedata.category(ch).startswith("Lo"):
            total += 1.0
        else:
            total += 0.5
    return math.ceil(total * 1.2)


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------


def plan_chunks(
    items: list[SubtitleItem],
    chunk_token_budget: int,
    max_items_per_chunk: int,
) -> list[ChunkTask]:
    translatable = [it for it in items if not it.is_markup]
    if not translatable:
        return []

    chunks: list[ChunkTask] = []
    chunk_id = 0
    current_ids: list[int] = []
    current_payload: list[dict[str, str]] = []
    current_tokens = 0

    for item in translatable:
        entry_json = json.dumps({"id": str(item.idx), "text": item.text}, ensure_ascii=False)
        entry_tokens = estimate_tokens(entry_json)

        if current_ids and (
            current_tokens + entry_tokens > chunk_token_budget or len(current_ids) >= max_items_per_chunk
        ):
            chunks.append(
                ChunkTask(
                    chunk_id=chunk_id,
                    item_ids=list(current_ids),
                    payload=list(current_payload),
                    estimated_tokens=current_tokens,
                )
            )
            chunk_id += 1
            current_ids = []
            current_payload = []
            current_tokens = 0

        current_ids.append(item.idx)
        current_payload.append({"id": str(item.idx), "text": item.text})
        current_tokens += entry_tokens

    if current_ids:
        chunks.append(
            ChunkTask(
                chunk_id=chunk_id,
                item_ids=list(current_ids),
                payload=list(current_payload),
                estimated_tokens=current_tokens,
            )
        )
    return chunks


def split_chunk(chunk: ChunkTask, next_chunk_id: int) -> list[ChunkTask] | None:
    if len(chunk.item_ids) <= 1:
        return None
    mid = len(chunk.item_ids) // 2
    left_ids = chunk.item_ids[:mid]
    left_payload = chunk.payload[:mid]
    right_ids = chunk.item_ids[mid:]
    right_payload = chunk.payload[mid:]
    return [
        ChunkTask(
            chunk_id=next_chunk_id,
            item_ids=left_ids,
            payload=left_payload,
            estimated_tokens=sum(estimate_tokens(json.dumps(p, ensure_ascii=False)) for p in left_payload),
        ),
        ChunkTask(
            chunk_id=next_chunk_id + 1,
            item_ids=right_ids,
            payload=right_payload,
            estimated_tokens=sum(estimate_tokens(json.dumps(p, ensure_ascii=False)) for p in right_payload),
        ),
    ]


# ---------------------------------------------------------------------------
# HTML tag handling
# ---------------------------------------------------------------------------


@dataclass
class TagContext:
    original_text: str
    stripped_text: str
    prefix_tags: str
    suffix_tags: str


def strip_html_tags(text: str) -> TagContext:
    prefix_tags = ""
    suffix_tags = ""
    inner = text

    prefix_match = re.match(r"^(<[^>]+>)+", inner)
    if prefix_match:
        prefix_tags = prefix_match.group(0)
        inner = inner[len(prefix_tags) :]

    suffix_match = re.search(r"(</[^>]+>)+$", inner)
    if suffix_match:
        suffix_tags = suffix_match.group(0)
        inner = inner[: suffix_match.start()]

    return TagContext(
        original_text=text,
        stripped_text=inner,
        prefix_tags=prefix_tags,
        suffix_tags=suffix_tags,
    )


def rewrap_html_tags(translated: str, ctx: TagContext) -> str:
    return ctx.prefix_tags + translated + ctx.suffix_tags


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------

_STYLE_PRESET_INTENT: dict[str, str] = {
    "accurate": "Prioritize semantic accuracy and avoid adding meaning not present in source.",
    "literal": "Stay close to original wording and sentence structure when this remains clear.",
    "natural": "Translate in a natural, idiomatic style appropriate for subtitles.",
    "expressive": "Use moderately expressive phrasing while preserving original meaning.",
}


def _load_guidance_file(path: str) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise ValueError(f"guidance-file not found: {path}")
    try:
        raw = p.read_text(encoding="utf-8")
    except OSError as e:
        raise ValueError(f"Failed to read guidance-file: {e}") from e
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid guidance-file JSON: {e}") from e
    if not isinstance(data, dict):
        raise ValueError("guidance-file root must be a JSON object")
    allowed_keys = {"style_preset", "style_notes", "topic_mode", "topic_notes", "topic_sample_size"}
    unknown_keys = set(data.keys()) - allowed_keys
    if unknown_keys:
        raise ValueError(f"Unsupported guidance-file keys: {sorted(unknown_keys)}")
    if "style_preset" in data:
        if not isinstance(data["style_preset"], str):
            raise ValueError("style_preset in guidance-file must be a string")
        if data["style_preset"] not in _STYLE_PRESET_INTENT:
            raise ValueError(f"Invalid style_preset in guidance-file: {data['style_preset']}")
    if "topic_mode" in data:
        if not isinstance(data["topic_mode"], str):
            raise ValueError("topic_mode in guidance-file must be a string")
        if data["topic_mode"] not in {"off", "sampled", "full"}:
            raise ValueError(f"Invalid topic_mode in guidance-file: {data['topic_mode']}")
    if "style_notes" in data and not isinstance(data["style_notes"], str):
        raise ValueError("style_notes in guidance-file must be a string")
    if "topic_notes" in data and not isinstance(data["topic_notes"], str):
        raise ValueError("topic_notes in guidance-file must be a string")
    if "topic_sample_size" in data:
        try:
            sample_size = int(data["topic_sample_size"])
        except (TypeError, ValueError) as e:
            raise ValueError("topic_sample_size in guidance-file must be an integer") from e
        if sample_size < 1:
            raise ValueError("topic_sample_size in guidance-file must be >= 1")
        data["topic_sample_size"] = sample_size
    return data


def resolve_guidance_config(args: argparse.Namespace) -> GuidanceConfig:
    base: dict[str, Any] = {
        "style_preset": "accurate",
        "style_notes": "",
        "topic_mode": "off",
        "topic_notes": "",
        "topic_sample_size": 80,
    }
    if args.guidance_file:
        base.update(_load_guidance_file(args.guidance_file))
    for key in ("style_preset", "style_notes", "topic_mode", "topic_notes", "topic_sample_size"):
        if hasattr(args, key):
            base[key] = getattr(args, key)
    return GuidanceConfig(
        style_preset=str(base["style_preset"]),
        style_notes=str(base["style_notes"]),
        topic_mode=str(base["topic_mode"]),
        topic_notes=str(base["topic_notes"]),
        topic_sample_size=int(base["topic_sample_size"]),
        topic_auto_summary=None,
    )


def build_system_prompt() -> str:
    return (
        "You are a professional subtitle translator. "
        "You MUST output ONLY valid JSON — no explanations, no Markdown, no code blocks, no extra text.\n"
        "Rules:\n"
        "- Do NOT add, remove, or modify any id.\n"
        "- Do NOT output timestamps, sequence numbers, or comments.\n"
        "- Preserve the tone and sentence structure of the original.\n"
        '- Output must be a JSON object with a single key "translations" '
        'containing an array of {"id": "...", "text": "..."}.'
    )


def build_user_prompt(
    payload: list[dict[str, str]],
    source_lang: str,
    target_lang: str,
    term_memory: dict[str, str],
    guidance: GuidanceConfig | None = None,
) -> str:
    parts: list[str] = []
    parts.append(f"Translate the following subtitles from {source_lang} to {target_lang}.")
    parts.append("")

    if guidance is not None:
        preset = guidance.style_preset if guidance.style_preset in _STYLE_PRESET_INTENT else "accurate"
        parts.append("### Translation Intent")
        parts.append(f"- style_preset: {preset}")
        parts.append(f"- intent: {_STYLE_PRESET_INTENT[preset]}")
        parts.append("")
        parts.append("### User Priority Guidance")
        parts.append(f"- style_preset: {preset}")
        if guidance.topic_notes.strip():
            parts.append(f"- topic_notes: {guidance.topic_notes.strip()}")
        if guidance.style_notes.strip():
            parts.append(f"- style_notes: {guidance.style_notes.strip()}")
        parts.append("- If conflict exists, follow User Priority Guidance first.")
        parts.append("")
        if guidance.topic_auto_summary and guidance.topic_auto_summary.strip():
            parts.append("### Auto Topic Summary (Reference Only)")
            parts.append(guidance.topic_auto_summary.strip())
            parts.append("")

    # Few-shot example
    parts.append("### Example")
    parts.append('Input: [{"id":"1","text":"Hello, how are you?"},{"id":"2","text":"I am fine, thank you."}]')
    zh_example = 'Output: {"translations":[{"id":"1","text":"你好，你怎么样？"},{"id":"2","text":"我很好，谢谢你。"}]}'
    generic_example = (
        'Output: {"translations":[{"id":"1","text":"...translated..."},{"id":"2","text":"...translated..."}]}'
    )
    parts.append(zh_example if target_lang.startswith("zh") else generic_example)
    parts.append("")

    if term_memory:
        parts.append("### Terminology (MUST use these translations)")
        for src, tgt in term_memory.items():
            parts.append(f"- {src} -> {tgt}")
        parts.append("")

    parts.append("### Input")
    parts.append(json.dumps(payload, ensure_ascii=False))
    parts.append("")
    parts.append("### Output")

    return "\n".join(parts)


def truncate_guidance_for_budget(guidance: GuidanceConfig, num_ctx: int) -> GuidanceConfig:
    budget = max(200, int(num_ctx * 0.1))
    topic_notes = guidance.topic_notes
    style_notes = guidance.style_notes
    auto_summary = guidance.topic_auto_summary or ""

    def _usage() -> int:
        return estimate_tokens("\n".join([topic_notes, style_notes, auto_summary]))

    while _usage() > budget and auto_summary:
        auto_summary = auto_summary[:-80]
    while _usage() > budget and style_notes:
        style_notes = style_notes[:-80]
    while _usage() > budget and topic_notes:
        topic_notes = topic_notes[:-80]

    return GuidanceConfig(
        style_preset=guidance.style_preset,
        style_notes=style_notes.strip(),
        topic_mode=guidance.topic_mode,
        topic_notes=topic_notes.strip(),
        topic_sample_size=guidance.topic_sample_size,
        topic_auto_summary=auto_summary.strip() or None,
    )


def build_repair_prompt(raw_output: str, expected_ids: list[str]) -> str:
    return (
        "The previous output was malformed or incomplete. "
        "Fix it so that it is valid JSON with the exact structure: "
        '{"translations":[{"id":"...","text":"..."},...]}\n'
        f"Expected IDs (in order): {json.dumps(expected_ids)}\n"
        "Do NOT re-translate. Only fix the format and fill missing entries.\n"
        f"Previous output:\n{raw_output[:4000]}"
    )


def build_topic_summary_prompt(
    payload: list[dict[str, str]],
    source_lang: str,
    target_lang: str,
) -> str:
    return (
        f"Summarize the likely topic/domain context from {source_lang} subtitles for {target_lang} translation.\n"
        'Output strict JSON object: {"topic_summary":"concise summary"}\n'
        f"Input:\n{json.dumps(payload, ensure_ascii=False)}"
    )


def generate_topic_summary(
    guidance: GuidanceConfig,
    items: list[SubtitleItem],
    source_lang: str,
    target_lang: str,
    call_fn: Any | None = None,
) -> str | None:
    if guidance.topic_mode == "off":
        return None
    if call_fn is None:
        return None

    translatable = [item for item in items if not item.is_markup]
    if not translatable:
        return None

    if guidance.topic_mode == "sampled":
        sample_size = max(1, guidance.topic_sample_size)
        payload = [{"id": str(item.idx), "text": item.text} for item in translatable[:sample_size]]
        log.info(
            "[stage topic_summary] mode=sampled sample_size=%d total_candidates=%d progress 1/1",
            sample_size,
            len(translatable),
        )
        result = call_fn(payload, source_lang, target_lang)
        if result is None:
            return None
        normalized = str(result).strip()
        return normalized or None

    if guidance.topic_mode == "full":
        batch_size = max(1, guidance.topic_sample_size)
        summaries: list[str] = []
        total_batches = math.ceil(len(translatable) / batch_size)
        for batch_index, start in enumerate(range(0, len(translatable), batch_size), 1):
            payload = [{"id": str(item.idx), "text": item.text} for item in translatable[start : start + batch_size]]
            log.info(
                "[stage topic_summary] progress %d/%d (%d%%) items=%d mode=full",
                batch_index,
                total_batches,
                int(batch_index / total_batches * 100),
                len(payload),
            )
            try:
                piece = call_fn(payload, source_lang, target_lang)
            except Exception as e:
                log.warning("topic summary batch failed: %s", e)
                continue
            if piece and str(piece).strip():
                summaries.append(str(piece).strip())
        return " ".join(summaries) if summaries else None

    return None


def safe_generate_topic_summary(
    guidance: GuidanceConfig,
    items: list[SubtitleItem],
    source_lang: str,
    target_lang: str,
    call_fn: Any | None = None,
) -> str | None:
    try:
        return generate_topic_summary(guidance, items, source_lang, target_lang, call_fn=call_fn)
    except Exception as e:
        log.warning("topic summary generation failed: %s", e)
        return None


def call_topic_summary_model(
    args: argparse.Namespace,
    base_url: str,
    payload: list[dict[str, str]],
    source_lang: str,
    target_lang: str,
) -> str:
    sys_prompt = (
        "You are a subtitle domain analyst. "
        "Infer the likely topic/domain and context that helps disambiguate translation choices. "
        'Return ONLY valid JSON object: {"topic_summary":"..."}'
    )
    user_prompt = build_topic_summary_prompt(payload, source_lang, target_lang)
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]
    raw = _call_with_backoff(
        args.backend,
        base_url,
        args.model,
        messages,
        min(args.temperature, 0.3),
        args.seed + 997,
        args.num_ctx,
        args.timeout_sec,
        args.think_mode,
    )
    json_text = extract_json_text(raw)
    parsed = json.loads(json_text)
    if not isinstance(parsed, dict):
        raise ValueError("Topic summary response must be a JSON object")
    summary = str(parsed.get("topic_summary", "")).strip()
    return summary


# ---------------------------------------------------------------------------
# Model clients
# ---------------------------------------------------------------------------


def _http_client(timeout: int) -> httpx.Client:
    return httpx.Client(timeout=httpx.Timeout(timeout, connect=10.0))


def call_ollama(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    seed: int,
    num_ctx: int,
    timeout: int,
    think_mode: str = "backend-default",
) -> str:
    url = f"{base_url.rstrip('/')}/api/chat"
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": temperature,
            "seed": seed,
            "num_ctx": num_ctx,
        },
    }
    if think_mode in {"on", "off"}:
        body["think"] = think_mode == "on"
    with _http_client(timeout) as client:
        resp = client.post(url, json=body)
        resp.raise_for_status()
        data = resp.json()
    return data["message"]["content"]


def call_llamacpp(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    seed: int,
    max_tokens: int,
    timeout: int,
) -> str:
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "seed": seed,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }
    with _http_client(timeout) as client:
        resp = client.post(url, json=body)
        resp.raise_for_status()
        data = resp.json()
    return data["choices"][0]["message"]["content"]


def call_model(
    backend: str,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    seed: int,
    num_ctx: int,
    timeout: int,
    think_mode: str = "backend-default",
) -> str:
    if backend == "ollama":
        return call_ollama(base_url, model, messages, temperature, seed, num_ctx, timeout, think_mode=think_mode)
    else:
        return call_llamacpp(base_url, model, messages, temperature, seed, num_ctx, timeout)


def _call_with_backoff(
    backend: str,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    seed: int,
    num_ctx: int,
    timeout: int,
    think_mode: str = "backend-default",
) -> str:
    delays = [1, 2, 4]
    last_err: Exception | None = None
    for attempt, delay in enumerate(delays):
        try:
            return call_model(
                backend,
                base_url,
                model,
                messages,
                temperature,
                seed,
                num_ctx,
                timeout,
                think_mode=think_mode,
            )
        except (httpx.TimeoutException, httpx.HTTPStatusError, httpx.ConnectError) as e:
            last_err = e
            log.warning("Network error (attempt %d/3): %s — retrying in %ds", attempt + 1, e, delay)
            time.sleep(delay)
    raise last_err  # type: ignore[misc]


def validate_think_mode_support(
    backend: str,
    base_url: str,
    model: str,
    think_mode: str,
    timeout: int,
) -> None:
    if think_mode == "backend-default":
        return
    if backend != "ollama":
        raise ValueError(f"Backend '{backend}' does not support --think-mode")

    url = f"{base_url.rstrip('/')}/api/show"
    try:
        with _http_client(min(timeout, 15)) as client:
            resp = client.post(url, json={"model": model})
            resp.raise_for_status()
            data = resp.json()
    except Exception as e:
        raise ValueError(f"Failed to validate think-mode support for model '{model}': {e}") from e

    capabilities: list[str] = []
    if isinstance(data, dict):
        top = data.get("capabilities")
        details = data.get("details", {}).get("capabilities") if isinstance(data.get("details"), dict) else None
        for raw in (top, details):
            if isinstance(raw, list):
                capabilities.extend(str(v).strip().lower() for v in raw if str(v).strip())
    if capabilities and "thinking" not in set(capabilities):
        raise ValueError(f"Model '{model}' does not support --think-mode (missing 'thinking' capability)")


# ---------------------------------------------------------------------------
# JSON extraction & validation
# ---------------------------------------------------------------------------


def extract_json_text(raw_output: str) -> str:
    raw = raw_output.strip()

    fenced = re.search(r"```(?:json)?\s*\n(.*?)\n```", raw, re.DOTALL)
    if fenced:
        raw = fenced.group(1).strip()

    for start_ch, end_ch in [("{", "}"), ("[", "]")]:
        start = raw.find(start_ch)
        if start == -1:
            continue
        depth = 0
        for i in range(start, len(raw)):
            if raw[i] == start_ch:
                depth += 1
            elif raw[i] == end_ch:
                depth -= 1
            if depth == 0:
                return raw[start : i + 1]

    return raw


def parse_model_json(json_text: str, expected_ids: list[str]) -> dict[int, str]:
    data = json.loads(json_text)

    translations_list: list[dict[str, str]]
    if isinstance(data, dict) and "translations" in data:
        translations_list = data["translations"]
    elif isinstance(data, list):
        translations_list = data
    else:
        raise ValueError(f"Unexpected JSON structure: {type(data)}")

    result: dict[int, str] = {}
    for entry in translations_list:
        if not isinstance(entry, dict) or "id" not in entry or "text" not in entry:
            raise ValueError(f"Invalid entry: {entry}")
        eid = str(entry["id"])
        result[int(eid)] = str(entry["text"])
    return result


class ValidationError(Exception):
    def __init__(self, error_type: str, message: str):
        self.error_type = error_type
        super().__init__(message)


def validate_translation_map(
    trans: dict[int, str],
    expected_ids: list[int],
    source_map: dict[int, str],
) -> None:
    expected_set = set(expected_ids)
    got_set = set(trans.keys())

    missing = expected_set - got_set
    if missing:
        raise ValidationError("id_mismatch", f"Missing IDs: {sorted(missing)}")

    extra = got_set - expected_set
    if extra:
        raise ValidationError("id_mismatch", f"Extra IDs: {sorted(extra)}")

    for eid, text in trans.items():
        if not text or not text.strip():
            raise ValidationError("empty_translation", f"Empty translation for ID {eid}")

    same_count = sum(1 for eid in expected_ids if trans.get(eid, "").strip() == source_map.get(eid, "").strip())
    ratio = same_count / len(expected_ids) if expected_ids else 0
    if ratio > 0.35:
        raise ValidationError(
            "suspected_untranslated",
            f"{same_count}/{len(expected_ids)} translations identical to source ({ratio:.0%})",
        )


# ---------------------------------------------------------------------------
# Retry engine
# ---------------------------------------------------------------------------


def retry_translate_chunk(
    chunk: ChunkTask,
    args: argparse.Namespace,
    base_url: str,
    term_memory: dict[str, str],
    work_dir: Path,
    next_sub_id: list[int],
    guidance: GuidanceConfig,
) -> ChunkResult:
    expected_ids = [str(i) for i in chunk.item_ids]
    expected_int_ids = chunk.item_ids
    source_map = {int(p["id"]): p["text"] for p in chunk.payload}

    tag_contexts: dict[int, TagContext] = {}
    cleaned_payload: list[dict[str, str]] = []
    for p in chunk.payload:
        ctx = strip_html_tags(p["text"])
        tag_contexts[int(p["id"])] = ctx
        cleaned_payload.append({"id": p["id"], "text": ctx.stripped_text})

    sys_prompt = build_system_prompt()
    user_prompt = build_user_prompt(cleaned_payload, args.source_lang, args.target_lang, term_memory, guidance)
    messages_main = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]

    chunks_dir = work_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    req_path = chunks_dir / f"chunk_{chunk.chunk_id}.request.json"
    req_data = {"chunk_id": chunk.chunk_id, "payload": chunk.payload}
    req_path.write_text(json.dumps(req_data, ensure_ascii=False, indent=2), encoding="utf-8")

    last_raw = ""
    for attempt in range(1, args.max_retries + 1):
        t0 = time.monotonic()
        error_type = "unknown"
        try:
            if attempt <= 2:
                seed = args.seed if attempt == 1 else args.seed + chunk.chunk_id + 1
                raw = _call_with_backoff(
                    args.backend,
                    base_url,
                    args.model,
                    messages_main,
                    args.temperature,
                    seed,
                    args.num_ctx,
                    args.timeout_sec,
                    args.think_mode,
                )
            elif attempt == 3:
                repair_prompt = build_repair_prompt(last_raw, expected_ids)
                messages_repair = [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": repair_prompt},
                ]
                raw = _call_with_backoff(
                    args.backend,
                    base_url,
                    args.model,
                    messages_repair,
                    args.temperature,
                    args.seed,
                    args.num_ctx,
                    args.timeout_sec,
                    args.think_mode,
                )
            else:
                sub_chunks = split_chunk(chunk, next_sub_id[0])
                if sub_chunks is None:
                    # Cannot split single-item chunk further
                    latency = int((time.monotonic() - t0) * 1000)
                    _log_attempt(chunk.chunk_id, attempt, args, "fail", "schema_error", latency, chunk)
                    log.warning(
                        "[chunk %d] attempt %d/%d: cannot split single-item chunk",
                        chunk.chunk_id,
                        attempt,
                        args.max_retries,
                    )
                    continue
                next_sub_id[0] += len(sub_chunks)
                merged: dict[int, str] = {}
                total_attempts = 0
                all_ok = True
                for sc in sub_chunks:
                    sub_result = retry_translate_chunk(sc, args, base_url, term_memory, work_dir, next_sub_id, guidance)
                    total_attempts += sub_result.attempts_used
                    if sub_result.status != "ok":
                        all_ok = False
                    merged.update(sub_result.translations)
                latency = int((time.monotonic() - t0) * 1000)
                _log_attempt(chunk.chunk_id, attempt, args, "ok" if all_ok else "partial", None, latency, chunk)
                result = ChunkResult(
                    chunk_id=chunk.chunk_id,
                    translations=_restore_tags(merged, tag_contexts),
                    attempts_used=attempt,
                    status="ok" if all_ok else "partial",
                )
                _save_result(chunks_dir, chunk.chunk_id, result)
                return result

            last_raw = raw
            raw_path = chunks_dir / f"chunk_{chunk.chunk_id}.attempt_{attempt}.raw.txt"
            raw_path.write_text(raw, encoding="utf-8")

            json_text = extract_json_text(raw)
            trans = parse_model_json(json_text, expected_ids)
            validate_translation_map(trans, expected_int_ids, source_map)

            latency = int((time.monotonic() - t0) * 1000)
            _log_attempt(chunk.chunk_id, attempt, args, "ok", None, latency, chunk)

            result = ChunkResult(
                chunk_id=chunk.chunk_id,
                translations=_restore_tags(trans, tag_contexts),
                attempts_used=attempt,
                status="ok",
            )
            _save_result(chunks_dir, chunk.chunk_id, result)
            return result

        except ValidationError as e:
            error_type = e.error_type
            latency = int((time.monotonic() - t0) * 1000)
            _log_attempt(chunk.chunk_id, attempt, args, "fail", error_type, latency, chunk)
            log.warning("[chunk %d] attempt %d/%d: %s — %s", chunk.chunk_id, attempt, args.max_retries, error_type, e)
        except json.JSONDecodeError as e:
            error_type = "json_parse_error"
            latency = int((time.monotonic() - t0) * 1000)
            _log_attempt(chunk.chunk_id, attempt, args, "fail", error_type, latency, chunk)
            log.warning("[chunk %d] attempt %d/%d: %s — %s", chunk.chunk_id, attempt, args.max_retries, error_type, e)
        except (httpx.TimeoutException, httpx.ConnectError) as e:
            error_type = "timeout" if isinstance(e, httpx.TimeoutException) else "api_error"
            latency = int((time.monotonic() - t0) * 1000)
            _log_attempt(chunk.chunk_id, attempt, args, "fail", error_type, latency, chunk)
            log.warning("[chunk %d] attempt %d/%d: %s — %s", chunk.chunk_id, attempt, args.max_retries, error_type, e)
        except httpx.HTTPStatusError as e:
            error_type = "api_error"
            latency = int((time.monotonic() - t0) * 1000)
            _log_attempt(chunk.chunk_id, attempt, args, "fail", error_type, latency, chunk)
            log.warning("[chunk %d] attempt %d/%d: %s — %s", chunk.chunk_id, attempt, args.max_retries, error_type, e)
        except Exception as e:
            latency = int((time.monotonic() - t0) * 1000)
            _log_attempt(chunk.chunk_id, attempt, args, "fail", "unknown", latency, chunk)
            log.warning("[chunk %d] attempt %d/%d: unknown — %s", chunk.chunk_id, attempt, args.max_retries, e)

    if args.line_fallback:
        return _line_fallback(chunk, args, base_url, term_memory, tag_contexts, work_dir, chunks_dir, guidance)

    result = ChunkResult(chunk_id=chunk.chunk_id, translations={}, attempts_used=args.max_retries, status="failed")
    _save_result(chunks_dir, chunk.chunk_id, result)
    return result


def _restore_tags(trans: dict[int, str], tag_contexts: dict[int, TagContext]) -> dict[int, str]:
    restored: dict[int, str] = {}
    for eid, text in trans.items():
        ctx = tag_contexts.get(eid)
        if ctx and (ctx.prefix_tags or ctx.suffix_tags):
            restored[eid] = rewrap_html_tags(text, ctx)
        else:
            restored[eid] = text
    return restored


def _line_fallback(
    chunk: ChunkTask,
    args: argparse.Namespace,
    base_url: str,
    term_memory: dict[str, str],
    tag_contexts: dict[int, TagContext],
    work_dir: Path,
    chunks_dir: Path,
    guidance: GuidanceConfig,
) -> ChunkResult:
    log.info("[chunk %d] entering line-fallback mode", chunk.chunk_id)
    merged: dict[int, str] = {}
    for p in chunk.payload:
        eid = int(p["id"])
        ctx = tag_contexts.get(eid)
        single_text = ctx.stripped_text if ctx else p["text"]
        single_payload = [{"id": p["id"], "text": single_text}]
        sys_prompt = build_system_prompt()
        user_prompt = build_user_prompt(single_payload, args.source_lang, args.target_lang, term_memory, guidance)
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]
        translated = False
        for line_attempt in range(1, 3):
            try:
                raw = _call_with_backoff(
                    args.backend,
                    base_url,
                    args.model,
                    messages,
                    args.temperature,
                    args.seed + eid + line_attempt,
                    args.num_ctx,
                    args.timeout_sec,
                    args.think_mode,
                )
                json_text = extract_json_text(raw)
                trans = parse_model_json(json_text, [p["id"]])
                if eid in trans and trans[eid].strip():
                    text = trans[eid]
                    if ctx and (ctx.prefix_tags or ctx.suffix_tags):
                        text = rewrap_html_tags(text, ctx)
                    merged[eid] = text
                    translated = True
                    break
            except Exception as e:
                log.warning("[chunk %d] line-fallback id=%d attempt %d: %s", chunk.chunk_id, eid, line_attempt, e)
        if not translated:
            merged[eid] = p["text"]
            log.error("[chunk %d] line-fallback id=%d: keeping original", chunk.chunk_id, eid)

    result = ChunkResult(chunk_id=chunk.chunk_id, translations=merged, attempts_used=args.max_retries, status="ok")
    _save_result(chunks_dir, chunk.chunk_id, result)
    return result


def _log_attempt(
    chunk_id: int,
    attempt: int,
    args: argparse.Namespace,
    status: str,
    error_type: str | None,
    latency_ms: int,
    chunk: ChunkTask,
) -> None:
    log.debug(
        "chunk_log: chunk_id=%d attempt=%d backend=%s model=%s "
        "status=%s error_type=%s latency_ms=%d input_items=%d input_chars=%d",
        chunk_id,
        attempt,
        args.backend,
        args.model,
        status,
        error_type or "none",
        latency_ms,
        len(chunk.item_ids),
        sum(len(p["text"]) for p in chunk.payload),
    )


def _save_result(chunks_dir: Path, chunk_id: int, result: ChunkResult) -> None:
    path = chunks_dir / f"chunk_{chunk_id}.result.json"
    data = {
        "chunk_id": result.chunk_id,
        "translations": {str(k): v for k, v in result.translations.items()},
        "attempts_used": result.attempts_used,
        "status": result.status,
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Term memory
# ---------------------------------------------------------------------------

_PROPER_NOUN = re.compile(r"\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})*)\b")
_QUOTED = re.compile(r'[""\'](.*?)[""\']')

_STOP_WORDS = frozenset(
    {
        "The",
        "This",
        "That",
        "These",
        "Those",
        "What",
        "When",
        "Where",
        "Which",
        "Who",
        "How",
        "And",
        "But",
        "For",
        "Not",
        "You",
        "Are",
        "Was",
        "Were",
        "His",
        "Her",
        "Its",
        "Our",
        "They",
        "She",
        "Him",
        "Has",
        "Have",
        "Had",
        "Can",
        "Could",
        "Would",
        "Should",
        "May",
        "Might",
        "Will",
        "Just",
        "Now",
        "Then",
        "Here",
        "There",
        "Very",
        "Really",
        "Well",
        "Also",
        "Still",
    }
)


def _extract_terms(text: str) -> set[str]:
    terms: set[str] = set()
    for m in _PROPER_NOUN.finditer(text):
        word = m.group(1)
        if word not in _STOP_WORDS and len(word) > 2:
            terms.add(word)
    for m in _QUOTED.finditer(text):
        q = m.group(1).strip()
        if q and len(q) > 1:
            terms.add(q)
    return terms


def update_term_memory(
    source_map: dict[int, str],
    trans_map: dict[int, str],
    term_memory: dict[str, str],
) -> dict[str, str]:
    all_source = " ".join(source_map.values())
    source_terms = _extract_terms(all_source)

    count_map: dict[str, dict[str, int]] = {}
    for src_term in source_terms:
        for eid, src_text in source_map.items():
            if src_term in src_text and eid in trans_map:
                trans_text = trans_map[eid]
                if src_term not in trans_text:
                    if src_term not in count_map:
                        count_map[src_term] = {}
                    if trans_text not in count_map[src_term]:
                        count_map[src_term][trans_text] = 0
                    count_map[src_term][trans_text] += 1

    for src_term, candidates in count_map.items():
        if src_term in term_memory:
            continue
        best_candidate = max(candidates, key=candidates.get)  # type: ignore[arg-type]
        if candidates[best_candidate] >= 2:
            term_memory[src_term] = best_candidate

    return term_memory


# ---------------------------------------------------------------------------
# SRT assembly
# ---------------------------------------------------------------------------


def assemble_srt(
    items: list[SubtitleItem],
    trans_map: dict[int, str],
    bilingual: bool = False,
) -> str:
    lines: list[str] = []
    for item in items:
        lines.append(str(item.idx))
        lines.append(f"{item.start_raw} --> {item.end_raw}")
        translated = trans_map.get(item.idx)
        if translated is not None:
            if bilingual:
                lines.append(item.text)
                lines.append(translated)
            else:
                lines.append(translated)
        else:
            lines.append(item.text)
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Final integrity check
# ---------------------------------------------------------------------------


def final_integrity_check(
    original_items: list[SubtitleItem],
    out_items: list[SubtitleItem],
) -> None:
    if len(original_items) != len(out_items):
        raise ValidationError(
            "schema_error",
            f"Item count mismatch: original={len(original_items)}, output={len(out_items)}",
        )
    for orig, out in zip(original_items, out_items):
        if orig.idx != out.idx:
            raise ValidationError("schema_error", f"Index mismatch at {orig.idx}: got {out.idx}")
        if orig.start_raw != out.start_raw:
            raise ValidationError(
                "schema_error",
                f"Start time mismatch at {orig.idx}: {orig.start_raw} != {out.start_raw}",
            )
        if orig.end_raw != out.end_raw:
            raise ValidationError(
                "schema_error",
                f"End time mismatch at {orig.idx}: {orig.end_raw} != {out.end_raw}",
            )


# ---------------------------------------------------------------------------
# Server health
# ---------------------------------------------------------------------------


def check_server_health(backend: str, base_url: str, timeout: int) -> None:
    url = base_url.rstrip("/")
    try:
        with _http_client(min(timeout, 10)) as client:
            if backend == "ollama":
                resp = client.get(f"{url}/api/tags")
            else:
                try:
                    resp = client.get(f"{url}/health")
                except Exception:
                    resp = client.get(f"{url}/v1/models")
            resp.raise_for_status()
    except httpx.ConnectError as e:
        print(f"ERROR: Cannot connect to {backend} at {url} — connection refused", file=sys.stderr)
        raise SystemExit(1) from e
    except httpx.TimeoutException as e:
        print(f"ERROR: Timeout connecting to {backend} at {url}", file=sys.stderr)
        raise SystemExit(1) from e
    except Exception as e:
        print(f"ERROR: Health check failed for {backend} at {url}: {e}", file=sys.stderr)
        raise SystemExit(1) from e


# ---------------------------------------------------------------------------
# Progress reporting
# ---------------------------------------------------------------------------


def print_progress(current_chunk: int, total_chunks: int, status: str, extra: str = "") -> None:
    pct = int(current_chunk / total_chunks * 100) if total_chunks else 0
    msg = f"[chunk {current_chunk}/{total_chunks}] {status}"
    if extra:
        msg += f" ({extra})"
    msg += f" | total: {pct}% done"
    print(msg, file=sys.stderr)


def _print_stage_progress(stage: str, current: int, total: int, extra: str = "") -> None:
    pct = int(current / total * 100) if total else 0
    msg = f"[stage {stage}] progress {current}/{total} ({pct}%)"
    if extra:
        msg += f" | {extra}"
    print(msg, file=sys.stderr)


# ---------------------------------------------------------------------------
# Manifest & resume
# ---------------------------------------------------------------------------


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _make_manifest(args: argparse.Namespace, base_url: str) -> dict[str, Any]:
    return {
        "version": __version__,
        "backend": args.backend,
        "model": args.model,
        "base_url": base_url,
        "num_ctx": args.num_ctx,
        "chunk_token_budget": args.chunk_token_budget,
        "max_items_per_chunk": args.max_items_per_chunk,
        "think_mode": args.think_mode,
        "input_file": str(Path(args.input).resolve()),
        "input_sha256": _file_sha256(args.input),
        "output_file": str(Path(args.output).resolve()),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def _default_work_dir_signature(args: argparse.Namespace, base_url: str) -> str:
    style_preset = getattr(args, "style_preset", "accurate")
    topic_mode = getattr(args, "topic_mode", "off")
    topic_sample_size = getattr(args, "topic_sample_size", 80)
    material = {
        "backend": args.backend,
        "model": args.model,
        "base_url": base_url,
        "source_lang": args.source_lang,
        "target_lang": args.target_lang,
        "num_ctx": args.num_ctx,
        "chunk_token_budget": args.chunk_token_budget,
        "max_items_per_chunk": args.max_items_per_chunk,
        "temperature": args.temperature,
        "seed": args.seed,
        "topic_mode": topic_mode,
        "topic_sample_size": topic_sample_size,
        "style_preset": style_preset,
        "line_fallback": args.line_fallback,
        "think_mode": args.think_mode,
    }
    return hashlib.sha256(
        json.dumps(material, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:12]


def _sanitize_path_fragment(path_str: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", path_str.strip())
    cleaned = cleaned.strip("._")
    return cleaned or "input"


def _resolve_work_dir(args: argparse.Namespace, base_url: str) -> Path:
    raw = str(args.work_dir)
    if raw != ".subtitle_translate_work":
        return Path(raw)

    input_path = Path(args.input).resolve()
    try:
        input_fragment = _sanitize_path_fragment(str(input_path.relative_to(Path.cwd())))
    except ValueError:
        input_fragment = _sanitize_path_fragment(input_path.name)
    signature = _default_work_dir_signature(args, base_url)
    return Path(raw) / input_fragment / signature


def _check_resume(work_dir: Path, args: argparse.Namespace, base_url: str) -> dict[str, Any] | None:
    manifest_path = work_dir / "run_manifest.json"
    if not manifest_path.exists():
        return None
    old = json.loads(manifest_path.read_text(encoding="utf-8"))
    current_hash = _file_sha256(args.input)
    if old.get("input_sha256") != current_hash:
        print("ERROR: --resume rejected: input file has changed (SHA256 mismatch)", file=sys.stderr)
        raise SystemExit(1)
    for key in ("backend", "model", "base_url", "num_ctx", "chunk_token_budget", "think_mode"):
        new_val = _make_manifest(args, base_url).get(key)
        if old.get(key) != new_val:
            print(f"ERROR: --resume rejected: parameter '{key}' changed ({old.get(key)} -> {new_val})", file=sys.stderr)
            raise SystemExit(1)
    return old


def _load_completed_chunks(work_dir: Path) -> dict[int, dict[int, str]]:
    chunks_dir = work_dir / "chunks"
    completed: dict[int, dict[int, str]] = {}
    if not chunks_dir.exists():
        return completed
    for p in chunks_dir.glob("chunk_*.result.json"):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if data.get("status") == "ok":
                cid = data["chunk_id"]
                trans = {int(k): v for k, v in data["translations"].items()}
                completed[cid] = trans
        except Exception:
            continue
    return completed


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _resolve_base_url(args: argparse.Namespace) -> str:
    if args.server_base_url:
        return args.server_base_url
    if args.backend == "ollama":
        return args.ollama_url
    return args.llamacpp_url


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(
        description="High-reliability SRT subtitle translator using local LLMs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--input", required=True, help="Input SRT file path")
    parser.add_argument("--output", required=True, help="Output SRT file path")
    parser.add_argument("--backend", required=True, choices=["ollama", "llamacpp"], help="LLM backend")
    parser.add_argument("--model", required=True, help="Model name")
    parser.add_argument("--source-lang", default="auto", help="Source language (default: auto)")
    parser.add_argument("--target-lang", default="zh-CN", help="Target language (default: zh-CN)")
    parser.add_argument("--num-ctx", type=int, default=32768, help="Context window size")
    parser.add_argument("--chunk-token-budget", type=int, default=5000, help="Max tokens per chunk")
    parser.add_argument("--max-items-per-chunk", type=int, default=120, help="Max subtitle items per chunk")
    parser.add_argument("--max-retries", type=int, default=4, help="Max retries per chunk")
    parser.add_argument("--temperature", type=float, default=0.1, help="Sampling temperature")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--timeout-sec", type=int, default=120, help="Request timeout in seconds")
    parser.add_argument("--server-base-url", default=None, help="Override backend URL")
    parser.add_argument("--ollama-url", default="http://localhost:11434", help="Ollama base URL")
    parser.add_argument("--llamacpp-url", default="http://localhost:8080", help="llama.cpp base URL")
    parser.add_argument("--line-fallback", action="store_true", help="Fall back to per-line translation")
    parser.add_argument(
        "--think-mode",
        choices=["backend-default", "on", "off"],
        default="backend-default",
        help="Control backend think/reasoning mode when supported",
    )
    parser.add_argument(
        "--style-preset",
        choices=["accurate", "literal", "natural", "expressive"],
        default=argparse.SUPPRESS,
        help="Style preset for translation guidance",
    )
    parser.add_argument("--style-notes", default=argparse.SUPPRESS, help="User style guidance (free text)")
    parser.add_argument(
        "--topic-mode",
        choices=["off", "sampled", "full"],
        default=argparse.SUPPRESS,
        help="Automatic topic summary mode",
    )
    parser.add_argument("--topic-notes", default=argparse.SUPPRESS, help="User topic guidance (free text)")
    parser.add_argument(
        "--topic-sample-size",
        type=_positive_int,
        default=argparse.SUPPRESS,
        help="Sample size used by automatic topic summary modes",
    )
    parser.add_argument("--guidance-file", default=None, help="JSON file with reusable guidance settings")
    parser.add_argument("--work-dir", default=".subtitle_translate_work", help="Working directory")
    parser.add_argument("--resume", action="store_true", help="Resume from previous run")
    parser.add_argument("--dry-run-parse", action="store_true", help="Parse only, print stats")
    parser.add_argument("--bilingual", action="store_true", help="Output bilingual subtitles")
    parser.add_argument("--cleanup-on-success", action="store_true", help="Remove work_dir on success")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stderr,
    )

    try:
        guidance = resolve_guidance_config(args)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    log.debug("Guidance resolved: style_preset=%s topic_mode=%s", guidance.style_preset, guidance.topic_mode)

    _print_stage_progress("parse_input", 0, 1, f"input={args.input}")
    # Parse input
    if not Path(args.input).exists():
        print(f"ERROR: Input file not found: {args.input}", file=sys.stderr)
        return 1

    try:
        items = parse_srt(args.input)
        items = normalize_srt_items(items)
        validate_srt_items(items)
    except Exception as e:
        print(f"ERROR: Failed to parse SRT: {e}", file=sys.stderr)
        return 1
    _print_stage_progress(
        "parse_input",
        1,
        1,
        f"entries={len(items)} translatable={sum(1 for i in items if not i.is_markup)}",
    )

    log.info("Parsed %d subtitle entries (%d translatable)", len(items), sum(1 for i in items if not i.is_markup))

    if args.dry_run_parse:
        total_chars = sum(len(i.text) for i in items if not i.is_markup)
        total_tokens = sum(estimate_tokens(i.text) for i in items if not i.is_markup)
        markup_count = sum(1 for i in items if i.is_markup)
        print(f"Entries: {len(items)}")
        print(f"Translatable: {len(items) - markup_count}")
        print(f"Markup (passthrough): {markup_count}")
        print(f"Total chars: {total_chars}")
        print(f"Estimated tokens: {total_tokens}")
        return 0

    # Resolve URL and check health
    base_url = _resolve_base_url(args)
    _print_stage_progress("server_health", 0, 1, f"backend={args.backend} url={base_url}")
    check_server_health(args.backend, base_url, args.timeout_sec)
    _print_stage_progress("server_health", 1, 1, "ok")
    log.info("Server health OK: %s (%s)", base_url, args.backend)
    if args.think_mode != "backend-default":
        try:
            validate_think_mode_support(args.backend, base_url, args.model, args.think_mode, args.timeout_sec)
        except ValueError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1
        log.info("Think mode enabled: %s", args.think_mode)

    # Budget validation
    sys_prompt_tokens = estimate_tokens(build_system_prompt())
    prompt_overhead = sys_prompt_tokens + 200
    effective_budget = args.num_ctx - prompt_overhead - int(args.chunk_token_budget * 1.8)
    actual_budget = min(args.chunk_token_budget, max(effective_budget, 200))
    if actual_budget < 200:
        print(
            "ERROR: Context too small. Increase --num-ctx or reduce --chunk-token-budget.",
            file=sys.stderr,
        )
        return 1

    # Work directory & resume
    work_dir = _resolve_work_dir(args, base_url)
    work_dir.mkdir(parents=True, exist_ok=True)
    log.info("Using work_dir: %s", work_dir)
    completed_chunks: dict[int, dict[int, str]] = {}

    if args.resume:
        _check_resume(work_dir, args, base_url)
        completed_chunks = _load_completed_chunks(work_dir)
        log.info("Resuming: %d chunks already completed", len(completed_chunks))
    else:
        if Path(args.output).exists():
            log.warning("Output file already exists, will be overwritten: %s", args.output)

    manifest = _make_manifest(args, base_url)
    (work_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # Plan chunks
    _print_stage_progress("plan_chunks", 0, 1, f"token_budget={actual_budget}")
    chunks = plan_chunks(items, actual_budget, args.max_items_per_chunk)
    _print_stage_progress("plan_chunks", 1, 1, f"chunks={len(chunks)}")
    log.info("Planned %d chunks (budget=%d tokens/chunk)", len(chunks), actual_budget)

    # Guidance: optional automatic topic summary + token-aware truncation
    _print_stage_progress(
        "topic_summary",
        0,
        1,
        f"mode={guidance.topic_mode} sample_size={guidance.topic_sample_size}",
    )
    guidance.topic_auto_summary = safe_generate_topic_summary(
        guidance,
        items,
        args.source_lang,
        args.target_lang,
        call_fn=lambda payload, source_lang, target_lang: call_topic_summary_model(
            args, base_url, payload, source_lang, target_lang
        ),
    )
    guidance = truncate_guidance_for_budget(guidance, args.num_ctx)
    _print_stage_progress(
        "topic_summary",
        1,
        1,
        f"generated={'yes' if guidance.topic_auto_summary else 'no'}",
    )
    (work_dir / "topic_guidance.json").write_text(
        json.dumps(
            {
                "style_preset": guidance.style_preset,
                "style_notes": guidance.style_notes,
                "topic_mode": guidance.topic_mode,
                "topic_notes": guidance.topic_notes,
                "topic_sample_size": guidance.topic_sample_size,
                "topic_auto_summary": guidance.topic_auto_summary,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    if not chunks:
        log.info("No translatable entries, writing passthrough output")
        srt_text = assemble_srt(items, {}, args.bilingual)
        Path(args.output).write_text(srt_text, encoding="utf-8")
        return 0

    # Term memory
    term_memory_path = work_dir / "term_memory.json"
    term_memory: dict[str, str] = {}
    if term_memory_path.exists():
        try:
            term_memory = json.loads(term_memory_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    max_term_tokens = int(args.num_ctx * 0.05)

    # Translate
    all_translations: dict[int, str] = {}
    stats = {"ok": 0, "failed": 0, "retried": 0}
    next_sub_id = [len(chunks) + 100]
    t_start = time.monotonic()

    for chunk in chunks:
        if chunk.chunk_id in completed_chunks:
            all_translations.update(completed_chunks[chunk.chunk_id])
            stats["ok"] += 1
            print_progress(chunk.chunk_id + 1, len(chunks), "ok (cached)")
            continue

        truncated_memory = dict(list(term_memory.items())[:50])
        mem_text = "\n".join(f"{k} -> {v}" for k, v in truncated_memory.items())
        if estimate_tokens(mem_text) > max_term_tokens:
            entries = list(truncated_memory.items())
            while entries and estimate_tokens("\n".join(f"{k} -> {v}" for k, v in entries)) > max_term_tokens:
                entries.pop()
            truncated_memory = dict(entries)

        result = retry_translate_chunk(chunk, args, base_url, truncated_memory, work_dir, next_sub_id, guidance)

        t_elapsed = time.monotonic() - t_start
        if result.status == "ok":
            all_translations.update(result.translations)
            stats["ok"] += 1
            if result.attempts_used > 1:
                stats["retried"] += 1
            print_progress(
                chunk.chunk_id + 1,
                len(chunks),
                "ok",
                f"attempt {result.attempts_used}, {t_elapsed:.1f}s | stage=translate",
            )

            source_map = {int(p["id"]): p["text"] for p in chunk.payload}
            term_memory = update_term_memory(source_map, result.translations, term_memory)
            term_memory_path.write_text(json.dumps(term_memory, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            stats["failed"] += 1
            print_progress(
                chunk.chunk_id + 1,
                len(chunks),
                "FAILED",
                f"after {result.attempts_used} attempts | stage=translate",
            )

    # Assembly
    _print_stage_progress("finalize_output", 0, 2, "assemble")
    srt_text = assemble_srt(items, all_translations, args.bilingual)

    preview_path = work_dir / "final_output_preview.srt"
    preview_path.write_text(srt_text, encoding="utf-8")

    # Final integrity check
    _print_stage_progress("finalize_output", 1, 2, "integrity_check")
    try:
        out_items = parse_srt(str(preview_path))
        out_items = normalize_srt_items(out_items)
        final_integrity_check(items, out_items)
    except ValidationError as e:
        log.error("Final integrity check FAILED: %s", e)
        return 2

    Path(args.output).write_text(srt_text, encoding="utf-8")
    _print_stage_progress("finalize_output", 2, 2, f"written={args.output}")

    total_time = time.monotonic() - t_start
    print(
        f"\nDone in {total_time:.1f}s | chunks: {stats['ok']} ok, {stats['retried']} retried, {stats['failed']} failed",
        file=sys.stderr,
    )

    if stats["failed"] > 0:
        return 2

    if args.cleanup_on_success:
        import shutil

        shutil.rmtree(work_dir, ignore_errors=True)
        log.info("Cleaned up work directory: %s", work_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
