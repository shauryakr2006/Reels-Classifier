"""Classify downloaded reels and images into Study, Fashion, Exercise, or Other using OpenCV + Gemini 2.5 Flash."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from types import SimpleNamespace
from pathlib import Path

import cv2
import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import types

DEFAULT_BASE_CATEGORIES = ("Study", "Fashion", "Exercise")
CATEGORY_MAP = {c.lower(): c for c in (*DEFAULT_BASE_CATEGORIES, "Other")}

CONFIG_FILENAME = ".classifier_config.json"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / CONFIG_FILENAME

FRAME_POSITIONS = (0.0, 0.50, 0.85)
MULTI_FRAME_MAX_DIM = 768
IMAGE_MAX_DIM = 512

DEFAULT_BATCH_SIZE = 5
DEFAULT_WORKERS = 3
DEFAULT_CREATOR_LOCK_COUNT = 2
DEFAULT_CACHE_SAVE_INTERVAL = 5

PROVIDER_DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-haiku-latest",
    "openrouter": "google/gemini-2.5-flash",
    "groq": "meta-llama/llama-4-scout-17b-16e-instruct",
}

GEMINI_FREE_FLASH_MODELS: tuple[str, ...] = (
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
)

_NON_CLASSIFIER_FLASH_TOKENS = ("tts", "audio", "live", "image-generation", "robotics")

PROVIDER_BASE_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "groq": "https://api.groq.com/openai/v1",
    "anthropic": "https://api.anthropic.com/v1",
}


class RateLimitError(RuntimeError):
    """Raised when an API provider returns a rate-limit or quota error."""


def is_rate_limit_error(exc: Exception) -> bool:
    """Return True if exc indicates a provider rate-limit or quota exhaustion."""
    if isinstance(exc, RateLimitError):
        return True
    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429:
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in ("429", "resource_exhausted", "quota", "rate_limit", "rate limit", "too many requests")
    )


def infer_provider_from_model(model: str) -> str | None:
    """Infer provider name from a model ID when possible."""
    lower = model.strip().lower()
    if not lower:
        return None
    if "/" in lower:
        if lower.startswith("meta-llama/"):
            return "groq"
        return "openrouter"
    if lower.startswith("gemini"):
        return "gemini"
    if lower.startswith(("gpt-", "o1", "o3", "o4")):
        return "openai"
    if lower.startswith("claude"):
        return "anthropic"
    return None


class ProviderClient:
    """Lightweight HTTP client for OpenAI, Anthropic, OpenRouter, Groq, and OpenAI-compatible vision APIs."""

    def __init__(
        self,
        provider: str,
        api_key: str,
        base_url: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.provider = provider
        self.api_key = api_key
        self.base_url = (base_url or PROVIDER_BASE_URLS.get(provider, "")).rstrip("/")
        self.timeout = timeout

    def generate(
        self,
        model: str,
        frames_groups: list[list[bytes]],
        prompt: str,
        max_output_tokens: int,
        is_batch: bool,
    ) -> str:
        """Send vision classification request to the configured provider and return raw text."""
        if self.provider == "anthropic":
            return self._generate_anthropic(model, frames_groups, prompt, max_output_tokens, is_batch)
        return self._generate_openai_compatible(model, frames_groups, prompt, max_output_tokens, is_batch)

    def _generate_openai_compatible(
        self,
        model: str,
        frames_groups: list[list[bytes]],
        prompt: str,
        max_output_tokens: int,
        is_batch: bool,
    ) -> str:
        content_parts: list[dict[str, object]] = []
        for idx, frames in enumerate(frames_groups, start=1):
            if is_batch:
                content_parts.append({"type": "text", "text": f"{idx}:"})
            for frame_bytes in frames:
                b64 = base64.b64encode(frame_bytes).decode("ascii")
                content_parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                    }
                )
        content_parts.append({"type": "text", "text": prompt})

        payload: dict[str, object] = {
            "model": model,
            "temperature": 0.0,
            "max_tokens": max_output_tokens,
            "messages": [{"role": "user", "content": content_parts}],
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self.base_url}/chat/completions"
        with httpx.Client(timeout=self.timeout) as http:
            resp = http.post(url, headers=headers, json=payload)
            if resp.status_code == 429:
                raise RateLimitError(f"{self.provider} rate limit (429): {resp.text}")
            resp.raise_for_status()
            data = resp.json()
        return data["choices"][0]["message"]["content"]

    def _generate_anthropic(
        self,
        model: str,
        frames_groups: list[list[bytes]],
        prompt: str,
        max_output_tokens: int,
        is_batch: bool,
    ) -> str:
        content_parts: list[dict[str, object]] = []
        for idx, frames in enumerate(frames_groups, start=1):
            if is_batch:
                content_parts.append({"type": "text", "text": f"{idx}:"})
            for frame_bytes in frames:
                b64 = base64.b64encode(frame_bytes).decode("ascii")
                content_parts.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": b64,
                        },
                    }
                )
        content_parts.append({"type": "text", "text": prompt})

        payload: dict[str, object] = {
            "model": model,
            "temperature": 0.0,
            "max_tokens": max_output_tokens,
            "messages": [{"role": "user", "content": content_parts}],
        }
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        url = f"{self.base_url}/messages"
        with httpx.Client(timeout=self.timeout) as http:
            resp = http.post(url, headers=headers, json=payload)
            if resp.status_code == 429:
                raise RateLimitError(f"anthropic rate limit (429): {resp.text}")
            resp.raise_for_status()
            data = resp.json()
        text_blocks = [
            block.get("text", "")
            for block in data.get("content", [])
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        return "\n".join(text_blocks).strip()


def build_client_for_provider(
    provider: str,
    api_key: str,
    base_url: str | None = None,
) -> genai.Client | ProviderClient:
    """Instantiate the appropriate client for the given provider."""
    if provider == "gemini":
        return genai.Client(api_key=api_key)
    return ProviderClient(provider=provider, api_key=api_key, base_url=base_url)

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif", ".heic"}
SUPPORTED_EXTENSIONS = VIDEO_EXTENSIONS | IMAGE_EXTENSIONS

CLASSIFICATION_PROMPT = (
    "Classify this media into exactly one category: Study, Fashion, Exercise, or Other. "
    "If Other, provide a 1-2 word topic in other_topic (for example, 'Cooking'). "
    "Set confidence to 'high' if clear, or 'low' if ambiguous."
)
CREATOR_CACHE_FILENAME = ".creator_cache.json"
CREATOR_FILENAME_RE = re.compile(r"^([A-Za-z0-9._-]+)_(\d{6,})(?:\s*\(\d+\))?$")
GENERIC_FILENAME_PREFIXES = {
    "img",
    "vid",
    "dsc",
    "pxl",
    "mov",
    "mvi",
    "dcim",
    "screenshot",
    "screen",
    "video",
    "reel",
    "audio",
    "clip",
}
INVALID_KIND_NAMES = {"other", "others", "none", "unknown", "misc", "general", "na", "n/a"}

SINGLE_RESPONSE_SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    properties={
        "category": types.Schema(type=types.Type.STRING),
        "other_topic": types.Schema(type=types.Type.STRING, nullable=True),
        "confidence": types.Schema(type=types.Type.STRING, enum=["high", "low"]),
    },
    required=["category", "confidence"],
)

BATCH_RESPONSE_SCHEMA = types.Schema(
    type=types.Type.ARRAY,
    items=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "index": types.Schema(type=types.Type.INTEGER),
            "category": types.Schema(type=types.Type.STRING),
            "other_topic": types.Schema(type=types.Type.STRING, nullable=True),
            "confidence": types.Schema(type=types.Type.STRING, enum=["high", "low"]),
        },
        required=["index", "category", "confidence"],
    ),
)


class RateLimiter:
    """Thread-safe minimum-interval rate limiter."""

    def __init__(self, min_interval: float) -> None:
        self.min_interval = max(0.0, float(min_interval))
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait(self) -> None:
        """Sleep if needed so calls are spaced by at least min_interval seconds."""
        if self.min_interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            wait_for = self._next_allowed - now
            if wait_for > 0:
                self._next_allowed = self._next_allowed + self.min_interval
            else:
                self._next_allowed = now + self.min_interval
                wait_for = 0.0
        if wait_for > 0:
            time.sleep(wait_for)


def compute_file_hash(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def extract_frames(
    video_path: Path,
    positions: tuple[float, ...] = FRAME_POSITIONS,
    max_dim: int = MULTI_FRAME_MAX_DIM,
) -> list[bytes]:
    """Sample frames at the given relative positions (e.g. 20%, 50%, 80%) as JPEG bytes."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames_bytes: list[bytes] = []

        if total_frames > 0:
            target_indices = sorted({min(max(int(total_frames * p), 0), total_frames - 1) for p in positions})
            for idx in target_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if ok and frame is not None:
                    frames_bytes.append(_encode_frame(frame, max_dim))
        else:
            # Fallback if container metadata does not report frame count
            ok, frame = cap.read()
            if ok and frame is not None:
                frames_bytes.append(_encode_frame(frame, max_dim))

        if not frames_bytes:
            raise RuntimeError(f"No readable frames found in: {video_path}")
        return frames_bytes
    finally:
        cap.release()


def extract_image_bytes(image_path: Path, max_dim: int = IMAGE_MAX_DIM) -> list[bytes]:
    """Load an image file, resize if needed, and return it as a single-item JPEG bytes list."""
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise RuntimeError(f"Could not open image: {image_path}")
    return [_encode_frame(frame, max_dim)]


def _encode_frame(frame, max_dim: int) -> bytes:
    """Resize frame if needed and encode it as JPEG bytes."""
    height, width = frame.shape[:2]
    longest = max(height, width)
    if longest > max_dim:
        scale = max_dim / longest
        frame = cv2.resize(
            frame,
            (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise RuntimeError("Failed to encode frame as JPEG")
    return buffer.tobytes()


def normalize_kind(raw_kind: str | None, allow_other: bool = False) -> str | None:
    """Normalize a category or 'Other' topic label into a safe Title-Case folder name."""
    if not raw_kind:
        return None
    stripped = raw_kind.strip()
    if allow_other and stripped.lower() == "other":
        return "Other"
    cleaned = re.sub(r'[<>:"/\\|?*.,!;\[\](){}]', " ", stripped)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return None
    words = cleaned.split()[:2]
    candidate = " ".join(w.capitalize() for w in words)
    if candidate.lower() in INVALID_KIND_NAMES:
        return None
    return candidate


def _atomic_write_text(target_path: Path, text: str) -> None:
    """Write text atomically to target_path via a temp file and os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target_path.parent,
            prefix=f"{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(text)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def default_user_config() -> dict[str, object]:
    """Return default persistent user settings."""
    return {
        "source": str(Path.home() / "Downloads"),
        "dest": None,
        "provider": "auto",
        "model": None,
        "delay": 0.5,
        "batch_size": DEFAULT_BATCH_SIZE,
        "workers": DEFAULT_WORKERS,
        "min_new_category": 2,
        "dry_run": False,
        "skip_duplicates": False,
        "use_creator_cache": True,
        "base_url": None,
    }


def load_user_config(config_path: Path | None = None) -> dict[str, object]:
    """Load persisted user settings from disk, falling back to defaults."""
    resolved = config_path or DEFAULT_CONFIG_PATH
    config = default_user_config()
    if not resolved.is_file():
        return config
    try:
        raw = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return config
    if not isinstance(raw, dict):
        return config

    for key, default_val in config.items():
        if key not in raw:
            continue
        val = raw[key]
        if key in ("source", "provider") and isinstance(val, str) and val.strip():
            config[key] = val.strip()
        elif key in ("dest", "model", "base_url") and (val is None or isinstance(val, str)):
            config[key] = val.strip() if isinstance(val, str) and val.strip() else None
        elif key == "delay" and isinstance(val, (int, float)) and val >= 0:
            config[key] = float(val)
        elif key in ("batch_size", "workers", "min_new_category") and isinstance(val, int) and val >= 1:
            config[key] = val
        elif key in ("dry_run", "skip_duplicates", "use_creator_cache") and isinstance(val, bool):
            config[key] = val
    return config


def save_user_config(
    config: dict[str, object],
    config_path: Path | None = None,
) -> None:
    """Persist user settings atomically to disk."""
    resolved = config_path or DEFAULT_CONFIG_PATH
    _atomic_write_text(resolved, json.dumps(config, indent=2) + "\n")


def _active_category_map(
    custom_categories: list[str] | tuple[str, ...] = (),
    base_categories: list[str] | tuple[str, ...] = DEFAULT_BASE_CATEGORIES,
    category_aliases: dict[str, str] | None = None,
) -> dict[str, str]:
    active_map: dict[str, str] = {"other": "Other"}
    for cat in (*base_categories, *custom_categories):
        active_map[cat.lower()] = cat
    if category_aliases:
        for alias_key, target in category_aliases.items():
            resolved = active_map.get(str(target).strip().lower())
            alias_norm = str(alias_key).strip().lower()
            if resolved and alias_norm and alias_norm not in active_map:
                active_map[alias_norm] = resolved
    return active_map


def _format_category_hints(
    active_categories: list[str] | tuple[str, ...],
    category_hints: dict[str, str] | None = None,
) -> str:
    if not category_hints:
        return ""
    hint_lookup = {k.lower(): v.strip() for k, v in category_hints.items() if isinstance(v, str) and v.strip()}
    parts = [f"{cat}={hint_lookup[cat.lower()]}" for cat in active_categories if cat.lower() in hint_lookup]
    return f" Hints: {'; '.join(parts)}." if parts else ""


def build_classification_prompt(
    custom_categories: list[str] | tuple[str, ...] = (),
    base_categories: list[str] | tuple[str, ...] = DEFAULT_BASE_CATEGORIES,
    category_hints: dict[str, str] | None = None,
) -> str:
    """Build classification prompt including active base and learned custom categories."""
    all_before_other = [*base_categories, *custom_categories]
    hints_suffix = _format_category_hints(all_before_other, category_hints)
    if not all_before_other:
        return (
            "Classify this media as Other and provide a 1-2 word topic in other_topic "
            "(for example, 'Cooking'). Set confidence to 'high' if clear, or 'low' if ambiguous."
        )
    if list(all_before_other) == list(DEFAULT_BASE_CATEGORIES) and not hints_suffix:
        return CLASSIFICATION_PROMPT
    joined = ", ".join(all_before_other)
    return (
        f"Classify this media into exactly one category: {joined}, or Other. "
        "If Other, provide a 1-2 word topic in other_topic (for example, 'Cooking'). "
        f"Set confidence to 'high' if clear, or 'low' if ambiguous.{hints_suffix}"
    )


def build_batch_prompt(
    item_count: int,
    custom_categories: list[str] | tuple[str, ...] = (),
    base_categories: list[str] | tuple[str, ...] = DEFAULT_BASE_CATEGORIES,
    category_hints: dict[str, str] | None = None,
) -> str:
    """Build prompt for classifying multiple numbered media items in one request."""
    all_before_other = [*base_categories, *custom_categories]
    joined = ", ".join(all_before_other)
    cat_part = f"{joined}, or Other" if joined else "Other"
    hints_suffix = _format_category_hints(all_before_other, category_hints)
    return (
        f"Classify each of the {item_count} numbered media items (1 to {item_count}) into exactly one "
        f"category: {cat_part}. "
        "Return a JSON array with one object per item: "
        "{index, category, other_topic, confidence}. "
        "If category is Other, set other_topic to a 1-2 word topic (e.g. 'Cooking'); otherwise null. "
        f"Set confidence to 'high' if clear, or 'low' if ambiguous.{hints_suffix}"
    )


def _match_topic_to_active(topic: str | None, active_map: dict[str, str]) -> str | None:
    if not topic:
        return None
    lower = topic.lower()
    if lower in active_map and active_map[lower] != "Other":
        return active_map[lower]
    for token in lower.split():
        if token in active_map and active_map[token] != "Other":
            return active_map[token]
    return None


def _resolve_structured_fields(
    raw_category: str | None,
    raw_other_topic: str | None,
    raw_confidence: str | None,
    custom_categories: list[str] | tuple[str, ...] = (),
    base_categories: list[str] | tuple[str, ...] = DEFAULT_BASE_CATEGORIES,
    category_aliases: dict[str, str] | None = None,
) -> tuple[str, str | None, str]:
    active_map = _active_category_map(
        custom_categories, base_categories=base_categories, category_aliases=category_aliases
    )
    confidence = "low" if str(raw_confidence or "").strip().lower() == "low" else "high"

    cat_text = str(raw_category or "").strip()
    other_match = re.match(r"^other\s*[:\-–—]\s*(.+)$", cat_text, flags=re.IGNORECASE)
    if other_match:
        kind = normalize_kind(other_match.group(1))
        matched_topic = _match_topic_to_active(kind, active_map)
        if matched_topic:
            return matched_topic, None, confidence
        return "Other", kind, confidence

    cleaned_cat = re.sub(r"[^a-zA-Z0-9\s]", " ", cat_text).strip().lower()
    matched_cat = active_map.get(cleaned_cat)
    if not matched_cat:
        for token in cleaned_cat.split():
            if token in active_map:
                matched_cat = active_map[token]
                break

    if not matched_cat:
        matched_cat = "Other"

    if matched_cat == "Other":
        kind = normalize_kind(raw_other_topic)
        matched_topic = _match_topic_to_active(kind, active_map)
        if matched_topic:
            return matched_topic, None, confidence
        return "Other", kind, confidence

    return matched_cat, None, confidence


def _strip_json_fences(raw_text: str) -> str:
    stripped = raw_text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"\s*```$", "", stripped)
    return stripped.strip()


def parse_classification_with_confidence(
    raw_text: str | None,
    custom_categories: list[str] | tuple[str, ...] = (),
    base_categories: list[str] | tuple[str, ...] = DEFAULT_BASE_CATEGORIES,
    category_aliases: dict[str, str] | None = None,
) -> tuple[str, str | None, str]:
    """Parse JSON or plain-text model output into (category, optional_other_kind, confidence)."""
    if not raw_text:
        return "Other", None, "low"

    stripped = _strip_json_fences(raw_text)
    if stripped.startswith("{"):
        try:
            payload = json.loads(stripped)
            if isinstance(payload, dict):
                return _resolve_structured_fields(
                    payload.get("category"),
                    payload.get("other_topic"),
                    payload.get("confidence"),
                    custom_categories=custom_categories,
                    base_categories=base_categories,
                    category_aliases=category_aliases,
                )
        except json.JSONDecodeError:
            pass

    active_map = _active_category_map(
        custom_categories, base_categories=base_categories, category_aliases=category_aliases
    )
    other_match = re.match(r"^other\s*[:\-–—]\s*(.+)$", stripped, flags=re.IGNORECASE)
    if other_match:
        kind = normalize_kind(other_match.group(1))
        matched_topic = _match_topic_to_active(kind, active_map)
        if matched_topic:
            return matched_topic, None, "high"
        return "Other", kind, "high"

    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", stripped).strip().lower()
    if cleaned in active_map:
        return active_map[cleaned], None, "high"
    for token in cleaned.split():
        if token in active_map:
            return active_map[token], None, "high"

    return "Other", None, "low"


def parse_classification(
    raw_text: str | None,
    custom_categories: list[str] | tuple[str, ...] = (),
) -> tuple[str, str | None]:
    """Parse model output into (category, optional_other_kind)."""
    category, other_kind, _ = parse_classification_with_confidence(
        raw_text, custom_categories=custom_categories
    )
    return category, other_kind


def parse_batch_classification(
    raw_text: str | None,
    expected_count: int,
    custom_categories: list[str] | tuple[str, ...] = (),
    base_categories: list[str] | tuple[str, ...] = DEFAULT_BASE_CATEGORIES,
    category_aliases: dict[str, str] | None = None,
) -> list[tuple[str, str | None, str]] | None:
    """Parse structured JSON array response for a batch, or return None if invalid."""
    if not raw_text:
        return None
    try:
        payload = json.loads(_strip_json_fences(raw_text))
    except json.JSONDecodeError:
        return None

    if not isinstance(payload, list):
        return None

    results_by_index: dict[int, tuple[str, str | None, str]] = {}
    for pos, item in enumerate(payload, start=1):
        if not isinstance(item, dict):
            continue
        raw_idx = item.get("index", pos)
        try:
            idx = int(raw_idx)
        except (TypeError, ValueError):
            continue
        if 1 <= idx <= expected_count:
            results_by_index[idx] = _resolve_structured_fields(
                item.get("category"),
                item.get("other_topic"),
                item.get("confidence"),
                custom_categories=custom_categories,
                base_categories=base_categories,
                category_aliases=category_aliases,
            )

    if len(results_by_index) != expected_count:
        return None

    return [results_by_index[i] for i in range(1, expected_count + 1)]


def _generate_with_retry(
    client: genai.Client | ProviderClient,
    model: str,
    contents: list[object],
    config: types.GenerateContentConfig,
    max_retries: int = 3,
    rate_limiter: RateLimiter | None = None,
    frames_groups: list[list[bytes]] | None = None,
    prompt: str = "",
    max_output_tokens: int = 80,
    is_batch: bool = False,
):
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        if rate_limiter is not None:
            rate_limiter.wait()
        try:
            if isinstance(client, ProviderClient):
                text = client.generate(
                    model=model,
                    frames_groups=frames_groups or [],
                    prompt=prompt,
                    max_output_tokens=max_output_tokens,
                    is_batch=is_batch,
                )
                return SimpleNamespace(text=text)
            return client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            last_error = exc
            if is_rate_limit_error(exc):
                if attempt < max_retries:
                    wait_seconds = 5 * (2**attempt)
                    print(
                        f"  Rate limited; retry {attempt + 1}/{max_retries} in {wait_seconds}s...",
                        file=sys.stderr,
                    )
                    time.sleep(wait_seconds)
                    continue
                print(
                    f"  Rate limit persisted after {max_retries} retries.",
                    file=sys.stderr,
                )
                raise RateLimitError(str(exc)) from exc
            raise
    raise RuntimeError(f"Classification failed: {last_error}")


def classify_frames_with_confidence(
    client: genai.Client | ProviderClient,
    frames: list[bytes],
    model: str = "gemini-2.5-flash",
    max_retries: int = 3,
    custom_categories: list[str] | tuple[str, ...] = (),
    rate_limiter: RateLimiter | None = None,
    base_categories: list[str] | tuple[str, ...] = DEFAULT_BASE_CATEGORIES,
    category_hints: dict[str, str] | None = None,
    category_aliases: dict[str, str] | None = None,
) -> tuple[str, str | None, str]:
    """Send sampled frames to Gemini/provider with structured JSON output and return (category, other_kind, confidence)."""
    prompt = build_classification_prompt(
        custom_categories, base_categories=base_categories, category_hints=category_hints
    )
    contents: list[object] = [
        types.Part.from_bytes(data=frame_bytes, mime_type="image/jpeg")
        for frame_bytes in frames
    ]
    contents.append(prompt)

    config = types.GenerateContentConfig(
        temperature=0.0,
        max_output_tokens=80,
        response_mime_type="application/json",
        response_schema=SINGLE_RESPONSE_SCHEMA,
    )
    response = _generate_with_retry(
        client=client,
        model=model,
        contents=contents,
        config=config,
        max_retries=max_retries,
        rate_limiter=rate_limiter,
        frames_groups=[frames],
        prompt=(
            f"{prompt} Return ONLY a single JSON object: "
            '{"category": "<category>", "other_topic": "<topic or null>", "confidence": "high"|"low"}.'
        ),
        max_output_tokens=80,
        is_batch=False,
    )
    return parse_classification_with_confidence(
        response.text,
        custom_categories=custom_categories,
        base_categories=base_categories,
        category_aliases=category_aliases,
    )


def classify_batch(
    client: genai.Client | ProviderClient,
    batch_frames: list[list[bytes]],
    model: str = "gemini-2.5-flash",
    max_retries: int = 3,
    custom_categories: list[str] | tuple[str, ...] = (),
    rate_limiter: RateLimiter | None = None,
    base_categories: list[str] | tuple[str, ...] = DEFAULT_BASE_CATEGORIES,
    category_hints: dict[str, str] | None = None,
    category_aliases: dict[str, str] | None = None,
) -> list[tuple[str, str | None, str]]:
    """Classify a batch of media items in one request; falls back to per-item calls if parsing fails."""
    if len(batch_frames) == 1:
        return [
            classify_frames_with_confidence(
                client=client,
                frames=batch_frames[0],
                model=model,
                max_retries=max_retries,
                custom_categories=custom_categories,
                rate_limiter=rate_limiter,
                base_categories=base_categories,
                category_hints=category_hints,
                category_aliases=category_aliases,
            )
        ]

    contents: list[object] = []
    for idx, frames in enumerate(batch_frames, start=1):
        contents.append(f"{idx}:")
        for frame_bytes in frames:
            contents.append(types.Part.from_bytes(data=frame_bytes, mime_type="image/jpeg"))
    prompt = build_batch_prompt(
        len(batch_frames),
        custom_categories=custom_categories,
        base_categories=base_categories,
        category_hints=category_hints,
    )
    contents.append(prompt)

    max_tokens = max(128, 64 * len(batch_frames))
    config = types.GenerateContentConfig(
        temperature=0.0,
        max_output_tokens=max_tokens,
        response_mime_type="application/json",
        response_schema=BATCH_RESPONSE_SCHEMA,
    )
    response = _generate_with_retry(
        client=client,
        model=model,
        contents=contents,
        config=config,
        max_retries=max_retries,
        rate_limiter=rate_limiter,
        frames_groups=batch_frames,
        prompt=prompt,
        max_output_tokens=max_tokens,
        is_batch=True,
    )
    parsed = parse_batch_classification(
        response.text,
        expected_count=len(batch_frames),
        custom_categories=custom_categories,
        base_categories=base_categories,
        category_aliases=category_aliases,
    )
    if parsed is not None:
        return parsed

    # Fallback to individual calls if the batch response was malformed
    return [
        classify_frames_with_confidence(
            client=client,
            frames=frames,
            model=model,
            max_retries=max_retries,
            custom_categories=custom_categories,
            rate_limiter=rate_limiter,
            base_categories=base_categories,
            category_hints=category_hints,
            category_aliases=category_aliases,
        )
        for frames in batch_frames
    ]


def resolve_unique_path(dest_dir: Path, filename: str) -> Path:
    """Return a non-colliding destination path inside dest_dir."""
    candidate = dest_dir / filename
    if not candidate.exists():
        return candidate

    stem = Path(filename).stem
    suffix = Path(filename).suffix
    counter = 1
    while True:
        candidate = dest_dir / f"{stem} ({counter}){suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def move_video(video_path: Path, dest_root: Path, category: str) -> Path:
    """Move video_path into dest_root/category, avoiding overwrites."""
    target_dir = dest_root / category
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = resolve_unique_path(target_dir, video_path.name)
    shutil.move(str(video_path), str(target_path))
    return target_path


def extract_creator(media_path: Path) -> str | None:
    """Extract normalized creator name from '<creator>_<id>' filenames, or None."""
    match = CREATOR_FILENAME_RE.match(media_path.stem)
    if not match:
        return None
    creator = match.group(1).strip().lower()
    if not creator or creator in GENERIC_FILENAME_PREFIXES:
        return None
    return creator


def _compute_locked_category(
    counts: dict[str, int],
    lock_threshold: int = DEFAULT_CREATOR_LOCK_COUNT,
) -> str | None:
    """Return locked category if top category has >= lock_threshold and strictly leads."""
    if not counts:
        return None
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    top_cat, top_cnt = ranked[0]
    if top_cnt < lock_threshold:
        return None
    if len(ranked) > 1 and ranked[1][1] == top_cnt:
        return None
    return top_cat


def load_base_categories(
    dest_root: Path,
    cache_path: Path | None = None,
) -> list[str]:
    """Load active base categories (defaults to Study, Fashion, Exercise if unset)."""
    resolved_cache_path = cache_path or (dest_root / CREATOR_CACHE_FILENAME)
    if not resolved_cache_path.is_file():
        return list(DEFAULT_BASE_CATEGORIES)
    try:
        raw = json.loads(resolved_cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return list(DEFAULT_BASE_CATEGORIES)
    if not isinstance(raw, dict) or "base_categories" not in raw:
        return list(DEFAULT_BASE_CATEGORIES)
    raw_base = raw.get("base_categories")
    if not isinstance(raw_base, list):
        return list(DEFAULT_BASE_CATEGORIES)
    result: list[str] = []
    seen: set[str] = {"other"}
    for item in raw_base:
        if isinstance(item, str):
            norm = normalize_kind(item) if item.strip().lower() not in CATEGORY_MAP else CATEGORY_MAP[item.strip().lower()]
            if norm and norm.lower() not in seen:
                result.append(norm)
                seen.add(norm.lower())
    return result


def load_category_rules(
    dest_root: Path,
    cache_path: Path | None = None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Load persisted (category_hints, category_aliases) from the classifier state file."""
    resolved_cache_path = cache_path or (dest_root / CREATOR_CACHE_FILENAME)
    if not resolved_cache_path.is_file():
        return {}, {}
    try:
        raw = json.loads(resolved_cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}, {}
    if not isinstance(raw, dict):
        return {}, {}

    hints: dict[str, str] = {}
    raw_hints = raw.get("category_hints", {})
    if isinstance(raw_hints, dict):
        for k, v in raw_hints.items():
            if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                hints[k.strip()] = v.strip()

    aliases: dict[str, str] = {}
    raw_aliases = raw.get("category_aliases", {})
    if isinstance(raw_aliases, dict):
        for k, v in raw_aliases.items():
            if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                aliases[k.strip().lower()] = v.strip()

    return hints, aliases


def load_classifier_state(
    dest_root: Path,
    cache_path: Path | None = None,
    lock_threshold: int = DEFAULT_CREATOR_LOCK_COUNT,
) -> tuple[dict[str, str], list[str], dict[str, dict[str, object]]]:
    """Load persisted creator->category mappings, learned custom categories, and creator stats."""
    resolved_cache_path = cache_path or (dest_root / CREATOR_CACHE_FILENAME)
    creators: dict[str, str] = {}
    custom_categories: list[str] = []
    creator_stats: dict[str, dict[str, object]] = {}

    if not resolved_cache_path.is_file():
        return creators, custom_categories, creator_stats

    try:
        raw = json.loads(resolved_cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return creators, custom_categories, creator_stats

    if not isinstance(raw, dict):
        return creators, custom_categories, creator_stats

    base_categories = load_base_categories(dest_root, resolved_cache_path)
    base_lower = {c.lower() for c in base_categories}

    # Support {"categories": ..., "creators": ..., "creator_stats": ...} and legacy flat {creator: category}
    if "creators" in raw or "categories" in raw or "creator_stats" in raw or "base_categories" in raw:
        raw_categories = raw.get("categories", [])
        if isinstance(raw_categories, list):
            seen_lower = set(base_lower) | {"other"}
            for item in raw_categories:
                if isinstance(item, str):
                    normalized = normalize_kind(item)
                    if normalized and normalized.lower() not in seen_lower:
                        custom_categories.append(normalized)
                        seen_lower.add(normalized.lower())

        raw_creators = raw.get("creators", {})
        raw_stats = raw.get("creator_stats", {})
    else:
        raw_creators = raw
        raw_stats = {}

    _, category_aliases = load_category_rules(dest_root, resolved_cache_path)
    valid_map = _active_category_map(
        custom_categories, base_categories=base_categories, category_aliases=category_aliases
    )

    if isinstance(raw_stats, dict):
        for raw_creator, entry in raw_stats.items():
            if not isinstance(raw_creator, str) or not isinstance(entry, dict):
                continue
            creator = raw_creator.strip().lower()
            if not creator:
                continue
            clean_counts: dict[str, int] = {}
            raw_counts = entry.get("counts", {})
            if isinstance(raw_counts, dict):
                for raw_cat, raw_cnt in raw_counts.items():
                    if isinstance(raw_cat, str) and isinstance(raw_cnt, int) and raw_cnt > 0:
                        norm_cat = valid_map.get(raw_cat.strip().lower())
                        if norm_cat:
                            clean_counts[norm_cat] = clean_counts.get(norm_cat, 0) + raw_cnt
            other_kind = normalize_kind(entry.get("other_kind"))
            if clean_counts or other_kind:
                creator_stats[creator] = {
                    "counts": clean_counts,
                    "other_kind": other_kind,
                }
                locked = _compute_locked_category(clean_counts, lock_threshold=lock_threshold)
                if locked:
                    creators[creator] = locked

    if isinstance(raw_creators, dict):
        for key, val in raw_creators.items():
            if isinstance(key, str) and isinstance(val, str):
                creator = key.strip().lower()
                normalized_val = valid_map.get(val.strip().lower())
                if creator and normalized_val:
                    creators[creator] = normalized_val
                    if creator not in creator_stats:
                        creator_stats[creator] = {
                            "counts": {normalized_val: lock_threshold},
                            "other_kind": None,
                        }

    return creators, custom_categories, creator_stats


def save_classifier_state(
    cache_path: Path,
    creators: dict[str, str],
    custom_categories: list[str],
    creator_stats: dict[str, dict[str, object]] | None = None,
    base_categories: list[str] | tuple[str, ...] | None = None,
    category_hints: dict[str, str] | None = None,
    category_aliases: dict[str, str] | None = None,
) -> None:
    """Atomically persist creator mappings, creator stats, and learned categories."""
    if base_categories is None:
        base_categories = load_base_categories(cache_path.parent, cache_path)
    if category_hints is None or category_aliases is None:
        existing_hints, existing_aliases = load_category_rules(cache_path.parent, cache_path)
        if category_hints is None:
            category_hints = existing_hints
        if category_aliases is None:
            category_aliases = existing_aliases
    payload: dict[str, object] = {
        "base_categories": list(base_categories),
        "categories": sorted(set(custom_categories), key=str.lower),
        "creators": dict(sorted(creators.items())),
    }
    if category_hints:
        payload["category_hints"] = dict(sorted(category_hints.items()))
    if category_aliases:
        payload["category_aliases"] = dict(sorted(category_aliases.items()))
    if creator_stats is not None:
        payload["creator_stats"] = dict(sorted(creator_stats.items()))

    _atomic_write_text(cache_path, json.dumps(payload, indent=2) + "\n")


def get_active_categories(
    dest_root: Path,
    cache_path: Path | None = None,
) -> list[str]:
    """Return active categories (base + custom, excluding 'Other')."""
    resolved_cache_path = cache_path or (dest_root / CREATOR_CACHE_FILENAME)
    base_categories = load_base_categories(dest_root, resolved_cache_path)
    _, custom_categories, _ = load_classifier_state(dest_root, resolved_cache_path)
    seen: set[str] = {"other"}
    result: list[str] = []
    for cat in (*base_categories, *custom_categories):
        if cat.lower() not in seen:
            result.append(cat)
            seen.add(cat.lower())
    return result


def _move_category_files(dest_root: Path, src_category: str, dst_category: str) -> int:
    src_dir = dest_root / src_category
    if not src_dir.is_dir():
        return 0
    moved = 0
    for item in sorted(src_dir.iterdir()):
        if item.is_file():
            move_video(item, dest_root, dst_category)
            moved += 1
    if src_dir.is_dir() and not any(src_dir.iterdir()):
        src_dir.rmdir()
    return moved


def _remap_creator_stats_category(
    creator_stats: dict[str, dict[str, object]],
    creator_cache: dict[str, str],
    old_category: str,
    new_category: str | None,
    lock_threshold: int = DEFAULT_CREATOR_LOCK_COUNT,
) -> None:
    for creator, entry in list(creator_stats.items()):
        counts = entry.get("counts")
        if not isinstance(counts, dict):
            continue
        old_cnt = counts.pop(old_category, 0)
        if old_cnt > 0 and new_category is not None:
            counts[new_category] = counts.get(new_category, 0) + old_cnt
        locked = _compute_locked_category(counts, lock_threshold=lock_threshold)
        if locked:
            creator_cache[creator] = locked
        else:
            creator_cache.pop(creator, None)


def _unlock_other_for_category(
    creator_cache: dict[str, str],
    creator_stats: dict[str, dict[str, object]],
    match_names: set[str],
    unlock_all_other: bool = False,
) -> None:
    lower_names = {n.strip().lower() for n in match_names if n and n.strip()}
    for creator, locked in list(creator_cache.items()):
        if locked != "Other":
            continue
        entry = creator_stats.get(creator, {})
        other_kind = str(entry.get("other_kind") or "").strip().lower() if isinstance(entry, dict) else ""
        kind_matches = bool(other_kind) and (
            other_kind in lower_names or any(tok in lower_names for tok in other_kind.split())
        )
        if unlock_all_other or kind_matches:
            creator_cache.pop(creator, None)
            if isinstance(entry, dict):
                counts = entry.get("counts")
                if isinstance(counts, dict):
                    counts.pop("Other", None)
                if kind_matches:
                    entry["other_kind"] = None


def _repoint_aliases(
    category_aliases: dict[str, str],
    old_name: str,
    new_name: str,
) -> None:
    old_lower = old_name.strip().lower()
    for alias, target in list(category_aliases.items()):
        if target.strip().lower() == old_lower:
            category_aliases[alias] = new_name
    if old_lower != new_name.strip().lower():
        category_aliases[old_lower] = new_name


def add_category(
    dest_root: Path,
    name: str,
    hint: str | None = None,
    cache_path: Path | None = None,
) -> bool:
    """Add a new category (and optional AI hint) and unlock 'Other' creators for re-sorting."""
    resolved_cache_path = cache_path or (dest_root / CREATOR_CACHE_FILENAME)
    norm_name = normalize_kind(name, allow_other=False)
    if not norm_name:
        raise ValueError(f"Invalid category name: {name}")

    base_categories = load_base_categories(dest_root, resolved_cache_path)
    creators, custom_categories, creator_stats = load_classifier_state(dest_root, resolved_cache_path)
    category_hints, category_aliases = load_category_rules(dest_root, resolved_cache_path)

    all_existing = {c.lower(): c for c in (*base_categories, *custom_categories)}
    added = norm_name.lower() not in all_existing
    actual_name = all_existing.get(norm_name.lower(), norm_name)
    if added:
        custom_categories.append(actual_name)

    if hint is not None and hint.strip():
        category_hints[actual_name] = hint.strip()

    category_aliases.pop(actual_name.lower(), None)
    _unlock_other_for_category(
        creators,
        creator_stats,
        {actual_name},
        unlock_all_other=added,
    )
    save_classifier_state(
        resolved_cache_path,
        creators,
        custom_categories,
        creator_stats=creator_stats,
        base_categories=base_categories,
        category_hints=category_hints,
        category_aliases=category_aliases,
    )
    return added


def set_category_hint(
    dest_root: Path,
    name: str,
    hint: str | None,
    cache_path: Path | None = None,
) -> None:
    """Set or clear the short AI classification hint for an active category."""
    resolved_cache_path = cache_path or (dest_root / CREATOR_CACHE_FILENAME)
    base_categories = load_base_categories(dest_root, resolved_cache_path)
    creators, custom_categories, creator_stats = load_classifier_state(dest_root, resolved_cache_path)
    category_hints, category_aliases = load_category_rules(dest_root, resolved_cache_path)

    all_existing = {c.lower(): c for c in (*base_categories, *custom_categories)}
    actual = all_existing.get(name.strip().lower())
    if not actual:
        raise ValueError(f"Category not found: {name}")

    for k in [k for k in category_hints if k.lower() == actual.lower()]:
        category_hints.pop(k, None)
    if hint and hint.strip():
        category_hints[actual] = hint.strip()

    save_classifier_state(
        resolved_cache_path,
        creators,
        custom_categories,
        creator_stats=creator_stats,
        base_categories=base_categories,
        category_hints=category_hints,
        category_aliases=category_aliases,
    )


def rename_category(
    dest_root: Path,
    old_name: str,
    new_name: str,
    hint: str | None = None,
    cache_path: Path | None = None,
) -> int:
    """Rename a category, move its files if present, and update persisted state."""
    resolved_cache_path = cache_path or (dest_root / CREATOR_CACHE_FILENAME)
    norm_new = normalize_kind(new_name, allow_other=True)
    if not norm_new or norm_new.lower() == "other":
        raise ValueError(f"Invalid target category name: {new_name}")

    base_categories = load_base_categories(dest_root, resolved_cache_path)
    creators, custom_categories, creator_stats = load_classifier_state(dest_root, resolved_cache_path)
    category_hints, category_aliases = load_category_rules(dest_root, resolved_cache_path)

    matched_old = None
    for idx, cat in enumerate(base_categories):
        if cat.lower() == old_name.strip().lower():
            matched_old = cat
            base_categories[idx] = norm_new
            break
    if matched_old is None:
        for idx, cat in enumerate(custom_categories):
            if cat.lower() == old_name.strip().lower():
                matched_old = cat
                custom_categories[idx] = norm_new
                break
    if matched_old is None:
        raise ValueError(f"Category not found: {old_name}")

    # Deduplicate if new_name already existed
    base_categories = list(dict.fromkeys(base_categories))
    base_lower = {c.lower() for c in base_categories}
    custom_categories = [c for c in dict.fromkeys(custom_categories) if c.lower() not in base_lower]

    moved = _move_category_files(dest_root, matched_old, norm_new)
    _remap_creator_stats_category(creator_stats, creators, matched_old, norm_new)
    _repoint_aliases(category_aliases, matched_old, norm_new)
    category_aliases.pop(norm_new.lower(), None)

    old_hint = None
    for k in [k for k in category_hints if k.lower() == matched_old.lower()]:
        old_hint = category_hints.pop(k)
    if hint is not None:
        if hint.strip():
            category_hints[norm_new] = hint.strip()
    elif old_hint:
        category_hints[norm_new] = old_hint

    _unlock_other_for_category(creators, creator_stats, {matched_old, norm_new})
    save_classifier_state(
        resolved_cache_path,
        creators,
        custom_categories,
        creator_stats=creator_stats,
        base_categories=base_categories,
        category_hints=category_hints,
        category_aliases=category_aliases,
    )
    return moved


def combine_categories(
    dest_root: Path,
    source_names: list[str],
    target_name: str,
    hint: str | None = None,
    cache_path: Path | None = None,
) -> int:
    """Combine one or more categories into target_name, moving files and updating state."""
    resolved_cache_path = cache_path or (dest_root / CREATOR_CACHE_FILENAME)
    norm_target = normalize_kind(target_name, allow_other=True)
    if not norm_target:
        raise ValueError(f"Invalid target category name: {target_name}")

    base_categories = load_base_categories(dest_root, resolved_cache_path)
    creators, custom_categories, creator_stats = load_classifier_state(dest_root, resolved_cache_path)
    category_hints, category_aliases = load_category_rules(dest_root, resolved_cache_path)
    all_existing = {c.lower(): c for c in (*base_categories, *custom_categories)}
    target_cat = all_existing.get(norm_target.lower(), norm_target)

    moved_total = 0
    merged_names: set[str] = {target_cat}
    for src in source_names:
        src_actual = all_existing.get(src.strip().lower())
        if not src_actual or src_actual.lower() == target_cat.lower():
            continue
        moved_total += _move_category_files(dest_root, src_actual, target_cat)
        base_categories = [c for c in base_categories if c.lower() != src_actual.lower()]
        custom_categories = [c for c in custom_categories if c.lower() != src_actual.lower()]
        _remap_creator_stats_category(creator_stats, creators, src_actual, target_cat)
        merged_names.add(src_actual)
        for k in [k for k in category_hints if k.lower() == src_actual.lower()]:
            category_hints.pop(k, None)
        if target_cat.lower() == "other":
            for alias, tgt in list(category_aliases.items()):
                if tgt.lower() == src_actual.lower():
                    category_aliases.pop(alias, None)
        else:
            _repoint_aliases(category_aliases, src_actual, target_cat)

    if target_cat.lower() != "other":
        existing_lower = {c.lower() for c in (*base_categories, *custom_categories)}
        if target_cat.lower() not in existing_lower:
            custom_categories.append(target_cat)
        category_aliases.pop(target_cat.lower(), None)
        if hint is not None and hint.strip():
            category_hints[target_cat] = hint.strip()
        _unlock_other_for_category(creators, creator_stats, merged_names)

    save_classifier_state(
        resolved_cache_path,
        creators,
        custom_categories,
        creator_stats=creator_stats,
        base_categories=base_categories,
        category_hints=category_hints,
        category_aliases=category_aliases,
    )
    return moved_total


def remove_category(
    dest_root: Path,
    name: str,
    move_to_other: bool = True,
    cache_path: Path | None = None,
) -> int:
    """Remove a category (moving existing files to Other by default) and update state."""
    resolved_cache_path = cache_path or (dest_root / CREATOR_CACHE_FILENAME)
    if name.strip().lower() == "other":
        raise ValueError("Cannot remove the 'Other' fallback category.")

    base_categories = load_base_categories(dest_root, resolved_cache_path)
    creators, custom_categories, creator_stats = load_classifier_state(dest_root, resolved_cache_path)
    category_hints, category_aliases = load_category_rules(dest_root, resolved_cache_path)

    all_existing = {c.lower(): c for c in (*base_categories, *custom_categories)}
    actual = all_existing.get(name.strip().lower())
    if not actual:
        raise ValueError(f"Category not found: {name}")

    base_categories = [c for c in base_categories if c.lower() != actual.lower()]
    custom_categories = [c for c in custom_categories if c.lower() != actual.lower()]

    moved = _move_category_files(dest_root, actual, "Other") if move_to_other else 0
    _remap_creator_stats_category(creator_stats, creators, actual, None)
    for k in [k for k in category_hints if k.lower() == actual.lower()]:
        category_hints.pop(k, None)
    for alias, tgt in list(category_aliases.items()):
        if tgt.lower() == actual.lower():
            category_aliases.pop(alias, None)
    save_classifier_state(
        resolved_cache_path,
        creators,
        custom_categories,
        creator_stats=creator_stats,
        base_categories=base_categories,
        category_hints=category_hints,
        category_aliases=category_aliases,
    )
    return moved


def _record_creator_classification(
    creator: str,
    category: str,
    other_kind: str | None,
    creator_cache: dict[str, str],
    creator_stats: dict[str, dict[str, object]],
    lock_threshold: int = DEFAULT_CREATOR_LOCK_COUNT,
) -> None:
    entry = creator_stats.setdefault(creator, {"counts": {}, "other_kind": None})
    counts = entry.setdefault("counts", {})
    assert isinstance(counts, dict)
    counts[category] = counts.get(category, 0) + 1
    if category == "Other" and other_kind:
        entry["other_kind"] = other_kind

    locked = _compute_locked_category(counts, lock_threshold=lock_threshold)
    if locked:
        creator_cache[creator] = locked
    else:
        creator_cache.pop(creator, None)


def find_media_files(source_dir: Path) -> list[Path]:
    """Return sorted supported video and image files directly inside source_dir."""
    return sorted(
        p
        for p in source_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def _extract_media_frames(media_path: Path) -> list[bytes]:
    if media_path.suffix.lower() in VIDEO_EXTENSIONS:
        return extract_frames(
            media_path,
            positions=FRAME_POSITIONS,
            max_dim=MULTI_FRAME_MAX_DIM,
        )
    return extract_image_bytes(media_path, max_dim=IMAGE_MAX_DIM)


def list_gemini_flash_models(
    client: genai.Client | ProviderClient | None = None,
) -> list[str]:
    """Return available Gemini Flash models (live API list merged with free-tier defaults)."""
    models = list(GEMINI_FREE_FLASH_MODELS)
    if not isinstance(client, genai.Client):
        return models

    try:
        seen = {m.lower() for m in models}
        for model_obj in client.models.list():
            raw_name = getattr(model_obj, "name", "") or ""
            short_name = raw_name.removeprefix("models/").strip()
            lower = short_name.lower()
            if "flash" not in lower:
                continue
            if any(tok in lower for tok in _NON_CLASSIFIER_FLASH_TOKENS):
                continue
            actions = getattr(model_obj, "supported_actions", None) or []
            if actions and "generateContent" not in actions:
                continue
            if lower not in seen:
                models.append(short_name)
                seen.add(lower)
    except Exception:
        pass
    return models


def prompt_model_change(
    current_model: str,
    error: Exception,
    available_models: list[str] | tuple[str, ...] | None = None,
) -> str | None:
    """Interactively ask the user to pick a numbered Gemini Flash model or enter a custom model ID."""
    print(f"\nRate limit reached on model '{current_model}': {error}", file=sys.stderr)
    candidates = [
        m for m in (available_models or GEMINI_FREE_FLASH_MODELS) if m != current_model
    ]
    if candidates:
        print("Selectable Gemini Flash models:", file=sys.stderr)
        for idx, model_name in enumerate(candidates, start=1):
            print(f"  {idx}. {model_name}", file=sys.stderr)
    try:
        range_hint = f"1-{len(candidates)} or " if candidates else ""
        answer = input(
            f"Enter {range_hint}any model ID (e.g. gpt-4o-mini, claude-3-5-haiku-latest), "
            "or press Enter to abort: "
        ).strip()
    except EOFError:
        return None
    if not answer:
        return None
    if answer.isdigit() and candidates:
        idx = int(answer)
        if 1 <= idx <= len(candidates):
            return candidates[idx - 1]
    return answer


def _resolve_api_keys(
    gemini_key: str | None = None,
    openai_key: str | None = None,
    anthropic_key: str | None = None,
    openrouter_key: str | None = None,
    groq_key: str | None = None,
) -> dict[str, str]:
    keys: dict[str, str] = {}
    resolved_gemini = gemini_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if resolved_gemini:
        keys["gemini"] = resolved_gemini
    resolved_openai = openai_key or os.getenv("OPENAI_API_KEY")
    if resolved_openai:
        keys["openai"] = resolved_openai
    resolved_anthropic = anthropic_key or os.getenv("ANTHROPIC_API_KEY")
    if resolved_anthropic:
        keys["anthropic"] = resolved_anthropic
    resolved_openrouter = openrouter_key or os.getenv("OPENROUTER_API_KEY")
    if resolved_openrouter:
        keys["openrouter"] = resolved_openrouter
    resolved_groq = groq_key or os.getenv("GROQ_API_KEY")
    if resolved_groq:
        keys["groq"] = resolved_groq
    return keys


def process_folder(
    source_dir: Path,
    dest_root: Path,
    client: genai.Client | ProviderClient,
    model: str = "gemini-2.5-flash",
    dry_run: bool = False,
    delay: float = 0.5,
    use_creator_cache: bool = True,
    cache_path: Path | None = None,
    min_new_category_count: int = 2,
    batch_size: int = DEFAULT_BATCH_SIZE,
    workers: int = DEFAULT_WORKERS,
    creator_lock_count: int = DEFAULT_CREATOR_LOCK_COUNT,
    cache_save_interval: int = DEFAULT_CACHE_SAVE_INTERVAL,
    skip_duplicates: bool = False,
    on_rate_limit: Callable[[str, Exception], str | None] | None = None,
    provider_keys: dict[str, str] | None = None,
    base_url: str | None = None,
) -> dict[str, int]:
    """Classify and optionally move root-folder media using deduplication, batching, and parallel workers."""
    media_files = find_media_files(source_dir)
    resolved_cache_path = cache_path or (dest_root / CREATOR_CACHE_FILENAME)
    base_categories = load_base_categories(dest_root, resolved_cache_path)
    counts = {c: 0 for c in (*base_categories, "Other")}
    counts["AutoClassified"] = 0
    counts["Duplicates"] = 0
    counts["Errors"] = 0

    if not media_files:
        print(f"No supported video or image files found in {source_dir}")
        return counts

    creator_cache, custom_categories, creator_stats = load_classifier_state(
        dest_root, resolved_cache_path, lock_threshold=creator_lock_count
    )
    category_hints, category_aliases = load_category_rules(dest_root, resolved_cache_path)
    if not use_creator_cache:
        creator_cache, creator_stats = {}, {}

    for cat in custom_categories:
        counts.setdefault(cat, 0)

    state_dirty = False
    processed_since_save = 0
    other_index: dict[str, list[tuple[Path, str | None]]] = defaultdict(list)

    if custom_categories or creator_cache or creator_stats:
        print(
            f"Loaded memory: {len(custom_categories)} custom category(ies), "
            f"{len(creator_cache)} locked creator(s)"
        )
    print(f"Found {len(media_files)} media file(s) in {source_dir}")

    # 1. Hash all files and partition into cached, duplicate, and needs-LLM
    file_hashes, resolved_results, hash_to_result, duplicate_of, pending_gemini = (
        _hash_and_partition_media(
            media_files,
            use_creator_cache=use_creator_cache,
            creator_cache=creator_cache,
            creator_stats=creator_stats,
        )
    )

    # 2. Extract 1 frame (50% at 512px), classify in batches, and escalate unsure videos
    rate_limiter = RateLimiter(delay)
    effective_workers = max(1, workers)
    effective_batch_size = max(1, batch_size)
    resolved_keys = provider_keys if provider_keys is not None else _resolve_api_keys()
    client_state: dict[str, object] = {"client": client, "model": model}

    def _maybe_switch_model(exc: Exception) -> bool:
        if on_rate_limit is None:
            return False
        cur_client = client_state["client"]
        cur_model = str(client_state["model"])
        new_model = on_rate_limit(cur_model, exc)
        if not new_model or new_model == cur_model:
            return False
        raw_provider = getattr(cur_client, "provider", None)
        current_provider = raw_provider if isinstance(raw_provider, str) else "gemini"
        new_provider = infer_provider_from_model(new_model)
        if new_provider and new_provider != current_provider:
            if new_provider not in resolved_keys:
                print(
                    f"Cannot switch to '{new_model}': missing API key for provider '{new_provider}'.",
                    file=sys.stderr,
                )
                return False
            client_state["client"] = build_client_for_provider(
                provider=new_provider,
                api_key=resolved_keys[new_provider],
                base_url=base_url if new_provider == "openai-compatible" else None,
            )
            print(f"Switched provider to '{new_provider}' and model to '{new_model}'.")
        else:
            print(f"Switched model to '{new_model}'.")
        client_state["model"] = new_model
        return True

    errors_by_path: dict[Path, Exception] = {}
    extracted_items = _extract_frames_parallel(
        pending_gemini, effective_workers, errors_by_path
    )
    pass1_results = _classify_batches_with_fallback(
        extracted_items=extracted_items,
        batch_size=effective_batch_size,
        workers=effective_workers,
        client_state=client_state,
        custom_categories=custom_categories,
        base_categories=base_categories,
        rate_limiter=rate_limiter,
        maybe_switch_model=_maybe_switch_model,
        errors_by_path=errors_by_path,
        category_hints=category_hints,
        category_aliases=category_aliases,
    )

    for p, (cat, other_kind, _) in pass1_results.items():
        if p not in errors_by_path:
            resolved_results[p] = (cat, other_kind, False, None)
            hash_to_result[file_hashes[p]] = (cat, other_kind, p.name)

    for dup_path, first_path in duplicate_of.items():
        if first_path in errors_by_path:
            errors_by_path[dup_path] = errors_by_path[first_path]

    # 3. Apply moves, update creator memory, and promote repeated 'Other' topics
    try:
        state_dirty = _apply_moves_and_update_cache(
            media_files=media_files,
            dest_root=dest_root,
            file_hashes=file_hashes,
            resolved_results=resolved_results,
            hash_to_result=hash_to_result,
            duplicate_of=duplicate_of,
            errors_by_path=errors_by_path,
            counts=counts,
            other_index=other_index,
            dry_run=dry_run,
            skip_duplicates=skip_duplicates,
            use_creator_cache=use_creator_cache,
            creator_cache=creator_cache,
            creator_stats=creator_stats,
            custom_categories=custom_categories,
            base_categories=base_categories,
            creator_lock_count=creator_lock_count,
            cache_save_interval=cache_save_interval,
            resolved_cache_path=resolved_cache_path,
            state_dirty=state_dirty,
        )
        if _promote_other_categories(
            other_index=other_index,
            dest_root=dest_root,
            dry_run=dry_run,
            min_new_category_count=min_new_category_count,
            counts=counts,
            custom_categories=custom_categories,
            creator_cache=creator_cache,
            creator_stats=creator_stats,
            creator_lock_count=creator_lock_count,
        ):
            state_dirty = True
    finally:
        if use_creator_cache and state_dirty and not dry_run:
            save_classifier_state(
                resolved_cache_path,
                creator_cache,
                custom_categories,
                creator_stats=creator_stats,
                base_categories=base_categories,
            )

    return counts


def _hash_and_partition_media(
    media_files: list[Path],
    use_creator_cache: bool,
    creator_cache: dict[str, str],
    creator_stats: dict[str, dict[str, object]],
) -> tuple[
    dict[Path, str],
    dict[Path, tuple[str, str | None, bool, str | None]],
    dict[str, tuple[str, str | None, str]],
    dict[Path, Path],
    list[Path],
]:
    """Hash media files and split into cached, duplicate, and pending LLM items."""
    file_hashes: dict[Path, str] = {}
    for media_path in media_files:
        try:
            file_hashes[media_path] = compute_file_hash(media_path)
        except Exception as exc:
            file_hashes[media_path] = f"err:{media_path}"
            print(f"Warning: could not hash {media_path.name}: {exc}", file=sys.stderr)

    resolved_results: dict[Path, tuple[str, str | None, bool, str | None]] = {}
    hash_to_result: dict[str, tuple[str, str | None, str]] = {}
    reserved_hashes: dict[str, Path] = {}
    duplicate_of: dict[Path, Path] = {}
    pending_gemini: list[Path] = []

    for media_path in media_files:
        fhash = file_hashes[media_path]
        creator = extract_creator(media_path) if use_creator_cache else None

        if creator and creator in creator_cache:
            category = creator_cache[creator]
            other_kind = None
            if category == "Other":
                entry = creator_stats.get(creator, {})
                raw_kind = entry.get("other_kind") if isinstance(entry, dict) else None
                other_kind = raw_kind if isinstance(raw_kind, str) else None
            resolved_results[media_path] = (category, other_kind, True, None)
            hash_to_result.setdefault(fhash, (category, other_kind, media_path.name))
            continue

        if not fhash.startswith("err:") and (fhash in hash_to_result or fhash in reserved_hashes):
            first_path = reserved_hashes.get(fhash)
            if first_path is not None:
                duplicate_of[media_path] = first_path
            else:
                category, other_kind, first_name = hash_to_result[fhash]
                resolved_results[media_path] = (category, other_kind, False, first_name)
                duplicate_of[media_path] = media_path.with_name(first_name)
            continue

        reserved_hashes[fhash] = media_path
        pending_gemini.append(media_path)

    return file_hashes, resolved_results, hash_to_result, duplicate_of, pending_gemini


def _extract_frames_parallel(
    pending_items: list[Path],
    workers: int,
    errors_by_path: dict[Path, Exception],
) -> list[tuple[Path, list[bytes]]]:
    """Extract 3 frames per video (or 1 per image) in parallel while preserving item order."""
    if not pending_items:
        return []
    path_to_frames: dict[Path, list[bytes]] = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_path = {
            executor.submit(_extract_media_frames, p): p for p in pending_items
        }
        for future in as_completed(future_to_path):
            p = future_to_path[future]
            try:
                path_to_frames[p] = future.result()
            except Exception as exc:
                errors_by_path[p] = exc
    return [(p, path_to_frames[p]) for p in pending_items if p in path_to_frames]


def _classify_batches_with_fallback(
    extracted_items: list[tuple[Path, list[bytes]]],
    batch_size: int,
    workers: int,
    client_state: dict[str, object],
    custom_categories: list[str],
    base_categories: list[str],
    rate_limiter: RateLimiter,
    maybe_switch_model: Callable[[Exception], bool],
    errors_by_path: dict[Path, Exception],
    category_hints: dict[str, str] | None = None,
    category_aliases: dict[str, str] | None = None,
) -> dict[Path, tuple[str, str | None, str]]:
    """Classify extracted 1-frame items in batches, handling rate-limit model switches."""
    pass1_results: dict[Path, tuple[str, str | None, str]] = {}
    if not extracted_items:
        return pass1_results

    pending_batches = [
        extracted_items[i : i + batch_size]
        for i in range(0, len(extracted_items), batch_size)
    ]
    while pending_batches:
        rate_limited_batches: list[list[tuple[Path, list[bytes]]]] = []
        last_rate_limit_exc: Exception | None = None
        cur_client = client_state["client"]
        cur_model = str(client_state["model"])
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_batch = {
                executor.submit(
                    classify_batch,
                    cur_client,  # type: ignore[arg-type]
                    [frames for _, frames in batch],
                    model=cur_model,
                    custom_categories=custom_categories,
                    rate_limiter=rate_limiter,
                    base_categories=base_categories,
                    category_hints=category_hints,
                    category_aliases=category_aliases,
                ): batch
                for batch in pending_batches
            }
            for future in as_completed(future_to_batch):
                batch = future_to_batch[future]
                try:
                    batch_preds = future.result()
                    for (p, _), pred in zip(batch, batch_preds):
                        pass1_results[p] = pred
                except Exception as exc:
                    if is_rate_limit_error(exc):
                        rate_limited_batches.append(batch)
                        last_rate_limit_exc = exc
                    else:
                        for p, _ in batch:
                            errors_by_path[p] = exc

        if rate_limited_batches and last_rate_limit_exc is not None:
            if maybe_switch_model(last_rate_limit_exc):
                pending_batches = rate_limited_batches
                continue
            for batch in rate_limited_batches:
                for p, _ in batch:
                    errors_by_path[p] = last_rate_limit_exc
        break
    return pass1_results


def _apply_moves_and_update_cache(
    media_files: list[Path],
    dest_root: Path,
    file_hashes: dict[Path, str],
    resolved_results: dict[Path, tuple[str, str | None, bool, str | None]],
    hash_to_result: dict[str, tuple[str, str | None, str]],
    duplicate_of: dict[Path, Path],
    errors_by_path: dict[Path, Exception],
    counts: dict[str, int],
    other_index: dict[str, list[tuple[Path, str | None]]],
    dry_run: bool,
    skip_duplicates: bool,
    use_creator_cache: bool,
    creator_cache: dict[str, str],
    creator_stats: dict[str, dict[str, object]],
    custom_categories: list[str],
    base_categories: list[str],
    creator_lock_count: int,
    cache_save_interval: int,
    resolved_cache_path: Path,
    state_dirty: bool,
) -> bool:
    """Move classified files, update counts and creator memory, and persist cache periodically."""
    processed_since_save = 0
    for i, media_path in enumerate(media_files, start=1):
        print(f"[{i}/{len(media_files)}] {media_path.name} ... ", end="", flush=True)
        if media_path in errors_by_path:
            counts["Errors"] += 1
            print(f"ERROR: {errors_by_path[media_path]}")
            continue

        fhash = file_hashes[media_path]
        if media_path in duplicate_of:
            category, other_kind, _ = hash_to_result[fhash]
            used_cache = False
            dup_name: str | None = duplicate_of[media_path].name
        else:
            category, other_kind, used_cache, dup_name = resolved_results[media_path]

        if dup_name is not None:
            counts["Duplicates"] += 1
            if skip_duplicates:
                print(f"SKIPPED (duplicate of {dup_name})")
                continue

        creator = extract_creator(media_path) if use_creator_cache else None
        tags: list[str] = []
        if used_cache:
            tags.append(f"auto: {creator}")
        if dup_name is not None:
            tags.append(f"duplicate of {dup_name}")
        if category == "Other" and other_kind:
            tags.append(f"indexed: {other_kind}")
        tag_str = f" ({', '.join(tags)})" if tags else ""

        try:
            if dry_run:
                if category == "Other" and other_kind:
                    other_index[other_kind].append((media_path, creator))
                print(f"{category}{tag_str} (dry-run)")
            else:
                dest_path = move_video(media_path, dest_root, category)
                if category == "Other" and other_kind:
                    other_index[other_kind].append((dest_path, creator))
                print(f"{category}{tag_str} -> {dest_path}")
        except Exception as exc:
            counts["Errors"] += 1
            print(f"ERROR: {exc}")
            continue

        if used_cache:
            counts["AutoClassified"] += 1
        counts[category] = counts.get(category, 0) + 1
        if creator and not used_cache and dup_name is None:
            _record_creator_classification(
                creator=creator,
                category=category,
                other_kind=other_kind,
                creator_cache=creator_cache,
                creator_stats=creator_stats,
                lock_threshold=creator_lock_count,
            )
            state_dirty = True

        processed_since_save += 1
        if (
            use_creator_cache
            and state_dirty
            and not dry_run
            and cache_save_interval > 0
            and processed_since_save >= cache_save_interval
        ):
            save_classifier_state(
                resolved_cache_path,
                creator_cache,
                custom_categories,
                creator_stats=creator_stats,
                base_categories=base_categories,
            )
            state_dirty = False
            processed_since_save = 0

    return state_dirty


def _promote_other_categories(
    other_index: dict[str, list[tuple[Path, str | None]]],
    dest_root: Path,
    dry_run: bool,
    min_new_category_count: int,
    counts: dict[str, int],
    custom_categories: list[str],
    creator_cache: dict[str, str],
    creator_stats: dict[str, dict[str, object]],
    creator_lock_count: int,
) -> bool:
    """Promote 'Other' topics meeting min_new_category_count into dedicated category folders."""
    state_dirty = False
    promoted: list[str] = []
    for kind, entries in other_index.items():
        if len(entries) < min_new_category_count:
            continue
        promoted.append(kind)
        if kind not in custom_categories:
            custom_categories.append(kind)
            state_dirty = True
        counts.setdefault(kind, 0)
        counts["Other"] = max(0, counts["Other"] - len(entries))
        counts[kind] += len(entries)

        if dry_run:
            print(
                f"New category '{kind}' detected ({len(entries)} items) "
                "-> would move from Other (dry-run)"
            )
        else:
            for file_path, creator in entries:
                if file_path.exists():
                    move_video(file_path, dest_root, kind)
                if creator:
                    entry = creator_stats.setdefault(creator, {"counts": {}, "other_kind": None})
                    c_counts = entry.setdefault("counts", {})
                    assert isinstance(c_counts, dict)
                    if c_counts.get("Other", 0) > 0:
                        c_counts["Other"] -= 1
                        if c_counts["Other"] == 0:
                            del c_counts["Other"]
                    c_counts[kind] = c_counts.get(kind, 0) + 1
                    if entry.get("other_kind") == kind:
                        entry["other_kind"] = None
                    locked = _compute_locked_category(
                        c_counts, lock_threshold=creator_lock_count
                    )
                    if locked:
                        creator_cache[creator] = locked
                    else:
                        creator_cache.pop(creator, None)
                    state_dirty = True
            print(
                f"New category '{kind}' detected ({len(entries)} items) "
                f"-> moved from Other to {dest_root / kind}"
            )

    if not dry_run and promoted:
        other_dir = dest_root / "Other"
        if other_dir.is_dir() and not any(other_dir.iterdir()):
            other_dir.rmdir()

    if other_index:
        other_index.clear()
        print(
            f"Cleanup: cleared temporary index; remembered {len(custom_categories)} "
            f"custom category(ies) and {len(creator_cache)} locked creator(s)."
        )
    return state_dirty


def _format_settings_summary(
    config: dict[str, object],
    dest_root: Path,
) -> str:
    categories = get_active_categories(dest_root)
    cat_display = ", ".join([*categories, "Other"])
    dest_display = config.get("dest") or f"{config['source']} (same as source)"
    model_display = config.get("model") or f"auto ({PROVIDER_DEFAULT_MODELS.get(str(config.get('provider', 'gemini')), 'gemini-2.5-flash')})"
    lines = [
        "\n=== Current Settings ===",
        f"  1. Source folder    : {config['source']}",
        f"  2. Dest folder      : {dest_display}",
        f"  3. Provider         : {config['provider']}",
        f"  4. Model            : {model_display}",
        f"  5. Min new category : {config['min_new_category']}",
        f"  6. Batch size       : {config['batch_size']}",
        f"  7. Workers          : {config['workers']}",
        f"  8. Delay (sec)      : {config['delay']}",
        f"  9. Dry run          : {config['dry_run']}",
        f" 10. Skip duplicates  : {config['skip_duplicates']}",
        f" 11. Creator cache    : {config['use_creator_cache']}",
        f"  Active categories   : {cat_display}",
    ]
    return "\n".join(lines)


def _prompt_change_settings(
    config: dict[str, object],
    config_path: Path | None = None,
) -> None:
    while True:
        dest_root = Path(str(config["dest"] or config["source"])).expanduser().resolve()
        print(_format_settings_summary(config, dest_root))
        choice = input(
            "\nEnter setting number (1-11) to change, or Enter to go back: "
        ).strip()
        if not choice:
            return
        if choice == "1":
            val = input(f"Source folder [{config['source']}]: ").strip()
            if val:
                config["source"] = str(Path(val).expanduser())
        elif choice == "2":
            val = input(f"Dest folder (or 'same') [{config['dest'] or 'same'}]: ").strip()
            if val.lower() == "same":
                config["dest"] = None
            elif val:
                config["dest"] = str(Path(val).expanduser())
        elif choice == "3":
            val = input(
                "Provider (auto, gemini, openai, anthropic, openrouter, groq, openai-compatible) "
                f"[{config['provider']}]: "
            ).strip().lower()
            if val in ("auto", "gemini", "openai", "anthropic", "openrouter", "groq", "openai-compatible"):
                config["provider"] = val
        elif choice == "4":
            print("Selectable Gemini Flash models:")
            for idx, m in enumerate(GEMINI_FREE_FLASH_MODELS, start=1):
                print(f"  {idx}. {m}")
            val = input(
                f"Enter 1-{len(GEMINI_FREE_FLASH_MODELS)}, model ID, or 'auto' [{config['model'] or 'auto'}]: "
            ).strip()
            if val.lower() == "auto":
                config["model"] = None
            elif val.isdigit() and 1 <= int(val) <= len(GEMINI_FREE_FLASH_MODELS):
                config["model"] = GEMINI_FREE_FLASH_MODELS[int(val) - 1]
            elif val:
                config["model"] = val
        elif choice == "5":
            val = input(f"Min items to create new category [{config['min_new_category']}]: ").strip()
            if val.isdigit() and int(val) >= 1:
                config["min_new_category"] = int(val)
        elif choice == "6":
            val = input(f"Batch size [{config['batch_size']}]: ").strip()
            if val.isdigit() and int(val) >= 1:
                config["batch_size"] = int(val)
        elif choice == "7":
            val = input(f"Workers [{config['workers']}]: ").strip()
            if val.isdigit() and int(val) >= 1:
                config["workers"] = int(val)
        elif choice == "8":
            val = input(f"Delay in seconds [{config['delay']}]: ").strip()
            try:
                if val and float(val) >= 0:
                    config["delay"] = float(val)
            except ValueError:
                pass
        elif choice == "9":
            config["dry_run"] = not bool(config["dry_run"])
        elif choice == "10":
            config["skip_duplicates"] = not bool(config["skip_duplicates"])
        elif choice == "11":
            config["use_creator_cache"] = not bool(config["use_creator_cache"])
        else:
            print("Invalid selection.")
            continue
        save_user_config(config, config_path)
        print("Settings saved.")


def _prompt_manage_categories(dest_root: Path) -> None:
    while True:
        categories = get_active_categories(dest_root)
        category_hints, _ = load_category_rules(dest_root)
        hint_lookup = {k.lower(): v for k, v in category_hints.items()}
        print("\n=== Manage Categories ===")
        for idx, cat in enumerate(categories, start=1):
            hint_str = f" [hint: {hint_lookup[cat.lower()]}]" if cat.lower() in hint_lookup else ""
            print(f"  {idx}. {cat}{hint_str}")
        print("  (Fallback 'Other' is always kept)")
        print("\nOptions: [1] Rename  [2] Combine  [3] Remove  [4] Add  [5] Edit hint  [Enter] Back")
        action = input("Choose action: ").strip()
        if not action:
            return
        try:
            if action == "1":
                src = input("Category name or number to rename: ").strip()
                if src.isdigit() and 1 <= int(src) <= len(categories):
                    src = categories[int(src) - 1]
                new_name = input("New category name: ").strip()
                raw_hint = input("Optional short AI hint/rule (Enter to keep/skip): ").strip()
                moved = rename_category(
                    dest_root,
                    src,
                    new_name,
                    hint=raw_hint if raw_hint else None,
                )
                print(f"Renamed '{src}' -> '{new_name}' (moved {moved} file(s)).")
            elif action == "2":
                raw_sources = input(
                    "Categories to combine (comma-separated names or numbers): "
                ).strip()
                sources: list[str] = []
                for part in raw_sources.split(","):
                    p = part.strip()
                    if not p:
                        continue
                    if p.isdigit() and 1 <= int(p) <= len(categories):
                        sources.append(categories[int(p) - 1])
                    else:
                        sources.append(p)
                target = input("Target category name (existing or new): ").strip()
                if sources and target:
                    raw_hint = input("Optional short AI hint/rule (Enter to skip): ").strip()
                    moved = combine_categories(
                        dest_root,
                        sources,
                        target,
                        hint=raw_hint if raw_hint else None,
                    )
                    print(f"Combined {sources} into '{target}' (moved {moved} file(s)).")
            elif action == "3":
                target = input("Category name or number to remove: ").strip()
                if target.isdigit() and 1 <= int(target) <= len(categories):
                    target = categories[int(target) - 1]
                moved = remove_category(dest_root, target, move_to_other=True)
                print(f"Removed '{target}' (moved {moved} file(s) to Other).")
            elif action == "4":
                new_name = input("New category name: ").strip()
                if new_name:
                    raw_hint = input("Optional short AI hint/rule (Enter to skip): ").strip()
                    added = add_category(dest_root, new_name, hint=raw_hint if raw_hint else None)
                    status = "Added" if added else "Updated"
                    print(f"{status} category '{normalize_kind(new_name) or new_name}'.")
            elif action == "5":
                target = input("Category name or number to edit hint: ").strip()
                if target.isdigit() and 1 <= int(target) <= len(categories):
                    target = categories[int(target) - 1]
                raw_hint = input("Short AI hint/rule (leave blank to clear): ").strip()
                set_category_hint(dest_root, target, raw_hint if raw_hint else None)
                print(f"Updated hint for '{target}'.")
            else:
                print("Invalid option.")
        except Exception as exc:
            print(f"Error: {exc}")


def show_startup_menu(
    config: dict[str, object],
    config_path: Path | None = None,
) -> bool:
    """Show current settings and allow changing settings, managing categories, or starting.
    Returns True to start classification, False to quit.
    """
    while True:
        dest_root = Path(str(config["dest"] or config["source"])).expanduser().resolve()
        print(_format_settings_summary(config, dest_root))
        print("\n[1] Start classification  [2] Change settings  [3] Manage categories  [4] Quit")
        choice = input("Select an option (1-4) [1]: ").strip() or "1"
        if choice == "1":
            return True
        if choice == "2":
            _prompt_change_settings(config, config_path)
        elif choice == "3":
            _prompt_manage_categories(dest_root)
        elif choice == "4":
            return False
        else:
            print("Invalid choice.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classify reels and images into Study, Fashion, Exercise, or Other using OpenCV + Vision LLMs."
    )
    parser.add_argument(
        "-s",
        "--source",
        type=Path,
        default=None,
        help="Folder containing reels and images (default: remembered or ~/Downloads)",
    )
    parser.add_argument(
        "-d",
        "--dest",
        type=Path,
        default=None,
        help="Destination root for category subfolders (default: remembered or same as --source)",
    )
    parser.add_argument(
        "--provider",
        default=None,
        choices=["auto", "gemini", "openai", "anthropic", "openrouter", "groq", "openai-compatible"],
        help="LLM provider to use (default: remembered or auto-detect)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model ID (default: remembered or provider default)",
    )
    parser.add_argument(
        "--dry-run",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Classify files without moving any",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=None,
        help="Minimum seconds between API calls (default: remembered or 0.5)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help=f"Number of items per batch request (default: remembered or {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help=f"Number of parallel worker threads (default: remembered or {DEFAULT_WORKERS})",
    )
    parser.add_argument(
        "--skip-duplicates",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Skip moving duplicate files (by SHA-256) instead of moving them to the same category",
    )
    parser.add_argument(
        "--min-new-category",
        type=int,
        default=None,
        help="Minimum number of matching 'Other' items required to create a new category folder (default: remembered or 2)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="API key override for the selected provider (or GEMINI_API_KEY / GOOGLE_API_KEY)",
    )
    parser.add_argument(
        "--openai-api-key",
        default=None,
        help="OpenAI API key (overrides OPENAI_API_KEY)",
    )
    parser.add_argument(
        "--anthropic-api-key",
        default=None,
        help="Anthropic API key (overrides ANTHROPIC_API_KEY)",
    )
    parser.add_argument(
        "--openrouter-api-key",
        default=None,
        help="OpenRouter API key (overrides OPENROUTER_API_KEY)",
    )
    parser.add_argument(
        "--groq-api-key",
        default=None,
        help="Groq API key (overrides GROQ_API_KEY)",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Custom OpenAI-compatible base URL (for --provider openai-compatible)",
    )
    parser.add_argument(
        "--cache",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable creator-based auto-classification cache (--no-cache to disable)",
    )
    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Skip the interactive startup menu and start immediately with current/remembered settings",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List selectable Gemini Flash models (and other provider defaults) and exit",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv)

    if args.list_models:
        gemini_key = args.api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        gemini_client = genai.Client(api_key=gemini_key) if gemini_key else None
        print("Selectable Gemini Flash models (free-tier defaults + API):")
        for idx, m in enumerate(list_gemini_flash_models(gemini_client), start=1):
            print(f"  {idx}. {m}")
        print("\nOther provider defaults:")
        for prov, m in PROVIDER_DEFAULT_MODELS.items():
            if prov != "gemini":
                print(f"  {prov}: {m}")
        return 0

    config = load_user_config()
    config_changed = False
    if args.source is not None:
        config["source"] = str(args.source.expanduser().resolve())
        config_changed = True
    if args.dest is not None:
        config["dest"] = str(args.dest.expanduser().resolve())
        config_changed = True
    if args.provider is not None:
        config["provider"] = args.provider
        config_changed = True
    if args.model is not None:
        config["model"] = args.model
        config_changed = True
    if args.delay is not None:
        config["delay"] = max(0.0, float(args.delay))
        config_changed = True
    if args.batch_size is not None:
        config["batch_size"] = max(1, int(args.batch_size))
        config_changed = True
    if args.workers is not None:
        config["workers"] = max(1, int(args.workers))
        config_changed = True
    if args.min_new_category is not None:
        config["min_new_category"] = max(1, int(args.min_new_category))
        config_changed = True
    if args.dry_run is not None:
        config["dry_run"] = bool(args.dry_run)
        config_changed = True
    if args.skip_duplicates is not None:
        config["skip_duplicates"] = bool(args.skip_duplicates)
        config_changed = True
    if args.cache is not None:
        config["use_creator_cache"] = bool(args.cache)
        config_changed = True
    if args.base_url is not None:
        config["base_url"] = args.base_url
        config_changed = True

    if config_changed:
        save_user_config(config)

    if sys.stdin.isatty() and not args.yes:
        if not show_startup_menu(config):
            return 0

    source_dir = Path(str(config["source"])).expanduser().resolve()
    dest_root = (
        Path(str(config["dest"])).expanduser().resolve()
        if config.get("dest")
        else source_dir
    )

    if not source_dir.is_dir():
        print(f"Error: Source folder does not exist: {source_dir}", file=sys.stderr)
        return 1

    provider = str(config.get("provider") or "auto")
    configured_model = config.get("model")
    configured_model_str = str(configured_model) if configured_model else None
    configured_base_url = str(config["base_url"]) if config.get("base_url") else None

    env_and_explicit_keys = _resolve_api_keys(
        openai_key=args.openai_api_key,
        anthropic_key=args.anthropic_api_key,
        openrouter_key=args.openrouter_api_key,
        groq_key=args.groq_api_key,
    )

    if provider == "auto":
        inferred = infer_provider_from_model(configured_model_str) if configured_model_str else None
        if configured_base_url:
            provider = "openai-compatible"
        elif inferred and (inferred in env_and_explicit_keys or args.api_key):
            provider = inferred
        else:
            for candidate in ("gemini", "openai", "anthropic", "openrouter", "groq"):
                if candidate in env_and_explicit_keys:
                    provider = candidate
                    break
            else:
                provider = inferred or "gemini"

    provider_keys = _resolve_api_keys(
        gemini_key=args.api_key if provider == "gemini" else None,
        openai_key=args.openai_api_key or (args.api_key if provider == "openai" else None),
        anthropic_key=args.anthropic_api_key or (args.api_key if provider == "anthropic" else None),
        openrouter_key=args.openrouter_api_key or (args.api_key if provider == "openrouter" else None),
        groq_key=args.groq_api_key or (args.api_key if provider == "groq" else None),
    )

    active_api_key = args.api_key or provider_keys.get(provider)
    if not active_api_key and provider != "openai-compatible":
        print(
            f"Error: Missing API key for provider '{provider}'. "
            "Set GEMINI_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY, OPENROUTER_API_KEY, or GROQ_API_KEY "
            "in .env/environment, or pass --api-key / --<provider>-api-key.",
            file=sys.stderr,
        )
        return 1

    if provider == "openai-compatible" and not configured_base_url:
        print("Error: --base-url is required when using --provider openai-compatible.", file=sys.stderr)
        return 1

    active_model = configured_model_str or PROVIDER_DEFAULT_MODELS.get(provider, "gemini-2.5-flash")
    client = build_client_for_provider(
        provider=provider,
        api_key=active_api_key or "no-key",
        base_url=configured_base_url,
    )

    def _on_rate_limit(cur_model: str, exc: Exception) -> str | None:
        chosen = prompt_model_change(
            cur_model,
            exc,
            available_models=list_gemini_flash_models(client),
        )
        if chosen and chosen != cur_model:
            config["model"] = chosen
            save_user_config(config)
        return chosen

    counts = process_folder(
        source_dir=source_dir,
        dest_root=dest_root,
        client=client,
        model=active_model,
        dry_run=bool(config["dry_run"]),
        delay=float(config["delay"]),
        use_creator_cache=bool(config["use_creator_cache"]),
        batch_size=int(config["batch_size"]),
        workers=int(config["workers"]),
        skip_duplicates=bool(config["skip_duplicates"]),
        min_new_category_count=max(1, int(config["min_new_category"])),
        on_rate_limit=_on_rate_limit if sys.stdin.isatty() else None,
        provider_keys=provider_keys,
        base_url=configured_base_url,
    )

    print("\nSummary:")
    for key, val in counts.items():
        print(f"  {key}: {val}")
    return 0 if counts["Errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
