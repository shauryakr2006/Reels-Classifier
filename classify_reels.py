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
from pathlib import Path

import cv2
import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import types

DEFAULT_CATEGORIES = ("Study", "Fashion", "Exercise", "Other")
CATEGORIES = DEFAULT_CATEGORIES
CATEGORY_MAP = {c.lower(): c for c in DEFAULT_CATEGORIES}

SINGLE_FRAME_POSITION = (0.50,)
SINGLE_FRAME_MAX_DIM = 512
FRAME_POSITIONS = (0.20, 0.50, 0.80)
MULTI_FRAME_MAX_DIM = 768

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

SUGGESTED_MODELS_PROMPT = (
    "gemini-2.5-flash-lite, gemini-2.0-flash, gpt-4o-mini, claude-3-5-haiku-latest"
)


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


def extract_image_bytes(image_path: Path, max_dim: int = SINGLE_FRAME_MAX_DIM) -> list[bytes]:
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


def normalize_kind(raw_kind: str | None) -> str | None:
    """Normalize a sub-kind label for 'Other' media into a safe Title-Case folder name."""
    if not raw_kind:
        return None
    cleaned = re.sub(r'[<>:"/\\|?*.,!;\[\](){}]', " ", raw_kind)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return None
    words = cleaned.split()[:2]
    candidate = " ".join(w.capitalize() for w in words)
    if candidate.lower() in INVALID_KIND_NAMES or candidate.lower() in CATEGORY_MAP:
        return None
    return candidate


def _active_category_map(custom_categories: list[str] | tuple[str, ...] = ()) -> dict[str, str]:
    active_map = dict(CATEGORY_MAP)
    for cat in custom_categories:
        active_map[cat.lower()] = cat
    return active_map


def build_classification_prompt(custom_categories: list[str] | tuple[str, ...] = ()) -> str:
    """Build classification prompt including any learned custom categories."""
    if not custom_categories:
        return CLASSIFICATION_PROMPT
    all_before_other = ["Study", "Fashion", "Exercise", *custom_categories]
    joined = ", ".join(all_before_other)
    return (
        f"Classify this media into exactly one category: {joined}, or Other. "
        "If Other, provide a 1-2 word topic in other_topic (for example, 'Cooking'). "
        "Set confidence to 'high' if clear, or 'low' if ambiguous."
    )


def build_batch_prompt(
    item_count: int,
    custom_categories: list[str] | tuple[str, ...] = (),
) -> str:
    """Build prompt for classifying multiple numbered media items in one request."""
    all_before_other = ["Study", "Fashion", "Exercise", *custom_categories]
    joined = ", ".join(all_before_other)
    return (
        f"Classify each of the {item_count} numbered media items (1 to {item_count}) into exactly one "
        f"category: {joined}, or Other. "
        "Return a JSON array with one object per item: "
        "{index, category, other_topic, confidence}. "
        "If category is Other, set other_topic to a 1-2 word topic (e.g. 'Cooking'); otherwise null. "
        "Set confidence to 'high' if clear, or 'low' if ambiguous."
    )


def _resolve_structured_fields(
    raw_category: str | None,
    raw_other_topic: str | None,
    raw_confidence: str | None,
    custom_categories: list[str] | tuple[str, ...] = (),
) -> tuple[str, str | None, str]:
    active_map = _active_category_map(custom_categories)
    confidence = "low" if str(raw_confidence or "").strip().lower() == "low" else "high"

    cat_text = str(raw_category or "").strip()
    other_match = re.match(r"^other\s*[:\-–—]\s*(.+)$", cat_text, flags=re.IGNORECASE)
    if other_match:
        kind = normalize_kind(other_match.group(1))
        if kind and kind.lower() in active_map:
            return active_map[kind.lower()], None, confidence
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
        if kind and kind.lower() in active_map:
            return active_map[kind.lower()], None, confidence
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
                )
        except json.JSONDecodeError:
            pass

    active_map = _active_category_map(custom_categories)
    other_match = re.match(r"^other\s*[:\-–—]\s*(.+)$", stripped, flags=re.IGNORECASE)
    if other_match:
        kind = normalize_kind(other_match.group(1))
        if kind and kind.lower() in active_map:
            return active_map[kind.lower()], None, "high"
        return "Other", kind, "high"

    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", stripped).strip().lower()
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
            )

    if len(results_by_index) != expected_count:
        return None

    return [results_by_index[i] for i in range(1, expected_count + 1)]


def normalize_category(raw_text: str | None) -> str:
    """Normalize model output into one of the allowed categories."""
    if not raw_text:
        return "Other"
    cleaned = re.sub(r"[^a-zA-Z]", " ", raw_text).strip().lower()
    for token in cleaned.split():
        if token in CATEGORY_MAP:
            return CATEGORY_MAP[token]
    return "Other"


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
                return types.SimpleNamespace(text=text) if hasattr(types, "SimpleNamespace") else type("Resp", (), {"text": text})()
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
) -> tuple[str, str | None, str]:
    """Send sampled frames to Gemini/provider with structured JSON output and return (category, other_kind, confidence)."""
    prompt = build_classification_prompt(custom_categories)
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
        response.text, custom_categories=custom_categories
    )


def classify_frames(
    client: genai.Client,
    frames: list[bytes],
    model: str = "gemini-2.5-flash",
    max_retries: int = 3,
    custom_categories: list[str] | tuple[str, ...] = (),
    rate_limiter: RateLimiter | None = None,
) -> tuple[str, str | None]:
    """Send sampled frames to Gemini and return (category, optional_other_kind)."""
    category, other_kind, _ = classify_frames_with_confidence(
        client=client,
        frames=frames,
        model=model,
        max_retries=max_retries,
        custom_categories=custom_categories,
        rate_limiter=rate_limiter,
    )
    return category, other_kind


def classify_batch(
    client: genai.Client,
    batch_frames: list[list[bytes]],
    model: str = "gemini-2.5-flash",
    max_retries: int = 3,
    custom_categories: list[str] | tuple[str, ...] = (),
    rate_limiter: RateLimiter | None = None,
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
            )
        ]

    contents: list[object] = []
    for idx, frames in enumerate(batch_frames, start=1):
        contents.append(f"{idx}:")
        for frame_bytes in frames:
            contents.append(types.Part.from_bytes(data=frame_bytes, mime_type="image/jpeg"))
    prompt = build_batch_prompt(len(batch_frames), custom_categories=custom_categories)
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

    # Support {"categories": ..., "creators": ..., "creator_stats": ...} and legacy flat {creator: category}
    if "creators" in raw or "categories" in raw or "creator_stats" in raw:
        raw_categories = raw.get("categories", [])
        if isinstance(raw_categories, list):
            seen_lower = set(CATEGORY_MAP.keys())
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

    valid_map = _active_category_map(custom_categories)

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
) -> None:
    """Atomically persist creator mappings, creator stats, and learned categories."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "categories": sorted(set(custom_categories), key=str.lower),
        "creators": dict(sorted(creators.items())),
    }
    if creator_stats is not None:
        payload["creator_stats"] = dict(sorted(creator_stats.items()))

    serialized = json.dumps(payload, indent=2) + "\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=cache_path.parent,
            prefix=f"{cache_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(serialized)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, cache_path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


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


def _extract_single_frame(media_path: Path) -> list[bytes]:
    if media_path.suffix.lower() in VIDEO_EXTENSIONS:
        return extract_frames(
            media_path,
            positions=SINGLE_FRAME_POSITION,
            max_dim=SINGLE_FRAME_MAX_DIM,
        )
    return extract_image_bytes(media_path, max_dim=SINGLE_FRAME_MAX_DIM)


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
    counts: dict[str, int] = {c: 0 for c in CATEGORIES}
    counts["AutoClassified"] = 0
    counts["Duplicates"] = 0
    counts["Errors"] = 0

    if not media_files:
        print(f"No supported video or image files found in {source_dir}")
        return counts

    resolved_cache_path = cache_path or (dest_root / CREATOR_CACHE_FILENAME)
    if use_creator_cache:
        creator_cache, custom_categories, creator_stats = load_classifier_state(
            dest_root, resolved_cache_path, lock_threshold=creator_lock_count
        )
    else:
        creator_cache, custom_categories, creator_stats = {}, [], {}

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

    # 1. Hash all files upfront for deduplication
    file_hashes: dict[Path, str] = {}
    for media_path in media_files:
        try:
            file_hashes[media_path] = compute_file_hash(media_path)
        except Exception as exc:
            file_hashes[media_path] = f"err:{media_path}"
            print(f"Warning: could not hash {media_path.name}: {exc}", file=sys.stderr)

    # 2. Partition into cached, duplicate, and needs-Gemini
    resolved_results: dict[Path, tuple[str, str | None, bool, str | None]] = {}
    hash_to_result: dict[str, tuple[str, str | None, str]] = {}
    duplicate_of: dict[Path, str] = {}
    pending_gemini: list[Path] = []
    errors_by_path: dict[Path, Exception] = {}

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

        if fhash in hash_to_result and not fhash.startswith("err:"):
            category, other_kind, first_name = hash_to_result[fhash]
            resolved_results[media_path] = (category, other_kind, False, first_name)
            duplicate_of[media_path] = first_name
            continue

        # Reserve hash so subsequent identical files in the same run wait for this one
        hash_to_result[fhash] = ("Other", None, media_path.name)
        pending_gemini.append(media_path)

    # 3. Extract 1 frame (middle 50% at 512px) in parallel & classify in batches
    rate_limiter = RateLimiter(delay)
    effective_workers = max(1, workers)
    effective_batch_size = max(1, batch_size)

    extracted_items: list[tuple[Path, list[bytes]]] = []
    if pending_gemini:
        with ThreadPoolExecutor(max_workers=effective_workers) as executor:
            future_to_path = {
                executor.submit(_extract_single_frame, p): p for p in pending_gemini
            }
            path_to_frames: dict[Path, list[bytes]] = {}
            for future in as_completed(future_to_path):
                p = future_to_path[future]
                try:
                    path_to_frames[p] = future.result()
                except Exception as exc:
                    errors_by_path[p] = exc
            for p in pending_gemini:
                if p in path_to_frames:
                    extracted_items.append((p, path_to_frames[p]))

    active_model = model
    active_client: genai.Client | ProviderClient = client
    resolved_keys = provider_keys if provider_keys is not None else _resolve_api_keys()

    def _maybe_switch_model(exc: Exception) -> bool:
        nonlocal active_model, active_client
        if on_rate_limit is None:
            return False
        if on_rate_limit is prompt_model_change:
            new_model = prompt_model_change(
                active_model,
                exc,
                available_models=list_gemini_flash_models(active_client),
            )
        else:
            new_model = on_rate_limit(active_model, exc)
        if not new_model or new_model == active_model:
            return False
        new_provider = infer_provider_from_model(new_model)
        if new_provider and new_provider in resolved_keys:
            active_client = build_client_for_provider(
                provider=new_provider,
                api_key=resolved_keys[new_provider],
                base_url=base_url if new_provider == "openai-compatible" else None,
            )
            print(f"Switched provider to '{new_provider}' and model to '{new_model}'.")
        else:
            print(f"Switched model to '{new_model}'.")
        active_model = new_model
        return True

    pass1_results: dict[Path, tuple[str, str | None, str]] = {}
    if extracted_items:
        pending_batches = [
            extracted_items[i : i + effective_batch_size]
            for i in range(0, len(extracted_items), effective_batch_size)
        ]
        while pending_batches:
            rate_limited_batches: list[list[tuple[Path, list[bytes]]]] = []
            last_rate_limit_exc: Exception | None = None
            with ThreadPoolExecutor(max_workers=effective_workers) as executor:
                future_to_batch = {
                    executor.submit(
                        classify_batch,
                        active_client,
                        [frames for _, frames in batch],
                        model=active_model,
                        custom_categories=custom_categories,
                        rate_limiter=rate_limiter,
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
                if _maybe_switch_model(last_rate_limit_exc):
                    pending_batches = rate_limited_batches
                    continue
                for batch in rate_limited_batches:
                    for p, _ in batch:
                        errors_by_path[p] = last_rate_limit_exc
            break

    # 4. Escalate unsure videos (Other or low confidence) to 3 frames at 768px
    escalate_videos: list[Path] = [
        p
        for p, (cat, _, conf) in pass1_results.items()
        if p.suffix.lower() in VIDEO_EXTENSIONS and (cat == "Other" or conf == "low")
    ]

    if escalate_videos:
        def _classify_3_frames(
            video_path: Path,
            cur_client: genai.Client | ProviderClient,
            cur_model: str,
        ) -> tuple[str, str | None, str]:
            frames = extract_frames(
                video_path, positions=FRAME_POSITIONS, max_dim=MULTI_FRAME_MAX_DIM
            )
            return classify_frames_with_confidence(
                client=cur_client,
                frames=frames,
                model=cur_model,
                custom_categories=custom_categories,
                rate_limiter=rate_limiter,
            )

        pending_escalations = list(escalate_videos)
        while pending_escalations:
            rate_limited_videos: list[Path] = []
            last_rate_limit_exc = None
            with ThreadPoolExecutor(max_workers=effective_workers) as executor:
                future_to_path = {
                    executor.submit(_classify_3_frames, p, active_client, active_model): p
                    for p in pending_escalations
                }
                for future in as_completed(future_to_path):
                    p = future_to_path[future]
                    try:
                        pass1_results[p] = future.result()
                    except Exception as exc:
                        if is_rate_limit_error(exc):
                            rate_limited_videos.append(p)
                            last_rate_limit_exc = exc
                        else:
                            errors_by_path[p] = exc

            if rate_limited_videos and last_rate_limit_exc is not None:
                if _maybe_switch_model(last_rate_limit_exc):
                    pending_escalations = rate_limited_videos
                    continue
                for p in rate_limited_videos:
                    errors_by_path[p] = last_rate_limit_exc
            break

    for p, (cat, other_kind, _) in pass1_results.items():
        if p not in errors_by_path:
            resolved_results[p] = (cat, other_kind, False, None)
            hash_to_result[file_hashes[p]] = (cat, other_kind, p.name)

    # 5. Apply moves, update creator memory, and save cache incrementally
    try:
        for i, media_path in enumerate(media_files, start=1):
            print(f"[{i}/{len(media_files)}] {media_path.name} ... ", end="", flush=True)
            if media_path in errors_by_path:
                counts["Errors"] += 1
                print(f"ERROR: {errors_by_path[media_path]}")
                continue

            fhash = file_hashes[media_path]
            if media_path in duplicate_of:
                first_name = duplicate_of[media_path]
                category, other_kind, _ = hash_to_result[fhash]
                used_cache = False
                dup_name: str | None = first_name
            else:
                category, other_kind, used_cache, dup_name = resolved_results[media_path]

            if dup_name is not None:
                counts["Duplicates"] += 1
                if skip_duplicates:
                    print(f"SKIPPED (duplicate of {dup_name})")
                    continue

            if used_cache:
                counts["AutoClassified"] += 1

            creator = extract_creator(media_path) if use_creator_cache else None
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

            counts[category] = counts.get(category, 0) + 1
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
                )
                state_dirty = False
                processed_since_save = 0

        # 6. Promote any 'Other' kind with multiple items into a dedicated category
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
    finally:
        if use_creator_cache and state_dirty and not dry_run:
            save_classifier_state(
                resolved_cache_path,
                creator_cache,
                custom_categories,
                creator_stats=creator_stats,
            )

    return counts


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classify reels and images into Study, Fashion, Exercise, or Other using OpenCV + Gemini 2.5 Flash."
    )
    parser.add_argument(
        "-s",
        "--source",
        type=Path,
        default=Path.home() / "Downloads",
        help="Folder containing reels and images (default: ~/Downloads)",
    )
    parser.add_argument(
        "-d",
        "--dest",
        type=Path,
        default=None,
        help="Destination root for category subfolders (default: same as --source)",
    )
    parser.add_argument(
        "--provider",
        default="auto",
        choices=["auto", "gemini", "openai", "anthropic", "openrouter", "groq", "openai-compatible"],
        help="LLM provider to use (default: auto-detect from --model or available API keys)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model ID (default: provider default, e.g. gemini-2.5-flash, gpt-4o-mini, claude-3-5-haiku-latest)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Classify files without moving any",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="Minimum seconds between API calls (default: 0.5)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Number of items per Gemini batch request (default: {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Number of parallel worker threads (default: {DEFAULT_WORKERS})",
    )
    parser.add_argument(
        "--skip-duplicates",
        action="store_true",
        help="Skip moving duplicate files (by SHA-256) instead of moving them to the same category",
    )
    parser.add_argument(
        "--min-new-category",
        type=int,
        default=2,
        help="Minimum number of matching 'Other' items required to create a new category folder (default: 2)",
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
        "--no-cache",
        action="store_true",
        help="Disable creator-based auto-classification cache",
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

    source_dir = args.source.expanduser().resolve()
    dest_root = args.dest.expanduser().resolve() if args.dest else source_dir

    if not source_dir.is_dir():
        print(f"Error: Source folder does not exist: {source_dir}", file=sys.stderr)
        return 1

    provider_keys = _resolve_api_keys(
        gemini_key=args.api_key if args.provider in ("auto", "gemini") else None,
        openai_key=args.openai_api_key or (args.api_key if args.provider == "openai" else None),
        anthropic_key=args.anthropic_api_key or (args.api_key if args.provider == "anthropic" else None),
        openrouter_key=args.openrouter_api_key or (args.api_key if args.provider == "openrouter" else None),
        groq_key=args.groq_api_key or (args.api_key if args.provider == "groq" else None),
    )

    provider = args.provider
    if provider == "auto":
        inferred = infer_provider_from_model(args.model) if args.model else None
        if args.base_url:
            provider = "openai-compatible"
        elif inferred and inferred in provider_keys:
            provider = inferred
        elif inferred and args.api_key:
            provider = inferred
        else:
            for candidate in ("gemini", "openai", "anthropic", "openrouter", "groq"):
                if candidate in provider_keys:
                    provider = candidate
                    break
            else:
                provider = inferred or "gemini"

    active_api_key = args.api_key or provider_keys.get(provider)
    if not active_api_key and provider != "openai-compatible":
        print(
            f"Error: Missing API key for provider '{provider}'. "
            "Set GEMINI_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY, OPENROUTER_API_KEY, or GROQ_API_KEY "
            "in .env/environment, or pass --api-key / --<provider>-api-key.",
            file=sys.stderr,
        )
        return 1

    if provider == "openai-compatible" and not args.base_url:
        print("Error: --base-url is required when using --provider openai-compatible.", file=sys.stderr)
        return 1

    active_model = args.model or PROVIDER_DEFAULT_MODELS.get(provider, "gemini-2.5-flash")
    client = build_client_for_provider(
        provider=provider,
        api_key=active_api_key or "no-key",
        base_url=args.base_url,
    )
    counts = process_folder(
        source_dir=source_dir,
        dest_root=dest_root,
        client=client,
        model=active_model,
        dry_run=args.dry_run,
        delay=args.delay,
        use_creator_cache=not args.no_cache,
        batch_size=args.batch_size,
        workers=args.workers,
        skip_duplicates=args.skip_duplicates,
        min_new_category_count=max(1, args.min_new_category),
        on_rate_limit=prompt_model_change if sys.stdin.isatty() else None,
        provider_keys=provider_keys,
        base_url=args.base_url,
    )

    print("\nSummary:")
    for key, val in counts.items():
        print(f"  {key}: {val}")
    return 0 if counts["Errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
