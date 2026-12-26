"""Classify downloaded .mp4 reels into Study, Fashion, Exercise, or Other using OpenCV + Gemini 2.5 Flash."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import time
from pathlib import Path

import cv2
from dotenv import load_dotenv
from google import genai
from google.genai import types

CATEGORIES = ("Study", "Fashion", "Exercise", "Other")
CATEGORY_MAP = {c.lower(): c for c in CATEGORIES}
FRAME_POSITIONS = (0.20, 0.50, 0.80)
VIDEO_EXTENSIONS = {".mp4"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SUPPORTED_EXTENSIONS = VIDEO_EXTENSIONS | IMAGE_EXTENSIONS
CLASSIFICATION_PROMPT = (
    "Classify this media into exactly one word: Study, Fashion, Exercise, or Other."
)


def extract_frames(
    video_path: Path,
    positions: tuple[float, ...] = FRAME_POSITIONS,
    max_dim: int = 768,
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


def extract_image_bytes(image_path: Path, max_dim: int = 768) -> list[bytes]:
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


def normalize_category(raw_text: str | None) -> str:
    """Normalize model output into one of the allowed categories."""
    if not raw_text:
        return "Other"
    cleaned = re.sub(r"[^a-zA-Z]", " ", raw_text).strip().lower()
    for token in cleaned.split():
        if token in CATEGORY_MAP:
            return CATEGORY_MAP[token]
    return "Other"


def classify_frames(
    client: genai.Client,
    frames: list[bytes],
    model: str = "gemini-2.5-flash",
    max_retries: int = 3,
) -> str:
    """Send sampled frames to Gemini and return one of: Study, Fashion, Exercise, Other."""
    contents: list[object] = [
        types.Part.from_bytes(data=frame_bytes, mime_type="image/jpeg")
        for frame_bytes in frames
    ]
    contents.append(CLASSIFICATION_PROMPT)

    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(temperature=0.0),
            )
            return normalize_category(response.text)
        except Exception as exc:
            last_error = exc
            msg = str(exc).lower()
            is_rate_limit = "429" in msg or "resource_exhausted" in msg or "quota" in msg
            if is_rate_limit and attempt < max_retries - 1:
                wait_seconds = 5 * (2**attempt)
                print(f"  Rate limited; retrying in {wait_seconds}s...", file=sys.stderr)
                time.sleep(wait_seconds)
                continue
            raise

    raise RuntimeError(f"Classification failed: {last_error}")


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


def find_media_files(source_dir: Path) -> list[Path]:
    """Return sorted supported video and image files directly inside source_dir."""
    return sorted(
        p
        for p in source_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def process_folder(
    source_dir: Path,
    dest_root: Path,
    client: genai.Client,
    model: str = "gemini-2.5-flash",
    dry_run: bool = False,
    delay: float = 0.5,
) -> dict[str, int]:
    """Classify and optionally move all supported videos and images in source_dir."""
    media_files = find_media_files(source_dir)
    counts = {c: 0 for c in CATEGORIES}
    counts["Errors"] = 0

    if not media_files:
        print(f"No supported video or image files found in {source_dir}")
        return counts

    print(f"Found {len(media_files)} media file(s) in {source_dir}")
    for i, media_path in enumerate(media_files, start=1):
        print(f"[{i}/{len(media_files)}] {media_path.name} ... ", end="", flush=True)
        try:
            if media_path.suffix.lower() in VIDEO_EXTENSIONS:
                frames = extract_frames(media_path)
            else:
                frames = extract_image_bytes(media_path)
            category = classify_frames(client, frames, model=model)
            counts[category] += 1
            if dry_run:
                print(f"{category} (dry-run)")
            else:
                dest_path = move_video(media_path, dest_root, category)
                print(f"{category} -> {dest_path}")
        except Exception as exc:
            counts["Errors"] += 1
            print(f"ERROR: {exc}")

        if delay > 0 and i < len(media_files):
            time.sleep(delay)

    return counts


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classify .mp4 reels into Study, Fashion, Exercise, or Other using OpenCV + Gemini 2.5 Flash."
    )
    parser.add_argument(
        "-s",
        "--source",
        type=Path,
        default=Path.home() / "Downloads",
        help="Folder containing .mp4 reels (default: ~/Downloads)",
    )
    parser.add_argument(
        "-d",
        "--dest",
        type=Path,
        default=None,
        help="Destination root for category subfolders (default: same as --source)",
    )
    parser.add_argument(
        "--model",
        default="gemini-2.5-flash",
        help="Gemini model ID (default: gemini-2.5-flash)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Classify videos without moving any files",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="Seconds to wait between API calls (default: 0.5)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Google AI Studio API key (overrides GEMINI_API_KEY / GOOGLE_API_KEY)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv)

    source_dir = args.source.expanduser().resolve()
    dest_root = args.dest.expanduser().resolve() if args.dest else source_dir

    if not source_dir.is_dir():
        print(f"Error: Source folder does not exist: {source_dir}", file=sys.stderr)
        return 1

    api_key = args.api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print(
            "Error: Missing API key. Set GEMINI_API_KEY in .env or environment, or pass --api-key.",
            file=sys.stderr,
        )
        return 1

    client = genai.Client(api_key=api_key)
    counts = process_folder(
        source_dir=source_dir,
        dest_root=dest_root,
        client=client,
        model=args.model,
        dry_run=args.dry_run,
        delay=args.delay,
    )

    print("\nSummary:")
    for key, val in counts.items():
        print(f"  {key}: {val}")
    return 0 if counts["Errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
