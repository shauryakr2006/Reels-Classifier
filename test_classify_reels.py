"""Unit tests for classify_reels.py."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np

import classify_reels


def _create_dummy_mp4(path: Path, frame_count: int = 15, width: int = 64, height: int = 64) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 5.0, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {path}")
    try:
        for i in range(frame_count):
            frame = np.full((height, width, 3), (i * 15) % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


class TestClassifyReels(unittest.TestCase):
    def test_extract_frames_samples_three_frames(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "sample.mp4"
            _create_dummy_mp4(video, frame_count=20)
            frames = classify_reels.extract_frames(video)
            self.assertEqual(len(frames), 3)
            for frame_bytes in frames:
                self.assertTrue(frame_bytes.startswith(b"\xff\xd8"))

    def test_normalize_category(self) -> None:
        self.assertEqual(classify_reels.normalize_category("Study"), "Study")
        self.assertEqual(classify_reels.normalize_category("  fashion. "), "Fashion")
        self.assertEqual(classify_reels.normalize_category("Exercise!"), "Exercise")
        self.assertEqual(classify_reels.normalize_category("Other"), "Other")
        self.assertEqual(classify_reels.normalize_category("Cooking"), "Other")
        self.assertEqual(classify_reels.normalize_category(None), "Other")

    def test_process_folder_dry_run_and_move(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "downloads"
            src.mkdir()
            video1 = src / "reel1.mp4"
            video2 = src / "reel2.mp4"
            _create_dummy_mp4(video1)
            _create_dummy_mp4(video2)

            mock_client = MagicMock()
            mock_client.models.generate_content.side_effect = [
                SimpleNamespace(text="Study"),
                SimpleNamespace(text="Exercise"),
                SimpleNamespace(text="Study"),
                SimpleNamespace(text="Exercise"),
            ]

            dry_counts = classify_reels.process_folder(
                source_dir=src,
                dest_root=src,
                client=mock_client,
                dry_run=True,
                delay=0,
            )
            self.assertEqual(dry_counts["Study"], 1)
            self.assertEqual(dry_counts["Exercise"], 1)
            self.assertTrue(video1.exists())
            self.assertTrue(video2.exists())

            move_counts = classify_reels.process_folder(
                source_dir=src,
                dest_root=src,
                client=mock_client,
                dry_run=False,
                delay=0,
            )
            self.assertEqual(move_counts["Study"], 1)
            self.assertEqual(move_counts["Exercise"], 1)
            self.assertFalse(video1.exists())
            self.assertFalse(video2.exists())
            self.assertTrue((src / "Study" / "reel1.mp4").exists())
            self.assertTrue((src / "Exercise" / "reel2.mp4").exists())

    def test_extract_image_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "outfit.png"
            img = np.full((120, 120, 3), 180, dtype=np.uint8)
            cv2.imwrite(str(img_path), img)
            frames = classify_reels.extract_image_bytes(img_path)
            self.assertEqual(len(frames), 1)
            self.assertTrue(frames[0].startswith(b"\xff\xd8"))

    def test_process_folder_classifies_images_and_videos(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "downloads"
            src.mkdir()
            video = src / "reel.mp4"
            image = src / "notes.jpg"
            _create_dummy_mp4(video)
            cv2.imwrite(str(image), np.full((64, 64, 3), 100, dtype=np.uint8))

            mock_client = MagicMock()
            mock_client.models.generate_content.side_effect = [
                SimpleNamespace(text="Study"),
                SimpleNamespace(text="Fashion"),
            ]

            counts = classify_reels.process_folder(
                source_dir=src,
                dest_root=src,
                client=mock_client,
                dry_run=False,
                delay=0,
            )
            self.assertEqual(counts["Study"], 1)
            self.assertEqual(counts["Fashion"], 1)
            self.assertTrue((src / "Study" / "notes.jpg").exists())
            self.assertTrue((src / "Fashion" / "reel.mp4").exists())

    def test_move_video_handles_duplicate_names(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Fashion").mkdir()
            (root / "Fashion" / "outfit.mp4").write_bytes(b"existing")
            incoming = root / "outfit.mp4"
            incoming.write_bytes(b"new")

            moved_path = classify_reels.move_video(incoming, root, "Fashion")
            self.assertEqual(moved_path.name, "outfit (1).mp4")
            self.assertTrue(moved_path.exists())
            self.assertFalse(incoming.exists())


if __name__ == "__main__":
    unittest.main()
