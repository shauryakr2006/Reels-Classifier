"""Unit tests for classify_reels.py."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np

import classify_reels


def _create_dummy_mp4(
    path: Path,
    frame_count: int = 15,
    width: int = 64,
    height: int = 64,
    seed: int = 0,
) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 5.0, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {path}")
    try:
        for i in range(frame_count):
            frame = np.full((height, width, 3), ((i * 15) + seed * 17) % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


def _json_batch(*items: tuple[str, str | None, str]) -> SimpleNamespace:
    payload = [
        {
            "index": idx,
            "category": cat,
            "other_topic": topic,
            "confidence": conf,
        }
        for idx, (cat, topic, conf) in enumerate(items, start=1)
    ]
    return SimpleNamespace(text=json.dumps(payload))


def _json_single(category: str, other_topic: str | None = None, confidence: str = "high") -> SimpleNamespace:
    return SimpleNamespace(
        text=json.dumps(
            {
                "category": category,
                "other_topic": other_topic,
                "confidence": confidence,
            }
        )
    )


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

    def test_expanded_media_extensions(self) -> None:
        for ext in (".mp4", ".mov", ".mkv", ".webm"):
            self.assertIn(ext, classify_reels.VIDEO_EXTENSIONS)
        for ext in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif", ".heic"):
            self.assertIn(ext, classify_reels.IMAGE_EXTENSIONS)

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            for name in ("a.mov", "b.mkv", "c.webm", "d.avif", "e.heic", "ignore.txt"):
                (src / name).write_bytes(b"data")
            found = [p.name for p in classify_reels.find_media_files(src)]
            self.assertEqual(found, ["a.mov", "b.mkv", "c.webm", "d.avif", "e.heic"])

    def test_process_folder_dry_run_and_move(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "downloads"
            src.mkdir()
            video1 = src / "reel1.mp4"
            video2 = src / "reel2.mp4"
            _create_dummy_mp4(video1, seed=1)
            _create_dummy_mp4(video2, seed=2)

            mock_client = MagicMock()
            mock_client.models.generate_content.side_effect = [
                _json_batch(("Study", None, "high"), ("Exercise", None, "high")),
                _json_batch(("Study", None, "high"), ("Exercise", None, "high")),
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
            _create_dummy_mp4(video, seed=1)
            cv2.imwrite(str(image), np.full((64, 64, 3), 100, dtype=np.uint8))

            mock_client = MagicMock()
            mock_client.models.generate_content.side_effect = [
                _json_batch(("Study", None, "high"), ("Fashion", None, "high")),
            ]

            counts = classify_reels.process_folder(
                source_dir=src,
                dest_root=src,
                client=mock_client,
                dry_run=False,
                delay=0,
                workers=1,
            )
            self.assertEqual(counts["Study"], 1)
            self.assertEqual(counts["Fashion"], 1)
            self.assertTrue((src / "Study" / "notes.jpg").exists())
            self.assertTrue((src / "Fashion" / "reel.mp4").exists())

    def test_single_frame_first_and_three_frame_fallback_when_unsure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "downloads"
            src.mkdir()
            clear_vid = src / "clear.mp4"
            unsure_vid = src / "unsure.mp4"
            _create_dummy_mp4(clear_vid, frame_count=20, seed=1)
            _create_dummy_mp4(unsure_vid, frame_count=20, seed=2)

            mock_client = MagicMock()
            # Pass 1: 1 batch call for both videos (1 frame each). unsure_vid returns low confidence.
            # Pass 2: 1 single call for unsure_vid with 3 frames -> resolves to Exercise.
            mock_client.models.generate_content.side_effect = [
                _json_batch(("Study", None, "high"), ("Fashion", None, "low")),
                _json_single("Exercise", None, "high"),
            ]

            counts = classify_reels.process_folder(
                source_dir=src,
                dest_root=src,
                client=mock_client,
                dry_run=False,
                delay=0,
                workers=1,
            )
            self.assertEqual(mock_client.models.generate_content.call_count, 2)
            self.assertEqual(counts["Study"], 1)
            self.assertEqual(counts["Exercise"], 1)
            self.assertTrue((src / "Study" / "clear.mp4").exists())
            self.assertTrue((src / "Exercise" / "unsure.mp4").exists())

            # Verify Pass 1 sent 2 image parts (1 per video) and Pass 2 sent 3 image parts
            pass1_contents = mock_client.models.generate_content.call_args_list[0].kwargs["contents"]
            pass2_contents = mock_client.models.generate_content.call_args_list[1].kwargs["contents"]
            pass1_images = [c for c in pass1_contents if hasattr(c, "inline_data")]
            pass2_images = [c for c in pass2_contents if hasattr(c, "inline_data")]
            self.assertEqual(len(pass1_images), 2)
            self.assertEqual(len(pass2_images), 3)

    def test_deduplicates_identical_files_by_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "downloads"
            src.mkdir()
            v1 = src / "original_reel.mp4"
            v2 = src / "copied_reel.mp4"
            _create_dummy_mp4(v1, seed=42)
            v2.write_bytes(v1.read_bytes())

            mock_client = MagicMock()
            mock_client.models.generate_content.side_effect = [
                _json_single("Exercise", None, "high"),
            ]

            counts = classify_reels.process_folder(
                source_dir=src,
                dest_root=src,
                client=mock_client,
                dry_run=False,
                delay=0,
                workers=1,
            )
            self.assertEqual(mock_client.models.generate_content.call_count, 1)
            self.assertEqual(counts["Exercise"], 2)
            self.assertEqual(counts["Duplicates"], 1)
            self.assertTrue((src / "Exercise" / v1.name).exists())
            self.assertTrue((src / "Exercise" / v2.name).exists())

    def test_skip_duplicates_leaves_duplicate_in_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "downloads"
            src.mkdir()
            v1 = src / "a_first.mp4"
            v2 = src / "b_duplicate.mp4"
            _create_dummy_mp4(v1, seed=7)
            v2.write_bytes(v1.read_bytes())

            mock_client = MagicMock()
            mock_client.models.generate_content.side_effect = [
                _json_single("Study", None, "high"),
            ]

            counts = classify_reels.process_folder(
                source_dir=src,
                dest_root=src,
                client=mock_client,
                dry_run=False,
                delay=0,
                skip_duplicates=True,
            )
            self.assertEqual(counts["Study"], 1)
            self.assertEqual(counts["Duplicates"], 1)
            self.assertTrue((src / "Study" / v1.name).exists())
            self.assertTrue(v2.exists())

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

    def test_extract_creator(self) -> None:
        self.assertEqual(
            classify_reels.extract_creator(Path("deadtherapy_3966674290904724534.mp4")),
            "deadtherapy",
        )
        self.assertEqual(
            classify_reels.extract_creator(Path("DeadTherapy_3966674290904724534 (1).mp4")),
            "deadtherapy",
        )
        self.assertEqual(
            classify_reels.extract_creator(Path("fit.coach_1234567890.jpg")),
            "fit.coach",
        )
        self.assertEqual(
            classify_reels.extract_creator(Path("my_creator_1234567890.mp4")),
            "my_creator",
        )
        self.assertIsNone(classify_reels.extract_creator(Path("reel1.mp4")))
        self.assertIsNone(classify_reels.extract_creator(Path("notes.jpg")))
        self.assertIsNone(classify_reels.extract_creator(Path("vacation_2025.mp4")))
        self.assertIsNone(classify_reels.extract_creator(Path("IMG_123456.jpg")))
        self.assertIsNone(classify_reels.extract_creator(Path("VID_20250101.mp4")))

    def test_creator_locks_after_two_matching_videos_and_handles_mixed_creators(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "downloads"
            src.mkdir()
            # 2 matching Exercise videos from deadtherapy -> should lock deadtherapy
            v1 = src / "deadtherapy_1111111111.mp4"
            v2 = src / "deadtherapy_2222222222.mp4"
            # Mixed creator posts 1 Exercise and 1 Fashion -> should NOT lock
            m1 = src / "mixeduser_1111111111.mp4"
            m2 = src / "mixeduser_2222222222.mp4"
            _create_dummy_mp4(v1, seed=1)
            _create_dummy_mp4(v2, seed=2)
            _create_dummy_mp4(m1, seed=3)
            _create_dummy_mp4(m2, seed=4)

            mock_client = MagicMock()
            mock_client.models.generate_content.side_effect = [
                _json_batch(
                    ("Exercise", None, "high"),
                    ("Exercise", None, "high"),
                    ("Exercise", None, "high"),
                    ("Fashion", None, "high"),
                ),
            ]

            counts1 = classify_reels.process_folder(
                source_dir=src,
                dest_root=src,
                client=mock_client,
                dry_run=False,
                delay=0,
            )
            self.assertEqual(mock_client.models.generate_content.call_count, 1)
            self.assertEqual(counts1["Exercise"], 3)
            self.assertEqual(counts1["Fashion"], 1)

            creators, _, stats = classify_reels.load_classifier_state(src)
            self.assertEqual(creators.get("deadtherapy"), "Exercise")
            self.assertNotIn("mixeduser", creators)
            self.assertEqual(stats["mixeduser"]["counts"], {"Exercise": 1, "Fashion": 1})

            # Second run: deadtherapy_3 is auto-classified; mixeduser_3 still calls Gemini
            v3 = src / "deadtherapy_3333333333.mp4"
            m3 = src / "mixeduser_3333333333.mp4"
            _create_dummy_mp4(v3, seed=5)
            _create_dummy_mp4(m3, seed=6)

            mock_client.models.generate_content.side_effect = [
                _json_single("Fashion", None, "high"),
            ]
            counts2 = classify_reels.process_folder(
                source_dir=src,
                dest_root=src,
                client=mock_client,
                dry_run=False,
                delay=0,
            )
            self.assertEqual(mock_client.models.generate_content.call_count, 2)
            self.assertEqual(counts2["AutoClassified"], 1)
            self.assertEqual(counts2["Exercise"], 1)
            self.assertEqual(counts2["Fashion"], 1)

    def test_creator_other_topic_persists_across_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "downloads"
            src.mkdir()
            c1 = src / "chef_bob_1111111111.mp4"
            _create_dummy_mp4(c1, seed=1)

            mock_client = MagicMock()
            # Pass 1 -> Other: Cooking, Pass 2 (3-frame fallback) -> Other: Cooking
            mock_client.models.generate_content.side_effect = [
                _json_single("Other", "Cooking", "high"),
                _json_single("Other", "Cooking", "high"),
            ]

            classify_reels.process_folder(
                source_dir=src,
                dest_root=src,
                client=mock_client,
                dry_run=False,
                delay=0,
            )
            _, _, stats = classify_reels.load_classifier_state(src)
            self.assertEqual(stats["chef_bob"]["other_kind"], "Cooking")

    def test_does_not_scan_already_classified_subfolders(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "downloads"
            (src / "Fashion").mkdir(parents=True)
            _create_dummy_mp4(src / "Fashion" / "styleguru_1234567890.mp4", seed=1)

            incoming = src / "styleguru_9876543210.mp4"
            _create_dummy_mp4(incoming, seed=2)

            mock_client = MagicMock()
            mock_client.models.generate_content.return_value = _json_single("Fashion", None, "high")
            counts = classify_reels.process_folder(
                source_dir=src,
                dest_root=src,
                client=mock_client,
                dry_run=False,
                delay=0,
                workers=1,
            )
            self.assertEqual(mock_client.models.generate_content.call_count, 1)
            self.assertEqual(counts["Fashion"], 1)
            self.assertEqual(counts["AutoClassified"], 0)
            self.assertTrue((src / "Fashion" / incoming.name).exists())

    def test_parse_classification(self) -> None:
        self.assertEqual(classify_reels.parse_classification("Study"), ("Study", None))
        self.assertEqual(
            classify_reels.parse_classification("Other: Cooking"),
            ("Other", "Cooking"),
        )
        self.assertEqual(
            classify_reels.parse_classification("Other - gaming!"),
            ("Other", "Gaming"),
        )
        self.assertEqual(
            classify_reels.parse_classification("Cooking", custom_categories=["Cooking"]),
            ("Cooking", None),
        )
        self.assertEqual(classify_reels.parse_classification("Other"), ("Other", None))
        self.assertEqual(
            classify_reels.parse_classification(
                '{"category": "Other", "other_topic": "Cooking", "confidence": "high"}'
            ),
            ("Other", "Cooking"),
        )

    def test_promotes_repeated_other_kind_and_cleans_up(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "downloads"
            src.mkdir()
            c1 = src / "chef_bob_1111111111.mp4"
            c2 = src / "chef_bob_2222222222.mp4"
            t1 = src / "travel_alone.mp4"
            _create_dummy_mp4(c1, seed=1)
            _create_dummy_mp4(c2, seed=2)
            _create_dummy_mp4(t1, seed=3)

            mock_client = MagicMock()
            # Pass 1 batch (3 items -> all Other), then Pass 2 (3-frame fallback for each)
            mock_client.models.generate_content.side_effect = [
                _json_batch(
                    ("Other", "Cooking", "high"),
                    ("Other", "Cooking", "high"),
                    ("Other", "Travel", "high"),
                ),
                _json_single("Other", "Cooking", "high"),
                _json_single("Other", "Cooking", "high"),
                _json_single("Other", "Travel", "high"),
            ]

            counts = classify_reels.process_folder(
                source_dir=src,
                dest_root=src,
                client=mock_client,
                dry_run=False,
                delay=0,
                workers=1,
            )
            self.assertEqual(counts["Cooking"], 2)
            self.assertEqual(counts["Other"], 1)
            self.assertTrue((src / "Cooking" / c1.name).exists())
            self.assertTrue((src / "Cooking" / c2.name).exists())
            self.assertTrue((src / "Other" / t1.name).exists())

            creators, categories, _ = classify_reels.load_classifier_state(src)
            self.assertEqual(categories, ["Cooking"])
            self.assertEqual(creators.get("chef_bob"), "Cooking")

            # Subsequent run from another creator uses the newly learned Cooking category
            c3 = src / "new_chef_3333333333.mp4"
            _create_dummy_mp4(c3, seed=4)
            mock_client.models.generate_content.side_effect = [
                _json_single("Cooking", None, "high"),
            ]
            counts2 = classify_reels.process_folder(
                source_dir=src,
                dest_root=src,
                client=mock_client,
                dry_run=False,
                delay=0,
            )
            self.assertEqual(counts2["Cooking"], 1)
            self.assertTrue((src / "Cooking" / c3.name).exists())

    def test_atomic_cache_save_leaves_no_temp_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / classify_reels.CREATOR_CACHE_FILENAME
            classify_reels.save_classifier_state(
                cache_path,
                creators={"alice": "Study"},
                custom_categories=["Cooking"],
                creator_stats={"alice": {"counts": {"Study": 2}, "other_kind": None}},
            )
            self.assertTrue(cache_path.exists())
            leftovers = [p for p in Path(tmp).iterdir() if p.name.endswith(".tmp")]
            self.assertEqual(leftovers, [])

    def test_dry_run_does_not_persist_cache_and_no_cache_disables_auto(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "downloads"
            src.mkdir()
            v1 = src / "deadtherapy_1111111111.mp4"
            v2 = src / "deadtherapy_2222222222.mp4"
            v3 = src / "deadtherapy_3333333333.mp4"
            _create_dummy_mp4(v1, seed=1)
            _create_dummy_mp4(v2, seed=2)
            _create_dummy_mp4(v3, seed=3)

            mock_client = MagicMock()
            mock_client.models.generate_content.side_effect = [
                _json_batch(
                    ("Exercise", None, "high"),
                    ("Exercise", None, "high"),
                    ("Exercise", None, "high"),
                ),
                _json_batch(
                    ("Exercise", None, "high"),
                    ("Exercise", None, "high"),
                    ("Exercise", None, "high"),
                ),
            ]

            dry_counts = classify_reels.process_folder(
                source_dir=src,
                dest_root=src,
                client=mock_client,
                dry_run=True,
                delay=0,
            )
            self.assertEqual(mock_client.models.generate_content.call_count, 1)
            self.assertEqual(dry_counts["Exercise"], 3)
            self.assertFalse((src / classify_reels.CREATOR_CACHE_FILENAME).exists())

            no_cache_counts = classify_reels.process_folder(
                source_dir=src,
                dest_root=src,
                client=mock_client,
                dry_run=True,
                delay=0,
                use_creator_cache=False,
            )
            self.assertEqual(mock_client.models.generate_content.call_count, 2)
            self.assertEqual(no_cache_counts["AutoClassified"], 0)

    def test_rate_limit_prompts_to_change_model_and_continues(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "downloads"
            src.mkdir()
            v1 = src / "reel1.mp4"
            _create_dummy_mp4(v1, seed=1)

            def _fake_generate(*, model, contents, config):
                if model == "gemini-2.5-flash":
                    raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")
                return _json_single("Study", None, "high")

            mock_client = MagicMock()
            mock_client.models.generate_content.side_effect = _fake_generate

            asked_models: list[str] = []

            def _on_rate_limit(current_model: str, exc: Exception) -> str | None:
                asked_models.append(current_model)
                return "gemini-2.5-flash-lite"

            with unittest.mock.patch("classify_reels.time.sleep") as mock_sleep:
                counts = classify_reels.process_folder(
                    source_dir=src,
                    dest_root=src,
                    client=mock_client,
                    model="gemini-2.5-flash",
                    dry_run=False,
                    delay=0,
                    on_rate_limit=_on_rate_limit,
                )
            self.assertEqual(mock_sleep.call_count, 3)
            self.assertEqual(asked_models, ["gemini-2.5-flash"])
            self.assertEqual(counts["Study"], 1)
            self.assertEqual(counts["Errors"], 0)
            self.assertTrue((src / "Study" / "reel1.mp4").exists())

    def test_rate_limit_switches_to_other_company_provider(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "downloads"
            src.mkdir()
            v1 = src / "reel1.mp4"
            _create_dummy_mp4(v1, seed=2)

            mock_client = MagicMock()
            mock_client.models.generate_content.side_effect = RuntimeError(
                "429 RESOURCE_EXHAUSTED"
            )

            original_generate = classify_reels.ProviderClient.generate
            try:
                classify_reels.ProviderClient.generate = MagicMock(
                    return_value='{"category": "Fashion", "other_topic": null, "confidence": "high"}'
                )
                with unittest.mock.patch("classify_reels.time.sleep"):
                    counts = classify_reels.process_folder(
                        source_dir=src,
                        dest_root=src,
                        client=mock_client,
                        model="gemini-2.5-flash",
                        dry_run=False,
                        delay=0,
                        on_rate_limit=lambda _m, _e: "gpt-4o-mini",
                        provider_keys={"openai": "sk-test-key"},
                    )
            finally:
                classify_reels.ProviderClient.generate = original_generate

            self.assertEqual(counts["Fashion"], 1)
            self.assertEqual(counts["Errors"], 0)
            self.assertTrue((src / "Fashion" / "reel1.mp4").exists())

    def test_infer_provider_and_fenced_json_parsing(self) -> None:
        self.assertEqual(classify_reels.infer_provider_from_model("gemini-2.5-flash"), "gemini")
        self.assertEqual(classify_reels.infer_provider_from_model("gpt-4o-mini"), "openai")
        self.assertEqual(
            classify_reels.infer_provider_from_model("claude-3-5-haiku-latest"), "anthropic"
        )
        self.assertEqual(
            classify_reels.infer_provider_from_model("google/gemini-2.5-flash"), "openrouter"
        )
        self.assertEqual(
            classify_reels.infer_provider_from_model("meta-llama/llama-4-scout-17b-16e-instruct"),
            "groq",
        )
        fenced = '```json\n{"category": "Other", "other_topic": "Travel", "confidence": "high"}\n```'
        self.assertEqual(classify_reels.parse_classification(fenced), ("Other", "Travel"))

    def test_prompt_model_change_accepts_number_or_custom_name(self) -> None:
        with unittest.mock.patch("builtins.input", return_value="1"):
            chosen = classify_reels.prompt_model_change(
                "gemini-2.5-flash",
                RuntimeError("429"),
                available_models=["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"],
            )
            self.assertEqual(chosen, "gemini-2.5-flash-lite")

        with unittest.mock.patch("builtins.input", return_value="gpt-4o-mini"):
            chosen = classify_reels.prompt_model_change(
                "gemini-2.5-flash",
                RuntimeError("429"),
            )
            self.assertEqual(chosen, "gpt-4o-mini")

    def test_list_gemini_flash_models_includes_free_tier_defaults(self) -> None:
        models = classify_reels.list_gemini_flash_models(None)
        for expected in classify_reels.GEMINI_FREE_FLASH_MODELS:
            self.assertIn(expected, models)


if __name__ == "__main__":
    unittest.main()
