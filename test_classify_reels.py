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

    def test_three_frames_sent_upfront_per_video(self) -> None:
        self.assertEqual(classify_reels.FRAME_POSITIONS, (0.0, 0.50, 0.85))
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "downloads"
            src.mkdir()
            vid1 = src / "vid1.mp4"
            vid2 = src / "vid2.mp4"
            _create_dummy_mp4(vid1, frame_count=20, seed=1)
            _create_dummy_mp4(vid2, frame_count=20, seed=2)

            mock_client = MagicMock()
            mock_client.models.generate_content.return_value = _json_batch(
                ("Study", None, "high"), ("Exercise", None, "high")
            )

            counts = classify_reels.process_folder(
                source_dir=src,
                dest_root=src,
                client=mock_client,
                dry_run=False,
                delay=0,
                workers=1,
            )
            self.assertEqual(mock_client.models.generate_content.call_count, 1)
            self.assertEqual(counts["Study"], 1)
            self.assertEqual(counts["Exercise"], 1)
            self.assertTrue((src / "Study" / "vid1.mp4").exists())
            self.assertTrue((src / "Exercise" / "vid2.mp4").exists())

            # Verify 3 frames per video (6 image parts total) were sent upfront
            pass1_contents = mock_client.models.generate_content.call_args_list[0].kwargs["contents"]
            pass1_images = [c for c in pass1_contents if hasattr(c, "inline_data")]
            self.assertEqual(len(pass1_images), 6)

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

    def test_persistent_user_config_save_and_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / classify_reels.CONFIG_FILENAME
            cfg = classify_reels.load_user_config(cfg_path)
            cfg["model"] = "gemini-2.5-flash-lite"
            cfg["min_new_category"] = 4
            cfg["source"] = str(Path(tmp) / "my_reels")
            classify_reels.save_user_config(cfg, cfg_path)

            reloaded = classify_reels.load_user_config(cfg_path)
            self.assertEqual(reloaded["model"], "gemini-2.5-flash-lite")
            self.assertEqual(reloaded["min_new_category"], 4)
            self.assertEqual(reloaded["source"], str(Path(tmp) / "my_reels"))

    def test_category_rename_combine_and_remove(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Study").mkdir()
            (root / "Fashion").mkdir()
            (root / "Cooking").mkdir()
            (root / "Study" / "notes.mp4").write_bytes(b"study")
            (root / "Fashion" / "fit.mp4").write_bytes(b"fashion")
            (root / "Cooking" / "pasta.mp4").write_bytes(b"cook")

            cache_path = root / classify_reels.CREATOR_CACHE_FILENAME
            classify_reels.save_classifier_state(
                cache_path,
                creators={"alice": "Study", "bob": "Cooking", "cara": "Fashion"},
                custom_categories=["Cooking"],
                creator_stats={
                    "alice": {"counts": {"Study": 2}, "other_kind": None},
                    "bob": {"counts": {"Cooking": 2}, "other_kind": None},
                    "cara": {"counts": {"Fashion": 2}, "other_kind": None},
                },
            )

            # Rename Study -> Learning
            moved = classify_reels.rename_category(root, "Study", "Learning", cache_path=cache_path)
            self.assertEqual(moved, 1)
            self.assertTrue((root / "Learning" / "notes.mp4").exists())
            self.assertFalse((root / "Study").exists())
            creators, _, _ = classify_reels.load_classifier_state(root, cache_path)
            self.assertEqual(creators["alice"], "Learning")

            # Combine Cooking + Learning -> Education
            moved = classify_reels.combine_categories(
                root, ["Cooking", "Learning"], "Education", cache_path=cache_path
            )
            self.assertEqual(moved, 2)
            self.assertTrue((root / "Education" / "notes.mp4").exists())
            self.assertTrue((root / "Education" / "pasta.mp4").exists())
            creators, custom_cats, _ = classify_reels.load_classifier_state(root, cache_path)
            self.assertEqual(creators["alice"], "Education")
            self.assertEqual(creators["bob"], "Education")
            self.assertIn("Education", custom_cats)

            # Remove Fashion -> moves files to Other and clears cara's lock
            moved = classify_reels.remove_category(root, "Fashion", cache_path=cache_path)
            self.assertEqual(moved, 1)
            self.assertTrue((root / "Other" / "fit.mp4").exists())
            active = classify_reels.get_active_categories(root, cache_path)
            self.assertNotIn("Fashion", active)
            creators, _, _ = classify_reels.load_classifier_state(root, cache_path)
            self.assertNotIn("cara", creators)

    def test_startup_menu_changes_settings_and_starts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / classify_reels.CONFIG_FILENAME
            cfg = classify_reels.default_user_config()
            cfg["source"] = tmp
            # Choose 2 (Change settings) -> 5 (Min new category) -> "4" -> Enter (back) -> 1 (Start)
            with unittest.mock.patch("builtins.input", side_effect=["2", "5", "4", "", "1"]):
                should_start = classify_reels.show_startup_menu(cfg, config_path=cfg_path)
            self.assertTrue(should_start)
            reloaded = classify_reels.load_user_config(cfg_path)
            self.assertEqual(reloaded["min_new_category"], 4)

    def test_duplicate_marked_error_when_original_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "downloads"
            src.mkdir()
            v1 = src / "a_orig.mp4"
            v2 = src / "b_dup.mp4"
            _create_dummy_mp4(v1, seed=11)
            v2.write_bytes(v1.read_bytes())

            mock_client = MagicMock()
            mock_client.models.generate_content.side_effect = RuntimeError("API failure")

            counts = classify_reels.process_folder(
                source_dir=src,
                dest_root=src,
                client=mock_client,
                dry_run=False,
                delay=0,
                workers=1,
            )
            self.assertEqual(counts["Errors"], 2)
            self.assertEqual(counts["Other"], 0)
            self.assertFalse((src / "Other").exists())
            self.assertTrue(v1.exists())
            self.assertTrue(v2.exists())

    def test_model_switch_rejects_provider_without_api_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "downloads"
            src.mkdir()
            v1 = src / "reel1.mp4"
            _create_dummy_mp4(v1, seed=12)

            mock_client = MagicMock(spec=classify_reels.genai.Client)
            mock_client.models.generate_content.side_effect = RuntimeError("429 RESOURCE_EXHAUSTED")

            with unittest.mock.patch("classify_reels.time.sleep"):
                counts = classify_reels.process_folder(
                    source_dir=src,
                    dest_root=src,
                    client=mock_client,
                    model="gemini-2.5-flash",
                    dry_run=False,
                    delay=0,
                    on_rate_limit=lambda _m, _e: "gpt-4o-mini",
                    provider_keys={"gemini": "AIza-only"},
                )
            self.assertEqual(counts["Errors"], 1)
            # Ensure gpt-4o-mini was never sent to the Gemini client
            for call in mock_client.models.generate_content.call_args_list:
                self.assertEqual(call.kwargs["model"], "gemini-2.5-flash")

    def test_move_failure_does_not_update_counts_or_creator_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "downloads"
            src.mkdir()
            v1 = src / "alice_1111111111.mp4"
            _create_dummy_mp4(v1, seed=13)

            mock_client = MagicMock()
            mock_client.models.generate_content.return_value = _json_single("Study", None, "high")

            with unittest.mock.patch("classify_reels.move_video", side_effect=PermissionError("locked")):
                counts = classify_reels.process_folder(
                    source_dir=src,
                    dest_root=src,
                    client=mock_client,
                    dry_run=False,
                    delay=0,
                )
            self.assertEqual(counts["Errors"], 1)
            self.assertEqual(counts["Study"], 0)
            self.assertFalse((src / classify_reels.CREATOR_CACHE_FILENAME).exists())

    def test_removed_base_category_can_be_relearned(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "downloads"
            src.mkdir()
            cache_path = src / classify_reels.CREATOR_CACHE_FILENAME
            classify_reels.save_classifier_state(
                cache_path,
                creators={},
                custom_categories=[],
                base_categories=["Study", "Exercise"],
            )
            f1 = src / "fit1.mp4"
            f2 = src / "fit2.mp4"
            _create_dummy_mp4(f1, seed=1)
            _create_dummy_mp4(f2, seed=2)

            mock_client = MagicMock()
            mock_client.models.generate_content.side_effect = [
                _json_batch(("Other", "Fashion", "high"), ("Other", "Fashion", "high")),
                _json_single("Other", "Fashion", "high"),
                _json_single("Other", "Fashion", "high"),
            ]

            counts = classify_reels.process_folder(
                source_dir=src,
                dest_root=src,
                client=mock_client,
                dry_run=False,
                delay=0,
                workers=1,
            )
            self.assertEqual(counts["Fashion"], 2)
            self.assertTrue((src / "Fashion" / f1.name).exists())
            self.assertTrue((src / "Fashion" / f2.name).exists())

    def test_provider_client_http_requests_and_429(self) -> None:
        # OpenAI-compatible
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": '{"category":"Study","other_topic":null,"confidence":"high"}'}}]
        }
        mock_http = MagicMock()
        mock_http.__enter__.return_value = mock_http
        mock_http.post.return_value = mock_resp

        with unittest.mock.patch("classify_reels.httpx.Client", return_value=mock_http):
            client = classify_reels.ProviderClient("openai", "sk-openai")
            out = client.generate("gpt-4o-mini", [[b"jpg"]], "prompt", 80, False)
        self.assertIn('"Study"', out)
        self.assertTrue(mock_http.post.call_args.args[0].endswith("/chat/completions"))

        # Anthropic 429 raises RateLimitError
        mock_429 = MagicMock()
        mock_429.status_code = 429
        mock_429.text = "rate limit"
        mock_http.post.return_value = mock_429
        with unittest.mock.patch("classify_reels.httpx.Client", return_value=mock_http):
            anth = classify_reels.ProviderClient("anthropic", "sk-anth")
            with self.assertRaises(classify_reels.RateLimitError):
                anth.generate("claude-3-5-haiku-latest", [[b"jpg"]], "prompt", 80, False)

    def test_classify_batch_falls_back_on_malformed_json(self) -> None:
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            SimpleNamespace(text="not valid json"),
            _json_single("Study", None, "high"),
            _json_single("Exercise", None, "high"),
        ]
        preds = classify_reels.classify_batch(
            mock_client,
            [[b"f1"], [b"f2"]],
            model="gemini-2.5-flash",
        )
        self.assertEqual(preds, [("Study", None, "high"), ("Exercise", None, "high")])
        self.assertEqual(mock_client.models.generate_content.call_count, 3)

    def test_main_cache_toggle_and_auto_provider_api_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "downloads"
            src.mkdir()
            cfg_path = Path(tmp) / classify_reels.CONFIG_FILENAME

            with unittest.mock.patch("classify_reels.DEFAULT_CONFIG_PATH", cfg_path), \
                 unittest.mock.patch("classify_reels.load_dotenv"), \
                 unittest.mock.patch("classify_reels.process_folder", return_value={"Errors": 0}) as mock_pf, \
                 unittest.mock.patch.dict("os.environ", {"USERPROFILE": tmp}, clear=True):
                rc = classify_reels.main([
                    "-y",
                    "--source", str(src),
                    "--model", "gpt-4o-mini",
                    "--api-key", "sk-openai-only",
                    "--no-cache",
                ])
                self.assertEqual(rc, 0)
                self.assertFalse(mock_pf.call_args.kwargs["use_creator_cache"])
                self.assertEqual(mock_pf.call_args.kwargs["provider_keys"], {"openai": "sk-openai-only"})

                # --cache re-enables creator cache
                rc2 = classify_reels.main(["-y", "--source", str(src), "--cache", "--api-key", "sk-openai-only"])
                self.assertEqual(rc2, 0)
                self.assertTrue(mock_pf.call_args.kwargs["use_creator_cache"])

    def test_rename_category_respects_new_name_aliases_and_hints_on_next_sort(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "downloads"
            src.mkdir()
            cache_path = src / classify_reels.CREATOR_CACHE_FILENAME
            classify_reels.save_classifier_state(
                cache_path,
                creators={},
                custom_categories=["Music Poster"],
            )
            classify_reels.rename_category(
                src,
                "Music Poster",
                "Poster",
                hint="all posters, music or movie posters",
                cache_path=cache_path,
            )

            f1 = src / "p1.mp4"
            f2 = src / "p2.mp4"
            _create_dummy_mp4(f1, seed=21)
            _create_dummy_mp4(f2, seed=22)

            mock_client = MagicMock()
            # Even if model replies with old name or "Other: Movie Poster", both route to Poster
            mock_client.models.generate_content.return_value = _json_batch(
                ("Music Poster", None, "high"),
                ("Other", "Movie Poster", "high"),
            )

            counts = classify_reels.process_folder(
                source_dir=src,
                dest_root=src,
                client=mock_client,
                dry_run=False,
                delay=0,
                cache_path=cache_path,
            )
            self.assertEqual(counts["Poster"], 2)
            self.assertTrue((src / "Poster" / f1.name).exists())
            self.assertTrue((src / "Poster" / f2.name).exists())

            sent_prompt = str(mock_client.models.generate_content.call_args.kwargs["contents"][-1])
            self.assertIn("Poster", sent_prompt)
            self.assertNotIn("Music Poster", sent_prompt)
            self.assertIn("Hints: Poster=all posters, music or movie posters.", sent_prompt)

    def test_add_category_unlocks_other_creators_and_guides_same_api_call(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "downloads"
            src.mkdir()
            cache_path = src / classify_reels.CREATOR_CACHE_FILENAME
            classify_reels.save_classifier_state(
                cache_path,
                creators={"designer_a": "Other", "gym_b": "Exercise"},
                custom_categories=[],
                creator_stats={
                    "designer_a": {"counts": {"Other": 2}, "other_kind": "Poster"},
                    "gym_b": {"counts": {"Exercise": 2}, "other_kind": None},
                },
            )

            added = classify_reels.add_category(
                src,
                "Poster",
                hint="posters, flyers, album covers",
                cache_path=cache_path,
            )
            self.assertTrue(added)

            creators, custom_cats, _ = classify_reels.load_classifier_state(src, cache_path)
            self.assertIn("Poster", custom_cats)
            self.assertNotIn("designer_a", creators)
            self.assertEqual(creators.get("gym_b"), "Exercise")

            p1 = src / "designer_a_1234567890.mp4"
            _create_dummy_mp4(p1, seed=23)
            mock_client = MagicMock()
            mock_client.models.generate_content.return_value = _json_single("Poster", None, "high")

            counts = classify_reels.process_folder(
                source_dir=src,
                dest_root=src,
                client=mock_client,
                dry_run=False,
                delay=0,
                cache_path=cache_path,
            )
            self.assertEqual(counts["Poster"], 1)
            self.assertTrue((src / "Poster" / p1.name).exists())
            sent_prompt = str(mock_client.models.generate_content.call_args.kwargs["contents"][-1])
            self.assertIn("Hints: Poster=posters, flyers, album covers.", sent_prompt)

    def test_set_category_hint_and_manage_menu_add_and_edit_hint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Option 4: Add "Poster" with hint; Option 5: Edit hint on "Poster"; Enter: Back
            with unittest.mock.patch(
                "builtins.input",
                side_effect=["4", "Poster", "music posters", "5", "Poster", "all posters and flyers", ""],
            ):
                classify_reels._prompt_manage_categories(root)

            hints, _ = classify_reels.load_category_rules(root)
            self.assertEqual(hints.get("Poster"), "all posters and flyers")

            # Clearing hint removes it
            classify_reels.set_category_hint(root, "Poster", None)
            hints_after, _ = classify_reels.load_category_rules(root)
            self.assertNotIn("Poster", hints_after)


if __name__ == "__main__":
    unittest.main()
