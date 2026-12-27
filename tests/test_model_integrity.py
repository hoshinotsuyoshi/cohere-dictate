import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

from huggingface_hub.errors import LocalEntryNotFoundError

import cohere_dictate


class ModelIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.snapshot = Path(self.enterContext(tempfile.TemporaryDirectory()))
        expected = {}
        for name in cohere_dictate.MODEL_FILES:
            contents = name.encode()
            (self.snapshot / name).write_bytes(contents)
            expected[name] = hashlib.sha256(contents).hexdigest()
        self.enterContext(patch.object(cohere_dictate, "MODEL_FILE_SHA256", expected))
        self.enterContext(patch("huggingface_hub.constants.HF_HUB_OFFLINE", False))
        self.download = self.enterContext(patch("huggingface_hub.snapshot_download"))
        self.download.return_value = str(self.snapshot)
        self.download_args = {
            "revision": cohere_dictate.MODEL_REVISION,
            "allow_patterns": cohere_dictate.MODEL_FILES,
        }

    def test_valid_cached_snapshot(self):
        self.assertEqual(cohere_dictate.model_path(offline=True), self.snapshot)
        self.download.assert_called_once_with(
            cohere_dictate.MODEL_ID, local_files_only=True, **self.download_args
        )

    def test_matching_download(self):
        self.download.side_effect = [LocalEntryNotFoundError("cache miss"), str(self.snapshot)]
        self.assertEqual(cohere_dictate.model_path(), self.snapshot)
        self.assertEqual(
            self.download.call_args_list,
            [
                call(cohere_dictate.MODEL_ID, local_files_only=True, **self.download_args),
                call(cohere_dictate.MODEL_ID, **self.download_args),
            ],
        )

    def test_each_modified_cache_file_stops_without_downloading(self):
        for name in cohere_dictate.MODEL_FILES:
            with self.subTest(name=name):
                path = self.snapshot / name
                original = path.read_bytes()
                path.write_bytes(b"modified")
                try:
                    with self.assertRaisesRegex(RuntimeError, rf"SHA-256.*{name}"):
                        cohere_dictate.model_path()
                    self.download.assert_called_once()
                finally:
                    path.write_bytes(original)
                    self.download.reset_mock()

    def test_modified_download_stops(self):
        self.download.side_effect = [LocalEntryNotFoundError("cache miss"), str(self.snapshot)]
        (self.snapshot / "model.safetensors").write_bytes(b"modified")
        with self.assertRaisesRegex(RuntimeError, r"SHA-256.*model\.safetensors"):
            cohere_dictate.model_path()
        self.assertEqual(self.download.call_count, 2)

    def test_missing_offline_snapshot_stops_without_downloading(self):
        self.download.side_effect = LocalEntryNotFoundError("cache miss")
        with self.assertRaisesRegex(RuntimeError, "The model cache is incomplete"):
            cohere_dictate.model_path(offline=True)
        self.download.assert_called_once_with(
            cohere_dictate.MODEL_ID, local_files_only=True, **self.download_args
        )

    def test_incomplete_snapshot_with_hub_offline_stops_without_downloading(self):
        (self.snapshot / "tokenizer.json").unlink()
        with patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
            with self.assertRaisesRegex(RuntimeError, "The model cache is incomplete"):
                cohere_dictate.model_path()
        self.download.assert_called_once_with(
            cohere_dictate.MODEL_ID, local_files_only=True, **self.download_args
        )
