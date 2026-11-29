"""Exercise the download-to-local-data workflow without network or GPUs."""

import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from datasets import Dataset, DatasetDict

import download
import generate
from common import HH_RLHF_DATASET, load_local_hh_rlhf


def preference(question):
    return dict(
        prompt=[dict(role="user", content=question)],
        chosen=[dict(role="assistant", content="Chosen response")],
        rejected=[dict(role="assistant", content="Rejected response")],
    )


def checkpoint(directory):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text("{}\n")
    (directory / "tokenizer_config.json").write_text("{}\n")
    (directory / "model.safetensors").touch()


class LocalDataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.dataset = DatasetDict(
            train=Dataset.from_list([preference("Training question")]),
            test=Dataset.from_list(
                [preference(f"Test question {i}") for i in range(3)]
            ),
        )

    def test_download_persists_both_splits_and_resolved_revisions(self):
        model_path = self.root / "model"
        dataset_path = self.root / "data"
        api = Mock()
        api.model_info.return_value = SimpleNamespace(sha="model-revision")
        api.dataset_info.return_value = SimpleNamespace(sha="dataset-revision")

        def snapshot(**kwargs):
            checkpoint(Path(kwargs["local_dir"]))

        with (
            patch("huggingface_hub.HfApi", return_value=api),
            patch("huggingface_hub.snapshot_download", side_effect=snapshot),
            patch("datasets.load_dataset", return_value=self.dataset) as fetch,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            download.main(
                ["--model_path", str(model_path), "--dataset_path", str(dataset_path)]
            )
        fetch.assert_called_once_with(HH_RLHF_DATASET, revision="dataset-revision")
        loaded = load_local_hh_rlhf(dataset_path)
        self.assertEqual(loaded["train"].to_list(), self.dataset["train"].to_list())
        self.assertEqual(loaded["test"].to_list(), self.dataset["test"].to_list())
        metadata = json.loads((dataset_path / "download_metadata.json").read_text())
        self.assertEqual(metadata["revision"], "dataset-revision")
        self.assertEqual(metadata["splits"], {"train": 1, "test": 3})
        self.assertEqual(
            json.loads((model_path / "download_metadata.json").read_text())["revision"],
            "model-revision",
        )

    def test_generation_reads_the_local_test_split(self):
        model_path, dataset_path = self.root / "model", self.root / "data"
        checkpoint(model_path)
        self.dataset.save_to_disk(str(dataset_path))
        output = self.root / "evaluation"

        def completions(model, tokenizer, prompts, args):
            self.assertTrue(
                all(p[0]["content"].startswith("Test question") for p in prompts)
            )
            return ["Generated response"] * len(prompts), [2] * len(prompts)

        argv = [
            "generate.py",
            "--model_path",
            str(model_path),
            "--reference_path",
            str(model_path),
            "--dataset_path",
            str(dataset_path),
            "--output_dir",
            str(output),
            "--eval_size",
            "2",
        ]
        with (
            patch("sys.argv", argv),
            patch.object(
                generate, "generate_completions", side_effect=completions
            ) as sample,
            patch(
                "datasets.load_dataset",
                side_effect=AssertionError("Unexpected Hub access"),
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            generate.main()
        self.assertEqual(sample.call_count, 2)
        self.assertEqual(
            len((output / "completions.jsonl").read_text().splitlines()), 2
        )
        metadata = json.loads((output / "generation_config.json").read_text())
        self.assertEqual(metadata["dataset_path"], str(dataset_path.resolve()))
        self.assertEqual(metadata["split"], "test")


if __name__ == "__main__":
    unittest.main()
