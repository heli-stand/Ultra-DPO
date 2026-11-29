"""Download the SFT checkpoint and HH-RLHF dataset before training."""

import argparse
import json
from pathlib import Path

from common import (
    DEFAULT_DATASET_PATH,
    DEFAULT_MODEL_PATH,
    HH_RLHF_DATASET,
    SFT_MODEL,
    require_local_checkpoint,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--dataset_path", default=DEFAULT_DATASET_PATH)
    parser.add_argument("--model_revision", default="main")
    parser.add_argument("--dataset_revision", default="main")
    args = parser.parse_args(argv)
    args.model_path = str(Path(args.model_path).expanduser().resolve())
    args.dataset_path = str(Path(args.dataset_path).expanduser().resolve())
    if args.model_path == args.dataset_path:
        parser.error("Use separate model and dataset directories.")

    from datasets import load_dataset
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    info = api.model_info(SFT_MODEL, revision=args.model_revision)
    snapshot_download(repo_id=SFT_MODEL, revision=info.sha, local_dir=args.model_path)
    checkpoint = require_local_checkpoint(args.model_path)
    metadata = {"repo_id": SFT_MODEL, "revision": info.sha}
    (Path(checkpoint) / "download_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(f"Downloaded {SFT_MODEL} at {info.sha} to {checkpoint}")

    info = api.dataset_info(HH_RLHF_DATASET, revision=args.dataset_revision)
    dataset = load_dataset(HH_RLHF_DATASET, revision=info.sha)
    dataset.save_to_disk(args.dataset_path)
    metadata = {
        "repo_id": HH_RLHF_DATASET,
        "revision": info.sha,
        "splits": {name: len(split) for name, split in dataset.items()},
    }
    (Path(args.dataset_path) / "download_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(f"Downloaded {HH_RLHF_DATASET} at {info.sha} to {args.dataset_path}")


if __name__ == "__main__":
    main()
