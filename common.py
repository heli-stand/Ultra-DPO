"""Shared HH-RLHF model and dataset settings."""

from pathlib import Path

HH_RLHF_DATASET = "heli-stand/hh-rlhf"
SFT_MODEL = "heli-stand/Qwen2.5-7B-hh-rlhf-sft"
DEFAULT_MODEL_PATH = "models/Qwen2.5-7B-hh-rlhf-sft"
DEFAULT_DATASET_PATH = "data/hh-rlhf"


def require_local_checkpoint(path):
    """Require a downloaded model so training never silently fetches weights."""
    checkpoint = Path(path).expanduser().resolve()
    if not checkpoint.is_dir() or not (checkpoint / "config.json").is_file():
        raise ValueError(
            f"Download the model and dataset first: python download.py --model_path {path}"
        )
    if not (checkpoint / "tokenizer_config.json").is_file():
        raise ValueError(f"Missing tokenizer_config.json in {checkpoint}")
    if not any(checkpoint.glob("*.safetensors")) and not any(
        checkpoint.glob("pytorch_model*.bin")
    ):
        raise ValueError(f"Missing model weights in {checkpoint}")
    return str(checkpoint)


def load_local_hh_rlhf(path):
    """Load the downloaded HH-RLHF splits without contacting Hugging Face."""
    directory = Path(path).expanduser().resolve()
    if not (directory / "dataset_dict.json").is_file():
        raise ValueError(
            f"Download HH-RLHF first: python download.py --dataset_path {path}"
        )

    from datasets import load_from_disk

    dataset = load_from_disk(str(directory))
    if not {"train", "test"}.issubset(dataset):
        raise ValueError(f"Expected HH-RLHF train and test splits in {directory}")
    for split in ("train", "test"):
        if not {"prompt", "chosen", "rejected"}.issubset(dataset[split].column_names):
            raise ValueError(f"Missing HH-RLHF preference columns in {split}")
    return dataset
