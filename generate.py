"""Generate paired HH-RLHF responses for Ultra-DPO and its SFT reference."""

import argparse
import gc
import json
import random
from pathlib import Path

from common import (
    DEFAULT_DATASET_PATH,
    DEFAULT_MODEL_PATH,
    HH_RLHF_DATASET,
    load_local_hh_rlhf,
    require_local_checkpoint,
)


def generate_completions(model_path, tokenizer_path, prompts, args):
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    stop_ids = list(
        dict.fromkeys(
            [tokenizer.eos_token_id]
            + [
                tokenizer.convert_tokens_to_ids(t)
                for t in ("<|im_end|>", "<|endoftext|>")
            ]
        )
    )
    stop_ids = [i for i in stop_ids if i is not None and i != tokenizer.unk_token_id]
    kwargs = dict(
        model=model_path,
        tokenizer=tokenizer_path,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=args.seed,
    )
    if args.max_model_len is not None:
        kwargs["max_model_len"] = args.max_model_len
    model = LLM(**kwargs)
    sampling = SamplingParams(
        temperature=0.7,
        top_k=50,
        top_p=1.0,
        max_tokens=256,
        stop_token_ids=stop_ids,
        seed=args.seed,
    )
    outputs = model.chat(prompts, sampling)
    completions = [output.outputs[0].text for output in outputs]
    lengths = [len(output.outputs[0].token_ids) for output in outputs]
    del outputs, model
    gc.collect()
    torch.cuda.empty_cache()
    return completions, lengths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model_path", required=True, help="Local Ultra-DPO checkpoint."
    )
    parser.add_argument("--reference_path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output_dir", default="outputs/hh_rlhf_eval")
    parser.add_argument("--dataset_path", default=DEFAULT_DATASET_PATH)
    parser.add_argument("--eval_size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    parser.add_argument("--max_model_len", type=int, default=None)
    args = parser.parse_args()
    args.model_path = require_local_checkpoint(args.model_path)
    args.reference_path = require_local_checkpoint(args.reference_path)
    output_dir = Path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        parser.error(
            "--output_dir must be empty; use a new directory for a new evaluation."
        )
    if args.eval_size < 1 or args.tensor_parallel_size < 1:
        parser.error("Evaluation size and tensor parallel size must be positive.")
    if not 0 < args.gpu_memory_utilization <= 1:
        parser.error("--gpu_memory_utilization must be in (0, 1].")

    args.dataset_path = str(Path(args.dataset_path).expanduser().resolve())
    dataset = load_local_hh_rlhf(args.dataset_path)["test"]
    if args.eval_size > len(dataset):
        parser.error("--eval_size exceeds the number of test examples.")
    indices = random.Random(args.seed).sample(range(len(dataset)), args.eval_size)
    # Evaluate the first user turn of each example.
    prompts = [dataset[i]["prompt"][:1] for i in indices]
    if any(not p or p[0]["role"] != "user" for p in prompts):
        raise ValueError("HH-RLHF evaluation requires an initial user message.")
    model_text, model_lengths = generate_completions(
        args.model_path, args.reference_path, prompts, args
    )
    reference_text, reference_lengths = generate_completions(
        args.reference_path, args.reference_path, prompts, args
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "completions.jsonl").open("w") as stream:
        for i, prompt, text, reference, length, ref_length in zip(
            indices,
            prompts,
            model_text,
            reference_text,
            model_lengths,
            reference_lengths,
        ):
            row = dict(
                custom_id=f"hh-{i}",
                source_index=i,
                prompt=prompt,
                model_completion=text,
                reference_completion=reference,
                model_tokens=length,
                reference_tokens=ref_length,
            )
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    metadata = vars(args).copy()
    metadata.update(
        dataset=HH_RLHF_DATASET,
        dataset_fingerprint=dataset._fingerprint,
        split="test",
        source_indices=indices,
        prompt_policy="first_user_turn",
        temperature=0.7,
        top_k=50,
        top_p=1.0,
        max_new_tokens=256,
    )
    dataset_metadata = Path(args.dataset_path) / "download_metadata.json"
    if dataset_metadata.is_file():
        metadata["dataset_download"] = json.loads(dataset_metadata.read_text())
    (output_dir / "generation_config.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(
        f"Saved {len(indices)} paired responses to {output_dir / 'completions.jsonl'}"
    )


if __name__ == "__main__":
    main()
