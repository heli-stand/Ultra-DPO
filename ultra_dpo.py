# Copyright 2020-2025 The HuggingFace Team. All rights reserved.
# Copyright 2026 The Ultra-DPO authors.
# SPDX-License-Identifier: Apache-2.0
# Includes code adapted from TRL 0.17.0 for Ultra-DPO on HH-RLHF.
# Changes: paper terminology, local checkpoint loading, portable launch and final export.
"""Ultra-DPO training on HH-RLHF."""

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from accelerate import utils as accelerate_utils

_USE_DEEPSPEED = os.environ.get("ACCELERATE_USE_DEEPSPEED", "false").lower() == "true"
if not _USE_DEEPSPEED:
    # Disable TRL 0.17.0's optional DeepSpeed import for ordinary DDP launches.
    def _deepspeed_is_disabled():
        return False

    accelerate_utils.is_deepspeed_available = _deepspeed_is_disabled

import trl
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
from transformers.data.data_collator import DataCollatorMixin
from trl import DPOConfig, DPOTrainer
from trl.models.utils import unwrap_model_for_generation
from trl.trainer.utils import empty_cache, flush_left, pad, selective_log_softmax

from common import HH_RLHF_DATASET, load_local_hh_rlhf, require_local_checkpoint
from on_policy_sampling import (
    build_on_policy_generation_config,
    mask_completions_after_eos,
)

if _USE_DEEPSPEED:
    from deepspeed.runtime.fp16.loss_scaler import LossScaler
    from deepspeed.runtime.zero.config import ZeroStageEnum
    from deepspeed.utils.tensor_fragment import fragment_address

    torch.serialization.add_safe_globals([LossScaler, ZeroStageEnum, fragment_address])


EVAL_SAVE_INTERVAL_EPOCHS = 0.2


class EpochIntervalCallback(TrainerCallback):
    """Evaluate and save at the first optimizer update reaching each epoch fraction."""

    def __init__(self, interval=EVAL_SAVE_INTERVAL_EPOCHS):
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("The epoch interval must be positive and finite.")
        self.interval = interval
        self.next_boundary = 1

    def on_train_begin(self, args, state, control, **kwargs):
        self.next_boundary = math.floor((state.epoch or 0) / self.interval + 1e-9) + 1
        return control

    def on_step_end(self, args, state, control, **kwargs):
        boundary = math.floor((state.epoch or 0) / self.interval + 1e-9)
        if boundary >= self.next_boundary:
            control.should_evaluate = True
            control.should_save = True
            self.next_boundary = boundary + 1
        return control


@dataclass
class DataCollatorForUltraDPO(DataCollatorMixin):
    """
    Data collator used for preference data. Inputs are dynamically padded to the maximum length of a batch if they
    are not all of the same length.
    """

    pad_token_id: int
    return_tensors: str = "pt"

    def torch_call(self, examples):
        # Convert to tensor
        prompt_input_ids = [
            torch.tensor(example["prompt_input_ids"]) for example in examples
        ]
        prompt_attention_mask = [
            torch.ones_like(input_ids) for input_ids in prompt_input_ids
        ]

        prompt_ids = [torch.tensor(example["prompt_ids"]) for example in examples]
        prompt_mask = [torch.ones_like(ids) for ids in prompt_ids]

        chosen_input_ids = [
            torch.tensor(example["chosen_input_ids"]) for example in examples
        ]
        chosen_attention_mask = [
            torch.ones_like(input_ids) for input_ids in chosen_input_ids
        ]
        rejected_input_ids = [
            torch.tensor(example["rejected_input_ids"]) for example in examples
        ]
        rejected_attention_mask = [
            torch.ones_like(input_ids) for input_ids in rejected_input_ids
        ]
        if "ref_chosen_logps" in examples[0] and "ref_rejected_logps" in examples[0]:
            ref_chosen_logps = torch.tensor(
                [example["ref_chosen_logps"] for example in examples]
            )
            ref_rejected_logps = torch.tensor(
                [example["ref_rejected_logps"] for example in examples]
            )

        # Pad
        output = {}
        output["prompt_input_ids"] = pad(
            prompt_input_ids, padding_value=self.pad_token_id, padding_side="left"
        )
        output["prompt_attention_mask"] = pad(
            prompt_attention_mask, padding_value=0, padding_side="left"
        )

        output["prompt_ids"] = pad(
            prompt_ids, padding_value=self.pad_token_id, padding_side="left"
        )
        output["prompt_mask"] = pad(prompt_mask, padding_value=0, padding_side="left")

        output["chosen_input_ids"] = pad(
            chosen_input_ids, padding_value=self.pad_token_id
        )
        output["chosen_attention_mask"] = pad(chosen_attention_mask, padding_value=0)
        output["rejected_input_ids"] = pad(
            rejected_input_ids, padding_value=self.pad_token_id
        )
        output["rejected_attention_mask"] = pad(
            rejected_attention_mask, padding_value=0
        )
        if "ref_chosen_logps" in examples[0] and "ref_rejected_logps" in examples[0]:
            output["ref_chosen_logps"] = ref_chosen_logps
            output["ref_rejected_logps"] = ref_rejected_logps

        return output


def concatenated_forward(self, model, batch):
    """Compute completion log probabilities with response masks."""
    num_examples = batch["prompt_input_ids"].shape[0]

    concatenated_batch = self.concatenated_inputs(
        batch, padding_value=self.padding_value
    )

    model_kwargs = {}

    prompt_input_ids = concatenated_batch["prompt_input_ids"]
    prompt_attention_mask = concatenated_batch["prompt_attention_mask"]
    completion_input_ids = concatenated_batch["completion_input_ids"]
    completion_attention_mask = concatenated_batch["completion_attention_mask"]

    # Concatenate the prompt and completion inputs
    input_ids = torch.cat((prompt_input_ids, completion_input_ids), dim=1)
    attention_mask = torch.cat(
        (prompt_attention_mask, completion_attention_mask), dim=1
    )
    # Mask the prompt but not the completion for the loss
    loss_mask = torch.cat(
        (torch.zeros_like(prompt_attention_mask), completion_attention_mask),
        dim=1,
    )

    # Flush left to reduce the memory usage
    # [[0, 0, x, x, x, x],  ->  [[x, x, x, x],
    #  [0, x, x, x, 0, 0]]       [x, x, x, 0]]
    attention_mask, input_ids, loss_mask = flush_left(
        attention_mask, input_ids, loss_mask
    )

    # Truncate right
    if self.max_length is not None:
        if self.truncation_mode == "keep_end":
            input_ids = input_ids[:, -self.max_length :]
            attention_mask = attention_mask[:, -self.max_length :]
            loss_mask = loss_mask[:, -self.max_length :]
        elif self.truncation_mode == "keep_start":
            input_ids = input_ids[:, : self.max_length]
            attention_mask = attention_mask[:, : self.max_length]
            loss_mask = loss_mask[:, : self.max_length]
        else:
            raise ValueError(
                f"Unknown truncation mode: '{self.truncation_mode}'. Should be one of ['keep_end', "
                "'keep_start']."
            )

    # use_logits_to_keep:
    # Compute logits_to_keep based on loss_mask pattern:
    # [[0, 0, 0, x, x, x, x],
    #  [0, 0, 0, x, x, x, 0]]
    #         ^ start computing logits from here ([:, -(7-3+1):])
    first_compute_index = loss_mask.nonzero(as_tuple=True)[1].min()
    logits_to_keep = (
        loss_mask.shape[1] - first_compute_index
    ).item() + 1  # +1 for the first label
    model_kwargs["logits_to_keep"] = logits_to_keep
    model_kwargs["attention_mask"] = attention_mask

    logits = model(input_ids, **model_kwargs).logits

    # Offset the logits by one to align with the labels
    labels = torch.roll(input_ids, shifts=-1, dims=1)
    loss_mask = torch.roll(loss_mask, shifts=-1, dims=1).bool()

    # self.use_logits_to_keep:
    # Align labels with logits
    # logits:    -,  -, [x2, x3, x4, x5, x6]
    #                     ^ --------- ^       after logits[:, :-1, :]
    # labels:   [y0, y1, y2, y3, y4, y5, y6]
    #                         ^ --------- ^   with logits_to_keep=4, [:, -4:]
    # loss_mask: [0,  0,  0,  1,  1,  1,  1]
    labels = labels[:, -logits_to_keep:]
    loss_mask = loss_mask[:, -logits_to_keep:]

    if logits.shape[:2] != labels.shape[:2]:
        seq_len = labels.shape[1]
        logits = logits[:, -seq_len:]

    del (
        input_ids,
        attention_mask,
        prompt_input_ids,
        prompt_attention_mask,
        completion_input_ids,
        completion_attention_mask,
    )
    del concatenated_batch, model_kwargs
    if getattr(self, "empty_cache_between_forwards", True):
        empty_cache()

    # Compute the log probabilities of the labels
    labels[~loss_mask] = 0  # dummy token; we'll ignore the losses on these tokens later
    per_token_logps = selective_log_softmax(logits, labels)
    per_token_logps[~loss_mask] = 0
    per_token_logps = torch.roll(per_token_logps, shifts=1, dims=1)

    all_logps = per_token_logps.sum(-1)

    output = {}

    output["chosen_logps"] = all_logps[:num_examples]
    output["rejected_logps"] = all_logps[num_examples:]

    # Compute the mean logits
    mean_chosen_logits = logits[:num_examples][loss_mask[:num_examples]].mean()
    mean_rejected_logits = logits[num_examples:][loss_mask[num_examples:]].mean()

    output["mean_chosen_logits"] = mean_chosen_logits
    output["mean_rejected_logits"] = mean_rejected_logits

    return output


def ultra_dpo_forward(
    self,
    model,
    prompt_input_ids,
    prompt_attention_mask,
    completion_input_ids,
    completion_attention_mask,
):
    """Compute completion log probabilities with response masks."""

    model_kwargs = {}

    # Concatenate the prompt and completion inputs
    input_ids = torch.cat((prompt_input_ids, completion_input_ids), dim=1)
    attention_mask = torch.cat(
        (prompt_attention_mask, completion_attention_mask), dim=1
    )
    # Mask the prompt but not the completion for the loss
    loss_mask = torch.cat(
        (torch.zeros_like(prompt_attention_mask), completion_attention_mask),
        dim=1,
    )

    # Flush left to reduce the memory usage
    # [[0, 0, x, x, x, x],  ->  [[x, x, x, x],
    #  [0, x, x, x, 0, 0]]       [x, x, x, 0]]
    attention_mask, input_ids, loss_mask = flush_left(
        attention_mask, input_ids, loss_mask
    )

    if self.use_logits_to_keep:
        # Compute logits_to_keep based on loss_mask pattern:
        # [[0, 0, 0, x, x, x, x],
        #  [0, 0, 0, x, x, x, 0]]
        #         ^ start computing logits from here ([:, -(7-3+1):])
        first_compute_index = loss_mask.nonzero(as_tuple=True)[1].min()
        logits_to_keep = (
            loss_mask.shape[1] - first_compute_index
        ).item() + 1  # +1 for the first label
        model_kwargs["logits_to_keep"] = logits_to_keep

    model_kwargs["attention_mask"] = attention_mask

    outputs = model(input_ids, **model_kwargs)
    logits = outputs.logits

    # Offset the logits by one to align with the labels
    labels = torch.roll(input_ids, shifts=-1, dims=1)
    loss_mask = torch.roll(loss_mask, shifts=-1, dims=1).bool()

    if self.use_logits_to_keep:
        # Align labels with logits
        # logits:    -,  -, [x2, x3, x4, x5, x6]
        #                     ^ --------- ^       after logits[:, :-1, :]
        # labels:   [y0, y1, y2, y3, y4, y5, y6]
        #                         ^ --------- ^   with logits_to_keep=4, [:, -4:]
        # loss_mask: [0,  0,  0,  1,  1,  1,  1]
        labels = labels[:, -logits_to_keep:]
        loss_mask = loss_mask[:, -logits_to_keep:]

    del (
        input_ids,
        attention_mask,
        prompt_input_ids,
        prompt_attention_mask,
        completion_input_ids,
        completion_attention_mask,
    )
    del model_kwargs
    if getattr(self, "empty_cache_between_forwards", True):
        empty_cache()
    # Compute the log probabilities of the labels
    labels[~loss_mask] = 0  # dummy token; we'll ignore the losses on these tokens later
    per_token_logps = selective_log_softmax(logits, labels)
    per_token_logps[~loss_mask] = 0
    per_token_logps = torch.roll(per_token_logps, shifts=1, dims=1)

    all_logps = per_token_logps.sum(-1)

    return all_logps


def ultra_dpo_get_batch_loss_metrics(
    self,
    model,
    batch,
    train_eval="train",
):
    """Compute the Ultra-DPO loss and other metrics for the given batch of inputs for train or test."""

    metrics = {}

    # Calculate the on-policy self-alignment loss first.
    if train_eval == "eval":
        prefix = "eval_"
    else:
        prefix = ""

    batch_size = batch["prompt_ids"].shape[0]
    k_shot = self.k_shot
    if k_shot < 2:
        raise ValueError("Ultra-DPO on-policy sampling requires k_shot >= 2.")

    model.eval()
    with torch.no_grad():
        with unwrap_model_for_generation(
            self.model_wrapped, self.accelerator, gather_deepspeed3_params=True
        ) as unwrapped_model:
            batch["prompt_ids"] = batch["prompt_ids"].repeat(k_shot, 1)
            batch["prompt_mask"] = batch["prompt_mask"].repeat(k_shot, 1)

            prompt_completion_ids = unwrapped_model.generate(
                batch["prompt_ids"],
                attention_mask=batch["prompt_mask"],
                generation_config=self.generation_config,
            )

            empty_cache()

        # Compute prompt length and extract completion ids
        completion_ids = prompt_completion_ids[:, batch["prompt_ids"].size(1) :]

        completion_mask, has_eos = mask_completions_after_eos(
            completion_ids,
            self.generation_config.eos_token_id,
        )

        # Compute ref logprobs for the completion
        ref_logps = self.forward(
            self.ref_model,
            batch["prompt_ids"],
            batch["prompt_mask"],
            completion_ids,
            completion_mask,
        )

        empty_cache()

    if train_eval == "train":
        model.train()

    # calculate online regularization loss
    logps = self.forward(
        model,
        batch["prompt_ids"],
        batch["prompt_mask"],
        completion_ids,
        completion_mask,
    )

    kl = logps - ref_logps

    beta1 = self.beta1
    beta2 = self.beta2

    implicit_rewards = (beta1) * kl

    implicit_rewards = implicit_rewards.reshape(k_shot, batch_size)
    baseline = implicit_rewards.mean(dim=0)

    advantages = implicit_rewards - baseline
    advantages = advantages.flatten()

    ratio = torch.exp(logps - logps.detach())

    self_alignment_losses = -(advantages.detach() - beta2 * kl) * ratio

    metrics[f"{prefix}self_alignment_loss"] = (
        self.accelerator.gather_for_metrics(self_alignment_losses)
        .detach()
        .mean()
        .item()
    )

    metrics[f"{prefix}entropy"] = (
        self.accelerator.gather_for_metrics(-logps).detach().mean().item()
    )
    metrics[f"{prefix}eos_token_rate"] = (
        self.accelerator.gather(has_eos).float().mean().item()
    )
    metrics[f"{prefix}completion_length"] = (
        self.accelerator.gather(completion_mask.sum(dim=1)).float().mean().item()
    )
    metrics[f"{prefix}rewards/online"] = (
        self.accelerator.gather_for_metrics(kl * beta1).detach().mean().item()
    )
    metrics[f"{prefix}kl"] = (
        self.accelerator.gather_for_metrics(kl).detach().mean().item()
    )

    del (
        kl,
        completion_ids,
        completion_mask,
        has_eos,
        logps,
        ref_logps,
        batch["prompt_ids"],
        batch["prompt_mask"],
    )
    empty_cache()

    # then compute dpo loss

    model_output = self.concatenated_forward(model, batch)
    ref_chosen_logps, ref_rejected_logps = self.compute_ref_log_probs(batch)

    dpo_losses, chosen_rewards, rejected_rewards = self.dpo_loss(
        model_output["chosen_logps"],
        model_output["rejected_logps"],
        ref_chosen_logps,
        ref_rejected_logps,
    )
    reward_accuracies = (chosen_rewards > rejected_rewards).float()

    metrics[f"{prefix}rewards/chosen"] = (
        self.accelerator.gather_for_metrics(chosen_rewards).mean().item()
    )
    metrics[f"{prefix}rewards/rejected"] = (
        self.accelerator.gather_for_metrics(rejected_rewards).mean().item()
    )
    metrics[f"{prefix}rewards/accuracies"] = (
        self.accelerator.gather_for_metrics(reward_accuracies).mean().item()
    )
    metrics[f"{prefix}rewards/margins"] = (
        self.accelerator.gather_for_metrics(chosen_rewards - rejected_rewards)
        .mean()
        .item()
    )
    metrics[f"{prefix}logps/chosen"] = (
        self.accelerator.gather_for_metrics(model_output["chosen_logps"])
        .detach()
        .mean()
        .item()
    )
    metrics[f"{prefix}logps/rejected"] = (
        self.accelerator.gather_for_metrics(model_output["rejected_logps"])
        .detach()
        .mean()
        .item()
    )
    metrics[f"{prefix}logits/chosen"] = (
        self.accelerator.gather_for_metrics(model_output["mean_chosen_logits"])
        .detach()
        .mean()
        .item()
    )
    metrics[f"{prefix}logits/rejected"] = (
        self.accelerator.gather_for_metrics(model_output["mean_rejected_logits"])
        .detach()
        .mean()
        .item()
    )

    metrics[f"{prefix}dpo_loss"] = (
        self.accelerator.gather_for_metrics(dpo_losses).detach().mean().item()
    )

    self_loss = self_alignment_losses.mean() * self.lambda_coef
    dpo_loss = dpo_losses.mean()
    total_loss = self_loss + dpo_loss

    del model_output, chosen_rewards, rejected_rewards, batch
    empty_cache()

    return total_loss, metrics


def ultra_dpo_tokenize_row(
    features,
    processing_class,
    max_prompt_length,
    max_completion_length,
    add_special_tokens,
):
    """
    Tokenize a row of the dataset.
    """
    tokenizer = processing_class  # the processing class is a tokenizer
    prompt_input_ids = tokenizer(features["prompt"], add_special_tokens=False)[
        "input_ids"
    ]
    chosen_input_ids = tokenizer(features["chosen"], add_special_tokens=False)[
        "input_ids"
    ]
    rejected_input_ids = tokenizer(features["rejected"], add_special_tokens=False)[
        "input_ids"
    ]

    prompt = (
        features["prompt"].split("<|im_start|>assistant\n")[0]
        + "<|im_start|>assistant\n"
    )
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]

    # Add special tokens (typically for encoder-decoder models)
    if add_special_tokens:
        if tokenizer.bos_token_id is not None:
            prompt_input_ids = [tokenizer.bos_token_id] + prompt_input_ids
        if tokenizer.eos_token_id is not None:
            prompt_input_ids = prompt_input_ids + [tokenizer.eos_token_id]

    # no need for extra eos after template

    # Truncate prompt and completion sequences
    if max_prompt_length is not None:
        prompt_input_ids = prompt_input_ids[-max_prompt_length:]
        prompt_ids = prompt_ids[-max_prompt_length:]
    if max_completion_length is not None:
        chosen_input_ids = chosen_input_ids[:max_completion_length]
        rejected_input_ids = rejected_input_ids[:max_completion_length]

    return {
        "prompt_input_ids": prompt_input_ids,
        "chosen_input_ids": chosen_input_ids,
        "rejected_input_ids": rejected_input_ids,
        "prompt_ids": prompt_ids,
    }


def train(args):
    if trl.__version__ != "0.17.0":
        raise RuntimeError(
            "This implementation requires trl==0.17.0; install requirements.txt."
        )
    model_path = require_local_checkpoint(args.model_path)
    args.dataset_path = str(Path(args.dataset_path).expanduser().resolve())
    dataset = load_local_hh_rlhf(args.dataset_path)
    output_path = Path(args.output_dir).expanduser().resolve()
    if output_path.exists() and any(output_path.iterdir()):
        raise ValueError("Use an empty --output_dir for a new training run.")
    args.output_dir = str(output_path)
    set_seed(args.seed)
    training_args = DPOConfig(
        bf16=True,
        beta=args.beta1,
        loss_type="sigmoid",
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        logging_steps=10,
        logging_first_step=True,
        # EpochIntervalCallback schedules both events from epoch progress.
        save_strategy="no",
        eval_strategy="no",
        do_eval=True,
        per_device_eval_batch_size=args.per_device_train_batch_size,
        report_to="tensorboard",
        num_train_epochs=args.num_train_epochs,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs=dict(use_reentrant=False),
        seed=args.seed,
        max_length=args.max_length,
        max_prompt_length=args.max_length // 2,
        max_completion_length=args.max_length // 2,
        max_grad_norm=1.0,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=15,
        optim="adamw_torch",
        learning_rate=args.lr,
        weight_decay=0.0,
        dataloader_drop_last=True,
        save_only_model=True,
        remove_unused_columns=False,
        use_logits_to_keep=True,
    )
    model_kwargs = dict(
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16,
        use_cache=False,
        local_files_only=True,
    )
    model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
    ref_model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tokenizer.pad_token_id = tokenizer.eos_token_id

    # Install the Ultra-DPO loss, forward pass, and tokenization methods.
    DPOTrainer.get_batch_loss_metrics = ultra_dpo_get_batch_loss_metrics
    DPOTrainer.forward = ultra_dpo_forward
    DPOTrainer.tokenize_row = staticmethod(ultra_dpo_tokenize_row)
    DPOTrainer.concatenated_forward = concatenated_forward
    trainer = DPOTrainer(
        model,
        ref_model=ref_model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        processing_class=tokenizer,
        data_collator=DataCollatorForUltraDPO(pad_token_id=tokenizer.pad_token_id),
        callbacks=[EpochIntervalCallback()],
    )
    trainer.generation_config = build_on_policy_generation_config(
        tokenizer,
        max_new_tokens=args.max_length // 2,
        temperature=1.0,
        top_k=200,
        top_p=1.0,
    )
    trainer.beta1 = args.beta1
    trainer.beta2 = args.beta2
    # `lambda` is a Python keyword; the CLI uses --lambda and Python uses lambda_coef.
    trainer.lambda_coef = args.lambda_coef
    trainer.k_shot = args.k_shot
    global_batch_size = (
        args.per_device_train_batch_size
        * args.gradient_accumulation_steps
        * trainer.accelerator.num_processes
    )
    if global_batch_size != 128:
        raise ValueError(
            f"The HH-RLHF recipe requires global batch size 128, got {global_batch_size}. "
            "Adjust per-device batch size or gradient accumulation for your GPU count."
        )
    if trainer.accelerator.is_main_process:
        output = Path(args.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        config = vars(args).copy()
        config["lambda"] = config.pop("lambda_coef")
        config.update(
            dataset=HH_RLHF_DATASET,
            dataset_fingerprint=dataset["train"]._fingerprint,
            train_examples=len(dataset["train"]),
            model_path=model_path,
            world_size=trainer.accelerator.num_processes,
            global_batch_size=global_batch_size,
            eval_examples=len(dataset["test"]),
            eval_save_interval_epochs=EVAL_SAVE_INTERVAL_EPOCHS,
            trl_version=trl.__version__,
            torch_version=torch.__version__,
            generation=dict(temperature=1.0, top_k=200, top_p=1.0),
        )
        initialization_metadata = Path(model_path) / "download_metadata.json"
        if initialization_metadata.is_file():
            config["initialization"] = json.loads(initialization_metadata.read_text())
        dataset_metadata = Path(args.dataset_path) / "download_metadata.json"
        if dataset_metadata.is_file():
            config["dataset_download"] = json.loads(dataset_metadata.read_text())
        (output / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    trainer.train()
    trainer.save_model(args.output_dir)
    if trainer.accelerator.is_main_process:
        tokenizer.save_pretrained(args.output_dir)


def parse_args(argv=None):
    from common import DEFAULT_DATASET_PATH, DEFAULT_MODEL_PATH

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model_path",
        default=DEFAULT_MODEL_PATH,
        help="Pre-downloaded SFT checkpoint directory.",
    )
    parser.add_argument("--output_dir", default="outputs/ultra-dpo-hh-rlhf/seed-42")
    parser.add_argument("--dataset_path", default=DEFAULT_DATASET_PATH)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=5e-8)
    parser.add_argument(
        "--beta1",
        type=float,
        default=0.05,
        help="Offline DPO regularization coefficient.",
    )
    parser.add_argument(
        "--beta2",
        type=float,
        default=0.005,
        help="On-policy KL regularization coefficient.",
    )
    parser.add_argument(
        "--lambda",
        dest="lambda_coef",
        type=float,
        default=0.03,
        help="Self-alignment weight.",
    )
    parser.add_argument("--k_shot", type=int, default=2)
    parser.add_argument("--per_device_train_batch_size", type=int, default=32)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=2)
    parser.add_argument("--num_train_epochs", type=float, default=1.0)
    parser.add_argument("--max_length", type=int, default=512)
    args = parser.parse_args(argv)
    if args.k_shot < 2:
        parser.error("--k_shot must be at least 2")
    if (
        min(args.beta1, args.beta2, args.lambda_coef, args.lr, args.num_train_epochs)
        <= 0
    ):
        parser.error("Coefficients, learning rate, and epochs must be positive.")
    if min(args.per_device_train_batch_size, args.gradient_accumulation_steps) < 1:
        parser.error("Batch size and gradient accumulation must be positive.")
    if args.max_length < 2 or args.max_length % 2:
        parser.error("--max_length must be a positive even number")
    return args


if __name__ == "__main__":
    train(parse_args())
