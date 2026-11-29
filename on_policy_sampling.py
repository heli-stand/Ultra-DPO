"""Shared on-policy generation configuration and EOS masking."""

import torch
from transformers import GenerationConfig


def build_on_policy_generation_config(
    tokenizer,
    max_new_tokens,
    temperature=1.0,
    top_k=200,
    top_p=1.0,
):
    """Build the common rollout configuration used by alignment trainers."""
    if tokenizer.eos_token_id is None:
        raise ValueError("On-policy sampling requires a tokenizer EOS token.")
    if tokenizer.pad_token_id is None:
        raise ValueError("On-policy sampling requires a tokenizer padding token.")
    if temperature <= 0:
        raise ValueError("Sampling temperature must be greater than zero.")
    if top_k < 0:
        raise ValueError("top_k must be non-negative.")
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be in the interval (0, 1].")

    eos_token_ids = [tokenizer.eos_token_id]
    for token in ("<|im_end|>", "<|endoftext|>"):
        token_id = tokenizer.convert_tokens_to_ids(token)
        if (
            token_id is not None
            and token_id != tokenizer.unk_token_id
            and token_id not in eos_token_ids
        ):
            eos_token_ids.append(token_id)

    return GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=True,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=eos_token_ids,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        use_cache=True,
        cache_implementation="dynamic",
    )


def mask_completions_after_eos(completion_ids, eos_token_ids):
    """Include the first configured EOS token and mask all following tokens."""
    eos_token_ids = torch.as_tensor(
        eos_token_ids,
        device=completion_ids.device,
    ).reshape(-1)
    is_eos = torch.isin(completion_ids, eos_token_ids)
    has_eos = is_eos.any(dim=1)
    eos_indices = torch.full(
        (completion_ids.shape[0],),
        completion_ids.shape[1],
        dtype=torch.long,
        device=completion_ids.device,
    )
    eos_indices[has_eos] = is_eos.int().argmax(dim=1)[has_eos]
    sequence_indices = torch.arange(
        completion_ids.shape[1],
        device=completion_ids.device,
    ).expand(completion_ids.shape[0], -1)
    completion_mask = (sequence_indices <= eos_indices.unsqueeze(1)).int()
    return completion_mask, has_eos
