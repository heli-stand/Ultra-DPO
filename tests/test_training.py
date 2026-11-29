"""Exercise response masking against a real, randomly initialized tiny Qwen."""

from types import SimpleNamespace
import unittest

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from on_policy_sampling import mask_completions_after_eos
from ultra_dpo import DataCollatorForUltraDPO, ultra_dpo_forward


class TrainingTests(unittest.TestCase):
    def test_forward_matches_unpadded_response_likelihoods_and_gradients(self):
        torch.manual_seed(42)
        model = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                pad_token_id=0,
                bos_token_id=1,
                eos_token_id=2,
            )
        ).eval()
        owner = SimpleNamespace(
            use_logits_to_keep=True, empty_cache_between_forwards=False
        )
        prompts = torch.tensor([[0, 1, 5], [1, 6, 7]])
        prompt_masks = torch.tensor([[0, 1, 1], [1, 1, 1]])
        completions = torch.tensor([[8, 2, 0], [9, 10, 2]])
        masks = torch.tensor([[1, 1, 0], [1, 1, 1]])
        actual = ultra_dpo_forward(
            owner, model, prompts, prompt_masks, completions, masks
        )
        expected = []
        for prompt, prompt_mask, completion, mask in zip(
            prompts, prompt_masks, completions, masks
        ):
            prompt = prompt[prompt_mask.bool()]
            completion = completion[mask.bool()]
            tokens = torch.cat([prompt, completion]).unsqueeze(0)
            logits = model(tokens).logits[0, len(prompt) - 1 : -1]
            expected.append(
                logits.log_softmax(-1).gather(-1, completion[:, None]).sum()
            )
        expected = torch.stack(expected)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        parameters = tuple(model.parameters())
        actual_grad = torch.autograd.grad(actual.sum(), parameters, retain_graph=True)
        expected_grad = torch.autograd.grad(expected.sum(), parameters)
        for left, right in zip(actual_grad, expected_grad):
            torch.testing.assert_close(left, right, rtol=1e-4, atol=1e-5)

    def test_eos_padding_and_different_length_prompts(self):
        ids = torch.tensor([[4, 2, 2, 2], [4, 5, 3, 2], [4, 5, 6, 7]])
        masks, has_eos = mask_completions_after_eos(ids, [2, 3])
        self.assertEqual(masks.tolist(), [[1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]])
        self.assertEqual(has_eos.tolist(), [True, True, False])
        batch = DataCollatorForUltraDPO(0)(
            [
                dict(
                    prompt_input_ids=[1, 5],
                    prompt_ids=[1, 5],
                    chosen_input_ids=[6, 2],
                    rejected_input_ids=[7, 2],
                ),
                dict(
                    prompt_input_ids=[1],
                    prompt_ids=[1],
                    chosen_input_ids=[8, 9, 2],
                    rejected_input_ids=[10, 2],
                ),
            ]
        )
        self.assertEqual(batch["prompt_ids"].tolist(), [[1, 5], [0, 1]])
        self.assertEqual(
            batch["chosen_attention_mask"].tolist(), [[1, 1, 0], [1, 1, 1]]
        )


if __name__ == "__main__":
    unittest.main()
