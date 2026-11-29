"""Check fractional-epoch evaluation and checkpointing with real TRL training."""

import contextlib
import copy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
import torch
from transformers import (
    PreTrainedTokenizerFast,
    Qwen2Config,
    Qwen2ForCausalLM,
    TrainerCallback,
    TrainerControl,
    TrainerState,
)
from trl import DPOConfig, DPOTrainer

import ultra_dpo


class EpochScheduleTests(unittest.TestCase):
    def test_boundaries_follow_each_epoch_without_accumulating_rounding_error(self):
        callback = ultra_dpo.EpochIntervalCallback()
        state = TrainerState(epoch=0, max_steps=14, num_train_epochs=2)
        callback.on_train_begin(None, state, TrainerControl())
        events = []
        # Seven optimizer updates per epoch cannot land exactly on each 0.2 boundary.
        for step in range(1, 15):
            state.global_step, state.epoch = step, step / 7
            control = callback.on_step_end(None, state, TrainerControl())
            self.assertEqual(control.should_evaluate, control.should_save)
            if control.should_save:
                events.append(step)
        self.assertEqual(events, [2, 3, 5, 6, 7, 9, 10, 12, 13, 14])

    def test_real_trainer_evaluates_and_saves_at_the_same_epoch_boundaries(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.manual_seed(42)
        backend = Tokenizer(
            WordLevel(
                {
                    "[PAD]": 0,
                    "[BOS]": 1,
                    "[EOS]": 2,
                    "[UNK]": 3,
                    "question": 4,
                    "good": 5,
                    "bad": 6,
                    "<|im_start|>assistant": 7,
                },
                unk_token="[UNK]",
            )
        )
        backend.pre_tokenizer = WhitespaceSplit()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend,
            pad_token="[PAD]",
            bos_token="[BOS]",
            eos_token="[EOS]",
            unk_token="[UNK]",
        )
        model = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=8,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                pad_token_id=0,
                bos_token_id=1,
                eos_token_id=2,
            )
        )
        row = dict(
            prompt="question <|im_start|>assistant\n",
            chosen="good [EOS]",
            rejected="bad [EOS]",
        )
        train_data = Dataset.from_list([row] * 28)
        eval_data = Dataset.from_list([row] * 2)

        class Events(TrainerCallback):
            def __init__(self):
                self.evaluations, self.saves = [], []

            def on_evaluate(self, args, state, control, metrics, **kwargs):
                self.evaluations.append((state.global_step, state.epoch, metrics))

            def on_save(self, args, state, control, **kwargs):
                self.saves.append((state.global_step, state.epoch))

        events = Events()
        with tempfile.TemporaryDirectory() as output, contextlib.ExitStack() as stack:
            for name, replacement in {
                "get_batch_loss_metrics": ultra_dpo.ultra_dpo_get_batch_loss_metrics,
                "forward": ultra_dpo.ultra_dpo_forward,
                "concatenated_forward": ultra_dpo.concatenated_forward,
                "tokenize_row": staticmethod(ultra_dpo.ultra_dpo_tokenize_row),
            }.items():
                stack.enter_context(
                    patch.object(DPOTrainer, name, replacement, create=True)
                )
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            args = DPOConfig(
                output_dir=output,
                num_train_epochs=2,
                per_device_train_batch_size=2,
                per_device_eval_batch_size=2,
                gradient_accumulation_steps=2,
                bf16=False,
                use_cpu=True,
                report_to=[],
                disable_tqdm=True,
                logging_strategy="no",
                save_strategy="no",
                eval_strategy="no",
                do_eval=True,
                save_only_model=True,
                prediction_loss_only=True,
                max_length=16,
                max_prompt_length=8,
                max_completion_length=8,
                remove_unused_columns=False,
                use_logits_to_keep=True,
                dataloader_drop_last=True,
                beta=0.05,
            )
            trainer = DPOTrainer(
                model,
                ref_model=copy.deepcopy(model),
                args=args,
                train_dataset=train_data,
                eval_dataset=eval_data,
                processing_class=tokenizer,
                data_collator=ultra_dpo.DataCollatorForUltraDPO(0),
                callbacks=[ultra_dpo.EpochIntervalCallback(), events],
            )
            trainer.generation_config = ultra_dpo.build_on_policy_generation_config(
                tokenizer,
                max_new_tokens=2,
                top_k=8,
            )
            trainer.beta1, trainer.beta2, trainer.lambda_coef = 0.05, 0.005, 0.03
            trainer.k_shot = 2
            trainer.train()
            expected = [2, 3, 5, 6, 7, 9, 10, 12, 13, 14]
            self.assertEqual(trainer.state.global_step, 14)
            self.assertEqual([event[0] for event in events.evaluations], expected)
            self.assertEqual([event[0] for event in events.saves], expected)
            for step, epoch, metrics in events.evaluations:
                self.assertTrue(torch.isfinite(torch.tensor(metrics["eval_loss"])))
                self.assertIn("eval_rewards/accuracies", metrics)
                self.assertAlmostEqual(epoch, step / 7)
                self.assertTrue(
                    (
                        Path(output) / f"checkpoint-{step}" / "model.safetensors"
                    ).is_file()
                )


if __name__ == "__main__":
    unittest.main()
