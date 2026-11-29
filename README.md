# Ultra-DPO

Official code for **Ultra-DPO: Reimagining LLM Alignment as a Semi-Supervised Task**.

[Paper](https://openreview.net/pdf?id=11tDIVzbAR) · [OpenReview](https://openreview.net/forum?id=11tDIVzbAR)

This release provides Ultra-DPO training on HH-RLHF and GPT-5.2 pairwise evaluation against the SFT initialization model. The workflow is **install → download → train → evaluate**.

## 1. Install

Use Linux, Python 3.12, CUDA 12, and NVIDIA GPUs with BF16 support. The default training launcher uses two GPUs with DeepSpeed ZeRO-2 and CPU optimizer offload. Its global preference batch size is 128.

```bash
git clone https://github.com/heli-stand/Ultra-DPO.git
cd Ultra-DPO
python3.12 -m venv .venv-train
source .venv-train/bin/activate
python -m pip install -r requirements.txt
```

Evaluation uses a separate environment because vLLM 0.8.3 requires PyTorch 2.6.0, while the training environment uses PyTorch 2.7.1:

```bash
python3.12 -m venv .venv-eval
source .venv-eval/bin/activate
python -m pip install -r requirements-eval.txt
```

## 2. Download the model and dataset

The policy and frozen reference both start from [heli-stand/Qwen2.5-7B-hh-rlhf-sft](https://huggingface.co/heli-stand/Qwen2.5-7B-hh-rlhf-sft). Download this checkpoint and the [HH-RLHF preference dataset](https://huggingface.co/datasets/heli-stand/hh-rlhf) **before training** with one command:

```bash
source .venv-train/bin/activate
python download.py
```

The checkpoint is saved to `models/Qwen2.5-7B-hh-rlhf-sft`, and the dataset's train and test splits are saved to `data/hh-rlhf`.

## 3. Train on HH-RLHF

```bash
source .venv-train/bin/activate
bash scripts/train_hh_rlhf.sh
```

| Parameter | Default |
| --- | --- |
| `beta1` (offline DPO regularization) | 0.05 |
| `beta2` (on-policy KL regularization) | 0.005 |
| `lambda` (self-alignment weight) | 0.03 |
| Learning rate | 5e-8 |
| Rollouts per prompt, K | 2 |
| Global batch size | 128 preference pairs |
| Epochs / seed | 1 / 42 |
| Maximum prompt / completion length | 256 / 256 tokens |
| Rollout temperature / top-k | 1.0 / 200 |
| Evaluation / checkpoint interval | 0.2 epoch |

Training evaluates loss and preference accuracy on the held-out HH-RLHF test split and saves a checkpoint every 0.2 epoch, at the next completed optimizer update. The final model and tokenizer are exported to `outputs/ultra-dpo-hh-rlhf/seed-42`. GPT-5.2 judging is run separately after training.

For four GPUs, preserve global batch size 128 by reducing the per-device batch size:

```bash
NUM_PROCESSES=4 PER_DEVICE_BATCH_SIZE=16 bash scripts/train_hh_rlhf.sh
```

The trainer uses `beta1`, `beta2`, and `--lambda`; internally, `lambda_coef` represents λ.

## 4. Evaluate with GPT-5.2

Activate the evaluation environment and set `OPENAI_API_KEY` in your shell. Then generate 1,000 paired responses on held-out HH-RLHF prompts, prepare the judging requests, and submit a GPT-5.2 batch:

```bash
source .venv-eval/bin/activate
bash scripts/evaluate_hh_rlhf.sh
```

This step calls the OpenAI API using your account. The judge uses `gpt-5.2`, `reasoning_effort="none"`, `verbosity="low"`, and randomized response positions.

The Batch API runs asynchronously. Retrieve the results after the batch completes:

```bash
python evaluate.py retrieve --output_dir outputs/hh_rlhf_eval/gpt52
```

Run that command again if it reports a pending status. The final win rate is written to `outputs/hh_rlhf_eval/gpt52/summary.json`. It is computed as `wins / (wins + losses)`.

Generation indices, sampling settings, paired completions, randomized positions, requests, and raw judgments are saved under the evaluation output directory.

Individual steps can also be run separately:

```bash
python generate.py --model_path outputs/ultra-dpo-hh-rlhf/seed-42
python evaluate.py prepare --completions outputs/hh_rlhf_eval/completions.jsonl --output_dir outputs/hh_rlhf_eval/gpt52
python evaluate.py submit --output_dir outputs/hh_rlhf_eval/gpt52
python evaluate.py retrieve --output_dir outputs/hh_rlhf_eval/gpt52
```

## Code and license

- `ultra_dpo.py`: training, data collation, tokenization, and the combined objective.
- `on_policy_sampling.py`: rollout configuration and EOS masking.
- `download.py`: initialization checkpoint and HH-RLHF dataset download.
- `generate.py` and `evaluate.py`: paired generation and GPT-5.2 evaluation.
- `scripts/` and `configs/`: the default HH-RLHF launch recipe.

Code is licensed under [Apache-2.0](LICENSE). Adapted TRL code is attributed in [NOTICE](NOTICE). Model weights and datasets retain their own licenses.

## Acknowledgements

Built with [PyTorch](https://github.com/pytorch/pytorch), Hugging Face [Transformers](https://github.com/huggingface/transformers), [TRL](https://github.com/huggingface/trl), [Datasets](https://github.com/huggingface/datasets), [Accelerate](https://github.com/huggingface/accelerate), [DeepSpeed](https://github.com/deepspeedai/DeepSpeed), and [vLLM](https://github.com/vllm-project/vllm). We thank [Qwen](https://huggingface.co/Qwen/Qwen2.5-7B) for the base model and [Anthropic](https://github.com/anthropics/hh-rlhf) for the preference dataset. TRL source attribution is retained in [NOTICE](NOTICE).

## Citation

If you use Ultra-DPO in your research, please cite our paper:

```bibtex
@inproceedings{he2026ultradpo,
  title     = {Ultra-{DPO}: Reimagining {LLM} Alignment as a Semi-Supervised Task},
  author    = {Li He and Jiaxian Guo and Yaqing Wang and Yue Yang and He Zhao and Stephen Wan and Dadong Wang and Lina Yao and Tongliang Liu},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://openreview.net/forum?id=11tDIVzbAR}
}
```
