# Model Card: Qwen3.6-27B-8bit QLoRA Finance and DataViz Experiment

No model weights, LoRA adapters, teacher completions, or third-party datasets are distributed in this repository. The measurements below document the completed local research run produced with the configs and evaluation harness published here.

| Field | Value |
| --- | --- |
| Base model | `mlx-community/Qwen3.6-27B-8bit` (Apache-2.0, `qwen3_5` GatedDeltaNet hybrid) |
| Adaptation method | QLoRA on 8-bit base, rank 16, `num_layers 4`, batch size 1, gradient accumulation 4, `max_seq_length 1152`, learning rate `1e-5`, 600 iterations, gradient checkpointing |
| Reference training config | `config/lora.yaml` (V1) and `config/lora_v2_clean.yaml` (V2 fixed-padding 32-layer experiment) |
| Private training split (excluded) | 1,592 train / 90 validation balanced chat-format examples with `<think>` reasoning traces |
| Hardware and runtime | Apple M5 Max with 128 GB unified memory, `mlx-lm 0.31.3` |
| V1 training outcome | Validation loss `1.951` to `1.221`, peak memory `82.3 GB`, runtime roughly `1.5 h` |
| Clean selector loss / perplexity | Base `1.895 / 6.652`, V1 iter-600 `1.128 / 3.089`, V2-clean continuation iter-200 `1.305 / 3.689` |
| Fused 8-bit artifact size (private) | 8-bit affine (`group_size 64`), 6 shards, 1,847 tensors, 28,599,912,955 bytes |

## Intended Use

Offline research harness for graduate-level financial reasoning and finance-grounded D3/Observable visualization workflows on Apple Silicon. Bring your own licensed dataset before training.

## Out of Scope

Investment advice, client-facing financial deployment, regulated decision making, and any use implying endorsement by Anthropic or Alibaba/Qwen.

## Known Limitations

1. V1 remained under-fit at 600 iterations while validation loss was still decreasing.
2. `max_seq_length 1152` truncated roughly 16 percent of assistant target tokens and affected roughly 32 percent of long `<think>` examples.
3. V2 32-layer continuation experiments did not beat V1 iter-600 on the clean validation selector (`1.305` vs `1.128`) and remained gated as `do_not_promote`.
4. Hallucination, calibration, temporal freshness, and benchmark-contamination checks are incomplete; no safety alignment tuning was performed.

## Reproducibility

Training scripts (`scripts/train_lora.sh`, `scripts/train_lora_fixedpad.py`, `scripts/fuse.sh`), LoRA configs (`config/`), checkpoint evaluators (`scripts/eval_v2_checkpoints.py`), and prompt suites (`eval/`) are included under Apache-2.0. Supply your own training corpus under `data/mlx/train.jsonl` and `data/mlx/valid.jsonl` matching the chat-message format in `scripts/build_seed.py`. Exact V1 weights are not publicly reproducible without the excluded private training set and original base revision.
