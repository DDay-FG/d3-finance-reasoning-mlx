# d3FinanceReasoningMlx

`d3FinanceReasoningMlx` is an Apple Silicon MLX QLoRA training harness, dataset-quality audit toolkit, and evaluation suite built around `mlx-community/Qwen3.6-27B-8bit` for financial reasoning and D3/Observable data visualization.

Code, LoRA configurations, evaluation prompt suites, and unit tests are released under Apache-2.0 as a bring-your-own-dataset engineering sample. Training corpora, teacher completions, third-party chart scrapes, spend ledgers, LoRA adapters, and fused model weights are excluded from this repository to respect upstream provider and data terms.

## Architecture

```mermaid
flowchart LR
  BYOD["Your Chat JSONL Corpus (data/mlx/)"] --> Audits["Data Audits (quality, tail-budget, leakage, scaffold)"]
  Audits --> Train["train_lora_fixedpad.py / mlx_lm.lora (config/*.yaml)"]
  Train --> EvalLoss["eval_v2_checkpoints.py (out-of-process selector)"]
  EvalLoss --> Gate["training_decision_gate.py & post_smoke_eval_gate.py"]
  EvalPrompts["eval/ (30 hard prompts + 250 workstation tasks)"] --> Gen["hard_prompt_generate.py & workstation_smoke_canary.py"]
  Gen --> Validators["deliverable_validator_suite.py (Excel, PPTX, DOCX/PDF, D3)"]
  Gate --> Fuse["scripts/fuse.sh & scripts/serve.sh"]
```

## Verified Qwen3.6-27B-8bit Benchmarks

Measured locally on an Apple M5 Max (128 GB unified memory) running `mlx-lm 0.31.3` against the excluded private balanced split (1,592 train / 90 validation). See [MODEL_CARD.md](MODEL_CARD.md) for full run parameters and limitations.

| Checkpoint | Config | Clean Selector Loss | Perplexity | Peak Memory | Status |
| --- | --- | --- | --- | --- | --- |
| Base `Qwen3.6-27B-8bit` | unadapted | `1.895` | `6.652` | baseline | baseline |
| V1 iter-600 | `config/lora.yaml` (rank 16, 4 layers, seq 1152) | `1.128` | `3.089` | `82.3 GB` | best selector |
| V2-clean cont. iter-200 | `config/lora_v2_clean.yaml` (rank 16, 32 layers, fixed pad) | `1.305` | `3.689` | `83.7 GB` | `do_not_promote` |

## Key Engineering Controls

Dynamic sequence padding during 32-layer MLX QLoRA training on `Qwen3.6-27B-8bit` (a 64-layer `qwen3_5` GatedDeltaNet hybrid) triggered Metal's 499,000 live-resource limit after 20 iterations. `scripts/train_lora_fixedpad.py` pads batches to a fixed maximum length (`1152` tokens) and keeps active Metal buffers flat across 60+ iterations at `83.678 GB` peak unified memory.

In-process validation during 32-layer runs also risked OOM spikes. `scripts/eval_v2_checkpoints.py` scores saved checkpoints out of process against a held-out test split, paired with `scripts/training_orchestration.py` and `scripts/system_contention_rollup.py` to block overlapping MLX runs and log host CPU/memory contention.

Dataset-hygiene and release-gate scripts (`data_quality_audit.py`, `tail_budget_audit.py`, `eval_prompt_leakage_audit.py`, `reasoning_scaffold_audit.py`, `semantic_gate_audit.py`, `training_decision_gate.py`, `post_smoke_eval_gate.py`) catch truncated targets, prompt leakage into training splits, placeholder answers, and formatting regressions before promoting an adapter.

## Repository Layout

| Path | Contents |
| --- | --- |
| `scripts/` | Fixed-padding QLoRA trainer, out-of-process checkpoint evaluator, dataset quality and leakage audits, BM25/filing retrieval gates, Excel/PPTX/DOCX/PDF/D3 artifact validators, and launch/fuse/serve wrappers. |
| `config/` | `lora.yaml` (V1), `lora_v2_clean.yaml` and continuation/repair configs, and `pricing.json`. |
| `eval/` | `hard_prompts.jsonl` (30 finance and dataviz prompts), `workstation_smoke_canary_10.jsonl` (10-task canary), and `workstation_smoke_suite.jsonl` (250-task 10-family eval suite marked `eval_only`). |
| `tests/` | 53 unit test modules covering 256 test cases across training guards, auditors, retrieval gates, validators, and orchestrators. |
| `MODEL_CARD.md` | Verified hardware metrics, selector results, scope boundaries, and known limitations. |
| `.env.schema` | Varlock schema declaring optional runtime variables with zero committed secrets. |

## Quickstart

Requires Python 3.11+ for all offline audits, validators, and unit tests. Training, fusing, and serving require Apple Silicon macOS with `mlx` and `mlx-lm`.

Install development dependencies and run the full 256-test suite (zero datasets, weights, or API keys required):

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -q
```

Verify Python and shell script syntax directly:

```sh
.venv/bin/python -m compileall -q scripts tests
bash -n scripts/*.sh
```

## Bring Your Own Dataset

Supply chat-format JSONL files at `data/mlx/train.jsonl` and `data/mlx/valid.jsonl` using the `messages` schema defined in `scripts/build_seed.py`:

```json
{"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "<think>...</think>\n\n..."}]}
```

Run pre-training hygiene audits and launch QLoRA training on Apple Silicon:

```sh
uv pip install --python .venv/bin/python -e ".[mlx]"
.venv/bin/python scripts/tail_budget_audit.py --help
./scripts/train_lora.sh mlx-community/Qwen3.6-27B-8bit
./scripts/fuse.sh
./scripts/serve.sh
```

## Legal and IP Scope

All code, configs, prompt specs, and tests in this repository are licensed under Apache-2.0. The following assets from the private research run are excluded intentionally and never committed here:

- Teacher-generated synthetic training sets (`data/generated*.jsonl`)
- Third-party chart corpora derived from external websites (`data/charts_*.jsonl`)
- Packaged training datasets (`datasets/`), spend ledgers (`cost_ledger*.jsonl`), and execution logs (`logs/`)
- LoRA adapters and fused model weights (`adapters*/`, `fused*/`, `*.safetensors`)

## License

Apache-2.0. See [LICENSE](LICENSE).
