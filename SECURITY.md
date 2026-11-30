# Security Policy

## Trust Boundaries

`d3FinanceReasoningMlx` provides local MLX fine-tuning scripts, dataset-hygiene gates, deliverable validators, and evaluation harnesses.

### Secrets and Environment Variables

API keys never belong in tracked files. `.env.schema` declares variable names and types only, while `.env` and `.env.local` are ignored by `.gitignore`. Dataset generation (`scripts/gen_dataset.py`) and optional API judge runs (`scripts/api_judge_hard_prompts.py`) read `ANTHROPIC_API_KEY` from the process environment at runtime.

### Excluded Artifacts and Data Hygiene

`.gitignore` blocks `data/`, `datasets/`, `external/`, `logs/`, `reports/`, `cost_ledger*.jsonl`, `adapters*/`, `fused*/`, and `*.safetensors` so model weights, third-party datasets, presigned download URLs, and API spend ledgers stay out of git commits.

### Local Sandboxed Execution

`scripts/code_sandbox.py` and the deliverable validators (`excel_validator.py`, `pptx_validator.py`, `docx_pdf_validator.py`, `d3_renderer.py`) parse and execute locally supplied outputs with your OS user privileges. Run validators only on model outputs you inspect or isolate inside a disposable container or VM.

## Reporting a Vulnerability

Report security issues privately through GitHub Security Advisories on this repository. Include reproduction steps, OS and Python versions, and the failing command output.
