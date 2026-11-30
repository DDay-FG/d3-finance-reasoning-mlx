#!/usr/bin/env python3
"""Score v2 LoRA checkpoints on the clean validation split out-of-process."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


LOSS_RE = re.compile(r"Test loss ([0-9]+(?:\.[0-9]+)?), Test ppl ([0-9]+(?:\.[0-9]+)?)")
CONFIG_ADAPTER_RE = re.compile(r"^\s*adapter_path:\s*['\"]?([^'\"\n#]+?)['\"]?\s*(?:#.*)?$", re.M)


def checkpoint_iter(path: Path) -> int:
    return int(path.name.split("_", 1)[0])


def ps_records(ps_output: str) -> list[dict]:
    records: list[dict] = []
    for line in ps_output.splitlines():
        parts = line.split(None, 9)
        if len(parts) < 10 or not parts[0].isdigit():
            continue
        records.append({"pid": int(parts[0]), "command": parts[9]})
    return records


def command_targets_adapter(command: str, adapter_dir: Path) -> bool:
    candidates = {str(adapter_dir), adapter_dir.name}
    try:
        candidates.add(str(adapter_dir.resolve()))
    except OSError:
        pass

    try:
        tokens = shlex.split(command)
    except ValueError:
        return any(f"--adapter-path {candidate}" in command for candidate in candidates)

    saw_explicit_adapter_path = False
    for i, token in enumerate(tokens):
        value = None
        if token == "--adapter-path" and i + 1 < len(tokens):
            value = tokens[i + 1]
        elif token.startswith("--adapter-path="):
            value = token.split("=", 1)[1]
        if value is None:
            continue
        saw_explicit_adapter_path = True
        if value in candidates or Path(value).name == adapter_dir.name:
            return True
    if saw_explicit_adapter_path:
        return False
    for i, token in enumerate(tokens):
        config_path = None
        if token in {"--config", "-c"} and i + 1 < len(tokens):
            config_path = tokens[i + 1]
        elif token.startswith("--config="):
            config_path = token.split("=", 1)[1]
        if config_path is None:
            continue
        adapter_path = adapter_path_from_config(Path(config_path))
        if adapter_path and (adapter_path in candidates or Path(adapter_path).name == adapter_dir.name):
            return True
    return False


def adapter_path_from_config(config_path: Path) -> str | None:
    try:
        text = config_path.read_text()
    except OSError:
        return None
    match = CONFIG_ADAPTER_RE.search(text)
    return match.group(1).strip() if match else None


def is_training_worker_command(command: str) -> bool:
    try:
        argv0 = Path(shlex.split(command)[0]).name
    except (IndexError, ValueError):
        return False
    return (
        "python" in argv0.lower() and "train_lora_fixedpad.py" in command
    ) or (
        argv0 == "mlx_lm.lora" and "--train" in command
    )


def active_training_processes(ps_output: str, adapter_dir: Path) -> list[dict]:
    return [
        record
        for record in ps_records(ps_output)
        if is_training_worker_command(record["command"])
        and command_targets_adapter(record["command"], adapter_dir)
    ]


def current_ps_output() -> str:
    proc = subprocess.run(
        ["ps", "-axo", "pid,ppid,user,stat,%cpu,%mem,rss,vsz,etime,command"],
        text=True,
        capture_output=True,
    )
    return proc.stdout


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-dir", default="adapters_v2", type=Path)
    parser.add_argument("--eval-data", default="data/mlx_valid_as_test", type=Path)
    parser.add_argument("--model", default="mlx-community/Qwen3.6-27B-8bit")
    parser.add_argument("--max-seq-length", default=1152, type=int)
    parser.add_argument("--batch-size", default=1, type=int)
    parser.add_argument("--output", default=None, type=Path)
    parser.add_argument(
        "--force-during-training",
        action="store_true",
        help="Allow evaluation even if a training process is using the same adapter dir.",
    )
    args = parser.parse_args()

    adapter_dir = args.adapter_dir
    active_train = active_training_processes(current_ps_output(), adapter_dir)
    if active_train and not args.force_during_training:
        pids = ", ".join(str(p["pid"]) for p in active_train)
        sys.stderr.write(
            f"Refusing to evaluate {adapter_dir}: active training process(es) "
            f"for the same adapter dir detected: {pids}. Use --force-during-training "
            "only if you intentionally want to load another model while training is active.\n"
        )
        return 2

    checkpoints = sorted(
        adapter_dir.glob("*_adapters.safetensors"),
        key=checkpoint_iter,
    )
    final_adapter = adapter_dir / "adapters.safetensors"
    if final_adapter.exists():
        checkpoints.append(final_adapter)
    if not checkpoints:
        raise SystemExit(f"No checkpoints found in {adapter_dir}")

    output = args.output or adapter_dir / "validation_losses.jsonl"
    tmp = adapter_dir / ".eval_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    shutil.copy2(adapter_dir / "adapter_config.json", tmp / "adapter_config.json")

    env = {**os.environ, "PYTHONUNBUFFERED": "1", "MTL_SHADER_VALIDATION": "0", "MLX_METAL_DEBUG": "0"}

    with output.open("a") as out:
        for checkpoint in checkpoints:
            shutil.copy2(checkpoint, tmp / "adapters.safetensors")
            label = "final" if checkpoint.name == "adapters.safetensors" else checkpoint.name.split("_", 1)[0]
            cmd = [
                "/opt/homebrew/bin/mlx_lm.lora",
                "--model",
                args.model,
                "--test",
                "--data",
                str(args.eval_data),
                "--adapter-path",
                str(tmp),
                "--test-batches",
                "-1",
                "--max-seq-length",
                str(args.max_seq_length),
                "--batch-size",
                str(args.batch_size),
            ]
            print(f"Evaluating {label}...", flush=True)
            proc = subprocess.run(cmd, text=True, capture_output=True, env=env)
            combined = proc.stdout + proc.stderr
            match = LOSS_RE.search(combined)
            record = {
                "checkpoint": checkpoint.name,
                "label": label,
                "returncode": proc.returncode,
                "test_loss": float(match.group(1)) if match else None,
                "test_ppl": float(match.group(2)) if match else None,
            }
            out.write(json.dumps(record) + "\n")
            out.flush()
            print(json.dumps(record), flush=True)
            if proc.returncode != 0 or match is None:
                sys.stderr.write(combined[-4000:])
                return proc.returncode or 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
