#!/usr/bin/env python3
"""Small orchestration helpers for distill-tutor training and eval runs."""

from __future__ import annotations

from dataclasses import dataclass
import argparse
import json
import re
import subprocess
import time
from pathlib import Path
from typing import Iterable, Sequence


TRAIN_RE = re.compile(
    r"Iter (?P<iter>\d+): Train loss (?P<loss>[0-9.]+), .*?Peak mem (?P<mem>[0-9.]+) GB"
)
RESOURCE_RE = re.compile(r"(Resource limit \(\d+\) exceeded|Insufficient[^.\n]*(?:memory|resources?))", re.I)
CHECKPOINT_FILE_RE = re.compile(r"^\d{7}_adapters\.safetensors$")
TRAINING_COMMAND_RE = re.compile(r"(mlx_lm\.lora|train_lora|train_lora_fixedpad)", re.I)
INSPECTION_COMMAND_RE = re.compile(
    r"^\s*(?:awk|grep|egrep|fgrep|rg|pgrep)\b|\bps\b.*\b(?:awk|grep|egrep|fgrep|rg)\b",
    re.I,
)


@dataclass(frozen=True)
class TrainLogState:
    status: str
    last_iter: int | None
    train_loss: float | None
    peak_mem_gb: float | None
    last_error: str | None


def parse_train_log(text: str) -> TrainLogState:
    reports = list(TRAIN_RE.finditer(text))
    last_report = reports[-1] if reports else None
    error = RESOURCE_RE.search(text)
    return TrainLogState(
        status="resource_limit" if error else ("running_or_complete" if last_report else "starting"),
        last_iter=int(last_report.group("iter")) if last_report else None,
        train_loss=float(last_report.group("loss")) if last_report else None,
        peak_mem_gb=float(last_report.group("mem")) if last_report else None,
        last_error=error.group(1) if error else None,
    )


def checkpoint_iteration(record: dict) -> int:
    label = str(record.get("label", ""))
    if label.isdigit():
        return int(label)
    checkpoint = str(record.get("checkpoint", ""))
    prefix = checkpoint.split("_", 1)[0]
    return int(prefix) if prefix.isdigit() else 10**12


def select_checkpoint(records: Sequence[dict], tie_epsilon: float = 0.01) -> dict:
    valid = [r for r in records if r.get("test_loss") is not None and r.get("returncode", 0) == 0]
    if not valid:
        raise ValueError("No successful checkpoint validation records")
    best_loss = min(float(r["test_loss"]) for r in valid)
    tied = [r for r in valid if float(r["test_loss"]) <= best_loss + tie_epsilon]
    return min(tied, key=checkpoint_iteration)


def dynamic_padded_length(length: int, max_seq_length: int, pad_to: int = 32) -> int:
    padded = 1 + pad_to * ((length + pad_to - 1) // pad_to)
    return min(padded, max_seq_length)


def padded_length(length: int, max_seq_length: int, fixed: bool = False, pad_to: int = 32) -> int:
    return max_seq_length if fixed else dynamic_padded_length(length, max_seq_length, pad_to)


def parse_ps_records(ps_output: str) -> list[dict]:
    records: list[dict] = []
    for line in ps_output.splitlines():
        parts = line.split(None, 8)
        if len(parts) < 9 or not parts[0].isdigit():
            continue
        try:
            cpu = float(parts[4])
        except ValueError:
            continue
        records.append(
            {
                "pid": int(parts[0]),
                "ppid": int(parts[1]),
                "user": parts[2],
                "stat": parts[3],
                "cpu": cpu,
                "mem": float(parts[5]),
                "rss": int(parts[6]),
                "vsz": int(parts[7]),
                "etime": parts[8].split(None, 1)[0] if parts[8] else "",
                "command": parts[8].split(None, 1)[1] if " " in parts[8] else parts[8],
            }
        )
    return records


def parse_ps_cpu_hogs(ps_output: str, cpu_threshold: float = 50.0) -> list[dict]:
    return [record for record in parse_ps_records(ps_output) if record["cpu"] >= cpu_threshold]


def is_training_process_command(command: str) -> bool:
    return bool(TRAINING_COMMAND_RE.search(command)) and not INSPECTION_COMMAND_RE.search(command)


def build_system_audit(ps_output: str, cpu_threshold: float = 50.0) -> dict:
    records = parse_ps_records(ps_output)
    high_cpu = [record for record in records if record["cpu"] >= cpu_threshold]
    training = [record for record in records if is_training_process_command(record["command"])]
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "severity": "warn" if high_cpu else "pass",
        "cpu_threshold": cpu_threshold,
        "process_count": len(records),
        "high_cpu_processes": high_cpu,
        "training_processes": training,
        "top_processes": sorted(records, key=lambda record: record["cpu"], reverse=True)[:10],
    }


def checkpoint_files(adapter_dir: Path) -> list[Path]:
    if not adapter_dir.exists():
        return []
    return sorted(
        (p for p in adapter_dir.iterdir() if CHECKPOINT_FILE_RE.match(p.name)),
        key=lambda p: int(p.name.split("_", 1)[0]),
    )


def active_training_pids(ps_output: str, adapter_dir: Path) -> list[int]:
    try:
        from scripts.eval_v2_checkpoints import active_training_processes
    except ModuleNotFoundError:
        from eval_v2_checkpoints import active_training_processes

    return [record["pid"] for record in active_training_processes(ps_output, adapter_dir)]


def snapshot_training_run(
    log_text: str,
    adapter_dir: Path,
    target_iters: int,
    ps_output: str,
) -> dict:
    state = parse_train_log(log_text)
    checkpoints = checkpoint_files(adapter_dir)
    pids = active_training_pids(ps_output, adapter_dir)
    progress_pct = None
    if state.last_iter is not None and target_iters:
        progress_pct = round(100 * state.last_iter / target_iters, 2)
    return {
        "status": state.status,
        "last_iter": state.last_iter,
        "target_iters": target_iters,
        "progress_pct": progress_pct,
        "train_loss": state.train_loss,
        "peak_mem_gb": state.peak_mem_gb,
        "last_error": state.last_error,
        "adapter_dir": str(adapter_dir),
        "checkpoint_count": len(checkpoints),
        "latest_checkpoint": checkpoints[-1].name if checkpoints else None,
        "has_latest_adapter": (adapter_dir / "adapters.safetensors").exists(),
        "active_training_pids": pids,
        "eval_allowed": not pids,
    }


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def cmd_status(args: argparse.Namespace) -> int:
    log_path = Path(args.log)
    if log_path.exists():
        state = parse_train_log(log_path.read_text(errors="replace"))
    else:
        state = TrainLogState(
            status="missing_log",
            last_iter=None,
            train_loss=None,
            peak_mem_gb=None,
            last_error=None,
        )
    payload = {**state.__dict__, "log_path": str(log_path), "log_missing": not log_path.exists()}
    print(json.dumps(payload, indent=2))
    return 1 if state.status == "resource_limit" else 0


def cmd_select(args: argparse.Namespace) -> int:
    selected = select_checkpoint(load_jsonl(Path(args.input)), tie_epsilon=args.tie_epsilon)
    if args.output:
        write_json(Path(args.output), selected)
    print(json.dumps(selected, indent=2))
    return 0


def cmd_system_audit(args: argparse.Namespace) -> int:
    report = build_system_audit(current_ps_output(), cpu_threshold=args.cpu_threshold)
    if args.output:
        write_json(Path(args.output), report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def current_ps_output() -> str:
    proc = subprocess.run(
        ["ps", "-axo", "pid,ppid,user,stat,%cpu,%mem,rss,vsz,etime,command"],
        text=True,
        capture_output=True,
    )
    return proc.stdout


def cmd_snapshot(args: argparse.Namespace) -> int:
    log_path = Path(args.log)
    log_missing = not log_path.exists()
    snapshot = snapshot_training_run(
        log_text="" if log_missing else log_path.read_text(errors="replace"),
        adapter_dir=Path(args.adapter_dir),
        target_iters=args.target_iters,
        ps_output=current_ps_output(),
    )
    snapshot["log_path"] = str(log_path)
    snapshot["log_missing"] = log_missing
    if log_missing:
        snapshot["status"] = "missing_log"
    if args.output:
        write_json(Path(args.output), snapshot)
    print(json.dumps(snapshot, indent=2, ensure_ascii=False))
    return 1 if snapshot["status"] == "resource_limit" else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    status = sub.add_parser("status")
    status.add_argument("--log", default="/tmp/train_v2.log")
    status.set_defaults(func=cmd_status)

    select = sub.add_parser("select-checkpoint")
    select.add_argument("--input", required=True)
    select.add_argument("--output")
    select.add_argument("--tie-epsilon", type=float, default=0.01)
    select.set_defaults(func=cmd_select)

    system = sub.add_parser("system-audit")
    system.add_argument("--cpu-threshold", type=float, default=50.0)
    system.add_argument("--output")
    system.set_defaults(func=cmd_system_audit)

    snapshot = sub.add_parser("snapshot")
    snapshot.add_argument("--log", default="/tmp/train_v2_clean.log")
    snapshot.add_argument("--adapter-dir", default="adapters_v2_clean")
    snapshot.add_argument("--target-iters", type=int, default=2200)
    snapshot.add_argument("--output")
    snapshot.set_defaults(func=cmd_snapshot)

    return parser


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
