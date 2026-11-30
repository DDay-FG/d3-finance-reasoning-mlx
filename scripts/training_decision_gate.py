#!/usr/bin/env python3
"""Decide the next safe model-improvement action from current gates and selector evidence."""

from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path
import time
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    payload["_path"] = str(path)
    return payload


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def split_rows(audit: dict[str, Any], split: str) -> int:
    stats = audit.get("splits", {}).get(split, {})
    return int(stats.get("rows") or 0) if isinstance(stats, dict) else 0


def prompt_overlap(audit: dict[str, Any], pair: str) -> int:
    stats = audit.get("overlaps", {}).get(pair, {})
    return int(stats.get("prompt_overlap") or 0) if isinstance(stats, dict) else 0


def data_status(audit: dict[str, Any], *, pending_canary: bool = False) -> str:
    if audit.get("severity") != "pass":
        return "rejected"
    return "eligible_pending_canary" if pending_canary else "eligible"


def eval_leakage_status(audit: dict[str, Any] | None) -> str:
    if audit is None:
        return "not_provided"
    return "eligible" if audit.get("severity") == "pass" else "rejected"


def best_loss(path: Path) -> dict[str, Any]:
    rows = [row for row in load_jsonl(path) if "test_loss" in row]
    if not rows:
        return {"path": str(path), "checkpoint": None, "label": None, "test_loss": None}
    best = min(rows, key=lambda row: float(row["test_loss"]))
    return {
        "path": str(path),
        "checkpoint": best.get("checkpoint"),
        "label": best.get("label"),
        "test_loss": float(best["test_loss"]),
    }


def best_across(paths: list[Path]) -> dict[str, Any]:
    candidates = [best_loss(path) for path in paths]
    candidates = [item for item in candidates if item["test_loss"] is not None]
    if not candidates:
        return {"path": None, "checkpoint": None, "label": None, "test_loss": None}
    return min(candidates, key=lambda item: float(item["test_loss"]))


def canary_complete(canary: dict[str, Any]) -> bool:
    return canary.get("status") == "complete" and int(canary.get("missing_jobs") or 0) == 0


def build_report(
    *,
    canary_analysis: Path,
    resume_gate: Path | None = None,
    smoke_readiness: Path | None = None,
    adversarial_audit: Path,
    clean_data_audit: Path,
    candidate_data_audit: Path,
    legacy_data_audit: Path,
    v1_selector_loss: Path,
    v2_selector_losses: list[Path],
    eval_leakage_audit: Path | None = None,
) -> dict[str, Any]:
    if resume_gate is None and smoke_readiness is None:
        raise ValueError("resume_gate or smoke_readiness is required")
    if resume_gate is not None and smoke_readiness is not None:
        raise ValueError("provide only one execution gate: resume_gate or smoke_readiness")

    canary = load_json(canary_analysis)
    execution = load_json(smoke_readiness if smoke_readiness is not None else resume_gate)
    adversarial = load_json(adversarial_audit)
    clean = load_json(clean_data_audit)
    candidate = load_json(candidate_data_audit)
    legacy = load_json(legacy_data_audit)
    leakage = load_json(eval_leakage_audit) if eval_leakage_audit else None

    complete_canary = canary_complete(canary)
    if smoke_readiness is not None:
        execution_gate_type = "smoke_readiness"
        execution_allowed = bool(execution.get("actions", {}).get("attached_smoke_allowed"))
        execution_decision = execution.get("decision")
    else:
        execution_gate_type = "resume_gate"
        execution_allowed = execution.get("decision") == "execute_canary_allowed"
        execution_decision = execution.get("decision")
    merge_allowed = bool(adversarial.get("training_merge_allowed"))
    clean_ok = clean.get("severity") == "pass"
    candidate_ok = candidate.get("severity") == "pass"
    eval_leakage_ok = leakage is None or leakage.get("severity") == "pass"

    v1_best = best_loss(v1_selector_loss)
    v2_best = best_across(v2_selector_losses)
    v1_loss = v1_best["test_loss"]
    v2_loss = v2_best["test_loss"]
    if v1_loss is None or v2_loss is None:
        promotion_status = "selector_evidence_missing"
    elif v2_loss < v1_loss:
        promotion_status = "v2_beats_v1_selector"
    else:
        promotion_status = "do_not_promote"

    blockers: list[str] = []
    if not complete_canary:
        blockers.append("local workstation canary is incomplete")
    if not execution_allowed:
        label = "smoke readiness" if execution_gate_type == "smoke_readiness" else "resume gate"
        blockers.append(f"{label} decision is {execution_decision}")
    if not merge_allowed:
        blockers.append("adversarial audit does not allow training merge")
    if not clean_ok:
        blockers.append("clean data audit does not pass")
    if not candidate_ok:
        blockers.append("candidate data audit does not pass")
    if not eval_leakage_ok:
        blockers.append(f"eval prompt leakage audit is {leakage.get('severity')}")

    training_allowed = not blockers
    api_allowed = training_allowed
    if training_allowed and promotion_status == "v2_beats_v1_selector":
        decision = "review_training_or_fusion_candidate"
    elif training_allowed:
        decision = "review_training_candidate_without_promotion"
    else:
        decision = "hold_training_and_api"

    candidate_status = data_status(candidate, pending_canary=not complete_canary)
    legacy_train = legacy.get("splits", {}).get("train", {})
    legacy_findings = {
        "placeholder_answers": int(legacy_train.get("placeholder_answers") or 0) if isinstance(legacy_train, dict) else 0,
        "unbalanced_code_fences": int(legacy_train.get("unbalanced_code_fences") or 0) if isinstance(legacy_train, dict) else 0,
        "tail_trim_answer_changed": int(legacy_train.get("tail_trim_answer_changed") or 0) if isinstance(legacy_train, dict) else 0,
    }

    next_steps: list[str] = []
    if not complete_canary:
        next_steps.append("complete the remaining local canary jobs under the live resume gate")
    if not execution_allowed:
        if execution_gate_type == "smoke_readiness":
            next_steps.append("rerun smoke readiness after a fresh clean system audit before launching MLX")
        else:
            next_steps.append("rerun the canary resume gate after consecutive clean live-guard plans")
    if promotion_status != "v2_beats_v1_selector":
        next_steps.append("do not promote or fuse v2 over v1 from selector evidence yet")
    if candidate_status == "eligible_pending_canary":
        next_steps.append("keep the hardprompt-cited v2.1 candidate staged until full canary failures are known")
    if legacy.get("severity") != "pass":
        next_steps.append("keep the legacy original v2 path out of long training unless repaired and re-audited")
    if leakage is None:
        next_steps.append("run eval prompt leakage audit before treating any candidate as training-final")
    elif leakage.get("severity") != "pass":
        next_steps.append("quarantine or rewrite eval-prompt leakage rows before any smoke, training, or API judging")
    if not next_steps:
        next_steps.append("review fusion, continued clean training, and bounded API judging as finalist actions")

    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "decision": decision,
        "actions": {
            "training_allowed": training_allowed,
            "api_judging_allowed": api_allowed,
            "fusion_review_allowed": training_allowed and promotion_status == "v2_beats_v1_selector",
        },
        "blockers": blockers,
        "canary": {
            "status": canary.get("status"),
            "completed_jobs": canary.get("completed_jobs"),
            "missing_jobs": canary.get("missing_jobs"),
            "complete": complete_canary,
        },
        "execution_gate": {
            "type": execution_gate_type,
            "decision": execution_decision,
            "allowed": execution_allowed,
            "consecutive_safe_plans": execution.get("consecutive_safe_plans"),
            "required_consecutive_safe": execution.get("required_consecutive_safe"),
            "attached_smoke_allowed": execution.get("actions", {}).get("attached_smoke_allowed")
            if isinstance(execution.get("actions"), dict)
            else None,
        },
        "resume_gate": {
            "decision": execution_decision if execution_gate_type == "resume_gate" else None,
            "consecutive_safe_plans": execution.get("consecutive_safe_plans") if execution_gate_type == "resume_gate" else None,
            "required_consecutive_safe": execution.get("required_consecutive_safe") if execution_gate_type == "resume_gate" else None,
        },
        "adversarial_audit": {
            "decision": adversarial.get("decision"),
            "training_merge_allowed": merge_allowed,
        },
        "data_policy": {
            "clean_data_status": data_status(clean),
            "clean_train_rows": split_rows(clean, "train"),
            "clean_train_heldout_prompt_overlap": prompt_overlap(clean, "train__heldout_test"),
            "candidate_data_status": candidate_status,
            "candidate_train_rows": split_rows(candidate, "train"),
            "candidate_train_heldout_prompt_overlap": prompt_overlap(candidate, "train__heldout_test"),
            "legacy_data_status": data_status(legacy),
            "eval_prompt_leakage_status": eval_leakage_status(leakage),
            "eval_prompt_exact_overlaps": (leakage.get("metrics") or {}).get("exact_overlaps") if leakage else None,
            "eval_prompt_near_overlaps": (leakage.get("metrics") or {}).get("near_overlaps") if leakage else None,
            "legacy_findings": legacy_findings,
        },
        "selector": {
            "v1_best_loss": v1_loss,
            "v1_best_checkpoint": v1_best.get("checkpoint"),
            "v2_best_loss": v2_loss,
            "v2_best_checkpoint": v2_best.get("checkpoint"),
            "v2_best_source": v2_best.get("path"),
            "loss_gap_v2_minus_v1": round(v2_loss - v1_loss, 6) if v1_loss is not None and v2_loss is not None else None,
            "promotion_status": promotion_status,
        },
        "inputs": {
            "canary_analysis": str(canary_analysis),
            "resume_gate": str(resume_gate) if resume_gate is not None else None,
            "smoke_readiness": str(smoke_readiness) if smoke_readiness is not None else None,
            "adversarial_audit": str(adversarial_audit),
            "clean_data_audit": str(clean_data_audit),
            "candidate_data_audit": str(candidate_data_audit),
            "legacy_data_audit": str(legacy_data_audit),
            "eval_leakage_audit": str(eval_leakage_audit) if eval_leakage_audit else None,
            "v1_selector_loss": str(v1_selector_loss),
            "v2_selector_losses": [str(path) for path in v2_selector_losses],
        },
        "next_steps": next_steps,
        "boundary": "Decision gate only. This script does not run MLX, merge data, fuse, serve, or spend API budget.",
    }


def write_html(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
    blockers = "".join(f"<li>{escape(item)}</li>" for item in report["blockers"]) or "<li>None</li>"
    next_steps = "".join(f"<li>{escape(item)}</li>" for item in report["next_steps"])
    metrics = {
        "decision": report["decision"],
        "training_allowed": report["actions"]["training_allowed"],
        "api_judging_allowed": report["actions"]["api_judging_allowed"],
        "v1_best_loss": report["selector"]["v1_best_loss"],
        "v2_best_loss": report["selector"]["v2_best_loss"],
        "v2_gap": report["selector"]["loss_gap_v2_minus_v1"],
    }
    cards = "".join(
        f"<div class=\"metric\"><b>{escape(str(key))}</b><br>{escape(str(value))}</div>"
        for key, value in metrics.items()
    )
    data_rows = "".join(
        f"<tr><td>{escape(key)}</td><td>{escape(str(value))}</td></tr>"
        for key, value in report["data_policy"].items()
    )
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Training Decision Gate</title>
<style>
body{{margin:0;background:#f7f6f2;color:#17212b;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
header{{background:#172333;color:#f8fafc;padding:28px max(24px,calc((100vw - 1120px)/2))}}main{{max-width:1120px;margin:auto;padding:24px}}
h1{{font-size:clamp(30px,5vw,50px);margin:8px 0;letter-spacing:0}}section,.metric{{background:#fff;border:1px solid #d8dee7;border-radius:8px;padding:16px;box-shadow:0 10px 26px rgba(23,33,43,.06)}}
section{{margin:16px 0}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:16px 0}}table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid #d8dee7;padding:8px;text-align:left;vertical-align:top}}th{{font-size:12px;text-transform:uppercase;color:#5e6b7d;background:#f8fafc}}code{{background:#eef2f7;border:1px solid #dbe3ed;border-radius:5px;padding:1px 4px;font:12px/1.45 ui-monospace,Menlo,Consolas,monospace;overflow-wrap:anywhere}}@media print{{section,.metric{{box-shadow:none;break-inside:avoid}}}}
</style></head><body>
<header><div>{escape(str(report['generated_at']))}</div><h1>Training Decision Gate</h1><p>{escape(report['boundary'])}</p></header>
<main>
<div class="metrics">{cards}</div>
<section><h2>Blockers</h2><ul>{blockers}</ul></section>
<section><h2>Data Policy</h2><table><tbody>{data_rows}</tbody></table></section>
<section><h2>Next Steps</h2><ol>{next_steps}</ol></section>
</main><script id="report-data" type="application/json">{data}</script></body></html>"""
    path.write_text(html)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canary-analysis", type=Path, required=True)
    parser.add_argument("--resume-gate", type=Path)
    parser.add_argument("--smoke-readiness", type=Path)
    parser.add_argument("--adversarial-audit", type=Path, required=True)
    parser.add_argument("--clean-data-audit", type=Path, required=True)
    parser.add_argument("--candidate-data-audit", type=Path, required=True)
    parser.add_argument("--legacy-data-audit", type=Path, required=True)
    parser.add_argument("--eval-leakage-audit", type=Path)
    parser.add_argument("--v1-selector-loss", type=Path, required=True)
    parser.add_argument("--v2-selector-loss", type=Path, action="append", required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-html", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if (args.resume_gate is None) == (args.smoke_readiness is None):
        raise SystemExit("provide exactly one of --resume-gate or --smoke-readiness")
    report = build_report(
        canary_analysis=args.canary_analysis,
        resume_gate=args.resume_gate,
        smoke_readiness=args.smoke_readiness,
        adversarial_audit=args.adversarial_audit,
        clean_data_audit=args.clean_data_audit,
        candidate_data_audit=args.candidate_data_audit,
        legacy_data_audit=args.legacy_data_audit,
        eval_leakage_audit=args.eval_leakage_audit,
        v1_selector_loss=args.v1_selector_loss,
        v2_selector_losses=args.v2_selector_loss,
    )
    write_json(args.output_json, report)
    if args.output_html:
        write_html(args.output_html, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["decision"] != "hold_training_and_api" else 1


if __name__ == "__main__":
    raise SystemExit(main())
