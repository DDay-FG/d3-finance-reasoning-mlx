import tempfile
import unittest
from pathlib import Path

from scripts import data_quality_audit as audit


def write(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n")


class DataQualityAuditTests(unittest.TestCase):
    def test_detects_duplicate_prompts_and_cross_split_overlap(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            train = root / "train.jsonl"
            test = root / "test.jsonl"
            row_a = '{"messages":[{"role":"user","content":"same prompt"},{"role":"assistant","content":"<think>ok</think> answer"}]}'
            row_b = '{"messages":[{"role":"user","content":"same prompt"},{"role":"assistant","content":"<think>ok</think> different"}]}'
            write(train, [row_a, row_b])
            write(test, [row_a])

            report = audit.audit_paths({"train": train, "test": test})

            self.assertEqual(report["splits"]["train"]["duplicate_prompts"], 1)
            self.assertEqual(report["overlaps"]["train__test"]["prompt_overlap"], 1)
            self.assertEqual(report["overlaps"]["train__test"]["full_overlap"], 1)
            self.assertEqual(report["severity"], "fail")

    def test_detects_malformed_chat_rows(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bad.jsonl"
            write(path, ['{"messages":[{"role":"user","content":"no assistant"}]}'])

            report = audit.audit_paths({"bad": path})

            self.assertEqual(report["splits"]["bad"]["malformed_rows"], 1)
            self.assertEqual(report["severity"], "fail")

    def test_prompt_only_eval_rows_are_not_chat_malformed(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "hard.jsonl"
            write(path, ['{"id":"fin01","pillar":"finance","prompt":"Explain IRR."}'])

            report = audit.audit_paths({"hard_prompts": path})

            self.assertEqual(report["splits"]["hard_prompts"]["malformed_rows"], 0)
            self.assertEqual(report["splits"]["hard_prompts"]["duplicate_prompts"], 0)
            self.assertEqual(report["severity"], "pass")

    def test_detects_placeholder_post_think_answer(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "placeholder.jsonl"
            write(path, ['{"messages":[{"role":"user","content":"x"},{"role":"assistant","content":"<think>work</think> see above"}]}'])

            report = audit.audit_paths({"train": path})

            self.assertEqual(report["splits"]["train"]["placeholder_answers"], 1)
            self.assertEqual(report["severity"], "fail")

    def test_detects_answer_changed_by_tail_trim(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            before = root / "before.jsonl"
            after = root / "after.jsonl"
            write(before, ['{"messages":[{"role":"user","content":"x"},{"role":"assistant","content":"<think>long</think> full final answer"}]}'])
            write(after, ['{"messages":[{"role":"user","content":"x"},{"role":"assistant","content":"<think></think> full"}]}'])

            report = audit.audit_paths({"train": after}, trim_backup_paths={"train": before})

            self.assertEqual(report["splits"]["train"]["tail_trim_answer_changed"], 1)
            self.assertEqual(report["severity"], "fail")

    def test_build_paths_accepts_clean_split_overrides(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for rel in [
                "clean_train/train.jsonl",
                "clean_valid/test.jsonl",
                "eval/hard_prompts.jsonl",
                "pkg/test.jsonl",
            ]:
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("")

            paths = audit.build_paths(
                root,
                train_path=Path("clean_train/train.jsonl"),
                valid_as_test_path=Path("clean_valid/test.jsonl"),
                hard_prompts_path=Path("eval/hard_prompts.jsonl"),
                heldout_test_path=Path("pkg/test.jsonl"),
            )

            self.assertEqual(paths["train"], root / "clean_train/train.jsonl")
            self.assertEqual(paths["valid_as_test"], root / "clean_valid/test.jsonl")


if __name__ == "__main__":
    unittest.main()
