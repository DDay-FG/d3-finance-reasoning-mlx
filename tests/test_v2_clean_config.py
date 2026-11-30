import ast
from pathlib import Path
import re
import unittest


CONFIG = Path("config/lora_v2_clean.yaml")
CONTINUE_CONFIG = Path("config/lora_v2_clean_continue_from_0100.yaml")
CONTINUE_0200_CONFIG = Path("config/lora_v2_clean_continue_from_0200.yaml")
HARDPROMPT_SMOKE_CONFIG = Path("config/lora_v2_1_hardprompt_smoke_from_0200.yaml")
V2_3_ITER40_SMOKE_CONFIG = Path("config/lora_v2_3_iter40_repair_smoke_from_v2_2_iter40.yaml")
V2_4_NO_FAB_SMOKE_CONFIG = Path("config/lora_v2_4_no_fabrication_repair_smoke_from_v2_2_iter40.yaml")
V2_5_COMPLETION_SMOKE_CONFIG = Path("config/lora_v2_5_completion_repair_smoke_from_v2_2_iter40.yaml")
V2_6_POSITIVE_GROUNDED_SMOKE_CONFIG = Path(
    "config/lora_v2_6_positive_grounded_repair_smoke_from_v2_2_iter40.yaml"
)
V2_7_TAILBUDGET_SAFE_SMOKE_CONFIG = Path("config/lora_v2_7_tailbudget_safe_smoke_from_v2_2_iter40.yaml")
V2_8_REASONING_STRICT_SMOKE_CONFIG = Path(
    "config/lora_v2_8_reasoning_strict_smoke_from_v2_2_iter40.yaml"
)


def scalar_value(text: str, key: str) -> str:
    match = re.search(rf"^\s*{re.escape(key)}:\s*(.+?)\s*(?:#.*)?$", text, re.M)
    if not match:
        raise AssertionError(f"Missing config key: {key}")
    return match.group(1).strip().strip('"')


class V2CleanConfigTests(unittest.TestCase):
    def test_clean_config_uses_quarantined_split_and_separate_adapter_dir(self):
        text = CONFIG.read_text()

        self.assertEqual(scalar_value(text, "data"), "data/mlx_v2_clean_trainonly")
        self.assertEqual(scalar_value(text, "adapter_path"), "adapters_v2_clean")
        self.assertEqual(scalar_value(text, "steps_per_eval"), "999999")

    def test_clean_config_keeps_epoch_count_near_original_run(self):
        text = CONFIG.read_text()

        self.assertEqual(int(scalar_value(text, "iters")), 2200)
        schedule = ast.literal_eval(scalar_value(text, "arguments"))

        self.assertEqual(schedule, [1.0e-5, 523, 1.5e-6])

    def test_continue_config_resumes_iter100_without_overwriting_original(self):
        text = CONTINUE_CONFIG.read_text()

        self.assertEqual(scalar_value(text, "data"), "data/mlx_v2_clean_trainonly")
        self.assertEqual(scalar_value(text, "adapter_path"), "adapters_v2_clean_continue_from_0100")
        self.assertEqual(
            scalar_value(text, "resume_adapter_file"),
            "adapters_v2_clean/0000100_adapters.safetensors",
        )
        self.assertEqual(int(scalar_value(text, "iters")), 2100)
        self.assertEqual(int(scalar_value(text, "warmup")), 0)

    def test_continue_0200_config_resumes_best_current_checkpoint_without_overwriting(self):
        text = CONTINUE_0200_CONFIG.read_text()

        self.assertEqual(scalar_value(text, "data"), "data/mlx_v2_clean_trainonly")
        self.assertEqual(scalar_value(text, "adapter_path"), "adapters_v2_clean_continue_from_0200")
        self.assertEqual(
            scalar_value(text, "resume_adapter_file"),
            "adapters_v2_clean_continue_from_0100/0000200_adapters.safetensors",
        )
        self.assertEqual(int(scalar_value(text, "iters")), 1900)
        self.assertEqual(int(scalar_value(text, "warmup")), 0)

    def test_hardprompt_smoke_config_uses_current_candidate_and_fresh_adapter_dir(self):
        text = HARDPROMPT_SMOKE_CONFIG.read_text()

        self.assertEqual(scalar_value(text, "data"), "data/mlx_v2_1_hardprompt_candidate_trainonly")
        self.assertEqual(scalar_value(text, "adapter_path"), "adapters_v2_1_hardprompt_smoke_from_0200")
        self.assertEqual(
            scalar_value(text, "resume_adapter_file"),
            "adapters_v2_clean_continue_from_0100/0000200_adapters.safetensors",
        )
        self.assertEqual(int(scalar_value(text, "iters")), 40)
        self.assertEqual(int(scalar_value(text, "save_every")), 20)
        self.assertEqual(int(scalar_value(text, "steps_per_report")), 10)
        self.assertEqual(int(scalar_value(text, "warmup")), 0)

    def test_v2_3_iter40_smoke_config_resumes_v2_2_iter40_without_overwriting(self):
        text = V2_3_ITER40_SMOKE_CONFIG.read_text()

        self.assertEqual(scalar_value(text, "data"), "data/mlx_v2_3_iter40_repair_candidate_trainonly")
        self.assertEqual(scalar_value(text, "adapter_path"), "adapters_v2_3_iter40_repair_smoke_from_v2_2_iter40")
        self.assertEqual(
            scalar_value(text, "resume_adapter_file"),
            "adapters_v2_2_workstation_smoke_from_0200/0000040_adapters.safetensors",
        )
        self.assertEqual(int(scalar_value(text, "num_layers")), 32)
        self.assertEqual(int(scalar_value(text, "max_seq_length")), 1152)
        self.assertEqual(int(scalar_value(text, "iters")), 40)
        self.assertEqual(int(scalar_value(text, "save_every")), 20)
        self.assertEqual(int(scalar_value(text, "steps_per_report")), 10)
        self.assertEqual(int(scalar_value(text, "steps_per_eval")), 999999)
        self.assertEqual(int(scalar_value(text, "warmup")), 0)

    def test_v2_4_no_fabrication_smoke_config_resumes_v2_2_iter40_without_overwriting(self):
        text = V2_4_NO_FAB_SMOKE_CONFIG.read_text()

        self.assertEqual(scalar_value(text, "data"), "data/mlx_v2_4_no_fabrication_repair_candidate_trainonly")
        self.assertEqual(scalar_value(text, "adapter_path"), "adapters_v2_4_no_fabrication_repair_smoke_from_v2_2_iter40")
        self.assertEqual(
            scalar_value(text, "resume_adapter_file"),
            "adapters_v2_2_workstation_smoke_from_0200/0000040_adapters.safetensors",
        )
        self.assertEqual(int(scalar_value(text, "num_layers")), 32)
        self.assertEqual(int(scalar_value(text, "max_seq_length")), 1152)
        self.assertEqual(int(scalar_value(text, "iters")), 40)
        self.assertEqual(int(scalar_value(text, "save_every")), 20)
        self.assertEqual(int(scalar_value(text, "steps_per_report")), 10)
        self.assertEqual(int(scalar_value(text, "steps_per_eval")), 999999)
        self.assertEqual(int(scalar_value(text, "warmup")), 0)

    def test_v2_5_completion_repair_smoke_config_resumes_v2_2_iter40_without_overwriting(self):
        text = V2_5_COMPLETION_SMOKE_CONFIG.read_text()

        self.assertEqual(scalar_value(text, "data"), "data/mlx_v2_5_completion_repair_candidate_trainonly")
        self.assertEqual(scalar_value(text, "adapter_path"), "adapters_v2_5_completion_repair_smoke_from_v2_2_iter40")
        self.assertEqual(
            scalar_value(text, "resume_adapter_file"),
            "adapters_v2_2_workstation_smoke_from_0200/0000040_adapters.safetensors",
        )
        self.assertEqual(int(scalar_value(text, "num_layers")), 32)
        self.assertEqual(int(scalar_value(text, "max_seq_length")), 1152)
        self.assertEqual(int(scalar_value(text, "iters")), 40)
        self.assertEqual(int(scalar_value(text, "save_every")), 20)
        self.assertEqual(int(scalar_value(text, "steps_per_report")), 10)
        self.assertEqual(int(scalar_value(text, "steps_per_eval")), 999999)
        self.assertEqual(int(scalar_value(text, "warmup")), 0)

    def test_v2_6_positive_grounded_smoke_config_resumes_v2_2_iter40_without_overwriting(self):
        text = V2_6_POSITIVE_GROUNDED_SMOKE_CONFIG.read_text()

        self.assertEqual(scalar_value(text, "data"), "data/mlx_v2_6_positive_grounded_repair_candidate_trainonly")
        self.assertEqual(
            scalar_value(text, "adapter_path"),
            "adapters_v2_6_positive_grounded_repair_smoke_from_v2_2_iter40",
        )
        self.assertEqual(
            scalar_value(text, "resume_adapter_file"),
            "adapters_v2_2_workstation_smoke_from_0200/0000040_adapters.safetensors",
        )
        self.assertEqual(int(scalar_value(text, "num_layers")), 32)
        self.assertEqual(int(scalar_value(text, "max_seq_length")), 1152)
        self.assertEqual(int(scalar_value(text, "iters")), 40)
        self.assertEqual(int(scalar_value(text, "save_every")), 20)
        self.assertEqual(int(scalar_value(text, "steps_per_report")), 10)
        self.assertEqual(int(scalar_value(text, "steps_per_eval")), 999999)
        self.assertEqual(int(scalar_value(text, "warmup")), 0)

    def test_v2_7_tailbudget_safe_smoke_config_resumes_v2_2_iter40_without_overwriting(self):
        text = V2_7_TAILBUDGET_SAFE_SMOKE_CONFIG.read_text()

        self.assertEqual(scalar_value(text, "data"), "data/mlx_v2_7_tailbudget_safe_candidate_trainonly")
        self.assertEqual(scalar_value(text, "adapter_path"), "adapters_v2_7_tailbudget_safe_smoke_from_v2_2_iter40")
        self.assertEqual(
            scalar_value(text, "resume_adapter_file"),
            "adapters_v2_2_workstation_smoke_from_0200/0000040_adapters.safetensors",
        )
        self.assertEqual(int(scalar_value(text, "num_layers")), 32)
        self.assertEqual(int(scalar_value(text, "max_seq_length")), 1152)
        self.assertEqual(int(scalar_value(text, "iters")), 40)
        self.assertEqual(int(scalar_value(text, "save_every")), 20)
        self.assertEqual(int(scalar_value(text, "steps_per_report")), 10)
        self.assertEqual(int(scalar_value(text, "steps_per_eval")), 999999)
        self.assertEqual(int(scalar_value(text, "warmup")), 0)

    def test_v2_8_reasoning_strict_smoke_config_resumes_v2_2_iter40_without_overwriting(self):
        text = V2_8_REASONING_STRICT_SMOKE_CONFIG.read_text()

        self.assertEqual(scalar_value(text, "data"), "data/mlx_v2_8_reasoning_strict_candidate_trainonly")
        self.assertEqual(scalar_value(text, "adapter_path"), "adapters_v2_8_reasoning_strict_smoke_from_v2_2_iter40")
        self.assertEqual(
            scalar_value(text, "resume_adapter_file"),
            "adapters_v2_2_workstation_smoke_from_0200/0000040_adapters.safetensors",
        )
        self.assertEqual(int(scalar_value(text, "num_layers")), 32)
        self.assertEqual(int(scalar_value(text, "max_seq_length")), 1152)
        self.assertEqual(int(scalar_value(text, "iters")), 40)
        self.assertEqual(int(scalar_value(text, "save_every")), 20)
        self.assertEqual(int(scalar_value(text, "steps_per_report")), 10)
        self.assertEqual(int(scalar_value(text, "steps_per_eval")), 999999)
        self.assertEqual(int(scalar_value(text, "warmup")), 0)


if __name__ == "__main__":
    unittest.main()
