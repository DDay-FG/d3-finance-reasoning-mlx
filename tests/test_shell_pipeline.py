import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class FuseScriptTests(unittest.TestCase):
    def test_fuse_script_accepts_v2_clean_artifact_paths(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "scripts").mkdir()
            shutil.copy2(ROOT / "scripts/fuse.sh", root / "scripts/fuse.sh")
            (root / "adapters_v2_clean").mkdir()
            bin_dir = root / "bin"
            bin_dir.mkdir()
            log = root / "calls.log"
            for name in ["mlx_lm.fuse", "mlx_lm.convert"]:
                stub = bin_dir / name
                stub.write_text(
                    "#!/usr/bin/env bash\n"
                    f"printf '%s %s\\n' {name!r} \"$*\" >> {str(log)!r}\n"
                )
                stub.chmod(0o755)

            env = {
                **os.environ,
                "PATH": f"{bin_dir}:{os.environ['PATH']}",
                "ADAPTER_PATH": "adapters_v2_clean",
                "FUSED_PATH": "fused-v2-clean-fp16",
                "OUT_MODEL": "qwen3.6-v2-clean-8bit",
                "Q_BITS": "8",
                "BASE_MODEL": "base-model",
            }

            proc = subprocess.run(
                ["bash", "scripts/fuse.sh"],
                cwd=root,
                env=env,
                text=True,
                capture_output=True,
            )

            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            calls = log.read_text()
            self.assertIn("--adapter-path adapters_v2_clean", calls)
            self.assertIn("--save-path fused-v2-clean-fp16", calls)
            self.assertIn("--mlx-path qwen3.6-v2-clean-8bit", calls)
            self.assertIn("--q-bits 8", calls)


if __name__ == "__main__":
    unittest.main()
