"""CPU tests for job isolation, worker selection and the public download plan."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import download, run


class LauncherTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "new"

    def launch(self, *args):
        run.main(["--output", str(self.out), *args])

    @patch.dict(os.environ, {"RANK": "1", "WORLD_SIZE": "2"}, clear=True)
    @patch("tools.run.subprocess.run")
    def test_single_and_no_overwrite(self, process):
        self.launch()
        call = process.call_args
        self.assertEqual(call.kwargs["cwd"], self.out)
        self.assertEqual(Path(call.args[0][-1]).name, "fast.py")
        env = call.kwargs["env"]
        self.assertNotIn("WORLD_SIZE", env)
        self.assertNotIn("fp8_dense", env["FEATURES"])
        self.assertEqual(env["STEPS"], "16")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.launch()
        process.assert_called_once()

    @patch.dict(os.environ, {}, clear=True)
    def test_invalid_settings(self):
        for args in (["--mode", "dual"], ["--tuned"], ["--sample", "-1"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.launch(*args)
        for port in ("", "invalid", "0", "65536"):
            with patch.dict(os.environ, RANK="0", MASTER_ADDR="leader.invalid", MASTER_PORT=port):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    self.launch("--mode", "dual")
        self.assertFalse(self.out.exists())

    @patch("tools.run.subprocess.run")
    def test_dual(self, process):
        for rank in ("0", "1"):
            self.out = self.out.parent / rank
            with patch.dict(os.environ, RANK=rank, MASTER_ADDR="leader.invalid", MASTER_PORT=str(2**14)):
                self.launch("--mode", "dual", "--precision", "fp8")
            call = process.call_args
            env = call.kwargs["env"]
            self.assertEqual(Path(call.args[0][-1]).name, "dual.py")
            self.assertEqual((env["RANK"], env["WORLD_SIZE"], env["LOCAL_RANK"]), (rank, "2", "0"))
            self.assertIn("replica31", env["FEATURES"])
            self.assertIn("w4a8_moe", env["FEATURES"])
            self.assertNotIn("partial_down", env["FEATURES"])

    def test_single_dry_run(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.launch("--precision", "fp8", "--tuned", "--dry-run")
        self.assertIn("partial_down,paced_io,reuse_ws", json.loads(output.getvalue())["features"])
        self.assertFalse(self.out.exists())

    def test_weight_plan(self):
        for target, folder in (("spark", "nvfp4"), ("thor", "MAGI-2-NVFP4")):
            rows = list(download.plan(target))
            names = {(d, f) for _, _, d, f, _ in rows}
            self.assertEqual(len(names), len(rows))
            self.assertTrue(all(len(rev) == 40 and size > 0 for _, rev, _, _, size in rows))
            self.assertIn((folder, "model.safetensors.index.json"), names)
            for i in range(1, 42):
                self.assertIn((folder, f"model-{i:05}-of-00041.safetensors"), names)
            self.assertEqual(("ear_vae", "pretrained_weight/ear_vae_44k.pyt") in names, target == "spark")
