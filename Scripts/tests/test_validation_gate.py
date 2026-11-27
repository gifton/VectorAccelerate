#!/usr/bin/env python3
"""Exercise gate decisions with deterministic runner transcripts, without a GPU."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class ValidationGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        swift = self.bin / "swift"
        swift.write_text("""#!/bin/sh
echo "LAYERS:${MTL_DEBUG_LAYER-unset}:${MTL_SHADER_VALIDATION-unset}:${MTL_DEBUG_LAYER_ERROR_MODE-unset}"
echo "Test Suite 'Selected tests' passed"
echo "Executed ${FAKE_TEST_COUNT-1} tests, with 0 failures (0 unexpected) in 0.01"
""")
        swift.chmod(0o755)
        self.env = dict(os.environ, PATH=str(self.bin) + os.pathsep + os.environ["PATH"])

    def run_gate(self, *args):
        return subprocess.run([str(ROOT / "Scripts/run_validation_gate.sh"), str(self.root / "out"),
                               "--filter", "Fixture", *args], env=self.env,
                              capture_output=True, text=True)

    def test_rejects_unknown_and_empty_labels(self):
        for args in [("--builds", "typo"), ("--envs", "typo"),
                     ("--builds", ""), ("--envs", "")]:
            with self.subTest(args=args):
                self.assertNotEqual(self.run_gate(*args).returncode, 0)

    def test_rejects_zero_executed_tests(self):
        self.env["FAKE_TEST_COUNT"] = "0"
        self.assertNotEqual(self.run_gate("--builds", "sb-debug", "--envs", "normal").returncode, 0)

    def test_log_cleanup_preserves_invalid_utf8_transcripts(self):
        # SwiftPM stderr can split a multibyte stdout character. The gate still needs the rest of the log.
        (self.bin / "swift").write_text("""#!/bin/sh
printf '\\033[31mbefore\\033[0m\\n\\342warning\\nafter\\n'
echo "Test Suite 'Selected tests' passed"
echo "Executed 1 tests, with 0 failures (0 unexpected) in 0.01"
""")
        self.env["LC_ALL"] = "en_US.UTF-8"
        result = self.run_gate("--builds", "sb-debug", "--envs", "normal")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        log = (self.root / "out" / "sb-debug.normal.log").read_bytes()
        self.assertIn(b"before\n\xe2warning\nafter\n", log)
        self.assertNotIn(b"\x1b[", log)
        self.assertFalse((self.root / "out" / "sb-debug.normal.raw.log").exists())

    def test_leg_environment_is_explicit(self):
        self.env.update(MTL_DEBUG_LAYER="1", MTL_SHADER_VALIDATION="1", MTL_DEBUG_LAYER_ERROR_MODE="nslog")
        result = self.run_gate("--builds", "sb-debug")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for leg, pair in [("normal", "unset:unset"), ("api", "1:unset"),
                          ("shader", "unset:1"), ("both", "1:1")]:
            log = (self.root / "out" / f"sb-debug.{leg}.log").read_text()
            self.assertIn(f"LAYERS:{pair}:unset", log)

    def test_empty_survey_cannot_pass(self):
        tests = self.root / "tests.txt"
        tests.write_text("")
        result = subprocess.run(["python3", str(ROOT / "Scripts/validation_survey.py"),
                                 "--tests", str(tests), "--bundle", "unused.xctest",
                                 "--out", str(self.root / "survey")],
                                env=dict(self.env, XCTEST="/usr/bin/true"), capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)

    def test_survey_environment_is_explicit(self):
        tests = self.root / "tests.txt"
        tests.write_text("VectorAccelerateTests.Fixture/testOne\n")
        runner = self.bin / "xctest"
        runner.write_text("""#!/bin/sh
echo "LAYERS:${MTL_DEBUG_LAYER-unset}:${MTL_SHADER_VALIDATION-unset}:${MTL_DEBUG_LAYER_ERROR_MODE-unset}"
echo "Test Case '-[VectorAccelerateTests.Fixture testOne]' started."
echo "Test Case '-[VectorAccelerateTests.Fixture testOne]' passed (0.01 seconds)."
""")
        runner.chmod(0o755)
        env = dict(self.env, XCTEST=str(runner), MTL_DEBUG_LAYER="1", MTL_SHADER_VALIDATION="1",
                   MTL_DEBUG_LAYER_ERROR_MODE="nslog")
        result = subprocess.run(["python3", str(ROOT / "Scripts/validation_survey.py"),
                                 "--tests", str(tests), "--bundle", "unused.xctest",
                                 "--out", str(self.root / "survey"), "--env", "MTL_SHADER_VALIDATION=1"],
                                env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        logs = list((self.root / "survey/logs").glob("*"))
        self.assertEqual(len(logs), 1)
        self.assertIn("LAYERS:unset:1:unset", logs[0].read_text())


if __name__ == "__main__":
    unittest.main()
