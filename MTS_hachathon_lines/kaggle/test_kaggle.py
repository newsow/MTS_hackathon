import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Benchmark(unittest.TestCase):
    def test_batch_time_is_not_single_request_latency(self):
        benchmark = load("benchmark")
        records = [dict(generation_seconds=2, output_tokens=10, hit_token_limit=False,
                        parse_error=None), dict(generation_seconds=2, output_tokens=30,
                                                hit_token_limit=True, parse_error="bad")]
        result = benchmark.summarize_speed(records, wall_seconds=5, batch=4)
        self.assertEqual(result["output_tokens_per_second_generation"], 10)
        self.assertEqual(result["calls_per_second_generation"], .5)
        self.assertEqual(result["calls_per_second_wall"], .4)
        self.assertIsNone(result["single_call_latency_p50_seconds"])
        self.assertEqual(result["hit_token_limit"], 1)
        self.assertEqual(result["parse_errors"], 1)
        single = benchmark.summarize_speed(records, wall_seconds=5, batch=1)
        self.assertEqual(single["single_call_latency_p50_seconds"], 2)


class Diagnostics(unittest.TestCase):
    def test_missing_gpu_preserves_failure_status_and_archive(self):
        runner = load("run_night")
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "r4_results"
            with patch("sys.argv", ["run_night", "--output", str(output)]), \
                 patch.object(runner.subprocess, "Popen", side_effect=FileNotFoundError("nvidia-smi")), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(runner.main(), 1)
            state = json.loads((output / "night_status.json").read_text())
            self.assertEqual(state["status"], "failed")
            self.assertEqual(state["phase"], "gpu")
            self.assertIn("FileNotFoundError", state["error"])
            with zipfile.ZipFile(Path(tmp) / "r4_results.zip") as archive:
                saved = json.loads(archive.read("r4_results/night_status.json"))
                self.assertEqual(saved["status"], "failed")


class Environment(unittest.TestCase):
    def test_bootstrap_commands_avoid_ensurepip(self):
        runner = load("run_night")
        commands = []
        target = Path("isolated")
        py = runner.create_environment(lambda label, command: commands.append(command), target)
        self.assertIn("--without-pip", commands[0])
        self.assertEqual(commands[1], [sys.executable, "-m", "pip", "--python", py,
                                       "install", "--upgrade", "pip"])
        self.assertEqual(commands[2], [py, "-m", "pip", "--version"])

    def test_external_pip_can_manage_empty_venv_without_network(self):
        import ensurepip
        wheels = list((Path(ensurepip.__file__).parent / "_bundled").glob("pip*.whl"))
        if not wheels:
            self.skipTest("Local offline pip wheel unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "isolated"
            subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(target)], check=True,
                           capture_output=True)
            py = target / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            env = os.environ.copy()
            env.pop("PYTHONPATH", None)
            empty = subprocess.run([str(py), "-m", "pip", "--version"], capture_output=True,
                                  text=True, env=env)
            self.assertNotEqual(empty.returncode, 0)
            # Supply an offline external pip, just as Kaggle supplies its system pip.
            env["PYTHONPATH"] = str(wheels[0])
            result = subprocess.run([sys.executable, "-m", "pip", "--python", str(py),
                                     "list", "--format=json", "--disable-pip-version-check"], capture_output=True,
                                    text=True, env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), [])


if __name__ == "__main__":
    unittest.main()
