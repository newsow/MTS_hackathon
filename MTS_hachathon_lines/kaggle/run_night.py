"""Kaggle batch entry point. Uses a clean venv; preserves logs even on a phase failure."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]


def create_environment(run, venv):
    # Kaggle's Python may not be able to bootstrap pip through ensurepip.
    # Existing system pip can install into an empty venv without changing Kaggle packages.
    run("venv", [sys.executable, "-m", "venv", "--without-pip", venv])
    py = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    run("pip", [sys.executable, "-m", "pip", "--python", py,
                "install", "--upgrade", "pip"])
    run("pip_check", [py, "-m", "pip", "--version"])
    return py


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("/kaggle/working/r4_results"))
    p.add_argument("--benchmark-calls", type=int, default=64)
    args = p.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    state = {"status": "running", "bootstrap_version": 2,
             "started_utc": datetime.now(timezone.utc).isoformat(), "phases": []}
    env = os.environ.copy()
    env.update(HF_HOME="/tmp/r4_hf_cache", TOKENIZERS_PARALLELISM="false",
               PYTHONUNBUFFERED="1", PIP_DISABLE_PIP_VERSION_CHECK="1")

    def save():
        (out / "night_status.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")

    def run(label, command, capture=False):
        state["phase"] = label
        phase = {"name": label, "command": [str(c) for c in command],
                 "started_utc": datetime.now(timezone.utc).isoformat()}
        state["phases"].append(phase)
        save()
        print(f"\n===== {label} =====", flush=True)
        with (out / f"{label}.log").open("w", encoding="utf-8") as log:
            proc = subprocess.Popen([str(c) for c in command], cwd=ROOT, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace")
            captured = []
            for line in proc.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
                if capture:
                    captured.append(line)
            code = proc.wait()
        phase.update(exit_code=code, ended_utc=datetime.now(timezone.utc).isoformat())
        save()
        if code:
            raise RuntimeError(f"{label} failed (exit {code}); see {label}.log")
        return "".join(captured)

    try:
        gpu_text = run("gpu", ["nvidia-smi", "--query-gpu=index,name,memory.total",
                               "--format=csv,noheader,nounits"], capture=True)
        if not gpu_text.strip():
            raise RuntimeError("No NVIDIA GPU; enable T4 x2 before Save & Run All")
        if sys.version_info[:2] not in ((3, 10), (3, 11), (3, 12), (3, 13)):
            raise RuntimeError("Pinned torch 2.7.1 requires a supported Python (3.10–3.13)")
        venv = Path("/tmp/r4_venv")
        if venv.exists():
            raise RuntimeError("/tmp/r4_venv already exists; run in a fresh Save & Run All session")
        py = create_environment(run, venv)
        run("torch", [py, "-m", "pip", "install", "--no-cache-dir", "torch==2.7.1",
                      "--index-url", "https://download.pytorch.org/whl/cu126"])
        run("dependencies", [py, "-m", "pip", "install", "--no-cache-dir", "-r",
                             ROOT / "requirements-training.txt"])
        run("cuda_check", [py, "-c", "import torch; assert torch.cuda.is_available(); "
                           "print(torch.__version__, torch.cuda.get_device_name(0)); "
                           "print((torch.ones((16,16),device='cuda') @ torch.ones((16,16),device='cuda')).sum().item())"])
        run("freeze", [py, "-m", "pip", "freeze"])
        run("oracle", [py, "-m", "fast.check_lines"])
        run("tests", [py, "-m", "unittest", "discover", "-s", "fast/tests", "-t", ".", "-v"])
        run("download", [py, "-c", "from huggingface_hub import snapshot_download; "
                         "from transformers import AutoTokenizer; from training.data import MODEL, REVISION; "
                         "snapshot_download(MODEL, revision=REVISION, allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja']); "
                         "AutoTokenizer.from_pretrained(MODEL, revision=REVISION).save_pretrained('" +
                         (out / "tokenizer").as_posix() + "')"])
        # No network dependence once weights and tokenizer are cached.
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        common = [py, "-u", "-m", "fast.train", "--data", "v3", "--format", "lines",
                  "--method", "lora", "--gpu", "0", "--checkpointing",
                  "--microbatch", "4", "--microbatch-tokens", "4000",
                  "--gen-batch", "4", "--gen-token-budget", "8000"]
        run("smoke", [*common, "--output", out / "smoke", "--max-steps", "2",
                      "--train-limit", "32", "--val-limit", "4", "--no-dev-eval"])
        training = out / "R4_lora_v3_lines_kaggle"
        run("train", [*common, "--output", training])
        shutil.copytree(out / "tokenizer", training / "tokenizer")
        run("inference_benchmark", [py, ROOT / "kaggle/benchmark.py", "--run", training,
                                    "--output", out / "inference_benchmark",
                                    "--calls", str(args.benchmark_calls), "--gpu", "0"])
        state["status"] = "completed"
    except Exception:
        state["status"] = "failed"
        state["error"] = traceback.format_exc()
        print(state["error"], flush=True)
    finally:
        state["ended_utc"] = datetime.now(timezone.utc).isoformat()
        save()
        # Normal completion of the notebook allows Kaggle to capture diagnostic outputs, too.
        archive = shutil.make_archive(str(out.parent / "r4_results"), "zip", out.parent, out.name)
        print(f"\nSTATUS: {state['status']}\nArchive: {archive}\nStatus file: {out / 'night_status.json'}", flush=True)
        if state["status"] != "completed":
            print("TRAINING DID NOT COMPLETE. Kaggle may mark the notebook completed because diagnostics were saved.", flush=True)
    return 0 if state["status"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
