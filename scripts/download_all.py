"""Download everything from our server runs to the laptop and redraw the charts.

Run it yourself on the laptop, from the project folder:
    python scripts/download_all.py              # traces of all runs (no weights) + charts
    python scripts/download_all.py --adapters   # + LoRA adapters (model_best, ~155 MB each)
    python scripts/download_all.py --fp16       # + fp16 exports of full models from /srv/mlteam/release (~1.2 GB each)
    python scripts/download_all.py --all        # all of the above

Where things land:
    runs/incoming/stage_traces/   metrics, answers, configs, step logs of every run + queue logs
    runs/incoming/adapters/       <run>/model_best for every LoRA run
    runs/incoming/release/        <name>_fp16/ full models in fp16 (+ tokenizer), made by scripts/export_fp16.py
    runs/stage_charts/            charts per metric and epoch, loss, summary.md, index.html
Nothing on the server is changed except two archives written to /srv/mlteam/ (stage_traces.tgz, adapters.tgz).
"""
import argparse
import importlib.util
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("stage_charts", ROOT / "scripts/stage_charts.py")
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)

LORA_RUNS = ["N01_lora_converter_V4", "LoRA_converter_V4_3ep", "LoRA_converter_V4_4ep", "LoRA_converter_V4_3ep_plusV5"]
ADAPTERS = ROOT / "runs/incoming/adapters"
RELEASE = ROOT / "runs/incoming/release"


def adapters():
    names = " ".join(f"{n}/model_best" for n in LORA_RUNS)
    remote = (f"cd /srv/mlteam/artifacts; A=$(ls -d {names} 2>/dev/null || true); echo \"adapters: $A\"; "
              f"tar czf /srv/mlteam/adapters.tgz $A; ls -lh /srv/mlteam/adapters.tgz")
    sc.run(["ssh", sc.HOST, remote])
    local = ROOT / "runs/incoming/adapters.tgz"
    sc.run(["scp", f"{sc.HOST}:/srv/mlteam/adapters.tgz", str(local)])
    ADAPTERS.mkdir(parents=True, exist_ok=True)
    with tarfile.open(local) as tar:  # raises if the download was cut off
        kwargs = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        tar.extractall(ADAPTERS, **kwargs)
    print(f"adapters in {ADAPTERS}")


def fp16():
    out = subprocess.run(["ssh", sc.HOST, "ls -d /srv/mlteam/release/*_fp16 2>/dev/null || true"],
                         capture_output=True, text=True).stdout.split()
    if not out:
        print("no fp16 exports in /srv/mlteam/release (make them with scripts/export_fp16.py on the server)")
        return
    RELEASE.mkdir(parents=True, exist_ok=True)
    for d in out:
        sc.run(["scp", "-r", f"{sc.HOST}:{d}", str(RELEASE)])
    print(f"fp16 models in {RELEASE}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--adapters", action="store_true")
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--all", action="store_true")
    p.add_argument("--no-open", action="store_true")
    a = p.parse_args()
    sc.download()
    if a.adapters or a.all:
        adapters()
    if a.fp16 or a.all:
        fp16()
    sys.argv = ["stage_charts.py", "--skip-download"] + (["--no-open"] if a.no_open else [])
    sc.main()


if __name__ == "__main__":
    main()
