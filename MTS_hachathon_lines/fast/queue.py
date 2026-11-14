"""Run a list of fast.train jobs, a fixed number at a time on each GPU.

Jobs file (JSON):
{
  "artifacts": "/srv/mlteam/artifacts",
  "logs": "/srv/mlteam/logs/queue",
  "slots": {"0": 1, "1": 2},
  "min_free_mib": 12000,
  "jobs": [
    {"name": "R5_full_v2", "args": ["--data", "v2", "--method", "full"]},
    {"name": "R7_lora_v2_seed43", "gpu": "1", "args": ["--data", "v2", "--seed", "43"]}
  ]
}
A job may pin "gpu"; otherwise it takes the first GPU with a free slot and enough free
memory. Jobs whose output folder already exists are skipped (finished or started before).
Status goes to <logs>/queue_status.json; each job logs to <logs>/<name>.log.

python -m fast.queue fast/jobs_night.json
"""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


def free_mib(gpu):
    try:
        out = subprocess.run(["nvidia-smi", f"--id={gpu}", "--query-gpu=memory.free",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=30).stdout.strip()
        return int(out.splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("jobs", type=Path)
    p.add_argument("--poll", type=int, default=30, help="Seconds between checks")
    args = p.parse_args(argv)
    spec = json.loads(args.jobs.read_text(encoding="utf-8"))
    artifacts, logs = Path(spec["artifacts"]), Path(spec["logs"])
    logs.mkdir(parents=True, exist_ok=True)
    slots = {str(k): int(v) for k, v in spec["slots"].items()}
    min_free = int(spec.get("min_free_mib", 0))
    root = Path(__file__).resolve().parents[1]
    pending = list(spec["jobs"])
    running, finished = {}, []
    status_path = logs / "queue_status.json"

    def save_status():
        status_path.write_text(json.dumps({
            "updated": datetime.now().isoformat(timespec="seconds"),
            "running": {n: {"gpu": r["gpu"], "started": r["started"]} for n, r in running.items()},
            "pending": [j["name"] for j in pending], "finished": finished}, indent=2) + "\n",
            encoding="utf-8")

    def log(msg):
        print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)

    while pending or running:
        for name, job in list(running.items()):
            code = job["proc"].poll()
            if code is not None:
                job["log"].close()
                finished.append({"name": name, "gpu": job["gpu"], "exit": code,
                                 "minutes": round((time.time() - job["t0"]) / 60, 1)})
                log(f"done {name} on GPU {job['gpu']} exit={code}")
                del running[name]
        for job in list(pending):
            out = artifacts / job["name"]
            if out.exists():
                log(f"skip {job['name']}: {out} already exists")
                pending.remove(job)
                finished.append({"name": job["name"], "exit": "skipped"})
                continue
            gpus = [str(job["gpu"])] if "gpu" in job else list(slots)
            for gpu in gpus:
                used = sum(1 for r in running.values() if r["gpu"] == gpu)
                free = free_mib(gpu)
                if used >= slots.get(gpu, 0) or (free is not None and free < min_free):
                    continue
                cmd = [sys.executable, "-u", "-m", "fast.train", "--gpu", gpu,
                       "--output", str(out), *job["args"]]
                handle = (logs / f"{job['name']}.log").open("w", encoding="utf-8")
                handle.write(" ".join(cmd) + "\n")
                handle.flush()
                proc = subprocess.Popen(cmd, cwd=root, stdout=handle, stderr=subprocess.STDOUT)
                running[job["name"]] = {"proc": proc, "gpu": gpu, "log": handle, "t0": time.time(),
                                        "started": datetime.now().isoformat(timespec="seconds")}
                pending.remove(job)
                log(f"start {job['name']} on GPU {gpu} (free {free} MiB)")
                time.sleep(20)  # let it allocate memory before the next free-memory check
                break
        save_status()
        if pending or running:
            time.sleep(args.poll)
    log("queue empty")
    save_status()


if __name__ == "__main__":
    main()
