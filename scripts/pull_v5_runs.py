"""Download the two V5 continuations with metrics, answers and the model, and pack one zip per model.

Run it yourself on the laptop, from the project folder, after both runs have finished:
    python scripts/pull_v5_runs.py
    python scripts/pull_v5_runs.py --no-model     # metrics and answers only (fast)

Runs:  FT_converter_V4_3ep_plusV5    (all weights)  -> model exported to fp16 on the server (1.2 GB), then downloaded
       LoRA_converter_V4_3ep_plusV5  (LoRA)         -> adapter model_best (~155 MB)
Steps:
  1. ssh: shows whether each run has finished (val_metrics.json written).
  2. ssh: fp16 export of FT model_best into /srv/mlteam/release/FT_converter_V4_3ep_plusV5_fp16 (CPU, once;
     uses scripts/export_fp16.py in /srv/mlteam/git/MTS_hachathon_lines_v4). Training is not touched.
  3. ssh: packs both runs without weights (+ the LoRA adapter, + queue logs) into /srv/mlteam/v5_runs.tgz; scp.
  4. scp the fp16 FT model.
  5. Builds runs/release/<run>_2026-11-15.zip: metrics, all answers (dev after each check, val), step log, config,
     data manifest (V5 composition), full log, model, README with the comparison to its 3ep start and the
     V4 control (4ep), MESSAGE.txt for Telegram, SHA256SUMS.txt.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOST = "lan-server-h2-ger"
SRV = "/srv/mlteam/git/MTS_hachathon_lines_v4"
INCOMING = ROOT / "runs/incoming/v5_runs"
RELEASE = ROOT / "runs/release"
DATE = "2026-11-15"
RUNS = {
    "FT_converter_V4_3ep_plusV5": {"kind": "full", "parent": "FT_converter_V4_3ep", "control": "FT_converter_V4_4ep",
                                   "what": "FT_converter_V4_3ep (все веса, 3 эпохи V4) + 253 шага V5 Cleaned, lr 1e-5"},
    "LoRA_converter_V4_3ep_plusV5": {"kind": "lora", "parent": "LoRA_converter_V4_3ep", "control": "LoRA_converter_V4_4ep",
                                     "what": "LoRA_converter_V4_3ep (LoRA r=64, 3 эпохи V4) + 253 шага V5 Cleaned, lr 5e-5"},
}
KEYS = [("fact_precision", "Precision"), ("fact_recall", "Recall"), ("fact_f1", "Fact F1"),
        ("temporal_recall", "Temporal"), ("state_accuracy", "State"), ("grounding_turn", "Grounding")]
GLM = {"fact_precision": .3348, "fact_recall": .3805, "fact_f1": .3562, "temporal_recall": .4706,
       "state_accuracy": .5345, "grounding_turn": .7835}
# val on the official v2.1 gold, from the [METRICS] VAL lines of these runs (used when their traces are not local)
KNOWN_VAL = {
    "FT_converter_V4_3ep": {"fact_precision": .6342, "fact_recall": .6033, "fact_f1": .6184, "temporal_recall": .5201,
                            "state_accuracy": .5907, "grounding_turn": .8194},
    "FT_converter_V4_4ep": {"fact_precision": .6202, "fact_recall": .6070, "fact_f1": .6135, "temporal_recall": .5054,
                            "state_accuracy": .5811, "grounding_turn": .8295},
    "LoRA_converter_V4_3ep": {"fact_precision": .5998, "fact_recall": .5767, "fact_f1": .5880, "temporal_recall": .5064,
                              "state_accuracy": .5425, "grounding_turn": .8064},
}


def run(cmd, check=True):
    print("$", " ".join(cmd), flush=True)
    r = subprocess.run(cmd)
    if check and r.returncode:
        sys.exit(f"STOP: command failed ({r.returncode})")
    return r.returncode


def ssh_out(cmd):
    return subprocess.run(["ssh", HOST, cmd], capture_output=True, text=True).stdout


def metrics(path):
    m = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: (m["additional"]["fact_f1"] if k == "fact_f1" else m["official"][k]) for k, _ in KEYS}


def reference(name):
    for base in (ROOT / "runs/incoming/stage_traces", INCOMING):
        f = base / name / "val_metrics.json"
        if f.exists():
            return metrics(f)
    return KNOWN_VAL.get(name)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def extract(tgz):
    with tarfile.open(tgz) as tar:  # raises if the download was cut off
        kwargs = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        tar.extractall(INCOMING, **kwargs)


def download(with_model):
    names = " ".join(RUNS)
    print(ssh_out(f"cd /srv/mlteam/artifacts; for n in {names}; do "
                  f"if [ -s $n/val_metrics.json ]; then echo \"$n: finished\"; "
                  f"elif [ -d $n ]; then echo \"$n: still running (val not written yet)\"; else echo \"$n: not started\"; fi; done"))
    if with_model:
        src = "/srv/mlteam/artifacts/FT_converter_V4_3ep_plusV5/model_best"
        dst = "/srv/mlteam/release/FT_converter_V4_3ep_plusV5_fp16"
        run(["ssh", HOST, f"if [ -d {dst} ]; then echo 'fp16 export exists'; "
                          f"elif [ -s {src}/model.safetensors ] && [ -s /srv/mlteam/artifacts/FT_converter_V4_3ep_plusV5/val_metrics.json ]; then "
                          f"cd {SRV} && source .venv/bin/activate && export HF_HOME=/srv/mlteam/shared/hf && "
                          f"python scripts/export_fp16.py {src} {dst}; else echo 'FT_converter_V4_3ep_plusV5 not finished: no fp16 export yet'; fi"])
    run(["ssh", HOST, f"cd /srv/mlteam/artifacts; R=$(ls -d {names} 2>/dev/null || true); "
                      f"tar czf /srv/mlteam/v5_runs.tgz --exclude='model_*' --exclude='*/model' $R "
                      f"-C /srv/mlteam/logs queue_v5_cont; ls -lh /srv/mlteam/v5_runs.tgz"])
    if with_model:  # the adapter in its own archive: tar would apply the model_* exclusion to it too
        run(["ssh", HOST, "cd /srv/mlteam/artifacts; A=LoRA_converter_V4_3ep_plusV5/model_best; "
                          "if [ -s $A/adapter_model.safetensors ]; then tar czf /srv/mlteam/v5_adapter.tgz $A; "
                          "ls -lh /srv/mlteam/v5_adapter.tgz; else rm -f /srv/mlteam/v5_adapter.tgz; echo 'no LoRA adapter yet'; fi"])
    local = ROOT / "runs/incoming/v5_runs.tgz"
    local.parent.mkdir(parents=True, exist_ok=True)
    run(["scp", f"{HOST}:/srv/mlteam/v5_runs.tgz", str(local)])
    if INCOMING.exists():
        shutil.rmtree(INCOMING)
    INCOMING.mkdir(parents=True)
    extract(local)
    if with_model and "v5_adapter.tgz" in ssh_out("ls /srv/mlteam/v5_adapter.tgz 2>/dev/null"):
        ad = ROOT / "runs/incoming/v5_adapter.tgz"
        run(["scp", f"{HOST}:/srv/mlteam/v5_adapter.tgz", str(ad)])
        extract(ad)
    if with_model and "fp16 export" not in ssh_out("ls -d /srv/mlteam/release/FT_converter_V4_3ep_plusV5_fp16 && echo 'fp16 export'"):
        print("no fp16 FT model on the server yet: the FT zip is built without weights")
    elif with_model:
        run(["scp", "-r", f"{HOST}:/srv/mlteam/release/FT_converter_V4_3ep_plusV5_fp16", str(INCOMING)])


def fmt_row(label, v, ref=None):
    cells = []
    for k, _ in KEYS:
        s = f"{v[k]:.4f}"
        if ref:
            d = v[k] - ref[k]
            s += f" ({d:+.4f})"
        cells.append(s)
    return f"| {label} | " + " | ".join(cells) + " |"


def readme(name, spec, folder):
    val = metrics(folder / "val_metrics.json") if (folder / "val_metrics.json").exists() else None
    cfg = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
    man = json.loads((folder / "data_manifest.json").read_text(encoding="utf-8"))
    sel = json.loads((folder / "checkpoint_selection.json").read_text(encoding="utf-8")) if (folder / "checkpoint_selection.json").exists() else {}
    res = json.loads((folder / "training_resources.json").read_text(encoding="utf-8")) if (folder / "training_resources.json").exists() else {}
    parent, control = reference(spec["parent"]), reference(spec["control"])
    head = "| Модель | " + " | ".join(t for _, t in KEYS) + " |\n|---|" + "---|" * len(KEYS)
    L = [f"# {name}", "", spec["what"] + ". Ответ строками (конвертер), Qwen3-0.6B.", ""]
    if val:
        L += ["## Итог на val (383 звонка, официальный эталон v2.1)", "", head,
              fmt_row("GLM-5.3", GLM), fmt_row(f"**{name}**", val),
              fmt_row(f"старт: {spec['parent']}", parent, None) if parent else "",
              fmt_row(f"контроль V4: {spec['control']}", control) if control else f"| контроль V4: {spec['control']} | ещё нет |",
              "", f"**{name} − старт:** " + ", ".join(f"{t} {val[k] - parent[k]:+.4f}" for k, t in KEYS) if parent else "",
              f"**{name} − контроль V4 (вклад данных V5):** " + ", ".join(f"{t} {val[k] - control[k]:+.4f}" for k, t in KEYS) if control else "",
              f"**К GLM:** " + ", ".join(f"{t} {(val[k] / GLM[k] - 1) * 100:+.1f}%" for k, t in KEYS),
              f"Требование задачи (temporal ≥ 0.4506, state ≥ 0.5145): "
              f"{'выполнено' if val['temporal_recall'] >= .4506 and val['state_accuracy'] >= .5145 else 'НЕ выполнено'}.", ""]
    else:
        L += ["Итога на val ещё нет: прогон не закончился.", ""]
    L += ["## Проверки на dev (194 звонка)", "", head]
    for d in sorted(folder.glob("dev_step_*")):
        if (d / "dev_metrics.json").exists():
            mark = " (выбрана)" if sel.get("step") == int(d.name.split("_")[-1]) else ""
            L.append(fmt_row(f"шаг {int(d.name.split('_')[-1])}{mark}", metrics(d / "dev_metrics.json")))
    comp = man.get("v5_composition") or {}
    L += ["", "## Как обучалась", "",
          f"- старт: `{cfg.get('init_model') or cfg.get('init_adapter')}`",
          f"- метод {cfg.get('method')}, lr {cfg.get('lr')}, шагов {cfg.get('steps')}, разогрев {cfg.get('warmup_steps')}, "
          f"seed {cfg.get('seed')}, проверки на dev {cfg.get('eval_steps')}",
          f"- данные: V5 Cleaned `{man['files'].get('v5', {}).get('path')}` sha256 {str(man['files'].get('v5', {}).get('sha256'))[:16]}…, "
          f"{comp.get('rows')} строк: {comp.get('real_rows')} реальных ({comp.get('same_call_changed_vs_v4')} с исправленными ответами), "
          f"{comp.get('synthetic_rows')} синтетических и ASR-копий, новых относительно V4 {comp.get('new_vs_v4')}",
          f"- код: ветка {cfg.get('git_branch')}, коммит {str(cfg.get('git_commit'))[:7]}, {cfg.get('host')}, {cfg.get('gpu')}",
          f"- обучение: {res.get('seconds', 0) / 60:.0f} мин, пик памяти {res.get('peak_allocated_bytes', 0) / 2**30:.1f} ГиБ, "
          f"пропусков fp16 {res.get('skipped_steps')}, пересчётов из-за памяти {res.get('oom_fallback_steps')}", "",
          "## Файлы", "",
          "`val_metrics.json`, `val_predictions.jsonl` (официальный формат), `val_raw_predictions.jsonl` (сырые ответы), "
          "`dev_step_*/` (метрики и ответы на каждой проверке), `checkpoint_selection.json`, `training_log.jsonl` (каждый шаг), "
          "`run_config.json`, `data_manifest.json`, `training_resources.json`, лог прогона, `model/` "
          + ("(fp16 + токенизатор, `SOURCE.txt` с хешем fp32-оригинала на сервере)" if spec["kind"] == "full" else "(адаптер LoRA к Qwen3-0.6B)")
          + ", `SHA256SUMS.txt`."]
    msg = [f"{name}", spec["what"] + "."]
    if val:
        msg += ["Val (383, официальный v2.1): " + ", ".join(f"{t} {val[k]:.4f} ({(val[k] / GLM[k] - 1) * 100:+.1f}% к GLM)" for k, t in KEYS)]
        if control:
            msg += ["Вклад V5 (против того же дообучения на V4): " + ", ".join(f"{t} {val[k] - control[k]:+.4f}" for k, t in KEYS)]
        if parent:
            msg += ["Против старта: " + ", ".join(f"{t} {val[k] - parent[k]:+.4f}" for k, t in KEYS)]
    return "\n".join(x for x in L if x is not None) + "\n", "\n".join(msg) + "\n"


def pack(name, spec):
    folder = INCOMING / name
    if not folder.exists():
        print(f"{name}: not on the server yet, skipped")
        return None
    pkg = RELEASE / name
    if pkg.exists():
        shutil.rmtree(pkg)
    shutil.copytree(folder, pkg, ignore=shutil.ignore_patterns("model_best", "model_last", "model"))
    log = INCOMING / "queue_v5_cont" / f"{name}.log"
    if log.exists():
        shutil.copy2(log, pkg / log.name)
    model = INCOMING / "FT_converter_V4_3ep_plusV5_fp16" if spec["kind"] == "full" else folder / "model_best"
    if model.exists():
        shutil.copytree(model, pkg / "model")
    text, msg = readme(name, spec, folder)
    (pkg / "README.md").write_text(text, encoding="utf-8")
    (pkg / "MESSAGE.txt").write_text(msg, encoding="utf-8")
    files = sorted(p for p in pkg.rglob("*") if p.is_file())
    (pkg / "SHA256SUMS.txt").write_text("".join(f"{sha(p)}  {p.relative_to(pkg).as_posix()}\n" for p in files), encoding="utf-8")
    out = RELEASE / f"{name}_{DATE}{'' if model.exists() else '_metrics'}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(pkg.rglob("*")):
            if p.is_file():
                z.write(p, f"{name}/{p.relative_to(pkg).as_posix()}",
                        compress_type=zipfile.ZIP_STORED if p.suffix == ".safetensors" else zipfile.ZIP_DEFLATED)
    print(f"{out}  {out.stat().st_size / 2**20:.1f} MB")
    print(msg)
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--no-model", action="store_true", help="metrics and answers only")
    a.add_argument("--skip-download", action="store_true", help="re-pack from runs/incoming/v5_runs/")
    args = a.parse_args()
    if not args.skip_download:
        download(not args.no_model)
    RELEASE.mkdir(parents=True, exist_ok=True)
    for name, spec in RUNS.items():
        pack(name, spec)


if __name__ == "__main__":
    main()
