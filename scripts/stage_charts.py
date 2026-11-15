"""Download the traces of our latest server runs and draw per-epoch charts of every metric.

Run it yourself on the laptop, from the project folder:
    python scripts/stage_charts.py                 # pack on the server, download, unpack, draw
    python scripts/stage_charts.py --skip-download # only redraw from runs/incoming/stage_traces/

What it does:
  1. ssh lan-server-h2-ger: packs the runs below WITHOUT model weights (only metrics, answers, logs)
     into /srv/mlteam/stage_traces.tgz. Nothing on the server is changed or stopped.
  2. scp downloads it to runs/incoming/stage_traces.tgz and unpacks it into runs/incoming/stage_traces/.
  3. Draws charts into runs/stage_charts/: one picture per metric and one overview,
     x = epoch (passes over V4 in this run), y = percent; GLM-5.3 as a dashed line;
     the final val result of every run on the right; plus the training loss.
  4. Writes runs/stage_charts/summary.md with the numbers and whether each run is still improving,
     and opens runs/stage_charts/index.html.
"""
import argparse
import json
import math
import re
import subprocess
import sys
import tarfile
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOST = "lan-server-h2-ger"
REMOTE_TGZ = "/srv/mlteam/stage_traces.tgz"
LOCAL_TGZ = ROOT / "runs/incoming/stage_traces.tgz"
TRACES = ROOT / "runs/incoming/stage_traces"
OUT = ROOT / "runs/stage_charts"

# name on the server -> label, colour, what it is
RUNS = {
    "FT_converter_V4_3ep": ("FT_converter_V4_3ep", "#2f5bea", "все веса с нуля, 3 прохода V4, строки"),
    "LoRA_converter_V4_3ep": ("LoRA_converter_V4_3ep", "#e07b24", "LoRA с нуля, 3 прохода V4, строки"),
    "N01_lora_converter_V4": ("N01_lora_converter_V4", "#1f9e8a", "R4 + 300 шагов V4 (доучивание), строки"),
    "N06_FT_converter_V4": ("N06_FT_converter_V4 (короткий)", "#8a94a3", "все веса, 300 шагов V4, остановлен на шаге 215"),
    "FT_converter_V4_4ep": ("FT_converter_V4_4ep", "#132a8c", "FT_converter_V4_3ep + 1 проход V4 (lr 1e-5)"),
    "LoRA_converter_V4_4ep": ("LoRA_converter_V4_4ep", "#9c4a0c", "LoRA_converter_V4_3ep + 1 проход V4 (lr 5e-5)"),
    "FT_converter_V4_3ep_plusV5": ("FT_converter_V4_3ep_plusV5", "#7b3fc4", "FT_converter_V4_3ep + 253 шага V5 (lr 1e-5)"),
    "LoRA_converter_V4_3ep_plusV5": ("LoRA_converter_V4_3ep_plusV5", "#c2185b", "LoRA_converter_V4_3ep + 253 шага V5 (lr 5e-5)"),
}
LOG_DIRS = ["queue_full_v4", "queue_lines_v4", "queue_lines_v4_n06", "queue_ft_4ep", "queue_lora_4ep", "queue_v5_cont"]
# continuation runs: drawn from the parent's selected version on, epochs shifted by the parent's epoch
CONT = {"FT_converter_V4_4ep": "FT_converter_V4_3ep", "LoRA_converter_V4_4ep": "LoRA_converter_V4_3ep",
        "FT_converter_V4_3ep_plusV5": "FT_converter_V4_3ep", "LoRA_converter_V4_3ep_plusV5": "LoRA_converter_V4_3ep"}

# (key in metrics["official"] or "fact_f1" in metrics["additional"], title, GLM-5.3 on val, task threshold)
METRICS = [
    ("fact_precision", "Precision — точность фактов", 33.48, None),
    ("fact_recall", "Recall — полнота фактов", 38.05, None),
    ("fact_f1", "Fact F1", 35.62, None),
    ("temporal_recall", "Temporal — даты", 47.06, 45.06),
    ("state_accuracy", "State — текущее состояние", 53.45, 51.45),
    ("grounding_turn", "Grounding — реплика-источник", 78.35, None),
]
LOG_KEYS = {"fact_precision": "fact_precision", "fact_recall": "fact_recall", "temporal_recall": "temporal_recall",
            "state_accuracy": "state_accuracy", "grounding_turn": "grounding_turn", "fact_f1": "F1"}


def run(cmd):
    print("$", " ".join(cmd), flush=True)
    code = subprocess.run(cmd).returncode
    if code:
        sys.exit(f"STOP: command failed with exit code {code}")


def download():
    names = " ".join(RUNS)
    logs = " ".join(LOG_DIRS)
    remote = (f"set -e; cd /srv/mlteam/artifacts; R=$(ls -d {names} 2>/dev/null || true); "
              f"L=$(cd /srv/mlteam/logs && ls -d {logs} 2>/dev/null || true); "
              f"echo \"runs: $R\"; "
              f"tar czf {REMOTE_TGZ} --exclude='model_*' --exclude='*/model' --exclude='*.safetensors' $R "
              f"-C /srv/mlteam/logs $L; ls -lh {REMOTE_TGZ}")
    run(["ssh", HOST, remote])
    LOCAL_TGZ.parent.mkdir(parents=True, exist_ok=True)
    run(["scp", f"{HOST}:{REMOTE_TGZ}", str(LOCAL_TGZ)])
    with tarfile.open(LOCAL_TGZ) as tar:  # raises if the download is cut off
        if TRACES.exists():
            import shutil
            shutil.rmtree(TRACES)
        TRACES.mkdir(parents=True)
        kwargs = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        tar.extractall(TRACES, **kwargs)
    print(f"unpacked into {TRACES}")


def pct(metrics, key):
    v = metrics["additional"]["fact_f1"] if key == "fact_f1" else metrics["official"][key]
    return None if v is None else 100 * v


def from_log(name):
    """Fallback: read [METRICS] lines from the queue log when metric files are missing."""
    dev, val = {}, None
    for d in LOG_DIRS:
        log = TRACES / d / f"{name}.log"
        if not log.exists():
            continue
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.search(r"\[METRICS\] (dev step (\d+) \(epoch ([\d.]+)\)|VAL): (.*)", line)
            if not m:
                continue
            vals = dict(re.findall(r"(\w+)=([\d.]+)", m.group(4)))
            point = {k: 100 * float(vals[lk]) for k, lk in LOG_KEYS.items() if lk in vals}
            if m.group(1) == "VAL":
                val = point
            else:
                dev[int(m.group(2))] = (float(m.group(3)), point)
    return dev, val


def load(name):
    folder = TRACES / name
    if not folder.exists():
        return None
    epochs, loss = {}, []
    log = folder / "training_log.jsonl"
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                epochs[r["step"]] = r["epoch"]
                loss.append((r["epoch"], r["weighted_loss"]))
    dev = {}
    for d in sorted(folder.glob("dev_step_*")):
        f = d / "dev_metrics.json"
        if f.exists():
            step = int(d.name.split("_")[-1])
            m = json.loads(f.read_text(encoding="utf-8"))
            dev[step] = (epochs.get(step, math.nan), {k: pct(m, k) for k, *_ in METRICS})
    val = None
    if (folder / "val_metrics.json").exists():
        m = json.loads((folder / "val_metrics.json").read_text(encoding="utf-8"))
        val = {k: pct(m, k) for k, *_ in METRICS}
    log_dev, log_val = from_log(name)
    for step, point in log_dev.items():
        dev.setdefault(step, point)
    val = val or log_val
    best = None
    if (folder / "checkpoint_selection.json").exists():
        best = json.loads((folder / "checkpoint_selection.json").read_text(encoding="utf-8"))["step"]
    return {"dev": dict(sorted(dev.items())), "val": val, "loss": loss, "best": best}


def verdict(dev):
    """Is the run still improving between its last two dev checks? Judged on temporal+state and F1."""
    pts = list(dev.values())
    if len(pts) < 2:
        return "мало проверок для вывода"
    (_, a), (_, b) = pts[-2], pts[-1]
    ts = (b["temporal_recall"] + b["state_accuracy"]) - (a["temporal_recall"] + a["state_accuracy"])
    f1 = b["fact_f1"] - a["fact_f1"]
    tail = f"temporal+state {ts:+.2f} п., F1 {f1:+.2f} п. между двумя последними проверками"
    if ts > 1:
        return f"ещё растёт ({tail}): больше проходов может помочь"
    if ts < -1:
        return f"падает ({tail}): похоже на переобучение, лучше ранняя версия"
    return f"вышла на плато ({tail}): больше проходов почти ничего не дадут"


def draw(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    max_ep = max([ep for d in data.values() for ep, _ in d["dev"].values() if not math.isnan(ep)] + [1])
    xmax = math.ceil(max_ep)
    xval = xmax + 1.0  # where the final val result sits

    def panel(ax, key, title, glm, thr, big=False):
        fs = 11 if big else 9
        for name, d in data.items():
            label, colour, _ = RUNS[name]
            pts = [(ep, p[key]) for ep, p in d["dev"].values() if p.get(key) is not None and not math.isnan(ep)]
            start = d.get("parent_point")
            if pts:
                line = ([(start[0], start[1][key])] if start and start[1].get(key) is not None else []) + pts
                xs, ys = zip(*line)
                ax.plot(xs, ys, "-o", color=colour, lw=2.2 if big else 1.8, ms=7 if big else 5, label=label, zorder=3)
                for x, y in pts:
                    ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center",
                                fontsize=fs - 1, color=colour)
            if d["val"] and d["val"].get(key) is not None:
                y = d["val"][key]
                ax.plot([xval], [y], marker="D", color=colour, ms=8 if big else 6, zorder=4,
                        label=None if pts else label)
                ax.annotate(f"{y:.2f}", (xval, y), textcoords="offset points", xytext=(10, -3), fontsize=fs - 1,
                            color=colour)
        # GLM-5.3 exists only on val, so its line and the task threshold are drawn only in the val zone:
        # dev points (other calls) must not be compared with them.
        zone = xmax + 0.35
        ax.axvspan(zone, xval + 0.9, color="#f1f4f8", zorder=0)
        ax.hlines(glm, zone, xval + 0.9, color="#222", ls="--", lw=1.6, zorder=2)
        ax.annotate(f"GLM-5.3 {glm:.2f}", (zone, glm), textcoords="offset points", xytext=(4, 4),
                    fontsize=fs - 1, color="#222")
        if thr is not None:
            ax.hlines(thr, zone, xval + 0.9, color="#b7791f", ls=":", lw=1.6, zorder=2)
            ax.annotate(f"порог {thr:.2f}", (zone, thr), textcoords="offset points", xytext=(4, -11),
                        fontsize=fs - 1, color="#b7791f")
        ax.axvline(zone, color="#bbb", lw=1)
        ax.annotate("dev: 194 звонка, проверка после каждого прохода (тренд)", (0.01, 0.98),
                    xycoords="axes fraction", va="top", fontsize=fs - 1, color="#666")
        ax.annotate("val: 383 звонка\nсравнение с GLM", (zone, 1), xycoords=("data", "axes fraction"),
                    textcoords="offset points", xytext=(4, -4), va="top", fontsize=fs - 1, color="#666")
        ticks = [x / 2 for x in range(0, 2 * xmax + 1)]
        ax.set_xticks(ticks + [xval], [f"{t:g}" for t in ticks] + ["итог\nval"], fontsize=fs)
        ax.set_xlim(0, xval + 0.9)
        ys = [glm] + ([thr] if thr else []) + [p[key] for d in data.values() for _, p in d["dev"].values()
                                                 if p.get(key) is not None] + \
             [d["val"][key] for d in data.values() if d["val"] and d["val"].get(key) is not None]
        lo, hi = min(ys), max(ys)
        pad = max(2.0, (hi - lo) * 0.18)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(title, fontsize=fs + 2, loc="left", fontweight="bold")
        ax.set_xlabel("эпоха (4ep и plusV5 продолжают 3ep; у plusV5 после 3 — проход по V5)", fontsize=fs)
        ax.set_ylabel("%", fontsize=fs)
        ax.grid(alpha=.25)
        ax.spines[["top", "right"]].set_visible(False)

    OUT.mkdir(parents=True, exist_ok=True)
    files = []
    fig, axes = plt.subplots(2, 3, figsize=(19, 10.5))
    for ax, (key, title, glm, thr) in zip(axes.flat, METRICS):
        panel(ax, key, title, glm, thr)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(.5, .955), ncol=len(l), fontsize=11, frameon=False)
    fig.suptitle("Метрики по эпохам: dev после каждого прохода, справа итог на val (официальный эталон v2.1)",
                 y=.995, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .92))
    fig.savefig(OUT / "00_overview.png", dpi=130)
    files.append("00_overview.png")
    plt.close(fig)

    for i, (key, title, glm, thr) in enumerate(METRICS, 1):
        fig, ax = plt.subplots(figsize=(11, 6.2))
        panel(ax, key, title, glm, thr, big=True)
        ax.legend(loc="lower right", fontsize=10, frameon=False)
        fig.tight_layout()
        fn = f"{i:02d}_{key}.png"
        fig.savefig(OUT / fn, dpi=130)
        files.append(fn)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for name, d in data.items():
        if not d["loss"]:
            continue
        label, colour, _ = RUNS[name]
        xs, ys = zip(*d["loss"])
        k = 15
        sm = [sum(ys[max(0, j - k + 1):j + 1]) / len(ys[max(0, j - k + 1):j + 1]) for j in range(len(ys))]
        ax.plot(xs, ys, color=colour, alpha=.18, lw=1)
        ax.plot(xs, sm, color=colour, lw=2, label=f"{label} (среднее за 15 шагов)")
    for e in range(1, xmax + 1):
        ax.axvline(e, color="#ccc", lw=1)
    ax.set_ylim(0, None)
    ax.set_title("Loss при обучении (ниже — модель лучше запомнила обучающие звонки)", loc="left", fontweight="bold")
    ax.set_xlabel("эпоха (4ep и plusV5 продолжают 3ep; у plusV5 после 3 — проход по V5)")
    ax.set_ylabel("взвешенный loss")
    ax.grid(alpha=.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "07_training_loss.png", dpi=130)
    files.append("07_training_loss.png")
    plt.close(fig)
    return files


def summary(data):
    lines = ["# Метрики по эпохам", "",
             "dev — 194 звонка после каждого прохода; val — 383 звонка, официальный эталон v2.1, лучшая версия по temporal+state на dev.",
             "GLM-5.3 на val: P 33.48 · R 38.05 · F1 35.62 · T 47.06 · S 53.45 · G 78.35. Порог задачи: T ≥ 45.06, S ≥ 51.45.", ""]
    head = "| проверка | эпоха | P | R | F1 | Temporal | State | Grounding |"
    for name, d in data.items():
        label, _, what = RUNS[name]
        lines += [f"## {label}", f"{what}", "", head, "|---|---|---|---|---|---|---|---|"]
        for step, (ep, p) in d["dev"].items():
            mark = " (лучшая)" if step == d["best"] else ""
            lines.append(f"| dev, шаг {step}{mark} | {ep:.2f} | " + " | ".join(
                "—" if p.get(k) is None else f"{p[k]:.2f}" for k, *_ in METRICS) + " |")
        if d["val"]:
            v = d["val"]
            lines.append("| **итог val** | | " + " | ".join(f"**{v[k]:.2f}**" for k, *_ in METRICS) + " |")
            ok = v["temporal_recall"] >= 45.06 and v["state_accuracy"] >= 51.45
            rel = lambda k, g: f"{(v[k] / g - 1) * 100:+.1f}%"
            lines.append("")
            lines.append(f"К GLM: T {rel('temporal_recall', 47.06)}, S {rel('state_accuracy', 53.45)}, "
                         f"F1 {rel('fact_f1', 35.62)}. Требование задачи: {'проходит' if ok else 'НЕ проходит'}.")
        else:
            lines += ["", "Итога на val ещё нет (прогон не закончился)."]
        chain = d["dev"] if not d.get("parent_point") else {0: d["parent_point"], **d["dev"]}
        lines += ["", f"**Дообучилась ли:** {verdict(chain)}", ""]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--skip-download", action="store_true", help="redraw from runs/incoming/stage_traces/")
    p.add_argument("--no-open", action="store_true", help="do not open the result in the browser")
    args = p.parse_args()
    if not args.skip_download:
        download()
    data = {}
    for name in RUNS:
        d = load(name)
        if d and (d["dev"] or d["val"]):
            data[name] = d
            print(f"{name}: dev checks at steps {list(d['dev'])}, val {'yes' if d['val'] else 'no'}")
        else:
            print(f"{name}: nothing found, skipped")
    if not data:
        sys.exit(f"STOP: no metrics found in {TRACES}")
    for child, parent in CONT.items():
        if child in data and parent in data and data[parent]["dev"]:
            pd = data[parent]
            sel = pd["best"] if pd["best"] in pd["dev"] else list(pd["dev"])[-1]
            off = pd["dev"][sel][0]
            d = data[child]
            d["dev"] = {s: (ep + off, pt) for s, (ep, pt) in d["dev"].items()}
            d["loss"] = [(ep + off, v) for ep, v in d["loss"]]
            d["parent_point"] = pd["dev"][sel]
            print(f"{child}: continues {parent} from its step {sel} (epoch {off:.2f})")
    files = draw(data)
    text = summary(data)
    (OUT / "summary.md").write_text(text, encoding="utf-8")
    print("\n" + text)
    imgs = "\n".join(f'<img src="{f}" style="max-width:100%;margin:12px 0;border:1px solid #ddd">' for f in files)
    (OUT / "index.html").write_text(
        f'<meta charset="utf-8"><title>Метрики по эпохам</title><body style="font-family:Segoe UI,sans-serif;'
        f'max-width:1500px;margin:20px auto;padding:0 16px"><h1>Метрики по эпохам</h1>{imgs}'
        f'<pre style="white-space:pre-wrap;font-size:14px">{text}</pre></body>', encoding="utf-8")
    print(f"\nCharts: {OUT}")
    if not args.no_open:
        webbrowser.open((OUT / "index.html").as_uri())


if __name__ == "__main__":
    main()
