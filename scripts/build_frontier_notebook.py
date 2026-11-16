"""Write notebooks/frontier_pipeline.ipynb: retrain FT_converter_V4_3ep with the same script and settings.

    python scripts/build_frontier_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks/frontier_pipeline.ipynb"

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n")})


md("""
# FT_converter_V4_3ep: повтор обучения frontier-модели

Повторяет прогон с сервера один в один: тот же скрипт `fast/train.py` (ветка `lines-v4-n01-n06`), те же данные
(контрольные суммы сверяются), те же параметры:

| | |
|---|---|
| Модель | Qwen/Qwen3-0.6B, ревизия `c1899de2…`, обучаются **все веса** |
| Данные | `data_v4/train_fit.jsonl` (4 048 = 3 732 V3 + 316 синтетики под state) |
| dev / val | `data_v3/train_dev.jsonl` (194) / `data_v3/val.jsonl` (383), эталон и скрипт метрик v2.1 |
| Формат ответа | строки `t\\|o\\|on\\|a\\|v\\|p\\|from\\|to` (конвертер `fast/lines.py`) |
| Оптимизатор | AdamW, lr 2e-5, weight decay 0.01, обрезка градиента 1.0, seed 42 |
| Расписание | 3 эпохи по 253 шага, разогрев 5% (38 шагов), косинус до 0 |
| Шаг | 16 звонков, микро-пачки до 6 000 токенов, fp16 autocast + GradScaler, веса fp32 |
| Выбор версии | max(temporal + state) на dev после каждой эпохи → `model_best` → итог на val |

На V100 32 ГБ это заняло 1 ч 28 мин обучения. Итог на val: P 0.6342 · R 0.6033 · T 0.5201 · S 0.5907 · G 0.8194.

**Что нужно:** GPU (Colab / Kaggle / свой) и файл `frontier_bundle.zip` (18 МБ, собирается
`python scripts/build_frontier_bundle.py`). Запускайте ячейки по порядку.
""")

md("## 1. GPU")
code("""
import subprocess, torch
print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
assert torch.cuda.is_available(), "Нужна GPU: Runtime -> Change runtime type -> GPU"
GPU_NAME = torch.cuda.get_device_name(0)
GPU_GB = torch.cuda.get_device_properties(0).total_memory / 2**30
print(f"{GPU_NAME}: {GPU_GB:.1f} GB, torch {torch.__version__}")
""")

md("""
## 2. Библиотеки

Те же версии, что у frontier (transformers 4.51.3, peft 0.15.2, accelerate 1.6.0). torch оставляем
платформенный: у frontier был 2.7.1, другая версия даёт то же обучение с точностью до шума.
""")
code("""
!pip install -q "transformers==4.51.3" "peft==0.15.2" "accelerate==1.6.0" "safetensors>=0.5.3" "tqdm>=4.66"
import importlib.metadata as md
print({d: md.version(d) for d in ("torch", "transformers", "peft", "accelerate")})
""")

md("""
## 3. Пакет с кодом и данными

Положите `frontier_bundle.zip` в одно из мест: рядом с ноутбуком, в `/content` (Colab, перетащить в «Файлы»),
в Kaggle Dataset (`/kaggle/input/...`) или в корень Google Drive. Ячейка найдёт его сама и проверит
контрольные суммы всех файлов.
""")
code("""
import glob, hashlib, os, zipfile
from pathlib import Path

CANDIDATES = ["frontier_bundle.zip", "/content/frontier_bundle.zip", "/content/drive/MyDrive/frontier_bundle.zip",
              *glob.glob("/kaggle/input/**/frontier_bundle.zip", recursive=True)]
if not any(Path(c).exists() for c in CANDIDATES) and Path("/content").exists():
    try:  # Colab: if the zip is not uploaded, look in Google Drive
        from google.colab import drive
        drive.mount("/content/drive")
    except Exception as e:
        print("Drive не подключён:", e)
BUNDLE = next((c for c in CANDIDATES if Path(c).exists()), None)
assert BUNDLE, "Не нашёл frontier_bundle.zip: загрузите его в /content или в Kaggle Dataset"

WORK = Path("/kaggle/working/frontier" if Path("/kaggle/working").exists() else "frontier_work").resolve()
WORK.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(BUNDLE) as z:
    z.extractall(WORK)
bad = []
for line in (WORK / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
    digest, rel = line.split("  ", 1)
    if hashlib.sha256((WORK / rel).read_bytes()).hexdigest() != digest:
        bad.append(rel)
assert not bad, f"Файлы повреждены: {bad}"
os.chdir(WORK)
print(f"Пакет {BUNDLE} распакован в {WORK}, все контрольные суммы совпали")
""")

md("""
## 4. Проверка данных

Тот же загрузчик, что и в обучении: размеры файлов, отсутствие утечек между train/dev/val по аккаунтам,
и «оракул» — эталон, собранный обратно сборщиком, должен дать P = R = 1.0 на официальном скрипте.
""")
code("""
import sys
sys.path.insert(0, str(WORK))
from fast.data_official import load_official
data, manifest = load_official(WORK, "v4")
print({k: len(v) for k, v in data.items()})
print("oracle:", manifest["oracle"]["official"])
""")

md("""
## 5. Обучение

Параметры — ровно команда frontier из `fast/jobs_full_v4.json`:
`--data v4 --format lines --method full --lr 2e-5 --epochs 3 --microbatch-tokens 6000 --save-eval-checkpoints`
(остальное по умолчанию: batch 16, fp16, seed 42, оценка на dev раз в эпоху).

**Если у GPU меньше ~30 ГБ** (T4, P100, L4 — 16–24 ГБ), включается пересчёт активаций и микро-пачки
по 3 000 токенов. Состав каждого шага и формула loss те же, меняется только расход памяти и скорость.
Без этого скрипт сам переделывал бы шаги по одному звонку при нехватке памяти — результат тот же, но медленнее.

`--save-eval-checkpoints` (копия модели 2.3 ГБ после каждой эпохи) по умолчанию выключен: на Kaggle
всего 20 ГБ диска, а для итога нужны только `model_best` и `model_last`.

Время: V100 — ~1.5 ч обучения + ~15 мин генерации; T4 — ориентировочно в 3–4 раза дольше.
""")
code("""
OUTPUT = WORK / "artifacts" / "FT_converter_V4_3ep"
SAVE_EVAL_CHECKPOINTS = False

args = ["--data", "v4", "--format", "lines", "--method", "full", "--lr", "2e-5", "--epochs", "3",
        "--seed", "42", "--gpu", "0", "--output", str(OUTPUT)]
if GPU_GB >= 30:
    args += ["--microbatch-tokens", "6000"]                    # exactly as on the V100 32 GB
else:
    args += ["--microbatch-tokens", "3000", "--checkpointing"]  # same steps, less memory
if SAVE_EVAL_CHECKPOINTS:
    args += ["--save-eval-checkpoints"]
if OUTPUT.exists() and any(OUTPUT.iterdir()):
    raise SystemExit(f"{OUTPUT} уже не пустая: удалите её или поменяйте OUTPUT")
print("python -m fast.train " + " ".join(args))
""")
code("""
import subprocess, sys
env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
log_path = WORK / "train.log"
with open(log_path, "w", encoding="utf-8") as log:
    proc = subprocess.Popen([sys.executable, "-m", "fast.train", *args], cwd=WORK, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
    for line in proc.stdout:
        log.write(line)
        # tqdm redraws its bar with \\r; print only finished lines and every 10th step
        if not line.startswith("training:") and not line.startswith("tokenize"):
            print(line, end="")
    proc.wait()
print("exit code", proc.returncode, "| полный лог:", log_path)
assert proc.returncode == 0, "Обучение упало, смотрите хвост лога выше"
""")

md("## 6. Итог на val против GLM-5.3 и серверного frontier")
code("""
import json
val = json.loads((OUTPUT / "val_metrics.json").read_text(encoding="utf-8"))
server = json.loads((WORK / "runs/release/FT_converter_V4_3ep/val_metrics.json").read_text(encoding="utf-8"))
GLM = {"fact_precision": .3348, "fact_recall": .3805, "temporal_recall": .4706, "state_accuracy": .5345,
       "grounding_turn": .7835}
names = {"fact_precision": "Precision", "fact_recall": "Recall", "temporal_recall": "Temporal",
         "state_accuracy": "State", "grounding_turn": "Grounding"}
print(f"{'метрика':<10} {'этот прогон':>12} {'сервер':>8} {'GLM-5.3':>8} {'к GLM':>8}")
for k, n in names.items():
    ours, srv, glm = val["official"][k], server["official"][k], GLM[k]
    print(f"{n:<10} {ours:>12.4f} {srv:>8.4f} {glm:>8.4f} {100 * (ours - glm) / glm:>+7.1f}%")
print("F1", round(val["additional"]["fact_f1"], 4), "| порог задачи: T >= 0.4506, S >= 0.5145")
print("генерация:", val["generation"])
print("выбранная эпоха:", json.loads((OUTPUT / "checkpoint_selection.json").read_text(encoding="utf-8"))["step"])
""")

md("""
## 7. Сохранить модель

`model_best` в fp16 (1.2 ГБ, генерация и так идёт в fp16, ответы те же) вместе с токенизатором, плюс все
метрики, ответы и логи — в один zip. На Colab он копируется в Google Drive, на Kaggle лежит в Output.
""")
code("""
import shutil, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
EXPORT = WORK / "export" / "FT_converter_V4_3ep_fp16"
model = AutoModelForCausalLM.from_pretrained(OUTPUT / "model_best", torch_dtype=torch.float16)
model.save_pretrained(EXPORT, safe_serialization=True)
AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", revision="c1899de289a04d12100db370d81485cdf75e47ca").save_pretrained(EXPORT)
for name in ("val_metrics.json", "val_predictions.jsonl", "val_raw_predictions.jsonl", "training_log.jsonl",
             "run_config.json", "data_manifest.json", "checkpoint_selection.json", "training_resources.json",
             "parameters.json", "encoded_example.txt"):
    if (OUTPUT / name).exists():
        shutil.copy2(OUTPUT / name, EXPORT.parent / name)
for d in OUTPUT.glob("dev_step_*"):
    shutil.copytree(d, EXPORT.parent / d.name, ignore=shutil.ignore_patterns("model"), dirs_exist_ok=True)
shutil.copy2(WORK / "train.log", EXPORT.parent / "train.log")
archive = shutil.make_archive(str(WORK / "FT_converter_V4_3ep_retrain"), "zip", EXPORT.parent)
print(archive, round(Path(archive).stat().st_size / 2**30, 2), "GB")
if Path("/content/drive/MyDrive").exists():
    shutil.copy2(archive, "/content/drive/MyDrive/")
    print("скопировано в Google Drive")
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}, "accelerator": "GPU"},
      "nbformat": 4, "nbformat_minor": 5}
OUT.parent.mkdir(exist_ok=True)
OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{OUT}: {len(cells)} cells")
