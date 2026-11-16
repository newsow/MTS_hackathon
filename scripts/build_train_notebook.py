"""Write notebooks/train_frontier.ipynb: fully retrain FT_converter_V4_3ep straight from this git repository.

    python scripts/build_train_notebook.py

Unlike frontier_pipeline.ipynb it needs no zip: code and data come from branch lines-v4-n01-n06
(the notebook clones it, or uses the checkout it is opened from). Checksums are pinned in the notebook.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks/train_frontier.ipynb"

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

**Что нужно:** только GPU (Colab / Kaggle / Selectel / свой сервер) и доступ к репозиторию.
Код и данные берутся из ветки `lines-v4-n01-n06` этого репозитория, базовая модель — с Hugging Face.
Запустите все ячейки (Run all): ноутбук сам склонирует репозиторий, проверит файлы, обучит и сохранит модель.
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
major, _ = torch.cuda.get_device_capability(0)
if major >= 12 and "sm_120" not in torch.cuda.get_arch_list():  # RTX 50xx needs a CUDA 12.8 build of torch
    !pip install -q "torch==2.7.1" --index-url https://download.pytorch.org/whl/cu128
    print("torch для RTX 50xx установлен: перезапустите среду (Runtime -> Restart) и запустите ноутбук снова")
!pip install -q "transformers==4.51.3" "peft==0.15.2" "accelerate==1.6.0" "safetensors>=0.5.3" "tqdm>=4.66"
import importlib.metadata as md
print({d: md.version(d) for d in ("torch", "transformers", "peft", "accelerate")})
""")

md("""
## 3. Код и данные из репозитория

Если ноутбук открыт из склонированного репозитория — берёт файлы оттуда. Иначе клонирует ветку `lines-v4-n01-n06`
с GitHub. Репозиторий приватный: ячейка спросит GitHub-токен с правом чтения (Settings → Developer settings →
Personal access tokens). Токен вводится скрыто и нигде не сохраняется. Затем сверяются SHA-256 всех файлов
данных с теми, на которых обучалась frontier-модель.
""")
code("""
import getpass, hashlib, os, subprocess
from pathlib import Path

REPO, BRANCH = "github.com/DaniilJechev/MTS_hachathon.git", "lines-v4-n01-n06"
PINNED = {  # SHA-256 recorded by the frontier run (runs/release/FT_converter_V4_3ep/data_manifest.json)
    "data_v4/train_fit.jsonl": "b079e148b1e2c41076498bebec134c2829f266aa9ae7c234610d25ce527b70bd",
    "data_v3/train_fit.jsonl": "d85498a9304d3c3b4d8014bfdb8020bdcf3c920d27203956add1713a4c9f8ad3",
    "data_v3/train_dev.jsonl": "82fdd00e2ef133e01eac81c6347d2d392188eae9616160695c21d2611611c2e7",
    "data_v3/val.jsonl": "8d02bf8913632982dcbf069a759658bdb783fd85383281eb5b9c037c3bcdd2d2",
    "docs/data/official_v2_1/train.jsonl": "0878bfd983e14c75b51f32f04d961c5b82b10fa243845a25fe1c811cb4882466",
    "docs/data/official_v2_1/val.jsonl": "e12610354aa69dff83e1d7c1e8c94736c97d5761d20af58790435f4be1941808",
    "docs/data/case_metrics.py": "274d7b24cfca8d3b3c6a0b3e3462f4eec2fdbfb251856e38933543036b10f455",
}

def repo_root(start):
    for p in [start, *start.parents]:
        if (p / "fast/train.py").exists() and (p / "data_v4/train_fit.jsonl").exists():
            return p
    return None

WORK = repo_root(Path.cwd().resolve())
if WORK is None:
    base = Path("/kaggle/working" if Path("/kaggle/working").exists() else ".").resolve()
    WORK = base / "MTS_hachathon"
    if not (WORK / "fast/train.py").exists():
        token = getpass.getpass("GitHub token (read access, input hidden): ").strip()
        url = f"https://x-access-token:{token}@{REPO}" if token else f"https://{REPO}"
        r = subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, url, str(WORK)],
                           capture_output=True, text=True)
        print((r.stdout + r.stderr).replace(token, "***") if token else r.stdout + r.stderr)
        assert r.returncode == 0, "git clone failed: check the token and access to the repository"
        subprocess.run(["git", "-C", str(WORK), "remote", "set-url", "origin", f"https://{REPO}"])  # drop the token
        del token, url
bad = [rel for rel, want in PINNED.items() if hashlib.sha256((WORK / rel).read_bytes()).hexdigest() != want]
assert not bad, f"These files differ from the frontier run: {bad}"
os.chdir(WORK)
commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
print(f"repository: {WORK} (commit {commit[:10]}), data checksums match the frontier run")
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
OUTPUT = WORK / "runs" / "notebook_train" / "FT_converter_V4_3ep"  # runs/ is git-ignored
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
log_path = WORK / "runs" / "notebook_train" / "train.log"
log_path.parent.mkdir(parents=True, exist_ok=True)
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
server = {"official": {"fact_precision": .6342, "fact_recall": .6033, "temporal_recall": .5201,
                       "state_accuracy": .5907, "grounding_turn": .8194}}  # frontier on V100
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
EXPORT = WORK / "runs" / "notebook_train" / "export" / "FT_converter_V4_3ep_fp16"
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
shutil.copy2(log_path, EXPORT.parent / "train.log")
archive = shutil.make_archive(str(WORK / "runs" / "notebook_train" / "FT_converter_V4_3ep_retrain"), "zip", EXPORT.parent)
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
