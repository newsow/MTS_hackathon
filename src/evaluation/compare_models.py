#!/usr/bin/env python3
"""Compare two raw compact-completion files on the pinned original Val.

Conversion, matching and error analysis remain in analyze_errors.py/assemble.py.
No training, repair of model answers, or changes to existing inputs are performed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation import analyze_errors as analyzer

DATA = analyzer.DATA


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def normalized_sha256(path):
    """Allow Git CRLF/LF checkout differences; preserve all other bytes."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def reference_inputs():
    """Pin the contract without requiring local SFT datasets or audit reports."""
    manifest_path = Path(__file__).with_name("reference_checksums.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest["sha256_after_crlf_to_lf"]
    for name, digest in expected.items():
        if normalized_sha256(ROOT / name) != digest:
            raise ValueError(f"Reference SHA256 mismatch: {name}; restore the delivered version")
    # Record actual byte hashes as well, so changes during a run are still caught.
    return {str(path): analyzer.sha256(path) for path in [*(ROOT / name for name in expected), manifest_path]}


def unsafe_completion_reason(text):
    """Guard JSON values the frozen analyzer cannot serialize safely.

Ordinary syntax errors are deliberately left to its existing rejection path.
No valid fact/date parsing or correction is duplicated here.
"""
    try:
        parsed = json.loads(text)
    except RecursionError:
        return "compact_json_nesting_exceeds_parser_limit"
    except (ValueError, TypeError):
        return None
    stack = [parsed]
    while stack:
        value = stack.pop()
        if isinstance(value, float) and not math.isfinite(value):
            return "nonfinite_number_in_compact_json"
        if isinstance(value, str):
            try:
                value.encode("utf-8")
            except UnicodeEncodeError:
                return "unpaired_unicode_surrogate_in_compact_json"
        elif isinstance(value, dict):
            stack.extend(value.keys())
            stack.extend(value.values())
        elif isinstance(value, list):
            stack.extend(value)
    return None


def preflight(path, gold_ids, allow_missing=False):
    """Transport/schema errors fail; malformed model completions stay scoreable."""
    raw = analyzer.load_calls(path)
    unknown, missing = sorted(set(raw) - set(gold_ids)), sorted(set(gold_ids) - set(raw))
    if unknown:
        raise ValueError(f"{path}: unknown call_id(s): {unknown[:5]}")
    if missing and not allow_missing:
        raise ValueError(f"{path}: missing {len(missing)} Val calls; use --allow-missing-calls only for an explicitly incomplete run")
    rows, quarantined = [], []
    for cid in gold_ids:
        if cid not in raw:
            continue
        row = raw[cid]
        if "facts" in row:
            raise ValueError(f"{path}: {cid}: expected compact prediction string, not full-schema facts")
        if "prediction" in row and "target" in row and row["prediction"] != row["target"]:
            raise ValueError(f"{path}: {cid}: conflicting prediction and target fields")
        completion = row.get("prediction", row.get("target"))
        if not isinstance(completion, str):
            raise ValueError(f"{path}: {cid}: prediction (or target alias) must be a string")
        # Escaped lone surrogates can exist even in malformed completion text.
        try:
            completion.encode("utf-8")
            reason = unsafe_completion_reason(completion)
        except UnicodeEncodeError:
            reason = "unpaired_unicode_surrogate_in_completion_text"
        if reason:
            quarantined.append({"call_id": cid, "reason": reason, "raw_response": completion,
                                "policy": "reject_entire_completion_as_empty_facts"})
        rows.append({"call_id": cid, "prediction": "" if reason else completion})
    return rows, {"provided_calls": len(raw), "missing_call_ids": missing,
                  "quarantined_completions": quarantined, "target_alias_calls": sum("prediction" not in r for r in raw.values())}


def ensure_new_output(path):
    path = Path(path).resolve()
    for name in ("data", "docs", "src", "tests", ".git", ".codex", ".agents"):
        if path.is_relative_to(ROOT / name):
            raise ValueError(f"Output must be outside protected tree: {name}")
    if path == ROOT or (path.exists() and (not path.is_dir() or any(path.iterdir()))):
        raise ValueError(f"Output must be a new or empty directory: {path}")
    return path


def delta(a, b):
    return round(b - a, 10) if a is not None and b is not None else None


def metric_rows(v1, v2, baseline):
    if set(v1) != set(v2) or set(v1) != set(baseline):
        raise ValueError("Official metric names differ between runs")
    return [{"metric": key, "baseline": baseline[key], "model_v1": v1[key], "model_v2": v2[key],
             "v2_minus_v1": delta(v1[key], v2[key])} for key in v1]


def official_cli(scored_path, output_dir):
    result = subprocess.run([sys.executable, str(DATA / "case_metrics.py"), str(DATA / "val.jsonl"),
                             str(scored_path), "--json", str(output_dir / "official_metrics_cli.json")],
                            cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
    (output_dir / "official_cli.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    return json.loads((output_dir / "official_metrics_cli.json").read_text(encoding="utf-8"))


def format_number(value):
    return "—" if value is None else str(value)


def compare(pred_v1, pred_v2, output_dir, allow_missing=False):
    paths = [Path(pred_v1).resolve(), Path(pred_v2).resolve()]
    output_dir = ensure_new_output(output_dir)
    hashes = reference_inputs()
    hashes.update({str(p): analyzer.sha256(p) for p in paths})
    gold = analyzer.load_calls(DATA / "val.jsonl")
    # Validate both inputs before creating any output or scoring either model.
    prepared = [preflight(path, gold, allow_missing) for path in paths]
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries, coverage = {}, []
    for name, path, (rows, transport) in zip(("model_v1", "model_v2"), paths, prepared):
        model_dir = output_dir / name
        model_dir.mkdir()
        scoring_input = model_dir / "scoring_input.jsonl"
        analyzer.write_jsonl(scoring_input, rows)
        # ensure_ascii also preserves otherwise unencodable raw completion text.
        write_json(model_dir / "input_diagnostics.json", {"input_path": str(path), **transport})
        summary = analyzer.run(scoring_input, model_dir / "analysis", mode="compact")
        cli_metrics = official_cli(model_dir / "analysis/predictions_scored.jsonl", model_dir)
        if cli_metrics != summary["metrics"]:
            raise RuntimeError(f"{name}: official CLI and analyzer metrics disagree")
        if summary["metrics"]["n_calls"] != len(gold):
            raise RuntimeError(f"{name}: evaluation did not cover all original Val calls")
        summaries[name] = summary
        scored = analyzer.load_calls(model_dir / "analysis/predictions_scored.jsonl")
        coverage.append({"model": name, "gold_calls": len(gold), "provided_calls": len(rows),
                         "missing_calls": len(transport["missing_call_ids"]),
                         "provided_calls_with_empty_facts": sum(not row["facts"] for row in scored.values()),
                         "quarantined_completions": len(transport["quarantined_completions"]),
                         "rejected_records_or_facts": summary["coverage"]["rejected_compact_records_or_facts"],
                         "official_cli_equals_analyzer": True})
    first, second = summaries["model_v1"], summaries["model_v2"]
    if first["baseline_recomputed"] != second["baseline_recomputed"]:
        raise RuntimeError("Baseline differs between model evaluations")
    table = metric_rows(first["metrics"], second["metrics"], first["baseline_recomputed"])
    attrs = []
    b = {r["attribute"]: r for r in second["by_attribute"]}
    for a in first["by_attribute"]:
        for field in ("gold", "pred", "tp", "fp", "fn", "precision", "recall", "f1"):
            attrs.append({"attribute": a["attribute"], "metric": field, "model_v1": a[field],
                          "model_v2": b[a["attribute"]][field], "v2_minus_v1": delta(a[field], b[a["attribute"]][field])})
    diagnostics = [{"metric": "dated_gold_recall", "model_v1": first["dated_gold_recall"],
                    "model_v2": second["dated_gold_recall"],
                    "v2_minus_v1": delta(first["dated_gold_recall"], second["dated_gold_recall"])}]
    for category in sorted(set(first["error_counts"]) | set(second["error_counts"])):
        a, b_count = first["error_counts"].get(category, 0), second["error_counts"].get(category, 0)
        diagnostics.append({"metric": "errors/" + category, "model_v1": a, "model_v2": b_count,
                            "v2_minus_v1": b_count - a})
    analyzer.write_csv(output_dir / "comparison.csv", table)
    analyzer.write_csv(output_dir / "by_attribute_comparison.csv", attrs)
    analyzer.write_csv(output_dir / "diagnostics_comparison.csv", diagnostics)
    analyzer.write_csv(output_dir / "coverage.csv", coverage)
    incomplete = any(r["missing_calls"] for r in coverage)
    result = {"status": "incomplete_predictions_scored_on_full_val" if incomplete else "complete",
              "gold_path": str(DATA / "val.jsonl"), "gold_sha256": hashes[str(DATA / "val.jsonl")],
              "official_metrics": table, "coverage": coverage, "by_attribute": attrs,
              "diagnostics_not_official_metrics": diagnostics,
              "allow_missing_calls": allow_missing, "training_config_equivalence_checked": False}
    write_json(output_dir / "comparison.json", result)
    lines = ["# Сравнение Model v1 / Model v2", "", f"Статус: `{result['status']}`.", "",
             f"Один оригинальный `docs/data/val.jsonl`: **{len(gold)} звонков**, SHA256 `{result['gold_sha256']}`.", "",
             "| Метрика официального оценщика | Baseline | Model v1 | Model v2 | v2 − v1 |",
             "|---|---:|---:|---:|---:|"]
    lines += ["| " + " | ".join(format_number(r[k]) for k in ("metric", "baseline", "model_v1", "model_v2", "v2_minus_v1")) + " |" for r in table]
    lines += ["", "Все официальные метрики сверены с отдельным запуском `case_metrics.py`. `—` / JSON null означает неопределённую метрику; это не ноль. Разность дана в исходных единицах, не в процентах.", "",
              "Пропуски не сокращают Val: отсутствующий звонок или невалидный ответ получает пустой список фактов. При частично валидном массиве сохраняются только факты, принятые неизменным assembler. Число отклонений и покрытие — в `coverage.csv`; причины — в `*/analysis/rejected_compact.jsonl` и `*/input_diagnostics.json`.", "",
              "Precision/Recall/F1 по атрибутам — `by_attribute_comparison.csv`. Дополнительные показатели и количества ошибок — `diagnostics_comparison.csv`. Для каждой модели в `analysis/` сохранены FP/FN с репликами, ошибки дат/состояний/источников и `review_top30.csv`.", "",
              "`temporal_recall` и `grounding_turn` условны по совпавшим фактам; сравнивайте также fact_recall, n_temporal и dated_gold_recall. Известные ограничения far и state_accuracy сохранены. Равенство условий обучения нельзя установить из одних предсказаний: используйте чек-лист команды."]
    (output_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for path, digest in hashes.items():
        if analyzer.sha256(path) != digest:
            raise RuntimeError(f"Input changed during comparison: {path}")
    # Written last: no successful manifest is produced for a partial/failed run.
    write_json(output_dir / "manifest.json", {
        "completed": True, "inputs_sha256": hashes, "wrapper_sha256": analyzer.sha256(__file__),
        "python_version": sys.version, "changes_to_inputs": 0, "same_original_val": True,
        "model_inputs": {"model_v1": str(paths[0]), "model_v2": str(paths[1])},
        "argv": ["--pred-v1", str(paths[0]), "--pred-v2", str(paths[1]), "--output-dir", str(output_dir)]
                + (["--allow-missing-calls"] if allow_missing else []),
        "artifacts_sha256": {p.relative_to(output_dir).as_posix(): analyzer.sha256(p)
                             for p in sorted(output_dir.rglob("*")) if p.is_file()}})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred-v1", type=Path, required=True)
    parser.add_argument("--pred-v2", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-missing-calls", action="store_true",
                        help="Score missing calls as empty facts on the FULL Val; mark comparison incomplete")
    args = parser.parse_args()
    try:
        result = compare(args.pred_v1, args.pred_v2, args.output_dir, args.allow_missing_calls)
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"Comparison failed: {exc}\n")
    print(json.dumps({"status": result["status"], "output_dir": str(args.output_dir),
                      "coverage": result["coverage"]}, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
