#!/usr/bin/env python3
"""Analyze schema predictions or compact model responses with official metrics.

python src/evaluation/analyze_errors.py --pred docs/data/baseline_pred.jsonl --output-dir outputs/evaluation/baseline
Compact JSONL: {"call_id":"...", "prediction":"[{...}]"}; target is also accepted.
Gold defaults to the original docs/data/val.jsonl. Input files are not modified.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import date
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs" / "data"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.common import fact_context
from src.rules.dates import date_to_label
from src.rules.assemble import assemble

ATTRIBUTES = ("service_state", "tariff", "ticket_status", "action", "agreement")
CSV_FIELDS = ["error_type", "priority", "call_id", "gold_fact_idx", "pred_fact_idx", "attribute",
              "object_name", "gold_value", "pred_value", "gold_polarity", "pred_polarity",
              "gold_turn_idx", "pred_turn_idx", "gold_source_text", "pred_source_text", "context",
              "field", "gold_date", "pred_date", "gold_label", "pred_label", "delta_days", "abs_delta_bucket",
              "reason", "gold_fact", "pred_fact", "review_status", "reviewer_notes"]


def dumps(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_calls(path):
    records = {}
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get("call_id"), str):
                    raise ValueError("Expected object with string call_id")
                if row["call_id"] in records:
                    raise ValueError(f"Duplicate call_id={row['call_id']}")
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
            records[row["call_id"]] = row
    return records


def official_module(path):
    spec = importlib.util.spec_from_file_location("error_analysis_official_metrics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_schema_predictions(records):
    """Reject shapes that can crash the evaluator; never silently drop schema facts."""
    for cid, row in records.items():
        if not isinstance(row.get("facts"), list):
            raise ValueError(f"{cid}: facts must be a list")
        for i, f in enumerate(row["facts"]):
            if not isinstance(f, dict) or not isinstance(f.get("object"), dict):
                raise ValueError(f"{cid}/fact[{i}]: fact and object must be dictionaries")
            for value in (f.get("attribute"), f.get("value"), f["object"].get("name", "")):
                if not isinstance(value, str):
                    raise ValueError(f"{cid}/fact[{i}]: attribute/value/object.name must be strings")
            if type(f.get("polarity", 1)) not in (int, float) or not math.isfinite(f.get("polarity", 1)):
                raise ValueError(f"{cid}/fact[{i}]: invalid polarity type")
            if any(f.get(k) is not None and not isinstance(f[k], str) for k in ("valid_from", "valid_to")):
                raise ValueError(f"{cid}/fact[{i}]: date must be a string or null")
            source = f.get("source")
            if source is not None and not isinstance(source, dict):
                raise ValueError(f"{cid}/fact[{i}]: source must be object or null")
            if (source or {}).get("turn_idx") is not None and type(source["turn_idx"]) is not int:
                raise ValueError(f"{cid}/fact[{i}]: source.turn_idx must be integer or null")
            span = (source or {}).get("span")
            if span is not None and (not isinstance(span, list) or len(span) != 2 or any(type(v) is not int for v in span)):
                raise ValueError(f"{cid}/fact[{i}]: span must be two integers or null")


def prepare_predictions(raw, gold, mode="auto"):
    predictions, labels, rejected = {}, {}, []
    for cid, row in raw.items():
        compact = mode == "compact" or (mode == "auto" and "facts" not in row)
        if not compact:
            predictions[cid] = row
            continue
        if cid not in gold:
            raise ValueError(f"Compact response for unknown call_id {cid}: no transcript/started_at available")
        text = row.get("prediction", row.get("target"))
        base = {k: v for k, v in gold[cid].items() if k != "facts"}
        try:
            items = json.loads(text)
            if not isinstance(items, list):
                raise ValueError("Compact output must be a JSON array")
        except (ValueError, TypeError) as exc:
            predictions[cid] = dict(base, facts=[])
            rejected.append({"call_id": cid, "error_type": "invalid_compact_json", "reason": str(exc), "raw_response": text})
            continue
        assembled = dict(base, facts=[])
        for raw_index, item in enumerate(items):
            result = assemble(base, dumps([item]))
            if result["facts"]:
                index = len(assembled["facts"])
                labels[cid, index] = {"from": item["from"], "to": item["to"], "raw_fact_idx": raw_index}
                assembled["facts"].append(result["facts"][0])
            else:
                rejected.append({"call_id": cid, "error_type": "invalid_compact_fact", "raw_fact_idx": raw_index, "raw_fact": item,
                                 "reason": "Frozen assemble() rejects this fact; it is absent from scored predictions."})
        predictions[cid] = assembled
    check_schema_predictions(predictions)
    return predictions, labels, rejected


def norm(text):
    return " ".join((text or "").lower().replace("ё", "е").split())


def day(value):
    return value[:10] if value else None  # Exactly the official comparison semantics.


def day_delta(gold, pred):
    try:
        return (date.fromisoformat(day(pred)) - date.fromisoformat(day(gold))).days
    except (ValueError, TypeError):
        return None


def bucket(delta):
    if delta is None:
        return "null_or_invalid"
    n = abs(delta)
    for limit, label in ((0, "0"), (1, "1"), (7, "2-7"), (30, "8-30"), (90, "31-90"), (180, "91-180")):
        if n <= limit:
            return label
    return "181+"


def family(label):
    if label is None:
        return "null"
    for prefix, result in (("wd-", "wd-"), ("wd+", "wd+"), ("d-", "d-N"), ("d+", "d+N")):
        if label.startswith(prefix):
            return result
    return label


def gold_label(call, fact, field):
    return date_to_label(call["started_at"], fact[field], fact_context(call, fact)) if fact.get(field) else None


def source_text(call, fact):
    idx = (fact.get("source") or {}).get("turn_idx") if fact else None
    return next((t["text"] for t in call.get("turns", []) if t["idx"] == idx), "")


def context(call, *facts):
    ids = {(f.get("source") or {}).get("turn_idx") for f in facts if f}
    positions = {j for j, t in enumerate(call.get("turns", [])) if t["idx"] in ids}
    chosen = {j for pos in positions for j in range(max(0, pos - 1), min(len(call["turns"]), pos + 2))}
    return "\n".join(f"[{call['turns'][j]['idx']}] {call['turns'][j]['speaker']}: {call['turns'][j]['text']}" for j in sorted(chosen))


def error_row(call, kind, gi=None, pi=None, g=None, p=None, priority=50, reason="", **extra):
    g, p = g or {}, p or {}
    row = dict.fromkeys(CSV_FIELDS, "")
    row.update(error_type=kind, priority=priority, call_id=call["call_id"],
               gold_fact_idx=gi if gi is not None else "", pred_fact_idx=pi if pi is not None else "",
               attribute=g.get("attribute", p.get("attribute", "")),
               object_name=g.get("object", p.get("object", {})).get("name", ""),
               gold_value=g.get("value", ""), pred_value=p.get("value", ""),
               gold_polarity=g.get("polarity"), pred_polarity=p.get("polarity"),
               gold_turn_idx=(g.get("source") or {}).get("turn_idx"), pred_turn_idx=(p.get("source") or {}).get("turn_idx"),
               gold_source_text=source_text(call, g), pred_source_text=source_text(call, p),
               context=context(call, g, p), reason=reason, gold_fact=g, pred_fact=p, review_status="pending")
    row.update(extra)
    return row


def matched_indexes(evaluator, gold, pred):
    gi = {id(f): i for i, f in enumerate(gold)}
    pi = {id(f): i for i, f in enumerate(pred)}
    return [(gi[id(g)], pi[id(p)], score) for g, p, score in evaluator.match_facts(gold, pred)]


def nearest(evaluator, fact, others):
    candidates = [(evaluator._value_sim(fact["value"], f.get("value", "")), i)
                  for i, f in enumerate(others) if f.get("attribute") == fact.get("attribute")]
    return max(candidates, key=lambda pair: (pair[0], -pair[1]), default=(0.0, None))


def state_errors(call, pf, evaluator):
    gf, reference = call["facts"], {}
    for i, f in enumerate(gf):
        if f["attribute"] in evaluator.SINGLE_VALUED and f["valid_to"] is None:
            key = f["object"]["id"], f["attribute"]
            if key not in reference or f["valid_from"] > reference[key][1]["valid_from"]:
                reference[key] = i, f
    states, errors = [], []
    for (oid, attr), (gi, g) in reference.items():
        candidates = [(i, f) for i, f in enumerate(pf) if f.get("attribute") == attr and f.get("valid_to") is None]
        pi, chosen = max(candidates, key=lambda pair: pair[1].get("valid_from") or "", default=(None, None))
        raw_candidates = [f for f in gf if f["attribute"] == attr and f["valid_to"] is None]
        self_chosen = max(raw_candidates, key=lambda f: f["valid_from"])
        self_ok = evaluator._value_sim(g["value"], self_chosen["value"]) >= evaluator.VALUE_SIM
        ok = chosen is not None and evaluator._value_sim(g["value"], chosen.get("value", "")) >= evaluator.VALUE_SIM
        same_object = [(i, f) for i, f in candidates if norm(f.get("object", {}).get("name")) == norm(g["object"]["name"])]
        object_choice = max(same_object, key=lambda pair: pair[1].get("valid_from") or "", default=(None, None))[1]
        object_ok = object_choice is not None and evaluator._value_sim(g["value"], object_choice["value"]) >= evaluator.VALUE_SIM
        reasons = []
        if not candidates:
            reasons.append("no_open_candidate")
        if chosen and norm(chosen["object"].get("name")) != norm(g["object"]["name"]):
            reasons.append("selected_name_differs_from_gold_object")
        if len({f["object"]["id"] for f in raw_candidates}) > 1:
            reasons.append("official_ignores_multiple_objects")
        if chosen and sum(f.get("valid_from") == chosen.get("valid_from") for _, f in candidates) > 1:
            reasons.append("equal_timestamp_first_candidate_wins")
        if chosen and chosen.get("polarity", 1) < 0:
            reasons.append("negative_candidate_is_not_filtered")
        own_open = [f for f in raw_candidates if f["object"]["id"] == oid]
        if len({norm(f["value"]) for f in own_open}) > 1:
            reasons.append("multiple_open_gold_values_same_object")
        if not self_ok:
            reasons.append("raw_gold_self_already_wrong")
        row = {"call_id": call["call_id"], "object_id": oid, "attribute": attr,
               "gold_fact_idx": gi, "pred_fact_idx": pi, "correct": ok, "gold_self_correct": self_ok,
               "object_name_filtered_correct": object_ok, "reasons": reasons,
               "gold_state": g, "selected_prediction": chosen, "self_selected": self_chosen,
               "object_name_filtered_prediction": object_choice}
        states.append(row)
        if not ok:
            errors.append(error_row(call, "state", gi, pi, g, chosen, 92 if self_ok else 70,
                                    "; ".join(reasons) or "latest value differs under official matching", state_diagnostic=row))
    return states, errors


def analyze(gold, predictions, evaluator, pred_labels=None):
    labels = pred_labels or {}
    errors, date_rows, matches, states = [], [], [], []
    totals = defaultdict(Counter)
    source_stats = Counter()
    for cid, call in gold.items():
        gf, pf = call["facts"], predictions.get(cid, {}).get("facts", [])
        matched = matched_indexes(evaluator, gf, pf)
        mg, mp = {i for i, _, _ in matched}, {i for _, i, _ in matched}
        for f in gf:
            totals[f["attribute"]]["gold"] += 1
        for f in pf:
            totals[f["attribute"]]["pred"] += 1
        for gi, pi, score in matched:
            g, p = gf[gi], pf[pi]
            totals[g["attribute"]]["tp"] += 1
            matches.append({"call_id": cid, "gold_fact_idx": gi, "pred_fact_idx": pi, "official_pair_score": score})
            for field, short in (("valid_from", "from"), ("valid_to", "to")):
                label = gold_label(call, g, field)
                delta = day_delta(g.get(field), p.get(field))
                equal = day(g.get(field)) == day(p.get(field))
                date_row = {"call_id": cid, "gold_fact_idx": gi, "pred_fact_idx": pi, "attribute": g["attribute"],
                            "field": field, "gold_date": g.get(field), "pred_date": p.get(field),
                            "gold_label": label, "gold_label_family": family(label),
                            "pred_label": labels.get((cid, pi), {}).get(short),
                            "correct": equal, "delta_days": delta, "abs_delta_bucket": bucket(delta)}
                date_rows.append(date_row)
                if not equal:
                    priority = 55 if label == "far" else 88
                    errors.append(error_row(call, "date", gi, pi, g, p, priority,
                                            "Day differs on an officially matched fact; labels are grouped by the Gold target policy.",
                                            **{k: v for k, v in date_row.items() if k not in {"call_id", "gold_fact_idx", "pred_fact_idx", "attribute", "correct"}}))
            gs, ps = g.get("source") or {}, p.get("source") or {}
            source_stats["matched"] += 1
            valid_turn = type(ps.get("turn_idx")) is int and any(t["idx"] == ps["turn_idx"] for t in call["turns"])
            source_stats["invalid_pred_turn"] += not valid_turn
            if ps.get("turn_idx") != gs.get("turn_idx"):
                source_stats["turn_mismatch"] += 1
                errors.append(error_row(call, "source", gi, pi, g, p, 95 if not valid_turn else 90,
                                        "source.turn_idx differs from Gold" + ("; predicted turn does not exist" if not valid_turn else "")))
            elif gs.get("span") and ps.get("span"):
                source_stats["comparable_spans"] += 1
                if min(gs["span"][1], ps["span"][1]) <= max(gs["span"][0], ps["span"][0]):
                    source_stats["nonoverlapping_spans"] += 1
                    errors.append(error_row(call, "source_span", gi, pi, g, p, 75, "Source turn agrees but spans do not overlap"))
            if p.get("speaker") is not None and p["speaker"] != g.get("speaker"):
                source_stats["speaker_mismatch"] += 1
                errors.append(error_row(call, "speaker", gi, pi, g, p, 80, "Speaker differs; speaker is not part of official fact matching"))
        for gi, g in enumerate(gf):
            if gi not in mg:
                similarity, pi = nearest(evaluator, g, pf)
                p = pf[pi] if pi is not None else None
                errors.append(error_row(call, "false_negative", gi, pi, g, p, 85,
                                        f"Unmatched Gold fact. Nearest same-attribute prediction similarity={similarity:.3f}; this is a diagnostic hint, not a TP.",
                                        nearest_value_similarity=similarity))
        for pi, p in enumerate(pf):
            if pi not in mp:
                similarity, gi = nearest(evaluator, p, gf)
                g = gf[gi] if gi is not None else None
                errors.append(error_row(call, "false_positive", gi, pi, g, p, 86,
                                        f"Unmatched prediction under the official scorer. Nearest Gold similarity={similarity:.3f}; may be paraphrase, missing Gold or hallucination, requires review.",
                                        nearest_value_similarity=similarity))
        state_rows, state_issues = state_errors(call, pf, evaluator)
        states.extend(state_rows)
        errors.extend(state_issues)
    by_attribute = []
    for attr in sorted(set(ATTRIBUTES) | set(totals)):
        c = totals[attr]
        tp, ng, np = c["tp"], c["gold"], c["pred"]
        precision, recall = tp / np if np else 0.0, tp / ng if ng else 0.0
        by_attribute.append({"attribute": attr, "gold": ng, "pred": np, "tp": tp, "fp": np - tp, "fn": ng - tp,
                             "precision": precision, "recall": recall,
                             "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0})
    metrics = evaluator.evaluate(gold, predictions)
    assert sum(r["tp"] for r in by_attribute) == metrics["n_temporal"]
    assert sum(r["gold"] for r in by_attribute) == metrics["n_gold_facts"]
    assert sum(r["pred"] for r in by_attribute) == metrics["n_pred_facts"]
    if states:
        assert sum(r["correct"] for r in states) == round(metrics["state_accuracy"] * len(states))
    return {"metrics": metrics, "by_attribute": by_attribute, "errors": errors,
            "date_rows": date_rows, "states": states, "matches": matches, "source": dict(source_stats)}


def date_groups(rows):
    grouped = defaultdict(lambda: [0, 0])
    for row in rows:
        for dimension, key in (("label", row["gold_label_family"]), ("attribute", row["attribute"]),
                               ("label_attribute", row["gold_label_family"] + "/" + row["attribute"]),
                               ("absolute_delta", row["abs_delta_bucket"])):
            counter = grouped[row["field"], dimension, key]
            counter[0] += 1
            counter[1] += not row["correct"]
    return [{"field": field, "dimension": dim, "group": key, "total": n, "errors": errors,
             "accuracy": (n - errors) / n} for (field, dim, key), (n, errors) in sorted(grouped.items())]


def top_errors(errors, limit=30):
    """Five core categories, unique facts/at most two entries per call, then fill."""
    ordered = sorted(errors, key=lambda r: (-r["priority"], r["call_id"], str(r["gold_fact_idx"]), str(r["pred_fact_idx"]), r["error_type"]))
    selected, seen, calls = [], set(), Counter()
    def add(row):
        key = row["call_id"], row["gold_fact_idx"], row["pred_fact_idx"]
        if key in seen or calls[row["call_id"]] >= 2 or len(selected) >= limit:
            return False
        selected.append(row)
        seen.add(key)
        calls[row["call_id"]] += 1
        return True
    for category in ("false_positive", "false_negative", "date", "state", "source"):
        count = 0
        for row in ordered:
            if row["error_type"] == category and add(row):
                count += 1
                if count >= 4:
                    break
    for row in ordered:
        add(row)
    return sorted(selected, key=lambda r: (-r["priority"], r["call_id"], r["error_type"]))


def write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(dumps(row) + "\n")


def write_csv(path, rows, fields=None):
    fields = fields or (list(rows[0]) if rows else [])
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()})


def markdown_report(summary):
    metrics = summary["metrics"]
    lines = ["# Анализ предсказаний", "", "Официальный оценщик импортирован без изменений. FP/FN означают результат его сопоставления, "
             "а не доказанную смысловую ошибку. Все индексы фактов — с нуля.", "",
             "| Метрика | Текущая модель | Baseline на этих файлах | Разность | Опубликованный baseline |", "|---|---:|---:|---:|---:|"]
    for key in ("fact_precision", "fact_recall", "temporal_recall", "state_accuracy", "grounding_turn", "grounding_span"):
        lines.append(f"| {key} | {metrics.get(key)} | {summary['baseline_recomputed'].get(key)} | {summary['delta_vs_baseline'].get(key)} | {summary['baseline_published'].get(key)} |")
    lines += ["", "Temporal и grounding считаются только по сопоставленным фактам. "
              "В знаменатель precision официальный оценщик не включает предсказания для неизвестных call_id; покрытие приведено ниже. "
              "Общая полнота дат дополнительно показана как число matched-фактов с обеими верными границами / все Gold-факты.", "",
              "Покрытие: `" + dumps(summary["coverage"]) + "`.", "",
              f"Доля всех Gold-фактов, извлечённых с обеими правильными датами: {summary['dated_gold_recall']:.4f}.", "",
              "## Атрибуты", "", "| Атрибут | TP | FP | FN | Precision | Recall | F1 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for row in summary["by_attribute"]:
        lines.append(f"| {row['attribute']} | {row['tp']} | {row['fp']} | {row['fn']} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} |")
    lines += ["", "## Ошибки дат", "",
              "Группы меток восстановлены из Gold по замороженной политике подготовки. Для schema-предсказаний "
              "исходная метка модели неизвестна (pred_label=null); для compact сохраняется фактически выданная метка. "
              "delta_days = pred − Gold: плюс означает дату позже Gold. null/null совпадает по официальной метрике, "
              "но не имеет числового отклонения. FN не включаются в таблицы ошибок дат среди matched.", "",
              "| Граница | Метка Gold | Всего | Ошибок | Точность |", "|---|---|---:|---:|---:|"]
    for row in summary["date_groups"]:
        if row["dimension"] == "label":
            lines.append(f"| {row['field']} | {row['group']} | {row['total']} | {row['errors']} | {row['accuracy']:.4f} |")
    lines += ["", "Полные разрезы по атрибутам, меткам и величине отклонения — date_groups.csv; "
              "все сопоставленные границы — date_pairs.jsonl, только ошибки — date_errors.jsonl.", "",
              "## Состояния и источники", "", "Причины ошибок state (могут пересекаться): `" + dumps(summary["state_reasons"]) + "`.", "",
              "Дополнительная диагностика state с фильтром по точному нормализованному object.name: `" +
              dumps(summary["object_name_state_diagnostic"]) + "`. Это не официальная метрика: синонимы и одноимённые разные объекты "
              "могут делать этот фильтр неверным; он нужен для проверки влияния выбора объекта.", "",
              "Источники среди matched: `" + dumps(summary["source"]) + "`.", "",
              "state_pairs.jsonl сохраняет и Gold-state, и фактически выбранный оценщиком факт, и результат Gold против себя. "
              "false_positives.jsonl/false_negatives.jsonl содержат оригинальные реплики и соседний контекст. "
              "Ближайшие пары FP/FN — только подсказка для ручного разбора: они не превращаются в TP.", "",
              "## Ручная проверка", "", "review_top30.csv: до 30 разных пар фактов, максимум 2 строки на звонок. "
              "Сначала обеспечивается представительство FP/FN/дат/state/source (до 4 каждой), затем выбор дополняется по priority. "
              "Приоритет выше у неверных ссылок и новых ошибок state; известные потери far ниже. "
              "Все строки pending; ничего автоматически не исправляется. CSV имеет UTF-8 BOM для Excel.", "",
              "Ограничения: ошибки самого Gold и дефекты official name/state matching сохраняются. "
              "Непарсящийся JSONL, повторный call_id или небезопасная форма schema-факта останавливают анализ с номером строки/факта. "
              "Невалидные compact-ответы проходят через замороженный assemble и журналируются в rejected_compact.jsonl; "
              "недостающие факты учитываются как FN. Пропущенные звонки считаются пустыми предсказаниями."]
    return "\n".join(lines) + "\n"


def run(pred_path, output_dir, gold_path=None, evaluator_path=None, baseline_path=None, published_path=None, mode="auto"):
    gold_path = Path(gold_path or DATA / "val.jsonl").resolve()
    evaluator_path = Path(evaluator_path or DATA / "case_metrics.py").resolve()
    baseline_path = Path(baseline_path or DATA / "baseline_pred.jsonl").resolve()
    published_path = Path(published_path or DATA / "baseline_metrics.json").resolve()
    pred_path, output_dir = Path(pred_path).resolve(), Path(output_dir).resolve()
    # Avoid collisions even if a caller puts inputs inside the chosen output directory.
    output_names = {"metrics.json", "report.md", "predictions_scored.jsonl", "by_attribute.csv", "all_errors.jsonl",
                    "false_positives.jsonl", "false_negatives.jsonl", "date_errors.jsonl", "state_errors.jsonl",
                    "source_errors.jsonl", "date_pairs.jsonl", "date_groups.csv", "state_pairs.jsonl",
                    "matched_pairs.jsonl", "review_top30.csv", "rejected_compact.jsonl", "provenance.json"}
    input_paths = [pred_path, gold_path, evaluator_path, baseline_path, published_path]
    if any(output_dir / name in input_paths for name in output_names):
        raise ValueError("Output filename would overwrite an input")
    review = output_dir / "review_top30.csv"
    if review.exists():
        with review.open(encoding="utf-8-sig", newline="") as stream:
            if any(r.get("review_status") not in ("", "pending") or r.get("reviewer_notes") for r in csv.DictReader(stream)):
                raise ValueError("Review CSV contains manual decisions; choose a new output directory")
    before = {str(p): sha256(p) for p in input_paths}
    gold, raw = load_calls(gold_path), load_calls(pred_path)
    predictions, labels, rejected = prepare_predictions(raw, gold, mode)
    evaluator = official_module(evaluator_path)
    baseline = load_calls(baseline_path)
    check_schema_predictions(baseline)
    result = analyze(gold, predictions, evaluator, labels)
    actual_baseline = evaluator.evaluate(gold, baseline)
    grouped = date_groups(result["date_rows"])
    joint = defaultdict(list)
    for row in result["date_rows"]:
        joint[row["call_id"], row["gold_fact_idx"], row["pred_fact_idx"]].append(row["correct"])
    dated_correct = sum(all(values) for values in joint.values())
    summary = {"metrics": result["metrics"], "baseline_recomputed": actual_baseline,
               "baseline_published": json.loads(published_path.read_text(encoding="utf-8")),
               "delta_vs_baseline": {k: round(v - actual_baseline[k], 6) if isinstance(v, (int, float)) and isinstance(actual_baseline.get(k), (int, float)) else None for k, v in result["metrics"].items()},
               "coverage": {"gold_calls": len(gold), "prediction_calls": len(predictions),
                            "missing_call_ids": sorted(set(gold) - set(predictions)), "extra_call_ids": sorted(set(predictions) - set(gold)),
                            "extra_facts_ignored_by_official": sum(len(predictions[c]["facts"]) for c in set(predictions) - set(gold)),
                            "rejected_compact_records_or_facts": len(rejected)},
               "by_attribute": result["by_attribute"], "date_groups": grouped,
               "dated_gold_recall": dated_correct / result["metrics"]["n_gold_facts"] if result["metrics"]["n_gold_facts"] else 0,
               "error_counts": dict(sorted(Counter(r["error_type"] for r in result["errors"]).items())),
               "source": result["source"],
               "state_reasons": dict(Counter(reason for s in result["states"] if not s["correct"] for reason in s["reasons"])),
               "object_name_state_diagnostic": {"correct": sum(s["object_name_filtered_correct"] for s in result["states"]), "total": len(result["states"])}}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_dir / "report.md").write_text(markdown_report(summary), encoding="utf-8")
    write_jsonl(output_dir / "predictions_scored.jsonl", predictions.values())
    write_jsonl(output_dir / "all_errors.jsonl", result["errors"])
    for name, types in {"false_positives": {"false_positive"}, "false_negatives": {"false_negative"},
                        "date_errors": {"date"}, "state_errors": {"state"}, "source_errors": {"source", "source_span", "speaker"}}.items():
        write_jsonl(output_dir / (name + ".jsonl"), [r for r in result["errors"] if r["error_type"] in types])
    write_jsonl(output_dir / "date_pairs.jsonl", result["date_rows"])
    write_jsonl(output_dir / "state_pairs.jsonl", result["states"])
    write_jsonl(output_dir / "matched_pairs.jsonl", result["matches"])
    write_jsonl(output_dir / "rejected_compact.jsonl", rejected)
    write_csv(output_dir / "by_attribute.csv", result["by_attribute"])
    write_csv(output_dir / "date_groups.csv", grouped)
    write_csv(output_dir / "review_top30.csv", top_errors(result["errors"]), CSV_FIELDS)
    for path, checksum in before.items():
        if sha256(path) != checksum:
            raise RuntimeError(f"Input changed while analyzing: {path}")
    (output_dir / "provenance.json").write_text(json.dumps({"inputs_sha256": before, "analyzer_sha256": sha256(__file__),
                                                           "prediction_format": mode, "changes_to_inputs": 0}, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gold", type=Path)
    parser.add_argument("--evaluator", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--published-baseline", type=Path)
    parser.add_argument("--prediction-format", choices=("auto", "schema", "compact"), default="auto")
    args = parser.parse_args()
    summary = run(args.pred, args.output_dir, args.gold, args.evaluator, args.baseline, args.published_baseline, args.prediction_format)
    print(json.dumps({"metrics": summary["metrics"], "error_counts": summary["error_counts"]}, indent=2))


if __name__ == "__main__":
    main()
