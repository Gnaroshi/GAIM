"""환자 진단 전체 검사의 문항별·표현별 결과를 집계한다. 새 추론은 하지 않는다."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

MODELS = ("clean_repeat_epoch10", "joint_epoch10")
STATUSES = ("present", "absent", "not_documented")


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def count_answers(rows, prediction, gold):
    return {
        "n": len(rows), "correct": sum(r.get(prediction) == r[gold] for r in rows),
        "invalid": sum(r.get(prediction) is None or r.get(prediction) == "contradictory" for r in rows),
        "truncated": sum(r.get("generation_truncated", False) for r in rows),
    }


def feature_table(rows):
    result = count_answers(rows, "parsed_status", "gold_status")
    result["by_gold"] = {}
    for gold in STATUSES:
        subset = [r for r in rows if r["gold_status"] == gold]
        result["by_gold"][gold] = {
            **count_answers(subset, "parsed_status", "gold_status"),
            "predictions": dict(Counter(r.get("parsed_status") or "unanswered" for r in subset)),
        }
    return result


def aggregate_scope(rows):
    summary = {}
    features = []
    for condition in ("clean", "all_cards"):
        selected = [r for r in rows if r["condition"] == condition]
        qa = [r for r in selected if r["channel"] == "diagnosis_score"]
        diag = [r for r in selected if r["channel"] == "diagnosis_response"]
        probes = [r for r in selected if r["channel"] == "feature_response"]
        by_case = defaultdict(list)
        for r in diag:
            by_case[r["question_id"]].append(r)
        for values in by_case.values():
            assert len(values) == 3 and {r["wording"] for r in values} == {0, 1, 2}
        entry = {
            "diagnosis_reference_score": count_answers(qa, "predicted", "gold_diagnosis"),
            "diagnosis_generated": {
                "by_wording": {str(w): count_answers([r for r in diag if r["wording"] == w], "parsed_diagnosis", "gold_diagnosis") for w in range(3)},
                "cases": len(by_case),
                "all_three_correct": sum(all(r.get("parsed_diagnosis") == r["gold_diagnosis"] for r in values) for values in by_case.values()),
                "same_answer_all_three": sum(len({r.get("parsed_diagnosis") for r in values}) == 1 and values[0].get("parsed_diagnosis") is not None for values in by_case.values()),
            },
            "feature_generated": {"by_wording": {str(w): feature_table([r for r in probes if r["wording"] == w]) for w in range(3)}},
        }
        grouped = defaultdict(list)
        for r in probes:
            grouped[(r["question_id"], r["probe_id"])].append(r)
        recurrence = []
        for (qid, pid), values in grouped.items():
            values.sort(key=lambda r: r["wording"])
            assert len(values) == 3 and [r["wording"] for r in values] == [0, 1, 2]
            gold = values[0]["gold_status"]
            predictions = [r.get("parsed_status") for r in values]
            wrong = Counter(p for p in predictions if p in STATUSES and p != gold)
            record = {
                "question_id": qid, "probe_id": pid, "patient_feature": values[0]["patient_feature"],
                "condition": condition, "gold": gold, "predictions": predictions,
                "correct_wordings": sum(p == gold for p in predictions),
                "invalid_wordings": sum(p not in STATUSES for p in predictions),
                "same_error_max_repeats": max(wrong.values(), default=0),
                "error_directions": {f"{gold}->{p}": count for p, count in wrong.items()},
            }
            recurrence.append(record)
        features.extend(recurrence)
        directions = sorted({k for r in recurrence for k in r["error_directions"]})
        entry["feature_generated"]["recurrence"] = {
            "unique_features": len(recurrence),
            "cases_with_features": len({r["question_id"] for r in recurrence}),
            "all_three_correct": sum(r["correct_wordings"] == 3 for r in recurrence),
            "same_error_repeat_distribution": {str(n): sum(r["same_error_max_repeats"] == n for r in recurrence) for n in range(4)},
            "same_error_at_least_two": sum(r["same_error_max_repeats"] >= 2 for r in recurrence),
            "cases_same_error_at_least_two": len({r["question_id"] for r in recurrence if r["same_error_max_repeats"] >= 2}),
            "by_direction": {direction: {
                "features_at_least_two": sum(r["error_directions"].get(direction, 0) >= 2 for r in recurrence),
                "features_all_three": sum(r["error_directions"].get(direction, 0) == 3 for r in recurrence),
                "cases_at_least_two": len({r["question_id"] for r in recurrence if r["error_directions"].get(direction, 0) >= 2}),
            } for direction in directions},
        }
        # 3개 답안 위치의 확률을 의미별로 평균한 점수는 문장 답변과 분리해 보존한다.
        scored = defaultdict(list)
        for r in selected:
            if r["channel"] == "feature_score":
                scored[(r["question_id"], r["probe_id"], r["wording"])].append(r)
        averaged = []
        for key, values in scored.items():
            assert len(values) == 3 and {r["rotation"] for r in values} == {0, 1, 2}
            probabilities = {s: sum(r["semantic_probabilities"][s] for r in values) / 3 for s in STATUSES}
            averaged.append({"wording": key[2], "gold_status": values[0]["gold_status"], "parsed_status": max(probabilities, key=probabilities.get)})
        entry["feature_choice_score"] = {"by_wording": {str(w): feature_table([r for r in averaged if r["wording"] == w]) for w in range(3)}}
        summary[condition] = entry
    by_feature = {(r["question_id"], r["probe_id"], r["condition"]): r for r in features}
    paired = []
    for record in features:
        if record["condition"] != "all_cards":
            continue
        clean = by_feature[(record["question_id"], record["probe_id"], "clean")]
        # 같은 표현의 원문 답이 맞고 설명 추가 후 같은 방향으로 틀린 횟수.
        worsened = Counter(p for c, p in zip(clean["predictions"], record["predictions"])
                           if c == record["gold"] and p in STATUSES and p != record["gold"])
        improved = sum(p == record["gold"] and c in STATUSES and c != record["gold"]
                       for c, p in zip(clean["predictions"], record["predictions"]))
        paired.append({**record, "clean_predictions": clean["predictions"],
                       "paired_new_error_directions": dict(worsened),
                       "same_new_error_at_least_two": max(worsened.values(), default=0) >= 2,
                       "improved_wordings": improved})
    summary["paired_card_changes"] = {
        "features_with_same_new_error_at_least_two": sum(r["same_new_error_at_least_two"] for r in paired),
        "cases_with_same_new_error_at_least_two": len({r["question_id"] for r in paired if r["same_new_error_at_least_two"]}),
    }
    return summary, features, paired


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--cases", type=Path, required=True)
    args = p.parse_args()
    cases = json.loads(args.cases.read_text())["cases"]
    assert len(cases) == 277 and len({c["id"] for c in cases}) == 277
    scopes = {
        "all_277": {c["id"] for c in cases},
        "text_without_missing_image": {c["id"] for c in cases if not c.get("missing_image_reference", c.get("case_flags", {}).get("missing_image_reference", False))},
        "new_cases": {c["id"] for c in cases if not c.get("pilot_replication", c.get("case_flags", {}).get("pilot_replication", False))},
        "pilot_cases": {c["id"] for c in cases if c.get("pilot_replication", c.get("case_flags", {}).get("pilot_replication", False))},
    }
    output = {"scope_counts": {k: len(v) for k, v in scopes.items()}, "models": {}}
    for model in MODELS:
        folder = args.root / "inference" / model
        paths = sorted(folder.glob("shard_*/predictions.jsonl"))
        if len(paths) != 4:
            raise ValueError(f"Expected four completed shards for {model}: {paths}")
        rows = [r for path in paths for r in read_rows(path)]
        assert len(rows) == len({r["id"] for r in rows})
        expected = 277 * 8 + sum(len(c["probes"]) for c in cases) * 24
        assert len(rows) == expected, (model, len(rows), expected)
        assert {r["question_id"] for r in rows} == scopes["all_277"]
        for path in paths:
            completion = json.loads((path.parent / "completion.json").read_text())
            assert completion["prediction_count"] == completion["expected_count"]
        model_result = {"prediction_count": len(rows), "scopes": {}}
        for name, ids in scopes.items():
            summary, features, paired = aggregate_scope([r for r in rows if r["question_id"] in ids])
            model_result["scopes"][name] = summary
            if name == "all_277":
                write(args.root / f"{model}_feature_recurrence.json", features)
                write(args.root / f"{model}_paired_feature_changes.json", paired)
        output["models"][model] = model_result
    write(args.root / "FULL_SUMMARY.json", output)
    print(json.dumps({"scopes": output["scope_counts"], "models": {m: x["prediction_count"] for m, x in output["models"].items()}}))


if __name__ == "__main__":
    main()
