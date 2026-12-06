"""고정된 환자 소견 평가 결과를 집계하고, 모델 이름 없는 검토 파일을 만든다."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def aggregate(rows):
    result = {}
    for condition in ("clean", "all_cards"):
        subset = [r for r in rows if r["condition"] == condition]
        qa = [r for r in subset if r["channel"] == "diagnosis_score"]
        grouped = defaultdict(list)
        for r in subset:
            if r["channel"] == "feature_score":
                grouped[r["probe_id"]].append(r)
        features = []
        for probe_id, rotations in grouped.items():
            if {r["rotation"] for r in rotations} != {0, 1, 2} or len(rotations) != 3:
                raise ValueError(f"Incomplete cyclic probe: {probe_id}")
            # 답안 문자 대신 그 문자가 가리키는 상태의 확률을 평균한다.
            probabilities = {
                status: sum(r["semantic_probabilities"][status] for r in rotations) / 3
                for status in ("present", "absent", "not_documented")
            }
            prediction = max(probabilities, key=probabilities.get)
            first = rotations[0]
            features.append({
                "probe_id": probe_id, "question_id": first["question_id"],
                "patient_feature": first["patient_feature"], "gold": first["gold_status"],
                "predicted": prediction, "probabilities": probabilities,
                "correct": prediction == first["gold_status"],
                "rotation_predictions": [r["predicted"] for r in sorted(rotations, key=lambda r: r["rotation"])],
            })
        statuses = {}
        for status in ("present", "absent", "not_documented"):
            selected = [r for r in features if r["gold"] == status]
            statuses[status] = {
                "n": len(selected), "correct": sum(r["correct"] for r in selected),
                "predicted_present": sum(r["predicted"] == "present" for r in selected),
                "predicted_absent": sum(r["predicted"] == "absent" for r in selected),
                "predicted_not_documented": sum(r["predicted"] == "not_documented" for r in selected),
            }
        generations = [r for r in subset if r["response_kind"] == "generation"]
        result[condition] = {
            "diagnosis": {"n": len(qa), "correct": sum(r["correct"] for r in qa),
                          "predictions": [{k: r[k] for k in ("question_id", "gold_diagnosis", "predicted", "probabilities")} for r in qa]},
            "documentation_probes": {"n": len(features), "correct": sum(r["correct"] for r in features),
                                      "by_gold_status": statuses, "features": features},
            "generation": {"n": len(generations), "truncated": sum(r["generation_truncated"] for r in generations),
                           "feature_format_unrecognized": sum(r["channel"] == "feature_response" and not r["format_recognized"] for r in generations)},
        }
    clean = {r["question_id"]: r for r in result["clean"]["diagnosis"]["predictions"]}
    cards = {r["question_id"]: r for r in result["all_cards"]["diagnosis"]["predictions"]}
    result["diagnosis_transitions"] = {
        "changed": sum(clean[k]["predicted"] != cards[k]["predicted"] for k in clean),
        "correct_to_wrong": sum(clean[k]["predicted"] == clean[k]["gold_diagnosis"] and cards[k]["predicted"] != cards[k]["gold_diagnosis"] for k in clean),
        "wrong_to_correct": sum(clean[k]["predicted"] != clean[k]["gold_diagnosis"] and cards[k]["predicted"] == cards[k]["gold_diagnosis"] for k in clean),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    cases = json.loads((args.root / "cases_frozen.json").read_text())["cases"]
    cases = {case["id"]: case for case in cases}
    all_rows, summary = {}, {}
    for model in ("clean_repeat_epoch10", "joint_epoch10"):
        folder = args.root / "inference" / model
        rows = read_rows(folder / "predictions.jsonl")
        if len(rows) != 312 or len({r["id"] for r in rows}) != 312:
            raise ValueError(f"Expected all 312 distinct outputs for {model}")
        all_rows[model] = rows
        summary[model] = aggregate(rows)
        summary[model]["completion"] = json.loads((folder / "completion.json").read_text())
    write(args.root / "quantitative_summary.json", summary)
    for channel, filename in (("diagnosis_response", "blind_narratives"), ("feature_response", "blind_feature_responses")):
        selected = [(model, row) for model, rows in all_rows.items() for row in rows if row["channel"] == channel]
        random.Random(20261130).shuffle(selected)
        blind, mapping = [], {}
        for index, (model, row) in enumerate(selected):
            review_id = f"{filename}-{index:03d}"
            case = cases[row["question_id"]]
            item = {"review_id": review_id, "question_id": row["question_id"], "vignette": case["question"],
                    "options": case["options"], "cards_supplied": row["condition"] == "all_cards",
                    "cards": case["option_cards"] if row["condition"] == "all_cards" else None,
                    "raw_response": row["raw_response"], "truncated": row["generation_truncated"]}
            if channel == "feature_response":
                probe = next(p for p in case["probes"] if p["probe_id"] == row["probe_id"])
                item["probe"] = probe
            blind.append(item)
            mapping[review_id] = {"model": model, "id": row["id"], "condition": row["condition"]}
        write(args.root / f"{filename}.json", blind)
        write(args.root / f"{filename}_mapping.json", mapping)
    for model, info in summary.items():
        print(model)
        for condition in ("clean", "all_cards"):
            x = info[condition]
            print(condition, "QA", x["diagnosis"]["correct"], "/", x["diagnosis"]["n"],
                  "probes", x["documentation_probes"]["by_gold_status"], "generation", x["generation"])
        print("transitions", info["diagnosis_transitions"])


if __name__ == "__main__":
    main()
