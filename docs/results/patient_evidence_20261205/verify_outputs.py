"""Verify published file hashes and recompute reported counts from saved model outputs."""

import gzip
import hashlib
import json
from pathlib import Path
import sys

BUNDLE = Path(__file__).resolve().parent
sys.path.insert(0, str(BUNDLE.parents[2]))
from scripts.run_state_balance_arm import patient_summary
from scripts.summarize_patient_fact_full import aggregate_scope


def read(name):
    return json.loads((BUNDLE / name).read_text())


def rows(prefix):
    with gzip.open(BUNDLE / "outputs" / f"{prefix}.jsonl.gz", "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def check(actual, expected, label):
    if actual != expected:
        raise ValueError(f"Published evidence mismatch: {label}")


def verify_qa(prefix, suite, reference):
    answers = rows(f"{prefix}_{suite}")
    correct = sum(r["predicted"] == r["gold"] for r in answers)
    check((correct, len(answers)), (reference["correct"], reference.get("total", reference.get("n"))),
          f"{prefix} {suite}")


def main():
    manifest = read("MANIFEST.json")
    for name, metadata in manifest["artifacts"].items():
        check(hashlib.sha256((BUNDLE / name).read_bytes()).hexdigest(), metadata["published_sha256"], name)

    # 같은 소견의 세 표현과 원문·설명 조건을 묶어 환자 단위의 새 오류를 재집계한다.
    result = read("balance/STATE_BALANCE_RESULTS.json")
    summaries = {"anchor": result["anchor"]}
    for key, prefix in [("balanced", "balanced"), ("matched_imbalanced", "matched_imbalanced"),
                        ("reviewed", "reviewed"), ("repeat", "matched_repeat")]:
        summaries[prefix] = result["arms"][key]["epochs"]["2"]
    for prefix, record in summaries.items():
        check(patient_summary(rows(prefix + "_patient")), record["patient"], prefix)
        for suite, expected in record["qa"].items():
            verify_qa(prefix, suite, expected["accuracy"])

    controls = read("controls/RESULTS_AUDIT.json")["qa_metrics"]
    for key, prefix in [("clean_repeat", "dec03_repeat"), ("gloss_only", "dec03_gloss")]:
        for suite in summaries["anchor"]["qa"]:
            verify_qa(prefix, suite, controls[f"{key}/epoch_2/{suite}"])
    literal = read("reviewed/arm_summaries.json")["arms"]["grounded_literal"]["qa"]
    for suite in summaries["anchor"]["qa"]:
        verify_qa("literal", suite, literal[f"evaluations/epoch_2/{suite}/summary.json"]["metrics"]["accuracy"])

    # 평가 전에 고정한 전체/이미지 누락 제외/새 문항/선행 파일럿 범위별 표를 비교한다.
    with gzip.open(BUNDLE / "fact/cases_reviewed.json.gz", "rt", encoding="utf-8") as stream:
        cases = json.load(stream)["cases"]
    scope = {"all_277": {c["id"] for c in cases},
             "text_without_missing_image": {c["id"] for c in cases if not c["missing_image_reference"]},
             "new_cases": {c["id"] for c in cases if not c["pilot_replication"]},
             "pilot_cases": {c["id"] for c in cases if c["pilot_replication"]}}
    for model, expected in read("fact/FULL_SUMMARY.json")["models"].items():
        answers = rows("fact_" + model)
        for name, ids in scope.items():
            table, _, _ = aggregate_scope([r for r in answers if r["question_id"] in ids])
            check(table, expected["scopes"][name], f"{model} {name}")

    prompt = read("reviewed/prompt_control/summary.json")["suites"]
    for suite, expected in prompt.items():
        answers = rows("prompt_" + suite)
        for group, saved in expected["groups"].items():
            condition, channel = group.split("/")
            group_rows = [r for r in answers if r["condition"] == condition and r["channel"] == channel]
            check((sum(r["correct"] for r in group_rows), len(group_rows)),
                  (saved["correct"], saved["responses"]), f"prompt {suite} {group}")
    print(f"Verified {len(manifest['artifacts'])} file hashes, QA counts, patient-state tables and 277-case scopes.")


if __name__ == "__main__":
    main()
