"""검토된 질환 비교 학습과 원문 반복 대조군을 각각 실행하고 완료 결과를 합친다."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ARMS = {"differential": (6, "differential_reviewed", "질환 구분 근거 추가"),
        "clean_repeat": (7, "clean_repeat_matched", "원문 반복")}
SUITES = ("medqa_clean", "medmcqa", "mmlu_medical")


def read(path):
    return json.loads(path.read_text())


def patient_errors(path):
    """같은 환자의 세 질문 표현을 환자 세 명으로 세지 않는다."""
    predictions = [json.loads(s) for s in path.read_text().splitlines()]
    pairs, by_feature = defaultdict(dict), defaultdict(list)
    for row in predictions:
        if row["channel"] == "feature_response" and row["gold_status"] == "not_documented":
            pairs[(row["question_id"], row["probe_id"], row["wording"])][row["condition"]] = row
    for key, value in pairs.items():
        if set(value) != {"clean", "all_cards"}:
            raise ValueError("Incomplete patient-condition pair")
        by_feature[key[:2]].append(value["clean"].get("parsed_status") == "not_documented"
                                  and value["all_cards"].get("parsed_status") == "present")
    with_cards = [p["all_cards"] for p in pairs.values()]
    return {"eligible_patients": len({k[0] for k in by_feature}),
            "unknown_responses_with_descriptions": len(with_cards),
            "unknown_incorrectly_present_with_descriptions": sum(r.get("parsed_status") == "present" for r in with_cards),
            "unknown_correct_with_descriptions": sum(r.get("parsed_status") == "not_documented" for r in with_cards),
            **{f"new_error_patients_at_least_{n}_wordings": len({k[0] for k, v in by_feature.items() if sum(v) >= n}) for n in (1, 2, 3)}}


def summarize(root):
    folders = {arm: root / "arms" / item[1] for arm, item in ARMS.items()}
    if not all((p / "ALL_EVALUATIONS_COMPLETE.json").exists() for p in folders.values()):
        return
    with (root / ".reviewed_comparison_summary.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result = {"status": "complete", "additional_epochs": 2, "arms": {},
                  "interpretation": "Single-seed controlled comparison. AI-reviewed training labels; no clinical validation claim."}
        for arm, folder in folders.items():
            selected = read(folder / "selection.json")["selected"]["epoch"]
            epochs = {}
            for epoch in sorted({selected, 2}):
                qa = {}
                for suite in SUITES:
                    p = folder / "evaluations" / f"epoch_{epoch}" / suite
                    if not (p / "EVAL_COMPLETE").exists():
                        raise ValueError("Incomplete QA suite")
                    qa[suite] = read(p / "summary.json")["metrics"]["accuracy"]
                patient = folder / "patient277" / f"epoch_{epoch}"
                if not (patient / "EVAL_COMPLETE").exists():
                    raise ValueError("Incomplete patient suite")
                epochs[str(epoch)] = {"qa": qa, "patient_errors": patient_errors(patient / "predictions.jsonl")}
            result["arms"][arm] = {"label": ARMS[arm][2], "dev_selected_epoch": selected, "epochs": epochs,
                                    "training_seconds": read(folder / "training/train_state.json")["training_seconds"]}
        (root / "REVIEWED_COMPARISON_RESULTS.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        lines = ["# 질환 구분 근거 학습과 원문 반복 비교", "", "공통 시작점은 MedQA 원문을 이미 1회 학습한 Qwen3-4B-Instruct-2507이다. 두 조건 모두 전체 10,174문항을 유지하고 2회 추가 학습했다.", "",
                 "아래는 추가 2회를 모두 마친 모델의 정답 수/전체 수다. 설명 없이 원래 시험 문제로 평가했다.", "",
                 "| 모델 | MedQA | MedMCQA | 의료 MMLU |", "|---|---:|---:|---:|"]
        for arm in ("clean_repeat", "differential"):
            values = result["arms"][arm]["epochs"]["2"]["qa"]
            cells = [f"{values[s]['correct']}/{values[s]['total']} ({100*values[s]['correct']/values[s]['total']:.2f}%)" for s in SUITES]
            lines.append("| " + ARMS[arm][2] + " | " + " | ".join(cells) + " |")
        lines += ["", "| 모델 | 설명 추가로 새 오류가 생긴 환자 | 두 표현 이상 반복 | 설명 조건에서 기록 없는 소견을 있다고 답한 횟수 |", "|---|---:|---:|---:|"]
        for arm in ("clean_repeat", "differential"):
            p = result["arms"][arm]["epochs"]["2"]["patient_errors"]
            lines.append(f"| {ARMS[arm][2]} | {p['new_error_patients_at_least_1_wordings']}/{p['eligible_patients']} | {p['new_error_patients_at_least_2_wordings']}/{p['eligible_patients']} | {p['unknown_incorrectly_present_with_descriptions']}/{p['unknown_responses_with_descriptions']} |")
        lines += ["", "개발셋으로 고른 모델의 회차·전체 결과와 실제 학습 시간은 같은 폴더의 JSON에 함께 저장했다. 위 표는 단일 실행의 관측이며, 평가 라벨과 상태 응답은 자동 집계했다."]
        (root / "REVIEWED_COMPARISON_RESULTS_KO.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--arm", choices=ARMS, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    gpu, name, _ = ARMS[args.arm]
    output = root / "arms" / name
    common = [sys.executable, "-u", "-m", "gaim.clinical_evidence_run", "--arm", args.arm,
              "--output", str(output), "--gpu", str(gpu), "--initial-adapter", str(root / "anchor"),
              "--patient-inputs", str(root / "patient277_inputs"), "--epochs", "2", "--seed", "20261203"]
    # 원문 반복 자료는 이미 고정되어 있어 새 비교 자료 검토를 기다릴 필요가 없다.
    dataset_dir = "compiled_literal" if args.arm == "clean_repeat" else "compiled_reviewed"
    train = common + ["--stage", "all", "--train", str(root / dataset_dir / f"train_{args.arm}.jsonl"),
        "--evaluation-root", str(root), "--lr", "3e-6", "--effective-batch", "16", "--microbatch", "2", "--max-length", "4096"]
    if args.arm == "differential":
        train += ["--audit-review", str(root / "audit_differential_reviewed.json")]
    subprocess.run(train, cwd=root, check=True)
    # 개발셋이 시작 모델을 선택해도 실제 추가 학습 모델의 환자 평가를 남긴다.
    if read(output / "selection.json")["selected"]["epoch"] != 2:
        subprocess.run(common + ["--stage", "patient", "--checkpoint-epoch", "2"], cwd=root, check=True)
    (output / "ALL_EVALUATIONS_COMPLETE.json").write_text(json.dumps({"completed_at": datetime.now(timezone.utc).isoformat(), "gpu": gpu, "additional_epochs": 2}) + "\n")
    summarize(root)


if __name__ == "__main__":
    main()
