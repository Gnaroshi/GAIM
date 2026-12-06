"""두 상태 비율 조건을 학습하고, 고정된 기존 결과와 선택/마지막 회차를 비교한다."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ARMS = {"balanced": (6, "상태 비율 조정"), "matched_imbalanced": (7, "동일 규모 불균형 대조군")}
HISTORICAL = {"reviewed": ("differential_reviewed", "기존 질환 비교 학습"),
              "repeat": ("clean_repeat_matched", "기존 원문 반복")}
QA_COUNTS = {"medqa_clean": 1273, "medmcqa": 4183, "mmlu_medical": 1089}
STATUSES = ("present", "absent", "not_documented")
CONDITIONS = ("clean", "all_cards")
CORRECTION = re.compile(r"\bCorrected\s*:\s*[*_]*Status\s*[*_]*:\s*[*_]*(present|absent|not_documented|not documented)\b", re.I)


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def patient_summary(predictions):
    """저장된 parser 판정을 유지하고 표현 반복은 같은 소견 안에서 센 뒤 환자를 합친다."""
    features = [r for r in predictions if r["channel"] == "feature_response"]
    paired = defaultdict(dict)
    ambiguities = []
    for row in features:
        key = (row["question_id"], row["probe_id"], row["wording"])
        condition = row["condition"]
        if condition not in CONDITIONS or condition in paired[key]:
            raise ValueError("Duplicate or unexpected feature-response condition")
        paired[key][condition] = row
        corrected = {s.lower().replace(" ", "_") for s in CORRECTION.findall(row.get("raw_response", ""))}
        stored = row.get("parsed_status")
        if corrected and (len(corrected) > 1 or stored not in corrected):
            ambiguities.append({key: row.get(key) for key in
                                ("id", "question_id", "probe_id", "wording", "condition", "gold_status", "parsed_status", "raw_response")}
                               | {"inline_corrected_statuses": sorted(corrected)})
    by_feature = defaultdict(list)
    for key, pair in paired.items():
        if set(pair) != set(CONDITIONS):
            raise ValueError("Incomplete patient-condition pair")
        if pair["clean"]["gold_status"] != pair["all_cards"]["gold_status"]:
            raise ValueError("Paired gold status changed")
        by_feature[key[:2]].append((key[2], pair))
    for values in by_feature.values():
        if sorted(w for w, _ in values) != [0, 1, 2]:
            raise ValueError("Every patient feature requires all three frozen wordings")
        if len({p["clean"]["gold_status"] for _, p in values}) != 1:
            raise ValueError("Feature gold status changed across wordings")
    unknown = {key: values for key, values in by_feature.items()
               if values[0][1]["clean"]["gold_status"] == "not_documented"}

    def recurrence(predicate):
        counts = {key: sum(predicate(pair) for _, pair in values) for key, values in unknown.items()}
        return {f"patients_at_least_{n}_wordings": len({key[0] for key, count in counts.items() if count >= n})
                for n in (1, 2, 3)}

    result = {"counting": "Automated status counts against frozen labels and saved parser outputs; not clinician-adjudicated.",
              "source_patients": len({r["question_id"] for r in predictions}),
              "eligible_unknown_patients": len({key[0] for key in unknown}),
              "eligible_unknown_features": len(unknown),
              "recurrence_definition": "At least n wordings of the same feature; patients deduplicated across features.",
              "feature_response": {}, "generated_diagnosis_secondary": {},
              "inline_correction_ambiguities": ambiguities,
              "inline_correction_ambiguity_count": len(ambiguities)}
    for condition in CONDITIONS:
        selected = [r for r in features if r["condition"] == condition]
        confusion = {gold: dict(Counter(r.get("parsed_status") or "unanswered" for r in selected if r["gold_status"] == gold))
                     for gold in STATUSES}
        unknown_rows = [r for r in selected if r["gold_status"] == "not_documented"]
        result["feature_response"][condition] = {
            "responses": len(selected), "correct": sum(r.get("parsed_status") == r["gold_status"] for r in selected),
            "confusion_gold_to_prediction": confusion,
            "unrecognized_or_contradictory": sum(r.get("parsed_status") not in STATUSES for r in selected),
            "truncated": sum(r.get("generation_truncated", False) for r in selected),
            "unknown_to_present": {"responses": sum(r.get("parsed_status") == "present" for r in unknown_rows),
                                   "total_unknown_responses": len(unknown_rows),
                                   **recurrence(lambda pair: pair[condition].get("parsed_status") == "present")}}
        generated = [r for r in predictions if r["condition"] == condition and r["channel"] == "diagnosis_response"]

        def diagnosis_counts(items):
            return {"correct": sum(r.get("parsed_diagnosis") == r["gold_diagnosis"] for r in items),
                    "total": len(items), "unrecognized": sum(r.get("parsed_diagnosis") not in ("A", "B", "C", "D") for r in items),
                    "truncated": sum(r.get("generation_truncated", False) for r in items)}

        result["generated_diagnosis_secondary"][condition] = {
            **diagnosis_counts(generated), "patients": len({r["question_id"] for r in generated}),
            "by_wording": {str(w): diagnosis_counts([r for r in generated if r["wording"] == w]) for w in range(3)}}
    new_errors = lambda pair: pair["clean"].get("parsed_status") == "not_documented" and pair["all_cards"].get("parsed_status") == "present"
    result["clean_unknown_to_cards_present"] = {
        "responses": sum(new_errors(pair) for values in unknown.values() for _, pair in values),
        "total_paired_unknown_responses": sum(len(values) for values in unknown.values()),
        **recurrence(new_errors)}
    return result


def completed_result(folder, patient=False):
    if not (folder / "EVAL_COMPLETE").exists():
        raise ValueError(f"Incomplete evaluation: {folder}")
    summary = read(folder / ("completion.json" if patient else "summary.json"))
    prediction_hash = sha(folder / "predictions.jsonl")
    if summary["predictions_sha256"] != prediction_hash:
        raise ValueError(f"Saved predictions changed: {folder}")
    identity = folder / "identity.json"
    if not patient and summary["identity_sha256"] != sha(identity):
        raise ValueError(f"Saved evaluation identity changed: {folder}")
    if patient and summary["prediction_count"] != summary["expected_count"]:
        raise ValueError(f"Incomplete patient responses: {folder}")
    return summary, {"path": str(folder), "identity": read(identity), "identity_sha256": sha(identity),
                     "predictions_sha256": prediction_hash}


def checkpoint_summary(qa_folder, patient_folder):
    qa, provenance = {}, {}
    for suite, count in QA_COUNTS.items():
        saved, source = completed_result(qa_folder / suite)
        metrics = saved["metrics"]
        if metrics["accuracy"]["total"] != count:
            raise ValueError(f"Expected full {suite} evaluation of {count} questions")
        qa[suite] = metrics
        if suite == "mmlu_medical" and ("subject_macro_accuracy" not in metrics or len(metrics.get("by_subject", {})) != 6):
            raise ValueError("Medical MMLU requires six-subject macro accuracy")
        provenance[suite] = source
    _, provenance["patient"] = completed_result(patient_folder, patient=True)
    return {"qa": qa, "patient": patient_summary(rows(patient_folder / "predictions.jsonl")),
            "evaluation_provenance": provenance}


def arm_summary(folder, label):
    if not (folder / "ALL_EVALUATIONS_COMPLETE.json").exists():
        raise ValueError(f"Arm has not completed: {folder}")
    selection = read(folder / "selection.json")
    epoch = selection["selected"]["epoch"]
    if selection.get("test_used_for_selection", False) or epoch not in (0, 1, 2):
        raise ValueError("Expected a development-only epoch selection")
    return {"label": label, "dev_selected_epoch": epoch,
            "selection": selection, "selection_sha256": sha(folder / "selection.json"),
            "training": read(folder / "training/train_state.json"),
            "epochs": {str(e): checkpoint_summary(folder / "evaluations" / f"epoch_{e}", folder / "patient277" / f"epoch_{e}")
                       for e in sorted({epoch, 2})}}


def anchor_folders(evidence_root, anchor_qa=None, anchor_patient=None):
    # 완료된 시작 모델 기록만 재사용한다. 위치를 찾지 못해도 재추론하지 않는다.
    arms = [evidence_root / "arms" / name for name in ("differential_reviewed", "clean_repeat_matched", "grounded_literal")]
    if anchor_qa is None:
        anchor_qa = next((p / "evaluations/epoch_0" for p in arms
                          if all((p / "evaluations/epoch_0" / suite / "EVAL_COMPLETE").exists() for suite in QA_COUNTS)), None)
    if anchor_patient is None:
        anchor_patient = next((p / "patient277/epoch_0" for p in arms if (p / "patient277/epoch_0/EVAL_COMPLETE").exists()), None)
    if anchor_qa is None or anchor_patient is None:
        raise ValueError("Existing anchor results not found; pass --anchor-qa and --anchor-patient (no reevaluation)")
    return anchor_qa, anchor_patient


def report_markdown(result):
    lines = ["# 환자 상태 비율 조정 실험", "",
             "공통 시작점은 MedQA 원문을 1회 학습한 Qwen3-4B-Instruct-2507이다. 새 두 조건은 동일한 전체 QA와 비교 자료를 유지하고 2회 추가 학습한다. 기존 모델은 저장된 평가를 재사용했다.", "",
             "상태 수치는 고정된 라벨과 저장된 parser 판정의 자동 집계다. 임상 전문가 판정이 아니며, 이미 설계에 사용한 277문항과 단일 seed의 비교다."]
    for view, heading in (("selected", "개발셋 선택 모델"), ("last", "마지막 추가 2회 모델")):
        lines += ["", f"## {heading}", "", "| 모델 | 추가 회차 | MedQA 정답/전체 | MedMCQA 정답/전체 | 의료 MMLU 정답/전체 | MMLU 6과목 macro |", "|---|---:|---:|---:|---:|---:|"]
        entries = [("공통 시작 모델", 0, result["anchor"])]
        entries += [(arm["label"], arm["dev_selected_epoch"] if view == "selected" else 2,
                     arm["epochs"][str(arm["dev_selected_epoch"] if view == "selected" else 2)]) for arm in result["arms"].values()]
        for label, epoch, data in entries:
            cells = []
            for suite in QA_COUNTS:
                metric = data["qa"][suite]["accuracy"]
                cells.append(f"{metric['correct']}/{metric['total']} ({100 * metric['correct'] / metric['total']:.2f}%)")
            lines.append(f"| {label} | {epoch} | " + " | ".join(cells) + f" | {100 * data['qa']['mmlu_medical']['subject_macro_accuracy']:.2f}% |")
        lines += ["", "설명으로 새 오류가 생긴 환자는 같은 소견에서 원문 답변이 기록 없음이고 설명 조건 답변이 있음으로 바뀐 경우다. 같은 소견의 반복 표현 수를 센 뒤 환자를 중복 없이 합쳤다.", "",
                  "| 모델 | 기록 없음→있음 응답: 원문 | 설명 조건 | 새 오류 환자 ≥1표현 | ≥2표현 | 3표현 | inline 수정 충돌 응답 |", "|---|---:|---:|---:|---:|---:|---:|"]
        for label, _, data in entries:
            patient = data["patient"]
            count = patient["clean_unknown_to_cards_present"]
            values = [f"{patient['feature_response'][c]['unknown_to_present']['responses']}/{patient['feature_response'][c]['unknown_to_present']['total_unknown_responses']}" for c in CONDITIONS]
            values += [f"{count[f'patients_at_least_{n}_wordings']}/{patient['eligible_unknown_patients']}" for n in (1, 2, 3)]
            lines.append(f"| {label} | " + " | ".join(values) + f" | {patient['inline_correction_ambiguity_count']} |")
    lines += ["", "상태별 confusion, 기록 없음→있음의 환자별 반복 수, 보조 지표인 생성 진단 정답 수, 학습 시간과 원본 hash는 JSON에 저장했다. `Corrected: Status:`가 기존 판정과 충돌하는 원문은 별도 ambiguity 목록에 남기며 기본 점수를 바꾸지 않았다."]
    return "\n".join(lines) + "\n"


def summarize(root, evidence_root, anchor_qa=None, anchor_patient=None):
    if not all((root / "arms" / arm / "ALL_EVALUATIONS_COMPLETE.json").exists() for arm in ARMS):
        return None
    with (root / ".state_balance_summary.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result = {"status": "complete", "additional_epochs": 2,
                  "interpretation": "Single-seed exploratory comparison; automated frozen-label status counts, not clinical validation.",
                  "arms": {arm: arm_summary(root / "arms" / arm, label) for arm, (_, label) in ARMS.items()}}
        result["arms"].update({arm: arm_summary(evidence_root / "arms" / folder, label)
                               for arm, (folder, label) in HISTORICAL.items()})
        result["anchor"] = checkpoint_summary(*anchor_folders(evidence_root, anchor_qa, anchor_patient))
        ambiguities = [{"model": "anchor", "epoch": 0, **r} for r in result["anchor"]["patient"]["inline_correction_ambiguities"]]
        for name, arm in result["arms"].items():
            for epoch, data in arm["epochs"].items():
                ambiguities.extend({"model": name, "epoch": int(epoch), **r} for r in data["patient"]["inline_correction_ambiguities"])
        write(root / "STATE_BALANCE_RESULTS.json", result)
        write(root / "STATE_BALANCE_AMBIGUITIES.json", ambiguities)
        (root / "STATE_BALANCE_RESULTS_KO.md").write_text(report_markdown(result))
        return result


def common_command(root, evidence_root, arm):
    return [sys.executable, "-u", "-m", "gaim.clinical_evidence_run", "--arm", "differential",
            "--output", str(root / "arms" / arm), "--gpu", str(ARMS[arm][0]),
            "--initial-adapter", str(evidence_root / "anchor"), "--evaluation-root", str(evidence_root),
            "--patient-inputs", str(evidence_root / "patient277_inputs"),
            "--epochs", "2", "--lr", "3e-6", "--effective-batch", "16", "--microbatch", "2",
            "--max-length", "4096", "--seed", "20261203"]


def run_logged(command, log_path):
    with log_path.open("a") as log:
        log.write(f"\n[{datetime.now(timezone.utc).isoformat()}] {shlex.join(command)}\n")
        log.flush()
        with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)


def run_arm(root, evidence_root, arm):
    output = root / "arms" / arm
    output.mkdir(parents=True, exist_ok=True)
    common = common_command(root, evidence_root, arm)
    train_path, audit_path = root / "compiled" / f"train_{arm}.jsonl", root / f"audit_{arm}.json"
    with (output / ".state_balance.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        source_paths = [Path(__file__), *(ROOT / "gaim" / name for name in
                        ("clinical_evidence_run.py", "evidence_sft.py", "patient_fact_full_eval.py", "stability_eval.py"))]
        provenance = {"arm": arm, "physical_gpu": ARMS[arm][0], "common_command": common,
                      "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in source_paths},
                      "input_sha256": {str(p): sha(p) for p in (train_path, audit_path, evidence_root / "data/manifest.json",
                                           evidence_root / "patient277_inputs/requests.jsonl")}}
        previous = output / "state_balance_run.json"
        if previous.exists() and read(previous) != provenance:
            raise ValueError("Existing balance run source or inputs changed; preserve its original provenance")
        write(previous, provenance)
        if not (output / "ALL_EVALUATIONS_COMPLETE.json").exists():
            log = output / "stdout.log"
            run_logged(common + ["--stage", "all", "--train", str(train_path), "--audit-review", str(audit_path)], log)
            epoch = read(output / "selection.json")["selected"]["epoch"]
            if epoch != 2:
                if not all((output / "evaluations/epoch_2" / suite / "EVAL_COMPLETE").exists() for suite in QA_COUNTS):
                    run_logged(common + ["--stage", "test", "--checkpoint-epoch", "2"], log)
                if not (output / "patient277/epoch_2/EVAL_COMPLETE").exists():
                    run_logged(common + ["--stage", "patient", "--checkpoint-epoch", "2"], log)
            # 선택/마지막 회차의 평가 파일이 모두 확인된 뒤에만 완료를 기록한다.
            for selected in sorted({epoch, 2}):
                checkpoint_summary(output / "evaluations" / f"epoch_{selected}", output / "patient277" / f"epoch_{selected}")
            write(output / "ALL_EVALUATIONS_COMPLETE.json", {"completed_at": datetime.now(timezone.utc).isoformat(),
                  "arm": arm, "physical_gpu": ARMS[arm][0], "additional_epochs": 2, "dev_selected_epoch": epoch,
                  "provenance_sha256": sha(previous)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--evidence-root", type=Path, help="Existing patient_evidence_20261204 root; defaults to sibling")
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--summarize-only", action="store_true", help="Read existing model results without launching inference")
    parser.add_argument("--anchor-qa", type=Path, help="Existing anchor directory containing the three QA suites")
    parser.add_argument("--anchor-patient", type=Path, help="Existing anchor patient directory with predictions.jsonl")
    args = parser.parse_args()
    if not args.summarize_only and args.arm is None:
        parser.error("--arm is required unless --summarize-only is set")
    root = args.root.resolve()
    evidence_root = (args.evidence_root or root.parent / "patient_evidence_20261204").resolve()
    if not args.summarize_only:
        run_arm(root, evidence_root, args.arm)
    result = summarize(root, evidence_root, args.anchor_qa, args.anchor_patient)
    print(json.dumps({"summary": "complete" if result else "waiting_for_both_new_arms", "root": str(root)}), flush=True)


if __name__ == "__main__":
    main()
