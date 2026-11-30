#!/usr/bin/env python3
"""고정 epoch의 MedMCQA 전이를 집계한다. 평가·학습을 실행하지 않는다."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import tempfile
import os

SEEDS = (20261023, 20261024, 20261025)
ARMS = ("matched_clean", "base", "knowledge", "cue", "joint")
N = 4183
BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_SEED = 20261123
LABELS = {"matched_clean": "원문×2 (동일 seed 대조)", "base": "원문+중립",
          "knowledge": "원문+중립+보기 설명", "cue": "원문+연상",
          "joint": "원문+연상+보기 설명"}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_write(path, text):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=path.name + ".", delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(text)
    os.replace(temporary, path)


def evaluate_saved(folder, cases):
    """완료 표식과 전체 ID/gold/정답 판정이 맞는 예측만 집계한다."""
    result = {"status": "pending", "evaluation_directory": str(folder), "expected_total": N}
    if not (folder / "EVAL_COMPLETE").is_file():
        result["reason"] = "EVAL_COMPLETE 없음: 평가 미완료 또는 미실행"
        return result, None
    path = folder / "predictions.jsonl"
    try:
        rows = read_jsonl(path)
        mapped = {row["id"]: row for row in rows}
        if len(rows) != N or len(mapped) != N or set(mapped) != set(cases):
            raise ValueError("예측의 전체 문항 수/고유 ID가 고정 4,183문항과 다름")
        for qid, row in mapped.items():
            if row["gold"] != cases[qid]["gold"] or row["predicted"] not in ("A", "B", "C", "D"):
                raise ValueError("원본 gold 또는 예측 답안 형식 불일치")
            if not isinstance(row["correct"], bool) or row["correct"] != (row["predicted"] == row["gold"]):
                raise ValueError("저장된 correct와 답안 비교가 불일치")
        correct = sum(row["correct"] for row in rows)
        result.update(status="complete", correct=correct, total=N, accuracy=correct / N,
                      predictions_sha256=digest(path))
        strata = {}
        for kind in sorted({row.get("choice_type", "unknown") for row in cases.values()}):
            ids = [qid for qid, row in cases.items() if row.get("choice_type", "unknown") == kind]
            count = sum(mapped[qid]["correct"] for qid in ids)
            strata[kind] = {"correct": count, "total": len(ids), "accuracy": count / len(ids)}
        result["choice_type"] = strata
        return result, {qid: mapped[qid]["correct"] for qid in cases}
    except (OSError, ValueError, KeyError, TypeError) as error:
        result.update(status="invalid", reason=str(error))
        return result, None


def paired_comparison(joint, clean, ids):
    import numpy as np
    # 같은 문항 위치에서 방법 간 정답 여부를 빼고 문항 단위로 재표집한다.
    a = np.array([joint[qid] for qid in ids], dtype=np.int8)
    b = np.array([clean[qid] for qid in ids], dtype=np.int8)
    counts = {"joint_only_correct": int(((a == 1) & (b == 0)).sum()),
              "matched_clean_only_correct": int(((a == 0) & (b == 1)).sum()),
              "both_correct": int(((a == 1) & (b == 1)).sum()),
              "neither_correct": int(((a == 0) & (b == 0)).sum())}
    return {"status": "complete", "total": N, "difference": float((a - b).mean()), **counts}, a - b


def confidence_interval(values):
    import numpy as np
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = []
    for _ in range(BOOTSTRAP_SAMPLES // 50):
        indices = rng.integers(0, len(values), size=(50, len(values)))
        samples.extend(values[indices].mean(axis=1).tolist())
    return np.quantile(samples, [.025, .975]).tolist()


def summarize(root):
    import numpy as np
    plan = json.loads((root / "plan.json").read_text())
    jobs = [job for queue in plan["gpu_jobs"].values() for job in queue]
    by_name = {job["name"]: job for job in jobs}
    if len(by_name) != len(jobs):
        raise ValueError("plan.json에 중복 작업 이름이 있음")
    source = root / "sources/runs/knowledge_cue_factorial_20261023_v3"
    dataset_path = root / "sources/runs/external_medical_eval_20261023/medmcqa.jsonl"
    rows = read_jsonl(dataset_path)
    cases = {row["id"]: row for row in rows}
    if len(rows) != N or len(cases) != N:
        raise ValueError("고정 MedMCQA validation 전체 4,183문항 필요")
    report = {"updated_at": datetime.now(timezone.utc).isoformat(),
              "protocol": {"dataset": "MedMCQA validation", "total": N,
                           "cases_sha256": digest(dataset_path), "training_seeds": list(SEEDS),
                           "fixed_epochs": [2, 10], "primary": "joint minus matched_clean, same seed",
                           "target_dataset_finetuning": False, "target_dataset_demonstrations": False,
                           "scoring": "Provided cop answer key; A/B/C/D next-token argmax; all source rows retained",
                           "bootstrap": {"samples": BOOTSTRAP_SAMPLES, "seed": BOOTSTRAP_SEED,
                                         "unit": "same question resampled jointly across all methods and seeds",
                                         "scope": "Question uncertainty conditional on trained checkpoints; not training-seed uncertainty"}},
              "epochs": {}, "historical_controls_epoch10": {}}
    report["public"], _ = evaluate_saved(source / "references/public/medmcqa", cases)
    for epoch in (2, 10):
        models, vectors, means = {}, {}, {}
        for arm in ARMS:
            for seed in SEEDS:
                name = f"{arm}_s{seed}"
                job = by_name.get(name)
                if epoch == 2 and arm != "matched_clean":
                    folder = source / "arms" / name / "medmcqa"
                elif job:
                    folder = Path(job["output"]) / ("epoch2_medmcqa" if epoch == 2 else "medmcqa")
                else:
                    models[name] = {"status": "pending", "reason": "plan.json에 작업 없음", "expected_total": N}
                    continue
                models[name], vector = evaluate_saved(folder, cases)
                if vector is not None:
                    vectors[name] = vector
            complete = [models[f"{arm}_s{s}"] for s in SEEDS if models[f"{arm}_s{s}"]["status"] == "complete"]
            means[arm] = {"status": "complete" if len(complete) == len(SEEDS) else "pending",
                          "completed_seeds": len(complete), "expected_seeds": len(SEEDS)}
            if len(complete) == len(SEEDS):
                means[arm].update(mean_accuracy=sum(x["accuracy"] for x in complete) / len(SEEDS),
                                  correct_per_seed=[x["correct"] for x in complete], total_per_seed=N)
        primary, differences = {}, []
        for seed in SEEDS:
            names = (f"joint_s{seed}", f"matched_clean_s{seed}")
            if all(name in vectors for name in names):
                comparison, values = paired_comparison(vectors[names[0]], vectors[names[1]], list(cases))
                comparison["ci95"] = confidence_interval(values)
                primary[str(seed)] = comparison
                differences.append(values)
            else:
                primary[str(seed)] = {"status": "pending", "reason": "같은 seed의 두 전체 평가가 모두 필요"}
        average = {"status": "pending", "completed_seed_pairs": len(differences)}
        if len(differences) == len(SEEDS):
            values = np.mean(differences, axis=0)
            average.update(status="complete", difference=float(values.mean()), ci95=confidence_interval(values),
                           unique_questions=N, seeds=len(SEEDS))
        report["epochs"][str(epoch)] = {"models": models, "arm_means": means,
                                         "primary_per_seed": primary, "primary_seed_mean": average}
    for name in ("old_clean", "gloss_clean", "routing_clean"):
        if name in by_name:
            report["historical_controls_epoch10"][name], _ = evaluate_saved(Path(by_name[name]["output"]) / "medmcqa", cases)
        else:
            report["historical_controls_epoch10"][name] = {"status": "pending", "reason": "plan.json에 작업 없음"}
    return report


def score(row):
    if row["status"] != "complete":
        return "대기" if row["status"] == "pending" else "검증 실패"
    return f'{row["correct"]:,}/{row["total"]:,} ({100 * row["accuracy"]:.2f}%)'


def markdown(report):
    lines = ["# 외부 의료 데이터 zero-shot 전이", "",
             "MedQA로 학습한 모델을 MedMCQA validation 전체 4,183문항에 평가한다. "
             "평가 입력은 원문 문제와 보기이며, MedMCQA 추가 학습이나 시범 답안은 사용하지 않는다.", "",
             "주 비교는 같은 seed의 **연상+보기 설명 − 원문×2**이며 epoch 2와 10을 각각 고정한다. "
             "세 seed의 결과와 두 학습 시점을 모두 함께 보고한다. 다른 학습 조건은 보조 비교다.", "",
             "공개 체크포인트: " + score(report["public"]), ""]
    for epoch, section in report["epochs"].items():
        lines.extend([f"## 고정 epoch {epoch}", "", "| 학습 입력 | seed 20261023 | seed 20261024 | seed 20261025 | 세 seed 평균 |",
                      "|---|---:|---:|---:|---:|"])
        for arm in ARMS:
            mean = section["arm_means"][arm]
            average = f'{100 * mean["mean_accuracy"]:.2f}%' if mean["status"] == "complete" else f'대기 ({mean["completed_seeds"]}/3 완료)'
            lines.append("| " + " | ".join([LABELS[arm]] + [score(section["models"][f"{arm}_s{s}"]) for s in SEEDS] + [average]) + " |")
        lines.extend(["", "| 주 비교 seed | 정답률 차이 (%p) | 문항 bootstrap 95% 구간 (%p) | 결합만 정답 | 원문×2만 정답 | 둘 다 정답 | 둘 다 오답 |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for seed, item in section["primary_per_seed"].items():
            if item["status"] != "complete":
                lines.append(f"| {seed} | 대기 | 대기 | — | — | — | — |")
            else:
                lo, hi = item["ci95"]
                lines.append(f'| {seed} | {100*item["difference"]:+.2f} | [{100*lo:+.2f}, {100*hi:+.2f}] | '
                             + " | ".join(str(item[k]) for k in ("joint_only_correct", "matched_clean_only_correct", "both_correct", "neither_correct")) + " |")
        mean = section["primary_seed_mean"]
        if mean["status"] == "complete":
            lo, hi = mean["ci95"]
            lines.extend(["", f'세 seed 평균 차이: **{100*mean["difference"]:+.2f}%p**, 95% 구간 [{100*lo:+.2f}, {100*hi:+.2f}]%p.'])
        else:
            lines.extend(["", f'세 seed 평균 차이: 대기 ({mean["completed_seed_pairs"]}/3 비교 완료).'])
        lines.append("")
    lines.extend(["## 과거 원문×2 대조 — epoch 10", "", "아래는 별도 과거 실행이며 동일 seed 대조의 반복으로 합치지 않는다.", "",
                  "| 기존 실행 | 정답 수/전체 |", "|---|---:|"])
    for name, item in report["historical_controls_epoch10"].items():
        lines.append(f"| {name} | {score(item)} |")
    lines.extend(["", "평균은 같은 4,183문항을 세 모델에서 평가한 정답률의 평균이다. "
                  "95% 구간은 같은 문항을 모든 seed에서 함께 1,000회 재표집한 결과이며 새로운 학습 seed의 불확실성은 포함하지 않는다.", "",
                  "모든 문항은 제공된 단일 cop 답안으로 채점한다. choice_type별 보조 집계는 JSON에 보존한다. "
                  "완료 표식과 전체 문항 ID·gold·정답 판정이 확인된 결과만 집계한다.", "",
                  "MedEinst는 진단명 매칭·형식·길이 제한 실패를 동반하므로 이 주 성능표에 합치지 않는다.", ""])
    invalid = [(f"epoch {epoch}/{name}", item["reason"]) for epoch, section in report["epochs"].items()
               for name, item in section["models"].items() if item["status"] == "invalid"]
    invalid.extend((name, item["reason"]) for name, item in {"public": report["public"], **report["historical_controls_epoch10"]}.items() if item["status"] == "invalid")
    if invalid:
        lines.extend(["## 검증 실패", ""] + [f"- {name}: {reason}" for name, reason in invalid] + [""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    with (root / ".zero_shot_summary.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        report = summarize(root)
        atomic_write(root / "ZERO_SHOT_RESULTS.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        atomic_write(root / "ZERO_SHOT_RESULTS.md", markdown(report))
    print(json.dumps({"output": str(root / "ZERO_SHOT_RESULTS.md"),
                      "primary_status": {epoch: item["primary_seed_mean"]["status"] for epoch, item in report["epochs"].items()}}))


if __name__ == "__main__":
    main()
