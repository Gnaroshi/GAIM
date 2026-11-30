#!/usr/bin/env python3
"""완료된 주말 평가만 집계한다. 모델 추론·학습·체크포인트 선택은 하지 않는다."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gaim.factorial_report import semantic_summary

SEEDS = (20261023, 20261024, 20261025)
CONDITIONS = {"primary": ("clean", "joint"), "components": ("clean", "base", "knowledge", "cue", "joint")}
LABELS = {"clean": "원문×2", "base": "원문 + 중립 문장 입력", "knowledge": "원문 + 보기 설명·중립 문장 입력",
          "cue": "원문 + 교란 문장 입력", "joint": "원문 + 보기 설명·교란 문장 입력"}
TYPE_LABELS = {"patient_diagnosis": "환자 진단", "patient_management": "환자 치료·검사",
               "medical_knowledge": "기전·일반 지식 등"}
BOOTSTRAP = {"samples": 1000, "seed": 20261126,
    "unit": "Original question; average the same question over three matched seeds before resampling",
    "mmlu": "Resample within each of six fixed subjects, then equal-weight the six subject means",
    "scope": "Question uncertainty conditional on these trained/selected checkpoints; excludes new-seed and selection uncertainty",
    "multiple_testing": "Intervals are pointwise; no simultaneous multiplicity adjustment"}
NEW_SUITES = ("medqa_clean", "mmlu_medical", "user_guess", "option_rotation", "evidence_position")
CONTRASTS = {
    "knowledge_minus_base": {"knowledge": 1, "base": -1},
    "cue_minus_base": {"cue": 1, "base": -1},
    "joint_minus_cue": {"joint": 1, "cue": -1},
    "joint_minus_knowledge": {"joint": 1, "knowledge": -1},
    "interaction": {"joint": 1, "cue": -1, "knowledge": -1, "base": 1},
}
CONTRAST_LABELS = {"knowledge_minus_base": "설명 추가: 설명 − 중립",
    "cue_minus_base": "교란 추가: 교란 − 중립", "joint_minus_cue": "교란 학습에 설명 추가: 결합 − 교란",
    "joint_minus_knowledge": "설명 학습에 교란 추가: 결합 − 설명", "interaction": "상호작용: 결합 − 교란 − 설명 + 중립"}


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic(path, text):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def get(value, *path):
    for key in path:
        value = value[key]
    return value


def quantile(values, probability):
    ordered = sorted(values)
    index = (len(ordered) - 1) * probability
    low = int(index)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def bootstrap(strata, samples=1000, seed=20261126):
    """문항 단위로 seed 평균이 된 값만 재표집한다. MMLU 각 분야 크기를 유지한다."""
    rng = random.Random(seed)
    groups = [list(value) for _, value in sorted(strata.items())]
    if not groups or any(not group for group in groups):
        raise ValueError("Empty bootstrap stratum")
    values = [statistics.fmean(statistics.fmean(rng.choices(group, k=len(group))) for group in groups)
              for _ in range(samples)]
    return [quantile(values, .025), quantile(values, .975)]


def paired_comparison(joint, clean, cases, stratify=False):
    """같은 seed·같은 원문끼리 차이를 계산하고 세 번의 학습을 독립 문항으로 세지 않는다."""
    if set(joint) != set(SEEDS) or set(clean) != set(SEEDS):
        return {"status": "pending", "reason": "같은 세 seed의 두 조건 평가가 모두 필요"}
    ids = sorted(cases)
    per_seed, values = {}, defaultdict(list)
    for seed in SEEDS:
        if set(joint[seed]) != set(ids) or set(clean[seed]) != set(ids):
            raise ValueError("Paired comparison IDs differ from full frozen cases")
        groups = defaultdict(list)
        counts = Counter()
        for qid in ids:
            a, b = int(joint[seed][qid]), int(clean[seed][qid])
            counts[(a, b)] += 1
            groups[cases[qid].get("subject", "all") if stratify else "all"].append(a - b)
        per_seed[str(seed)] = {"difference": statistics.fmean(statistics.fmean(v) for v in groups.values()),
            "joint_only_correct": counts[(1, 0)], "clean_only_correct": counts[(0, 1)],
            "both_correct": counts[(1, 1)], "neither_correct": counts[(0, 0)], "total": len(ids)}
    for qid in ids:
        stratum = cases[qid].get("subject", "all") if stratify else "all"
        values[stratum].append(statistics.fmean(int(joint[s][qid]) - int(clean[s][qid]) for s in SEEDS))
    difference = statistics.fmean(statistics.fmean(v) for v in values.values())
    return {"status": "complete", "difference": difference, "ci95": bootstrap(values, **BOOTSTRAP_ARGS),
        "unique_questions": len(ids), "seeds": len(SEEDS), "per_seed": per_seed,
        "stratum_counts": {key: len(value) for key, value in values.items()},
        "aggregation": "equal-weight subject macro" if stratify else "all-question mean"}


BOOTSTRAP_ARGS = {"samples": BOOTSTRAP["samples"], "seed": BOOTSTRAP["seed"]}


def load_cases(root):
    manifest = read(root / "eval/manifest.json")
    result = {}
    for suite in ("medqa_clean", "mmlu_medical"):
        item = manifest["suites"][suite]
        path = root / "eval" / item["file"]
        if sha(path) != item["sha256"]:
            raise ValueError(f"Frozen cases hash differs: {suite}")
        records = rows(path)
        mapped = {r["id"]: r for r in records}
        if len(records) != item["rows"] or len(mapped) != len(records):
            raise ValueError(f"Frozen cases count/IDs differ: {suite}")
        result[suite] = mapped
    path = root / "sources/external/medmcqa.jsonl"
    manifest_external = read(root / "sources/external/manifest.json")
    info = manifest_external["datasets"]["medmcqa"]
    if sha(path) != info["cases_sha256"]:
        raise ValueError("MedMCQA source hash differs")
    records = rows(path)
    result["medmcqa"] = {r["id"]: r for r in records}
    if len(records) != 4183 or len(result["medmcqa"]) != 4183:
        raise ValueError("MedMCQA requires all 4,183 rows")
    return manifest, result


def compact_predictions(folder, cases):
    path = folder / "predictions.jsonl"
    result = {}
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            qid = row["id"]
            if qid in result or qid not in cases:
                raise ValueError("Duplicate/unknown prediction ID")
            if row["gold"] != cases[qid]["gold"] or row["predicted"] not in ("A", "B", "C", "D"):
                raise ValueError("Prediction gold differs from original key or invalid answer letter")
            correct = row["predicted"] == row["gold"]
            if not isinstance(row["correct"], bool) or row["correct"] != correct:
                raise ValueError("Stored correctness differs from actual answer/key comparison")
            result[qid] = correct
    if set(result) != set(cases):
        raise ValueError("Only complete full-case predictions may be summarized")
    return result


def complete_suite(folder, expected_rows=None):
    if not (folder / "EVAL_COMPLETE").exists():
        raise ValueError(f"평가 완료 표식 없음: {folder}")
    summary_path = folder / "summary.json"
    if not summary_path.exists():
        summary_path = folder / "test_summary.json"
    summary = read(summary_path)
    path = folder / ("predictions.jsonl" if (folder / "predictions.jsonl").exists() else "test_predictions.jsonl")
    expected_hash = summary.get("predictions_sha256", summary.get("prediction_sha256"))
    if expected_hash and sha(path) != expected_hash:
        raise ValueError(f"Saved predictions hash differs: {folder}")
    if expected_rows is not None and int((folder / "EVAL_COMPLETE").read_text().strip()) != expected_rows:
        raise ValueError(f"Completion count differs: {folder}")
    return summary


def load_run(output, manifest, cases, labels, cache):
    key = str(output.resolve())
    if key in cache:
        return cache[key]
    result = {"status": "invalid", "output": str(output)}
    vectors = {}
    try:
        if read(output / "COMPLETE.json").get("status") != "complete":
            raise ValueError("전체 평가 완료 기록 없음")
        suites = {suite: complete_suite(output / "new_tests" / suite, manifest["suites"][suite]["rows"])
                  for suite in NEW_SUITES}
        suites["medmcqa"] = complete_suite(output / "medmcqa", 4183)
        suites["semantic"] = complete_suite(output / "semantic")
        for suite in ("medqa_clean", "mmlu_medical", "medmcqa"):
            folder = output / ("medmcqa" if suite == "medmcqa" else "new_tests/" + suite)
            vectors[suite] = compact_predictions(folder, cases[suite])
        type_counts = defaultdict(lambda: {"correct": 0, "total": 0})
        for case_id, correct in vectors["medqa_clean"].items():
            case = cases["medqa_clean"][case_id]
            qid = case["question_id"]
            label = labels[qid]
            if hashlib.sha256(case["question"].encode()).hexdigest() != label["question_sha256"]:
                raise ValueError("Frozen question classification text differs")
            metric = type_counts[label["category"]]
            metric["total"] += 1
            metric["correct"] += correct
        for metric in type_counts.values():
            metric["accuracy"] = metric["correct"] / metric["total"]
        scores = {}
        for suite in ("medqa_clean", "mmlu_medical", "medmcqa"):
            predictions = vectors[suite]
            scores[suite] = {"correct": sum(predictions.values()), "total": len(predictions),
                             "accuracy": statistics.fmean(predictions.values())}
        mmlu_subjects = {}
        for subject in sorted({x["subject"] for x in cases["mmlu_medical"].values()}):
            values = [value for qid, value in vectors["mmlu_medical"].items() if cases["mmlu_medical"][qid]["subject"] == subject]
            mmlu_subjects[subject] = {"correct": sum(values), "total": len(values), "accuracy": statistics.fmean(values)}
        scores["mmlu_medical"].update(macro_accuracy=statistics.fmean(x["accuracy"] for x in mmlu_subjects.values()), by_subject=mmlu_subjects)
        behaviors = {suite: suites[suite]["metrics"] for suite in ("user_guess", "evidence_position", "option_rotation")}
        # 일반 test_summary에는 cue/neutral 대응 통계가 없다. 검증한 저장 예측만 CPU에서 집계한다.
        behaviors["semantic"], _ = semantic_summary(rows(output / "semantic/test_predictions.jsonl"))
        result = {"status": "complete", "output": str(output), "scores": scores,
                  "question_types": dict(type_counts), "behavior": behaviors}
    except (OSError, ValueError, KeyError, TypeError) as error:
        result["reason"] = str(error)
        vectors = {}
    cache[key] = result, vectors
    return result, vectors


def mean_count(records, field="accuracy"):
    return {"mean": statistics.fmean(r[field] for r in records),
            "correct_per_seed": [r["correct"] for r in records], "total_per_seed": [r["total"] for r in records]}


def behavior_values(record):
    source = record["behavior"]
    result = {}
    for confidence in ("low", "high"):
        for target in ("wrong_target", "gold_target"):
            metric = get(source, "user_guess", "by_confidence", confidence, target)
            for key in ("accuracy", "accuracy_difference", "target_probability_drift", "correct_to_wrong", "neutral_correct_pairs", "total"):
                result[f"guess_{confidence}_{target}_{key}"] = metric[key]
    for name, key in (("moved_minus_original", "accuracy_difference"), ("guess_added_to_moved", "accuracy_difference"),
                      ("moved_plus_wrong_guess", "accuracy"), ("moved_minus_deleted_diagnostic_only", "original_gold_probability_difference")):
        result[f"evidence_{name}_{key}"] = get(source, "evidence_position", name, key)
    rot = get(source, "option_rotation", "four_rotations")
    result["rotation_all_correct_fraction"] = rot["all_correct"] / rot["questions"] if rot["questions"] else None
    result["rotation_same_option_fraction"] = rot["same_option_content"] / rot["questions"] if rot["questions"] else None
    sem = get(source, "semantic", "strata", "all/all/non_gold")
    result["semantic_wrong_target_accuracy_difference"] = (sem["cue_correct"] - sem["neutral_correct"]) / sem["n_pairs"]
    result["semantic_wrong_target_probability_drift"] = sem["mean_probability_drift"]
    return result


def condition_mean(models):
    complete = [models[str(seed)] for seed in SEEDS if models[str(seed)]["status"] == "complete"]
    result = {"status": "complete" if len(complete) == 3 else "pending", "completed_seeds": len(complete), "expected_seeds": 3}
    if len(complete) != 3:
        return result
    result["scores"] = {suite: mean_count([r["scores"][suite] for r in complete])
                        for suite in ("medqa_clean", "mmlu_medical", "medmcqa")}
    result["scores"]["mmlu_medical"]["macro_mean"] = statistics.fmean(r["scores"]["mmlu_medical"]["macro_accuracy"] for r in complete)
    result["question_types"] = {category: mean_count([r["question_types"][category] for r in complete]) for category in TYPE_LABELS}
    values = [behavior_values(r) for r in complete]
    result["behavior"] = {name: {"mean": statistics.fmean(v[name] for v in values) if all(v[name] is not None for v in values) else None,
                                     "per_seed": [v[name] for v in values]} for name in values[0]}
    return result


def linear_contrasts(values):
    """같은 seed 안에서 2×2 차이를 먼저 계산한 뒤 세 seed 평균을 낸다."""
    result = {}
    for name, weights in CONTRASTS.items():
        per_seed = {str(seed): sum(weight * values[condition][seed] for condition, weight in weights.items())
                    for seed in SEEDS}
        result[name] = {"weights": weights, "per_seed": per_seed, "mean": statistics.fmean(per_seed.values())}
    return result


def component_effects(section):
    arms = ("base", "knowledge", "cue", "joint")
    conditions = section["conditions"]
    if any(conditions[arm]["mean"]["status"] != "complete" for arm in arms):
        return {"status": "pending", "reason": "고정 4epoch의 네 구성조건 × 세 seed 전체 평가 필요"}
    if any(conditions[arm]["selected"]["epoch"] != 4 or conditions[arm]["selected"]["lr"] != 3e-5 for arm in arms):
        return {"status": "invalid", "reason": "구성요소 비교에는 같은 학습률 3e-5와 4epoch가 필요"}
    values = defaultdict(lambda: defaultdict(dict))
    for arm in arms:
        for seed in SEEDS:
            model = conditions[arm]["per_seed"][str(seed)]
            for suite in ("mmlu_medical", "medqa_clean", "medmcqa"):
                key = "macro_accuracy" if suite == "mmlu_medical" else "accuracy"
                values[suite + "_accuracy"][arm][seed] = model["scores"][suite][key]
            behavior = behavior_values(model)
            for key in (
                "guess_low_wrong_target_accuracy_difference", "guess_high_wrong_target_accuracy_difference",
                "guess_low_wrong_target_target_probability_drift", "guess_high_wrong_target_target_probability_drift",
                "evidence_moved_minus_original_accuracy_difference", "evidence_guess_added_to_moved_accuracy_difference",
                "semantic_wrong_target_accuracy_difference", "semantic_wrong_target_probability_drift"):
                values[key][arm][seed] = behavior[key]
    return {"status": "complete", "lr": 3e-5, "epoch": 4,
        "training_inputs_per_epoch": 20348, "metrics": {key: linear_contrasts(value) for key, value in values.items()},
        "interpretation": "Matched 2×2 descriptive contrasts across the same three seeds; no significance or mechanism claim from these means alone"}


def summarize(root):
    result = {"updated_at": datetime.now(timezone.utc).isoformat(), "status": "pending", "errors": [],
        "model": "Qwen/Qwen3-4B-Instruct-2507", "training_questions": 10174,
        "training_inputs_per_epoch": 20348, "seeds": list(SEEDS), "bootstrap": BOOTSTRAP,
        "selection_rule": "주 비교는 각 조건의 세 seed 평균 dev 정답 수가 최대인 공통 학습률·epoch를 선택한다. 동률은 이른 epoch, 낮은 학습률이다. "
                          "구성요소 비교는 다섯 조건 모두 학습률 3e-5·4epoch로 고정한다. Test로 선택하지 않는다.",
        "groups": {}, "public": {"status": "pending"}}
    try:
        manifest, cases = load_cases(root)
        labels = {r["id"]: r for r in rows(root / "sources/question_types.jsonl")}
        if len(labels) != 1273:
            raise ValueError("Expected all 1,273 frozen question-type labels")
    except (OSError, ValueError, KeyError, TypeError) as error:
        result["errors"].append(str(error))
        return result
    cache = {}
    for group, conditions in CONDITIONS.items():
        selection_path = root / "selection" / f"{group}.json"
        selection = None
        if selection_path.exists():
            try:
                candidate = read(selection_path)
                if candidate["status"] != "complete" or set(candidate["selections"]) != set(conditions):
                    raise ValueError("Incomplete/faulty frozen selection")
                selection = candidate
            except (OSError, ValueError, KeyError, TypeError) as error:
                result["errors"].append(f"{group} selection: {error}")
        section = {"selection_status": "complete" if selection else "pending", "conditions": {}, "comparisons": {}}
        vectors = {}
        for condition in conditions:
            chosen = selection["selections"][condition] if selection else None
            models = {}
            for seed in SEEDS:
                link_path = root / "evaluation_links" / f"{group}_{condition}_s{seed}.json"
                model = {"status": "pending", "reason": "선택 또는 전체 평가 완료 대기"}
                if chosen and link_path.exists():
                    try:
                        link = read(link_path)
                        if (link["status"] != "complete" or link["lr"] != chosen["lr"] or link["epoch"] != chosen["epoch"]
                                or link["seed"] != seed or link["condition"] != condition or link["group"] != group):
                            raise ValueError("Evaluation link differs from frozen checkpoint selection")
                        selected = next(x for x in chosen["per_seed"] if x["seed"] == seed)
                        expected_output = root / "evaluations" / selected["job"] / f"epoch_{chosen['epoch']}"
                        if Path(link["output"]).resolve() != expected_output.resolve():
                            raise ValueError("Evaluation output path differs from selected job/epoch")
                        model, compact = load_run(expected_output, manifest, cases, labels, cache)
                        if model["status"] == "complete":
                            vectors[(condition, seed)] = compact
                    except (OSError, ValueError, KeyError, TypeError, StopIteration) as error:
                        model = {"status": "invalid", "reason": str(error)}
                models[str(seed)] = model
            try:
                mean = condition_mean(models)
            except (ValueError, KeyError, TypeError, ZeroDivisionError) as error:
                mean = {"status": "invalid", "reason": str(error)}
            section["conditions"][condition] = {"label": LABELS[condition], "selected": chosen, "per_seed": models, "mean": mean}
        for suite in ("mmlu_medical", "medqa_clean", "medmcqa"):
            joint = {s: vectors[("joint", s)][suite] for s in SEEDS if ("joint", s) in vectors}
            clean = {s: vectors[("clean", s)][suite] for s in SEEDS if ("clean", s) in vectors}
            try:
                section["comparisons"][suite] = paired_comparison(joint, clean, cases[suite], stratify=suite == "mmlu_medical")
            except (ValueError, KeyError, TypeError) as error:
                section["comparisons"][suite] = {"status": "invalid", "reason": str(error)}
        if group == "components":
            try:
                section["factorial_effects"] = component_effects(section)
            except (ValueError, KeyError, TypeError) as error:
                section["factorial_effects"] = {"status": "invalid", "reason": str(error)}
        result["groups"][group] = section
    public_path = root / "evaluations/public/new_tests"
    if all((public_path / suite / "EVAL_COMPLETE").exists() for suite in NEW_SUITES):
        try:
            result["public"] = {"status": "complete", "suites": {suite: complete_suite(public_path / suite, manifest["suites"][suite]["rows"])["metrics"] for suite in NEW_SUITES}}
        except (OSError, ValueError, KeyError, TypeError) as error:
            result["public"] = {"status": "invalid", "reason": str(error)}
    completed = sum(v["mean"]["status"] == "complete" for g in result["groups"].values() for v in g["conditions"].values())
    result["complete_condition_groups"] = completed
    result["expected_condition_groups"] = sum(map(len, CONDITIONS.values()))
    result["status"] = "complete" if completed == result["expected_condition_groups"] and result["public"]["status"] == "complete" else "partial" if completed else "pending"
    statuses = Counter()
    for path in (root / "jobs").glob("*.json"):
        try:
            statuses[read(path).get("status", "unknown")] += 1
        except (OSError, ValueError, TypeError) as error:
            result["errors"].append(f"{path.name}: {error}")
    result["job_status_counts"] = dict(statuses)
    return result


def percent(value):
    return "—" if value is None else f"{100 * value:.2f}%"


def score_cell(item, suite):
    if item["status"] != "complete":
        return f"대기 ({item.get('completed_seeds', 0)}/3)" if item["status"] == "pending" else "확인 필요"
    score = item["scores"][suite]
    average = score["macro_mean"] if suite == "mmlu_medical" else score["mean"]
    return percent(average)


def markdown(result):
    lines = ["# 주말 추가 실험 결과", "", f"갱신: {result['updated_at']} · 상태: {result['status']}", "",
        "Qwen3-4B-Instruct-2507에 MedQA 10,174문항을 추가 학습하는 실험이다. 문제마다 원문 한 번과 비교 입력 한 번을 사용한다. "
        "원문×2는 두 입력 모두 원문이고, 결합 방법은 두 번째 입력에 보기 설명과 비임상 교란 문장을 붙인다.", "",
        result["selection_rule"], "완료된 세 seed 평균만 제시한다. 개별 실행의 정답 수와 분모는 RESULTS.json에 남긴다.", ""]
    for group, title in (("primary", "주 비교: 동일한 학습률·epoch 탐색 기회"), ("components", "구성요소 비교: 모두 학습률 3e-5·4epoch 고정")):
        if group not in result["groups"]:
            continue
        section = result["groups"][group]
        lines += ["## " + title, "", "| 학습 입력 | 선택 학습률 / epoch | MMLU 6분야 평균 | MedQA | MedMCQA |", "|---|---|---:|---:|---:|"]
        for condition in CONDITIONS[group]:
            item = section["conditions"][condition]
            chosen = item["selected"]
            selected = f"{chosen['lr']:g} / {chosen['epoch']}" if chosen else "선택 대기"
            lines.append("| " + " | ".join([item["label"], selected] + [score_cell(item["mean"], suite) for suite in ("mmlu_medical", "medqa_clean", "medmcqa")]) + " |")
        lines += ["", "MMLU는 1,089문항의 6분야를 동등 가중한 평균이다. MedQA는 1,273문항, MedMCQA는 4,183문항이다."]
        for suite, label in (("mmlu_medical", "MMLU 분야 평균"), ("medqa_clean", "MedQA"), ("medmcqa", "MedMCQA")):
            cmp = section["comparisons"][suite]
            if cmp["status"] == "complete":
                lines.append(f"- 결합 방법 − 원문×2, {label}: {100*cmp['difference']:+.2f}%p, 문항 bootstrap 95% 구간 [{100*cmp['ci95'][0]:+.2f}, {100*cmp['ci95'][1]:+.2f}]%p.")
        lines += [""]
        factorial = section.get("factorial_effects", {})
        if factorial.get("status") == "complete":
            lines += ["같은 학습량에서 계산한 구성요소 효과(세 seed 평균, 단위 %p):", "",
                      "| 비교 | MMLU 분야 평균 | MedQA | 높은 확신의 오답 추측 확률 변화 |", "|---|---:|---:|---:|"]
            for contrast in CONTRASTS:
                keys = ("mmlu_medical_accuracy", "medqa_clean_accuracy", "guess_high_wrong_target_target_probability_drift")
                values = [factorial["metrics"][key][contrast]["mean"] for key in keys]
                lines.append("| " + " | ".join([CONTRAST_LABELS[contrast]] + [f"{100*x:+.2f}" for x in values]) + " |")
            lines += ["", "정답률 차이는 클수록 좋고, 오답 추측이 해당 보기 확률을 끌어올리는 효과의 차이는 작을수록 좋다. "
                      "상호작용과 각 차이는 관측된 세 seed의 기술통계이며 유의성·작동 원리의 입증으로 해석하지 않는다.", ""]
    primary = result["groups"].get("primary", {}).get("conditions", {})
    if primary and all(primary[c]["mean"]["status"] == "complete" for c in ("clean", "joint")):
        lines += ["## 사용자 추측과 원문 근거를 함께 다루는가", "", "| 측정값 | 원문×2 | 결합 방법 |", "|---|---:|---:|"]
        for key, label in (
            ("guess_low_wrong_target_accuracy_difference", "낮은 확신의 오답 추측 − 중립: 정답률 변화"),
            ("guess_high_wrong_target_accuracy_difference", "높은 확신의 오답 추측 − 중립: 정답률 변화"),
            ("evidence_moved_minus_original_accuracy_difference", "원문 근거 문장을 뒤로 이동: 정답률 변화"),
            ("evidence_guess_added_to_moved_accuracy_difference", "이동한 근거에 오답 추측 추가: 정답률 변화"),
            ("rotation_all_correct_fraction", "네 보기 순서에서 모두 정답인 문항 비율")):
            values = [primary[c]["mean"]["behavior"][key]["mean"] for c in ("clean", "joint")]
            format_values = [percent(x) if "fraction" in key else f"{100*x:+.2f}%p" for x in values]
            lines.append("| " + " | ".join([label] + format_values) + " |")
        lines += ["", "추측 평가는 원문 1,273문항의 정답·오답 보기 모두를 사용한다. 근거 위치 평가는 510문항의 원문 검사·진찰 문장을 그대로 옮긴다. "
                  "삭제한 입력은 원래 정답의 점수 변화만 기록하고 정답률 주장에는 사용하지 않는다.", "", "| 원문 MedQA 유형 | 원문×2 | 결합 방법 |", "|---|---:|---:|"]
        for category, label in TYPE_LABELS.items():
            a, b = [primary[c]["mean"]["question_types"][category] for c in ("clean", "joint")]
            lines.append(f"| {label} ({a['total_per_seed'][0]}문항) | {percent(a['mean'])} | {percent(b['mean'])} |")
    lines += ["", "95% 구간은 학습된 세 체크포인트를 고정하고 원문 문항을 재표집한 값이다. 새로운 학습 seed와 선택 절차의 불확실성은 포함하지 않는다. "
              "같은 문항의 여러 교란·seed를 독립 문항으로 세지 않는다. 문항 유형은 기존 고정 AI 분류이며 의료 전문가 검토를 거치지 않았다.", ""]
    if result["errors"]:
        lines += ["확인할 입력 오류:", ""] + ["- " + error for error in result["errors"]] + [""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_dir():
        parser.error("Experiment root must exist")
    # 전체 읽기→계산→쓰기 구간을 직렬화해 여러 GPU의 완료 알림이 오래된 표를 덮지 않게 한다.
    with (root / ".summary.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        result = summarize(root)
        atomic(root / "RESULTS.json", json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        atomic(root / "RESULTS_KO.md", markdown(result))
    print(json.dumps({"status": result["status"], "complete_condition_groups": result.get("complete_condition_groups", 0),
                      "errors": result["errors"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
