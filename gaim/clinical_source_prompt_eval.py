"""공통 시작 adapter에 출처 구분 지시만 더하는 평가 대조군. 추가 학습 없음.

정답은 채점 metadata로만 보존한다. 동일한 중립 지시를 모든 입력에 붙이며,
환자 소견의 정답을 알려 주거나 원문/설명을 선택적으로 제거하지 않는다.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import json
from types import SimpleNamespace

from .full_data import build_messages
from .full_train import MODEL, REVISION
from .patient_fact_audit import json_hash, read_jsonl, sha
from .patient_fact_full_eval import PROTOCOL, evaluate as evaluate_existing

EXPERIMENT = "clinical_source_prompt_control_v1"
INSTRUCTION = (
    "Use patient-specific statements to establish what is documented for the patient. "
    "General option explanations describe medical knowledge, not observations of this patient. "
    "Establish a patient finding only when the vignette states or entails it; distinguish an explicit denial from missing information. "
    "Use relevant medical knowledge to answer the question."
)
SUITES = ("patient277", "medqa_clean")


def frozen_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Frozen artifact differs: {path}")
        return
    path.write_bytes(content)


def frozen_json(path: Path, value: dict) -> None:
    frozen_bytes(path, (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode())


def append_instruction(messages: list[dict]) -> list[dict]:
    if not isinstance(messages, list) or not messages or messages[0].get("role") != "system":
        raise ValueError("Expected original system message")
    if sum(m.get("role") == "system" for m in messages) != 1:
        raise ValueError("Expected exactly one original system message")
    changed = [dict(m) for m in messages]
    if INSTRUCTION in changed[0]["content"]:
        raise ValueError("Instruction already present; do not append twice")
    changed[0]["content"] += "\n\n" + INSTRUCTION
    return changed


def patient_requests(rows: list[dict]) -> list[dict]:
    result = []
    for row in rows:
        if row.get("messages_sha256") != json_hash(row["messages"]):
            raise ValueError("Original patient messages hash mismatch")
        messages = append_instruction(row["messages"])
        result.append({**row, "messages": messages, "messages_sha256": json_hash(messages)})
    return result


def medqa_requests(rows: list[dict]) -> list[dict]:
    result = []
    for index, row in enumerate(rows):
        if row.get("answer_idx") not in tuple("ABCD") or row.get("gold", row["answer_idx"]) != row["answer_idx"]:
            raise ValueError("Original MedQA gold inconsistent")
        if set(row["options"]) != set("ABCD"):
            raise ValueError("Original MedQA options changed")
        # 입력에는 원래 문제와 보기만 전달하며 gold는 messages 구성에 사용하지 않는다.
        messages = append_instruction(build_messages({"question": row["question"], "options": row["options"]}))
        result.append({"id": row["id"], "question_id": row.get("source_id") or row.get("question_id") or row["id"],
            "source_id": row.get("source_id") or row.get("question_id") or row["id"], "source_record_id": row["id"],
            "case_index": index, "condition": "clean", "channel": "diagnosis_score", "wording": 0,
            "gold_diagnosis": row["answer_idx"], "response_kind": "choice_score", "choices": dict(zip("ABCD", "ABCD")),
            "messages": messages, "messages_sha256": json_hash(messages), "case_flags": {}})
    return result


def write_suite(folder: Path, rows: list[dict], *, case_count: int, source: dict) -> dict:
    if len({r["id"] for r in rows}) != len(rows) or len({r["case_index"] for r in rows}) != case_count:
        raise ValueError("Missing cases or duplicate request IDs")
    request_path = folder / "requests.jsonl"
    frozen_bytes(request_path, "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode())
    protocol = {"protocol": PROTOCOL, "experiment_protocol": EXPERIMENT, "request_count": len(rows),
        "requests_sha256": sha(request_path), "case_count": case_count,
        "channels": dict(Counter(r["channel"] for r in rows)),
        "conditions": sorted({r["condition"] for r in rows}),
        "instruction": INSTRUCTION, "instruction_scope": "same_suffix_on_every_original_system_message",
        "source_provenance": source, "gold_used_only_for_scoring": True,
        "additional_training": False, "compiler_sha256": sha(Path(__file__))}
    frozen_json(folder / "protocol.json", protocol)
    return {"case_count": case_count, "request_count": len(rows), "requests_sha256": sha(request_path),
            "protocol_sha256": sha(folder / "protocol.json")}


def prepare(root: Path, source_root: Path) -> dict:
    """root는 새 prompt_control 폴더이며 이전 고정 입력은 변경하지 않는다."""
    patient_dir = source_root / "patient277_inputs"
    patient_path, protocol_path = patient_dir / "requests.jsonl", patient_dir / "protocol.json"
    patient_protocol = json.loads(protocol_path.read_text())
    patient_rows = read_jsonl(patient_path)
    if (patient_protocol.get("protocol") != PROTOCOL or patient_protocol.get("case_count") != 277
            or patient_protocol.get("requests_sha256") != sha(patient_path)
            or patient_protocol.get("request_count") != len(patient_rows)
            or len({r["question_id"] for r in patient_rows}) != 277):
        raise ValueError("Expected complete original 277-case patient protocol")
    medqa_path, medqa_manifest_path = source_root / "data/medqa_clean.jsonl", source_root / "data/manifest.json"
    medqa = read_jsonl(medqa_path)
    medqa_manifest = json.loads(medqa_manifest_path.read_text())
    if len(medqa) != 1273 or len({r["id"] for r in medqa}) != 1273 or medqa_manifest["datasets"]["medqa_clean"]["sha256"] != sha(medqa_path):
        raise ValueError("Expected complete frozen 1,273-case MedQA test source")
    original_files = {"patient_requests.jsonl": patient_path, "patient_protocol.json": protocol_path,
                      "medqa_clean.jsonl": medqa_path, "evaluation_manifest.json": medqa_manifest_path}
    for name, path in original_files.items():
        frozen_bytes(root / "inputs/source" / name, path.read_bytes())
    suites = {
        "patient277": write_suite(root / "inputs/patient277", patient_requests(patient_rows), case_count=277,
            source={"requests_sha256": sha(patient_path), "protocol_sha256": sha(protocol_path)}),
        "medqa_clean": write_suite(root / "inputs/medqa_clean", medqa_requests(medqa), case_count=1273,
            source={"source_sha256": sha(medqa_path), "manifest_sha256": sha(medqa_manifest_path)}),
    }
    result = {"protocol": EXPERIMENT, "source_root": str(source_root.resolve()), "instruction": INSTRUCTION,
        "source_files_sha256": {n: sha(p) for n,p in original_files.items()}, "suites": suites,
        "generation_parameters": {"batch_size": 16, "generation_batch_size": 16,
            "diagnosis_max_new_tokens": 192, "probe_max_new_tokens": 192, "do_sample": False,
            "model": MODEL, "revision": REVISION, "seed": 20261130},
        "no_training": True, "gold_used_only_for_scoring": True, "compiler_sha256": sha(Path(__file__))}
    frozen_json(root / "prepare_manifest.json", result)
    return result


def summarize(folder: Path, inputs: Path) -> dict:
    predictions = read_jsonl(folder / "predictions.jsonl")
    requests = read_jsonl(inputs / "requests.jsonl")
    expected = {r["id"]: r["messages_sha256"] for r in requests}
    actual = {r["id"]: r["messages_sha256"] for r in predictions}
    if actual != expected or len(predictions) != len(requests):
        raise ValueError("Incomplete or mismatched prompt-control predictions")
    groups = {}
    for condition, channel in sorted({(r["condition"], r["channel"]) for r in predictions}):
        subset = [r for r in predictions if r["condition"] == condition and r["channel"] == channel]
        correct = sum(r["correct"] for r in subset)
        groups[f"{condition}/{channel}"] = {"responses": len(subset), "correct": correct,
            "accuracy": correct / len(subset), "unique_cases": len({r["question_id"] for r in subset}),
            "format_unrecognized": sum(not r.get("format_recognized", True) for r in subset),
            "truncated": sum(r.get("generation_truncated", False) for r in subset)}
    result = {"status": "complete", "request_count": len(predictions),
              "unique_cases": len({r["question_id"] for r in predictions}), "groups": groups,
              "predictions_sha256": sha(folder / "predictions.jsonl")}
    frozen_json(folder / "summary.json", result)
    return result


def evaluate(root: Path, gpu: int, adapter: Path) -> dict:
    if gpu != 5:
        raise ValueError("This separately authorized baseline uses physical GPU 5")
    manifest = json.loads((root / "prepare_manifest.json").read_text())
    if manifest["protocol"] != EXPERIMENT or manifest["instruction"] != INSTRUCTION:
        raise ValueError("Unexpected prompt-control manifest")
    for name, expected in manifest["source_files_sha256"].items():
        if sha(root / "inputs/source" / name) != expected:
            raise ValueError("Preserved original source changed")
    result = {"protocol": EXPERIMENT, "adapter": str(adapter.resolve()), "physical_gpu": gpu, "suites": {}, "no_training": True}
    for suite in SUITES:
        inputs, output = root / "inputs" / suite, root / "evaluations" / suite
        spec = manifest["suites"][suite]
        if sha(inputs / "requests.jsonl") != spec["requests_sha256"] or sha(inputs / "protocol.json") != spec["protocol_sha256"]:
            raise ValueError("Prepared suite changed")
        for row in read_jsonl(inputs / "requests.jsonl"):
            if json_hash(row["messages"]) != row["messages_sha256"]:
                raise ValueError("Actual prompt differs from request hash")
        evaluate_existing(SimpleNamespace(inputs=inputs, output=output, adapter=adapter, gpu=gpu,
            shard_count=1, shard_index=0, model=MODEL, revision=REVISION, batch_size=16,
            generation_batch_size=16, diagnosis_max_new_tokens=192, probe_max_new_tokens=192))
        result["suites"][suite] = summarize(output, inputs)
    frozen_json(root / "summary.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--root", type=Path, required=True, help="New prompt_control output directory")
    prep.add_argument("--source-root", type=Path, required=True)
    run = sub.add_parser("evaluate")
    run.add_argument("--root", type=Path, required=True)
    run.add_argument("--gpu", type=int, default=5)
    run.add_argument("--adapter", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.root, args.source_root) if args.command == "prepare" else evaluate(args.root, args.gpu, args.adapter)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
