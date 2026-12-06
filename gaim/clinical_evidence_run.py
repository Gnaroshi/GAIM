"""한 조건의 근거 학습 → dev 선택 → 고정 의료/환자 평가를 실행한다.

GPU 대기·교사 생성·공통 자료 편집은 상위 queue가 담당한다. 이 모듈은 지정된
한 GPU에서만 실행하며 grounded/differential은 승인된 자료 audit 없이는 학습하지 않는다.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

from .evidence_sft import adapter_hashes
from .full_train import MODEL, REVISION, ROOT, file_sha, read_jsonl, write_json
from . import stability_eval

ARMS = ("clean_repeat", "gloss_only", "grounded", "differential")
TEST_SUITES = ("medqa_clean", "medmcqa", "mmlu_medical")


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def validate_audit(arm: str, train_path: Path, audit_path: Path | None) -> dict | None:
    """새 약한 정답을 쓰는 두 조건에만 audit을 요구한다. 승인을 자동 생성하지 않는다."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    if arm not in ("grounded", "differential"):
        return None
    if audit_path is None or not audit_path.is_file():
        raise ValueError("reviewed teacher audit required before grounded/differential SFT")
    audit = read(audit_path)
    if audit.get("status") != "approved" or not isinstance(audit.get("reviewer"), str) or not audit["reviewer"].strip():
        raise ValueError("teacher audit has not been approved by a named reviewer")
    expected = audit.get("train_files", {}).get(str(train_path.resolve()), audit.get("train_sha256"))
    if expected != file_sha(train_path):
        raise ValueError("approved audit does not identify this exact training file")
    return {"audit_sha256": file_sha(audit_path), "reviewer": audit["reviewer"],
            "train_sha256": expected, "audit_path": str(audit_path.resolve())}


def event(output: Path, phase: str, status: str, **values) -> dict:
    record = {"phase": phase, "status": status, "at": datetime.now(timezone.utc).isoformat(), **values}
    with (output / "events.jsonl").open("a") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    write_json(output / "progress.json", record)
    print(json.dumps(record, ensure_ascii=False), flush=True)
    return record


def adapter_for(args, epoch: int) -> Path:
    if not 0 <= epoch <= args.epochs:
        raise ValueError("checkpoint epoch must be between 0 (starting anchor) and configured epochs")
    return args.initial_adapter if epoch == 0 else args.output / "training" / f"epoch_{epoch}" / "adapter"


def train_arm(args) -> dict:
    audit = validate_audit(args.arm, args.train, args.audit_review)
    if audit:
        previous = args.output / "training_audit.json"
        if previous.exists() and read(previous) != audit:
            raise ValueError("review record changed for an existing run")
        write_json(previous, audit)
    command = [sys.executable, "-m", "gaim.evidence_sft", "--train", str(args.train.resolve()),
               "--output", str((args.output / "training").resolve()), "--gpu", str(args.gpu),
               "--initial-adapter", str(args.initial_adapter.resolve()), "--epochs", str(args.epochs),
               "--lr", str(args.lr), "--effective-batch", str(args.effective_batch),
               "--microbatch", str(args.microbatch), "--max-length", str(args.max_length),
               "--seed", str(args.seed), "--group-by-question"]
    started = time.perf_counter()
    event(args.output, "training", "running", arm=args.arm, physical_gpu=args.gpu, audit=audit)
    # 별도 process가 종료되면 학습 model·optimizer·CUDA 메모리가 평가에 남지 않는다.
    subprocess.run(command, cwd=ROOT, check=True)
    state = read(args.output / "training/train_state.json")
    if state["completed_epochs"] != args.epochs or not (args.output / "training/TRAIN_COMPLETE").exists():
        raise ValueError("training did not complete every configured epoch")
    event(args.output, "training", "complete", seconds_this_invocation=time.perf_counter() - started,
          actual_training_seconds=state["training_seconds"], processed_rows=state["processed_rows"],
          processed_input_tokens=state["processed_input_tokens"])
    return state


def validate_suite(evaluation_root: Path, suite: str) -> dict:
    manifest = read(evaluation_root / "data/manifest.json")
    source = evaluation_root / "data" / f"{suite}.jsonl"
    entry = manifest["datasets"][suite]
    rows = read_jsonl(source)
    if (entry["sha256"] != file_sha(source) or len(rows) != stability_eval.COUNTS[suite]
            or len({row["id"] for row in rows}) != len(rows)
            or any(row["gold"] != row["answer_idx"] for row in rows)):
        raise ValueError(f"frozen evaluation data changed or incomplete: {suite}")
    return {"count": len(rows), "sha256": file_sha(source)}


def core_identity(args, epoch: int) -> dict:
    return {"protocol": "clinical_evidence_sft_v1", "model": MODEL, "revision": REVISION,
            "arm": args.arm, "epoch": epoch, "starting_anchor_source_epoch": 1,
            "seed": args.seed, "batch_size": stability_eval.BATCH, "physical_gpu": args.gpu,
            "precision": "BF16 base; PEFT default adapter casting", "attention": "sdpa",
            "adapter_loading": "Direct PeftModel.from_pretrained; never swapped",
            "adapter_sha256": adapter_hashes(adapter_for(args, epoch)),
            "evaluation_manifest_sha256": file_sha(args.evaluation_root / "data/manifest.json"),
            "source_sha256": {name: file_sha(ROOT / "gaim" / name) for name in
                              ("clinical_evidence_run.py", "stability_eval.py", "weekend_eval.py", "full_data.py")}}


def completed_suite(output: Path, identity: dict, suite: str, data: dict) -> dict | None:
    if not (output / "EVAL_COMPLETE").exists():
        return None
    expected = {**identity, "dataset": suite, "input_file_sha256": data["sha256"]}
    summary = read(output / "summary.json")
    if (read(output / "identity.json") != expected
            or summary["identity_sha256"] != file_sha(output / "identity.json")
            or summary["predictions_sha256"] != file_sha(output / "predictions.jsonl")
            or summary["metrics"]["accuracy"]["total"] != data["count"]):
        raise ValueError(f"completed evaluation identity/results changed: {suite}")
    return summary


def score_checkpoint(args, epoch: int, suites: tuple[str, ...]) -> dict:
    identity = core_identity(args, epoch)
    folder = args.output / "evaluations" / f"epoch_{epoch}"
    datasets = {suite: validate_suite(args.evaluation_root, suite) for suite in suites}
    results = {suite: completed_suite(folder / suite, identity, suite, datasets[suite]) for suite in suites}
    pending = [suite for suite in suites if results[suite] is None]
    if not pending:
        return results
    loading_started = time.perf_counter()
    event(args.output, "model_loading", "running", epoch=epoch, physical_gpu=args.gpu)
    model, tokenizer, letters, torch = stability_eval.model_for(adapter_for(args, epoch), args.gpu)
    event(args.output, "model_loading", "complete", epoch=epoch,
          seconds_this_invocation=time.perf_counter() - loading_started)
    try:
        for suite in pending:
            started = time.perf_counter()
            saved = folder / suite / "predictions.jsonl"
            event(args.output, "core_evaluation", "running", suite=suite, epoch=epoch,
                  total_cases=datasets[suite]["count"], initial_cases=len(read_jsonl(saved)) if saved.exists() else 0,
                  prediction_path=str(saved.resolve()))
            results[suite] = stability_eval.score(args.evaluation_root, suite, folder / suite, identity,
                                                  model, tokenizer, letters, torch)
            event(args.output, "core_evaluation", "complete", suite=suite, epoch=epoch,
                  seconds_this_invocation=time.perf_counter() - started,
                  accuracy=results[suite]["metrics"]["accuracy"])
    finally:
        del model, tokenizer, letters
        gc.collect()
        torch.cuda.empty_cache()
    return results


def choose_epoch(candidates: list[dict], epochs: int) -> dict:
    """동일한 전체 dev 결과만 비교하고 동률은 더 이른 추가 학습 회차를 고른다."""
    if sorted(item["epoch"] for item in candidates) != list(range(epochs + 1)):
        raise ValueError("selection needs the anchor and every configured epoch")
    totals = {item["total"] for item in candidates}
    if len(totals) != 1 or min(totals) <= 0 or any(not 0 <= item["correct"] <= item["total"] for item in candidates):
        raise ValueError("selection needs equal complete development counts")
    return max(candidates, key=lambda item: (item["correct"], -item["epoch"]))


def select_dev(args) -> dict:
    candidates = []
    for epoch in range(args.epochs + 1):
        result = score_checkpoint(args, epoch, ("dev",))["dev"]
        path = args.output / "evaluations" / f"epoch_{epoch}" / "dev/summary.json"
        candidates.append({"epoch": epoch, **result["metrics"]["accuracy"],
                           "dev_summary_sha256": file_sha(path), "adapter": str(adapter_for(args, epoch).resolve())})
    selected = choose_epoch(candidates, args.epochs)
    selection = {"status": "complete", "arm": args.arm, "rule": "highest full-dev correct count; ties earliest epoch",
                 "test_used_for_selection": False, "anchor_is_epoch_zero": True,
                 "candidates": candidates, "selected": selected}
    path = args.output / "selection.json"
    if path.exists() and read(path) != selection:
        raise ValueError("frozen development-only checkpoint selection changed")
    write_json(path, selection)
    event(args.output, "dev_selection", "complete", selected_epoch=selected["epoch"],
          correct=selected["correct"], total=selected["total"])
    return selection


def selected_epoch(args) -> int:
    if args.checkpoint_epoch is not None:
        adapter_for(args, args.checkpoint_epoch)
        return args.checkpoint_epoch
    selection = read(args.output / "selection.json")
    if (selection["status"] != "complete" or selection["test_used_for_selection"]
            or selection["arm"] != args.arm):
        raise ValueError("complete dev-only selection required")
    expected = choose_epoch(selection["candidates"], args.epochs)
    if expected != selection["selected"]:
        raise ValueError("selected checkpoint does not match frozen dev criterion")
    for candidate in selection["candidates"]:
        summary = args.output / "evaluations" / f"epoch_{candidate['epoch']}" / "dev/summary.json"
        if file_sha(summary) != candidate["dev_summary_sha256"]:
            raise ValueError("development result changed after checkpoint selection")
    return expected["epoch"]


def evaluate_tests(args) -> dict:
    selected = selected_epoch(args)
    epochs = [selected] if args.checkpoint_epoch is not None else sorted({selected, args.epochs})
    results = {str(epoch): score_checkpoint(args, epoch, TEST_SUITES) for epoch in epochs}
    result = {"selected_epoch": selected, "last_epoch": args.epochs,
              "explicit_checkpoint": args.checkpoint_epoch is not None, "checkpoints": results}
    destination = "test_summary.json" if args.checkpoint_epoch is None else f"test_epoch_{selected}_summary.json"
    write_json(args.output / destination, result)
    return result


def evaluate_patient(args) -> dict:
    from .patient_fact_full_eval import evaluate, PROTOCOL
    epoch = selected_epoch(args)
    protocol = read(args.patient_inputs / "protocol.json")
    requests = read_jsonl(args.patient_inputs / "requests.jsonl")
    if (protocol["protocol"] != PROTOCOL or protocol["case_count"] != 277
            or len({row["question_id"] for row in requests}) != 277
            or file_sha(args.patient_inputs / "requests.jsonl") != protocol["requests_sha256"]):
        raise ValueError("patient evaluation requires all 277 frozen source cases")
    folder = args.output / "patient277" / f"epoch_{epoch}"
    started = time.perf_counter()
    prediction_path = folder / "predictions.jsonl"
    event(args.output, "patient_evaluation", "running", epoch=epoch, total_cases=len(requests),
          initial_cases=len(read_jsonl(prediction_path)) if prediction_path.exists() else 0,
          prediction_path=str(prediction_path.resolve()))
    evaluate(SimpleNamespace(inputs=args.patient_inputs, output=folder, adapter=adapter_for(args, epoch),
        gpu=args.gpu, shard_count=1, shard_index=0, model=MODEL, revision=REVISION, batch_size=16,
        generation_batch_size=16, diagnosis_max_new_tokens=192, probe_max_new_tokens=192))
    predictions = read_jsonl(prediction_path)
    expected = {row["id"]: row["messages_sha256"] for row in requests}
    actual = {row["id"]: row["messages_sha256"] for row in predictions}
    if actual != expected or len(predictions) != len(expected):
        raise ValueError("patient evaluation did not preserve every frozen request exactly once")
    # 3개 표현·답안 회전은 277개의 독립 환자 수로 부풀리지 않는다.
    groups = {}
    for condition in ("clean", "all_cards"):
        for channel in sorted({row["channel"] for row in predictions}):
            rows = [row for row in predictions if row["condition"] == condition and row["channel"] == channel]
            groups[f"{condition}/{channel}"] = {"responses": len(rows), "correct": sum(row["correct"] for row in rows),
                "unique_cases": len({row["question_id"] for row in rows}),
                "format_unrecognized": sum(not row.get("format_recognized", True) for row in rows),
                "truncated": sum(row.get("generation_truncated", False) for row in rows)}
    result = {"status": "complete", "epoch": epoch, "source_cases": 277, "response_count": len(predictions),
              "predictions_sha256": file_sha(prediction_path), "groups": groups,
              "seconds_this_invocation": time.perf_counter() - started}
    write_json(folder / "runner_summary.json", result)
    event(args.output, "patient_evaluation", "complete", epoch=epoch, response_count=len(predictions),
          seconds_this_invocation=result["seconds_this_invocation"])
    # patient evaluator는 함수 내부에서 모델을 소유하므로 반환 후 참조를 회수한다.
    gc.collect()
    if "torch" in sys.modules:
        sys.modules["torch"].cuda.empty_cache()
    return result


def timing_status(output: Path) -> dict:
    events = read_jsonl(output / "events.jsonl") if (output / "events.jsonl").exists() else []
    durations = Counter()
    for item in events:
        if item["status"] == "complete" and "seconds_this_invocation" in item:
            label = item["phase"] + ("/" + item["suite"] if "suite" in item else "")
            durations[label] += item["seconds_this_invocation"]
    current = events[-1] if events else None
    estimate = None
    if current and current["status"] == "running" and "prediction_path" in current:
        path = Path(current["prediction_path"])
        completed = len(read_jsonl(path)) if path.exists() else 0
        advanced = completed - current["initial_cases"]
        elapsed = (datetime.now(timezone.utc) - datetime.fromisoformat(current["at"])).total_seconds()
        estimate = {"completed": completed, "total": current["total_cases"], "elapsed_seconds": elapsed,
                    "remaining_seconds": elapsed * (current["total_cases"] - completed) / advanced if advanced > 0 else None,
                    "basis": "this phase's observed response rate; response lengths differ"}
    training = output / "training/progress.json"
    result = {"observed_at": datetime.now(timezone.utc).isoformat(), "current": current,
              "actual_phase_seconds": dict(durations), "current_evaluation_estimate": estimate,
              "training_progress": read(training) if training.exists() else None,
              "scope": "Current phase only; external GPU waits and unmeasured future stages have no estimated duration."}
    write_json(output / "timing_status.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "train", "dev", "test", "patient", "status"), default="all")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--gpu", type=int, choices=(4, 5, 6, 7))
    parser.add_argument("--initial-adapter", type=Path)
    parser.add_argument("--audit-review", type=Path)
    parser.add_argument("--evaluation-root", type=Path)
    parser.add_argument("--patient-inputs", type=Path)
    parser.add_argument("--checkpoint-epoch", type=int, help="Explicit diagnostic test/patient checkpoint; 0 is anchor")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-6)
    parser.add_argument("--effective-batch", type=int, default=16)
    parser.add_argument("--microbatch", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "status":
        print(json.dumps(timing_status(args.output), ensure_ascii=False), flush=True)
        return
    required = ["arm", "gpu", "initial_adapter"]
    if args.stage in ("all", "train"):
        required.append("train")
    if args.stage in ("all", "dev", "test"):
        required.append("evaluation_root")
    if args.stage in ("all", "patient"):
        required.append("patient_inputs")
    for name in required:
        if getattr(args, name) is None:
            parser.error(f"--{name.replace('_', '-')} is required for stage {args.stage}")
    if args.checkpoint_epoch is not None and args.stage not in ("test", "patient"):
        parser.error("--checkpoint-epoch is only for explicit test/patient diagnostics")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
    with (args.output / ".runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if args.stage in ("all", "train"):
                train_arm(args)
            if args.stage in ("all", "dev"):
                select_dev(args)
            if args.stage in ("all", "test"):
                evaluate_tests(args)
            if args.stage in ("all", "patient"):
                evaluate_patient(args)
            if args.stage == "all":
                write_json(args.output / "RUN_COMPLETE.json", {"arm": args.arm, "selected_epoch": selected_epoch(args)})
        except Exception as error:
            event(args.output, args.stage, "failed", error_type=type(error).__name__, error=str(error))
            raise
        finally:
            timing_status(args.output)


if __name__ == "__main__":
    main()
