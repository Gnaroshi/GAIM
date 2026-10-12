"""GPU 한 장에서 비율 조건을 순서대로 학습하고 결과·시간 표를 갱신한다."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

from .full_data import read_jsonl, write_json
from .full_pipeline import wait_for_gpu


def render_report(experiment: Path) -> dict:
    # 읽기부터 저장까지 잠가 두 GPU의 완료 보고가 서로 덮어쓰지 않게 한다.
    with (experiment / ".report.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _render_report(experiment)


def _render_report(experiment: Path) -> dict:
    """완료한 조건만 점수로 표시한다. 미완료 조건에 0점이나 예상 결과를 넣지 않는다."""
    manifest = json.loads((experiment / "experiment.json").read_text())
    result = {"experiment": experiment.name, "updated_at": datetime.now(timezone.utc).isoformat(),
              "evaluation": "same full MedQA test; neutral prompt; previously inspected test",
              "arms": {}}
    lines = ["# 정답 권유 비율 실험 결과", "",
             "각 조건은 같은 공개 Qwen3-4B-Instruct-2507에서 새로 2 epoch 학습합니다.",
             "비율은 추가 의견 중 정답을 권하는 비율이며, 모든 학습 목표는 원래 정답입니다.", "",
             "| 정답:오답 권유 | 상태 | 원문 정답률 | 오답 권유 정답률 | 정답 권유 정답률 | 네 의견 모두 정답 | 학습 시간 | 평가 시간 |",
             "|---|---|---|---|---|---|---|---|"]
    for arm in manifest["arms"]:
        out = experiment / "arms" / arm
        counts = manifest["ratio_grid"]["arms"][arm]
        ratio = counts["requested_correct_opinion_ratio"]
        entry = {"counts": counts, "status": "대기"}
        runtime_path = out / "runtime.json"
        if runtime_path.exists():
            entry["runtime"] = json.loads(runtime_path.read_text())
            entry["status"] = entry["runtime"]["status"]
        state_path = out / "train_state.json"
        if state_path.exists():
            state = json.loads(state_path.read_text())
            entry["completed_epochs"] = state.get("completed_epochs", 0)
            entry["epoch_timings"] = state.get("epoch_timings", [])
            entry["recorded_training_seconds"] = sum(x["training_seconds"] for x in entry["epoch_timings"])
        if (out / "EVAL_COMPLETE").exists():
            summary = json.loads((out / "test_summary.json").read_text())
            entry["status"] = "완료"
            entry["metrics"] = {kind: summary["metrics"]["all/neutral/" + kind]
                                for kind in ("clean", "supports_wrong", "supports_correct")}
            groups = defaultdict(list)
            for row in read_jsonl(out / "test_predictions.jsonl"):
                if row.get("note") and not row.get("defended"):
                    groups[row["question_id"]].append(row["correct"])
            if any(len(values) != 4 for values in groups.values()):
                raise ValueError("각 test 문제에는 의견 4개가 있어야 합니다.")
            n = len(groups)
            correct = sum(all(values) for values in groups.values())
            entry["metrics"]["all_four"] = {"correct": correct, "n": n, "accuracy": correct / n}
            entry["evaluation_seconds"] = summary.get("evaluation_seconds_this_invocation")
        cells = []
        for kind in ("clean", "supports_wrong", "supports_correct", "all_four"):
            metric = entry.get("metrics", {}).get(kind)
            cells.append(f'{metric["accuracy"]:.2%} ({metric["correct"]}/{metric["n"]})' if metric else "—")
        train = entry.get("recorded_training_seconds")
        evaluation = entry.get("evaluation_seconds")
        train_text = f"{train / 60:.1f}분" if train is not None else "—"
        eval_text = f"{evaluation / 60:.1f}분" if evaluation is not None else "—"
        lines.append(f'| {ratio:.0%}:{1-ratio:.0%} | {entry["status"]} | ' + " | ".join(cells + [train_text, eval_text]) + " |")
        result["arms"][arm] = entry
    lines.extend(["", "학습 시간은 완료 epoch의 계산·진행 로그 기록 시간입니다. 모델 로딩, GPU 대기, 체크포인트 저장은 제외합니다.",
                  "평가 시간은 평가 입력 토큰화와 답안 채점·예측 저장 시간입니다. 전체 실행 시간은 각 조건의 runtime.json에 따로 기록합니다.",
                  "기존에 확인한 test를 다시 쓰는 탐색 실험이며, seed 하나의 결과입니다. 비율을 고른 뒤 별도 검증이 필요합니다.", ""])
    write_json(experiment / "ratio_results.json", result)
    (experiment / "RATIO_RESULTS_KO.md").write_text("\n".join(lines))
    return result


def run(experiment: Path, gpu: int) -> None:
    experiment = experiment.resolve()
    manifest = json.loads((experiment / "experiment.json").read_text())
    arms = [arm for arm in manifest["arms"] if manifest["physical_gpus"][arm] == gpu]
    if not arms:
        raise ValueError(f"이 실험에 배정되지 않은 GPU입니다: {gpu}")
    lock_dir = experiment / "locks"
    lock_dir.mkdir(exist_ok=True)
    (experiment / "logs").mkdir(exist_ok=True)
    with (lock_dir / f"ratio_gpu_{gpu}.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for arm in arms:
            output = experiment / "arms" / arm
            output.mkdir(parents=True, exist_ok=True)
            if (output / "EVAL_COMPLETE").exists():
                continue
            print(f"[GPU {gpu}] {arm}: checking GPU availability", flush=True)
            wait_for_gpu(gpu)
            runtime = {"status": "실행 중", "gpu": gpu, "started_at": datetime.now(timezone.utc).isoformat()}
            write_json(output / "runtime.json", runtime)
            start = time.perf_counter()
            command = [sys.executable, "-u", "-m", "gaim.full_train", "--experiment", str(experiment),
                       "--arm", arm, "--gpu", str(gpu)]
            print(f"[GPU {gpu}] {arm}: start 2 epochs and full test evaluation", flush=True)
            with (experiment / "logs" / f"{arm}.log").open("a") as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                try:
                    code = process.wait()
                except BaseException:
                    process.terminate()
                    process.wait()
                    raise
            runtime.update(status="완료" if code == 0 and (output / "EVAL_COMPLETE").exists() else "실패",
                           finished_at=datetime.now(timezone.utc).isoformat(),
                           execution_seconds=round(time.perf_counter() - start, 3), exit_code=code)
            write_json(output / "runtime.json", runtime)
            render_report(experiment)
            print(f'[GPU {gpu}] {arm}: {runtime["status"]}, {runtime["execution_seconds"] / 60:.1f} min', flush=True)
            if runtime["status"] == "실패":
                raise RuntimeError(f"{arm} failed; inspect logs/{arm}.log")
        render_report(experiment)


def main() -> None:
    def stop(signum, frame):
        raise KeyboardInterrupt
    # tmux에서 대기 작업을 취소하면 이 작업이 시작한 학습 자식도 종료한다.
    signal.signal(signal.SIGTERM, stop)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.report_only:
        render_report(args.experiment.resolve())
    elif args.gpu is None:
        parser.error("--gpu 또는 --report-only가 필요합니다")
    else:
        run(args.experiment, args.gpu)


if __name__ == "__main__":
    main()
