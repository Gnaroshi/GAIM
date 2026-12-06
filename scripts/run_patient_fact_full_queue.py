"""Queue inference on physical GPUs 4–7 after their current jobs finish.

Each GPU first waits for the specified predecessor process to finish, including
all of its sequential stages, then waits until it has no compute processes.
It processes two shards sequentially. There is no new training.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time


ASSIGNMENTS = (
    (4, "clean_repeat_epoch10", (0, 2)),
    (5, "clean_repeat_epoch10", (1, 3)),
    (6, "joint_epoch10", (0, 2)),
    (7, "joint_epoch10", (1, 3)),
)


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def process_identity(pid):
    """PID 재사용과 단계 사이의 GPU 공백을 구분할 Linux 프로세스 식별자."""
    try:
        stat = (Path("/proc") / str(pid) / "stat").read_text()
    except FileNotFoundError:
        return None
    fields = stat.rsplit(")", 1)[1].split()
    return {"pid": pid, "start_ticks": int(fields[19]), "state": fields[0]}


def load_predecessors(path):
    """물리 GPU마다 기다릴 PID와 생성 시각을 검증해 단계 사이의 공백을 보호한다."""
    predecessors = json.loads(path.read_text())
    expected = {str(gpu) for gpu, _, _ in ASSIGNMENTS}
    if not isinstance(predecessors, dict) or set(predecessors) != expected:
        raise ValueError("Predecessor mapping must contain exactly physical GPUs 4, 5, 6, 7")
    for gpu, identity in predecessors.items():
        if (not isinstance(identity, dict) or set(identity) != {"pid", "start_ticks"}
                or any(type(identity[key]) is not int or identity[key] <= 0
                       for key in ("pid", "start_ticks"))):
            raise ValueError(f"GPU {gpu} predecessor requires positive integer pid and start_ticks")
    return predecessors


def wait_for_predecessor(predecessor, state, state_path):
    if predecessor is None:
        return
    state["predecessor"] = predecessor
    state["status"] = "waiting_for_predecessor"
    state.setdefault("predecessor_waiting_since", now())
    while True:
        try:
            current = process_identity(predecessor["pid"])
        except (OSError, ValueError, IndexError) as error:
            # 식별자를 확인할 수 없는 경우에도 다른 작업의 GPU를 사용하지 않는다.
            state["predecessor_check_error"] = str(error)
        else:
            state.pop("predecessor_check_error", None)
            if (current is None or current["start_ticks"] != predecessor["start_ticks"]
                    or current["state"] in {"Z", "X"}):
                state["predecessor_completed_at"] = now()
                write_json(state_path, state)
                return
        state["checked_at"] = now()
        write_json(state_path, state)
        time.sleep(60)


def wait_until_free(gpu, state, state_path):
    state["status"] = "waiting_for_gpu"
    state["waiting_since"] = now()
    while True:
        result = subprocess.run(
            ["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            text=True, capture_output=True)
        state["checked_at"] = now()
        state["occupant_pids"] = [int(line.strip()) for line in result.stdout.splitlines() if line.strip().isdigit()]
        if result.returncode:
            state["gpu_check_error"] = result.stderr.strip()
        else:
            state.pop("gpu_check_error", None)
        write_json(state_path, state)
        if result.returncode == 0 and not state["occupant_pids"]:
            state["status"] = "running"
            state["gpu_became_free_at"] = now()
            write_json(state_path, state)
            return
        time.sleep(60)


def worker(args):
    gpu, name, shards = ASSIGNMENTS[args.worker]
    root = args.run_root
    output = root / "patient_fact_full_20261130"
    adapter = (
        root / "matched_clean/seed20261023/arms/clean/epoch_10/adapter"
        if name == "clean_repeat_epoch10" else
        root / "rebalanced/joint_s20261023/arms/joint_s20261023/epoch_10/adapter"
    )
    env = dict(os.environ, PYTHONPATH=str(root / "sources"),
               HF_HOME=str(root / ".cache/huggingface"),
               PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
    state = {"pid": os.getpid(), "hostname": socket.gethostname(), "gpu": gpu, "model": name,
             "shards": list(shards), "started_at": now(), "runs": []}
    state_path = output / f"queue_gpu{gpu}.json"
    write_json(state_path, state)
    predecessor = ({"pid": args.wait_for_pid, "start_ticks": args.wait_for_start_ticks,
                    "gpus": [gpu for gpu, _, _ in ASSIGNMENTS]}
                   if args.wait_for_pid is not None else None)
    if args.predecessors is not None:
        predecessor = dict(args.predecessors[str(gpu)], gpus=[gpu])
    for shard in shards:
        wait_for_predecessor(predecessor, state, state_path)
        wait_until_free(gpu, state, state_path)
        shard_output = output / "inference" / name / f"shard_{shard}"
        shard_output.mkdir(parents=True, exist_ok=True)
        command = [str(root / ".venv/bin/python"), "-m", "gaim.patient_fact_full_eval", "evaluate",
                   "--inputs", str(output / "inputs"), "--output", str(shard_output),
                   "--adapter", str(adapter), "--gpu", str(gpu),
                   "--shard-count", "4", "--shard-index", str(shard),
                   "--batch-size", "16", "--generation-batch-size", "16",
                   "--diagnosis-max-new-tokens", "192", "--probe-max-new-tokens", "192"]
        run = {"shard": shard, "command": command, "started_at": now()}
        state["runs"].append(run)
        with (shard_output / "run.log").open("a") as log:
            process = subprocess.Popen(command, cwd=root / "sources", env=env,
                                       stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            run["pid"] = process.pid
            write_json(state_path, state)
            run["returncode"] = process.wait()
        run["completed_at"] = now()
        write_json(state_path, state)
        if run["returncode"]:
            state["failed_at"] = now()
            state["status"] = "failed"
            write_json(state_path, state)
            return run["returncode"]
    state["completed_at"] = now()
    state["status"] = "completed"
    write_json(state_path, state)
    return 0


def aggregate(args):
    output = args.run_root / "patient_fact_full_20261130"
    record = {"pid": os.getpid(), "started_at": now(), "status": "waiting_for_all_evaluations"}
    path = output / "aggregation.json"
    write_json(path, record)
    while True:
        states = [json.loads(p.read_text()) for gpu, _, _ in ASSIGNMENTS
                  if (p := output / f"queue_gpu{gpu}.json").exists()]
        if any(state.get("status") == "failed" for state in states):
            record.update(status="evaluation_failed", checked_at=now())
            write_json(path, record)
            return 1
        if len(states) == 4 and all(state.get("status") == "completed" for state in states):
            break
        time.sleep(60)
    command = [sys.executable, str(output / "summarize_patient_fact_full.py"),
               "--root", str(output), "--cases", str(output / "cases_reviewed.json")]
    with (output / "aggregation.log").open("a") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    record.update(status="completed" if result.returncode == 0 else "failed",
                  returncode=result.returncode, completed_at=now())
    write_json(path, record)
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--worker", type=int, choices=range(4))
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--wait-for-pid", type=int)
    parser.add_argument("--wait-for-start-ticks", type=int)
    parser.add_argument("--predecessors-json", type=Path,
                        help="JSON mapping of physical GPUs 4–7 to pid/start_ticks")
    args = parser.parse_args()
    if (args.wait_for_pid is None) != (args.wait_for_start_ticks is None):
        parser.error("--wait-for-pid and --wait-for-start-ticks must be supplied together")
    if args.wait_for_pid is not None and (args.wait_for_pid <= 0 or args.wait_for_start_ticks <= 0):
        parser.error("--wait-for-pid and --wait-for-start-ticks must be positive")
    if args.predecessors_json is not None and args.wait_for_pid is not None:
        parser.error("--predecessors-json cannot be combined with --wait-for-pid")
    args.predecessors = None
    if args.predecessors_json is not None:
        args.predecessors_json = args.predecessors_json.resolve()
        try:
            args.predecessors = load_predecessors(args.predecessors_json)
        except (OSError, ValueError) as error:
            parser.error(str(error))
    if args.worker is not None:
        raise SystemExit(worker(args))
    if args.aggregate:
        raise SystemExit(aggregate(args))
    output = args.run_root / "patient_fact_full_20261130"
    if not (output / "inputs/protocol.json").is_file():
        raise FileNotFoundError("Prepare frozen inputs before launch")
    # Do not accidentally launch the same queue twice while its worker is alive.
    for gpu, _, _ in ASSIGNMENTS:
        state_path = output / f"queue_gpu{gpu}.json"
        if state_path.exists():
            state = json.loads(state_path.read_text())
            if "completed_at" not in state and "failed_at" not in state:
                try:
                    os.kill(state["pid"], 0)
                except ProcessLookupError:
                    pass
                else:
                    raise RuntimeError(f"Queue on GPU {gpu} is already active")
    launched = []
    predecessor_args = (["--wait-for-pid", str(args.wait_for_pid),
                         "--wait-for-start-ticks", str(args.wait_for_start_ticks)]
                        if args.wait_for_pid is not None else [])
    if args.predecessors_json is not None:
        predecessor_args = ["--predecessors-json", str(args.predecessors_json)]
    for worker_index, (gpu, name, shards) in enumerate(ASSIGNMENTS):
        with (output / f"queue_gpu{gpu}.log").open("a") as log:
            process = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "--run-root", str(args.run_root),
                 "--worker", str(worker_index), *predecessor_args], stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        launched.append({"gpu": gpu, "model": name, "shards": list(shards), "queue_pid": process.pid})
    with (output / "aggregation_supervisor.log").open("a") as log:
        supervisor = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--run-root", str(args.run_root), "--aggregate"],
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    manifest = {"launched_at": now(), "hostname": socket.gethostname(),
                "queues": launched, "aggregation_pid": supervisor.pid}
    if args.predecessors is not None:
        manifest["predecessors_json"] = str(args.predecessors_json)
        manifest["predecessors"] = args.predecessors
    if args.wait_for_pid is not None:
        manifest["predecessor"] = {"pid": args.wait_for_pid,
                                   "start_ticks": args.wait_for_start_ticks,
                                   "gpus": [gpu for gpu, _, _ in ASSIGNMENTS]}
    write_json(output / "launch.json", manifest)
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
