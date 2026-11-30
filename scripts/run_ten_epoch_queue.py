#!/usr/bin/env python3
"""할당 GPU가 비면 한 모델의 이어 학습과 평가를 순서대로 실행한다."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def gpu_uuid(gpu: int) -> str:
    value = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid", "--format=csv,noheader"],
        text=True, timeout=20,
    ).strip()
    if not value.startswith("GPU-") or len(value.splitlines()) != 1:
        raise RuntimeError(f"Cannot identify physical GPU {gpu}: {value!r}")
    return value


def compute_pids(uuid: str) -> list[int]:
    # 번호가 재해석되지 않도록 처음 확인한 물리 GPU의 UUID로 조회한다.
    output = subprocess.check_output(
        ["nvidia-smi", "-i", uuid, "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True, timeout=20,
    )
    return sorted({int(line.strip()) for line in output.splitlines() if line.strip()})


class WorkerInterrupted(Exception):
    pass


def interrupted(signum, _frame) -> None:
    raise WorkerInterrupted(f"received signal {signum}")


def terminate_group(child: subprocess.Popen | None) -> None:
    # worker는 setsid로 분리되어 있다. 이 그룹만 종료하므로 tmux 셸은 보존한다.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.killpg(os.getpid(), signal.SIGTERM)
    if child is not None:
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            # 상태 파일은 호출 전에 기록한다. 응답 없는 자식과 worker를 함께 정리한다.
            os.killpg(os.getpid(), signal.SIGKILL)


def run(plan_path: Path, gpu: int) -> None:
    if gpu not in range(8):
        raise ValueError("Only physical GPUs 0 through 7 are authorized")
    if os.getpgrp() != os.getpid() or os.getsid(0) != os.getpid():
        raise RuntimeError("Start this worker with setsid to preserve its tmux shell")
    plan_path = plan_path.resolve()
    plan = json.loads(plan_path.read_text())
    cwd = Path(plan["working_directory"]).resolve()
    if not cwd.is_dir():
        raise ValueError(f"Working directory does not exist: {cwd}")
    jobs = plan["gpu_jobs"][str(gpu)]
    names = set()
    for job in jobs:
        name = job["name"]
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in names:
            raise ValueError(f"Invalid or duplicate job name: {name!r}")
        names.add(name)
        commands = job["commands"]
        if not isinstance(commands, list) or not commands or any(
            not isinstance(command, list) or not command
            or any(not isinstance(argument, str) for argument in command)
            for command in commands
        ):
            raise ValueError(f"{name}: commands must be nonempty argument lists")
        for key in ("complete", "output"):
            if not isinstance(job[key], str) or not job[key]:
                raise ValueError(f"{name}: {key} must be a path")

    def path(value: str) -> Path:
        result = Path(value)
        return result if result.is_absolute() else cwd / result

    root = plan_path.parent
    # Keep all runtime caches and temporary files inside the removable run folder.
    cache_environment = {
        'XDG_CACHE_HOME': root / '.cache', 'HF_HOME': root / '.cache/huggingface',
        'TORCH_HOME': root / '.cache/torch', 'TRITON_CACHE_DIR': root / '.cache/triton',
        'TORCHINDUCTOR_CACHE_DIR': root / '.cache/torchinductor',
        'TORCH_EXTENSIONS_DIR': root / '.cache/torch_extensions',
        'CUDA_CACHE_PATH': root / '.cache/cuda', 'TMPDIR': root / 'tmp',
        'PYTHONPYCACHEPREFIX': root / '.cache/pycache', 'WANDB_DIR': root / '.cache/wandb',
    }
    for key, value in cache_environment.items():
        value.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(value)
    state_path = root / "workers" / f"gpu{gpu}.json"
    state = {"pid": os.getpid(), "pgid": os.getpgrp(), "host": os.uname().nodename,
             "gpu": gpu, "plan": str(plan_path), "status": "waiting", "started_at": now(),
             "current_job": None}
    child = None
    record = None
    job_path = None
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    with (root / f".gpu{gpu}.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_json(state_path, state)
        try:
            uuid = gpu_uuid(gpu)
            state["gpu_uuid"] = uuid
            for job in jobs:
                name, marker = job["name"], path(job["complete"])
                record, job_path = None, None
                if marker.exists():
                    print(f"[GPU {gpu}] {name}: already complete", flush=True)
                    continue
                state.update(status="waiting", current_job=name, waiting_since=now(), updated_at=now())
                write_json(state_path, state)
                while True:
                    pids = compute_pids(uuid)
                    state.update(waiting_for_pids=pids, updated_at=now())
                    write_json(state_path, state)
                    if not pids:
                        break
                    print(f"[GPU {gpu}] {name}: waiting for compute processes {pids}", flush=True)
                    time.sleep(60)
                output = path(job["output"])
                output.mkdir(parents=True, exist_ok=True)
                job_path = root / "jobs" / f"gpu{gpu}_{name}.json"
                log_path = root / "logs" / f"gpu{gpu}_{name}.log"
                log_path.parent.mkdir(parents=True, exist_ok=True)
                record = {"name": name, "gpu": gpu, "gpu_uuid": uuid, "status": "running",
                          "started_at": now(), "commands": job["commands"], "output": str(output),
                          "estimated_seconds": job.get("estimated_seconds"), "completed_commands": 0,
                          "log": str(log_path)}
                state.update(status="running", updated_at=now())
                write_json(state_path, state)
                write_json(job_path, record)
                env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu))
                started = time.monotonic()
                print(f"[GPU {gpu}] {name}: started; log={log_path}", flush=True)
                with log_path.open("a") as log:
                    # 한 모델의 명령 묶음 중간에는 GPU 사용 여부를 다시 검사하지 않는다.
                    for index, command in enumerate(job["commands"]):
                        record.update(current_command=index, updated_at=now())
                        write_json(job_path, record)
                        log.write(json.dumps({"started_at": now(), "command": command}) + "\n")
                        log.flush()
                        child = subprocess.Popen(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
                        code = child.wait()
                        child = None
                        if code != 0:
                            raise RuntimeError(f"{name}: command {index + 1} exited with {code}")
                        record.update(completed_commands=index + 1, updated_at=now())
                        write_json(job_path, record)
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.touch()
                record.update(status="complete", finished_at=now(), execution_seconds=round(time.monotonic() - started, 3))
                write_json(job_path, record)
                print(f"[GPU {gpu}] {name}: complete", flush=True)
            state.update(status="complete", current_job=None, finished_at=now(), updated_at=now())
            write_json(state_path, state)
        except BaseException as error:
            state.update(status="failed", error=repr(error), finished_at=now(), updated_at=now())
            write_json(state_path, state)
            if record is not None and job_path is not None:
                record.update(status="failed", error=repr(error), finished_at=now())
                write_json(job_path, record)
            if isinstance(error, WorkerInterrupted) or child is not None:
                terminate_group(child)
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--gpu", type=int, choices=range(8), required=True)
    args = parser.parse_args()
    run(args.plan, args.gpu)


if __name__ == "__main__":
    main()
