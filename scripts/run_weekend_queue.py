#!/usr/bin/env python3
"""Run the fixed weekend plan on independent physical GPUs 4, 5, 6, and 7.

Only the Python standard library is required. A command must validate its own
outputs before exiting with zero; its output path is a directory, not a marker.
Use --status for a read-only queue snapshot and approximate per-GPU finish times.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time


GPUS = (4, 5, 6, 7)
TERMINAL = {"complete", "failed", "blocked", "interrupted"}
HOST = os.uname().nodename


def now() -> datetime:
    return datetime.now(timezone.utc)


def timestamp() -> str:
    return now().isoformat()


def parse_time(value: str) -> datetime:
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("Timestamps, including deadline, must have a UTC offset")
    return result.astimezone(timezone.utc)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    # 다른 worker가 JSON을 읽는 도중 부분 기록을 보지 않도록 같은 디렉토리에서 교체한다.
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextmanager
def locked(path: Path, *, nonblocking: bool = False):
    with path.open("a") as handle:
        operation = fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0)
        try:
            fcntl.flock(handle, operation)
        except BlockingIOError as error:
            raise RuntimeError(f"Another worker holds {path.name}") from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def process_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def load_plan(root: Path) -> dict:
    plan = read_json(root / "plan.json")
    parse_time(plan["deadline"])
    if not Path(plan["working_directory"]).is_dir():
        raise ValueError("Plan working_directory does not exist")
    if not isinstance(plan.get("python"), str) or not Path(plan["python"]).is_file():
        raise ValueError("Plan python must be an existing interpreter path")
    if not isinstance(plan.get("jobs"), list):
        raise ValueError("Plan jobs must be a list")
    names = set()
    for job in plan["jobs"]:
        name = job.get("name")
        if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", name)
                or name in names):
            raise ValueError(f"Invalid or duplicate job name: {name!r}")
        names.add(name)
        command = job.get("command")
        if (not isinstance(command, list) or not command
                or any(not isinstance(argument, str) or "\0" in argument for argument in command)):
            raise ValueError(f"{name}: command must be a nonempty argv list")
        for field in ("priority", "estimated_seconds"):
            value = job.get(field)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or (field == "estimated_seconds" and value < 0)):
                raise ValueError(f"{name}: invalid {field}")
        if not isinstance(job.get("output"), str) or not job["output"]:
            raise ValueError(f"{name}: output must be a directory path")
        dependencies = job.get("depends_on", [])
        if not isinstance(dependencies, list) or any(not isinstance(item, str) for item in dependencies):
            raise ValueError(f"{name}: depends_on must be a list of job names")
    dependencies = {job["name"]: set(job.get("depends_on", [])) for job in plan["jobs"]}
    if any(not required <= names for required in dependencies.values()):
        raise ValueError("Plan contains an unknown dependency")
    done = set()
    while len(done) < len(names):
        ready = {name for name, required in dependencies.items() if name not in done and required <= done}
        if not ready:
            raise ValueError("Plan contains a dependency cycle")
        done.update(ready)
    return plan


def specification_hash(job: dict) -> str:
    return hashlib.sha256(json.dumps(job, sort_keys=True).encode("utf-8")).hexdigest()


def retry_gpu(job: dict, record: dict, plan: dict) -> int | None:
    """이미 학습 상태를 저장한 수동 재시도는 최초 실행의 물리 GPU 매핑을 보존한다."""
    previous = record.get("previous_attempts", [])
    if job.get("category") != "training" or not previous:
        return None
    output = Path(job["output"])
    if not output.is_absolute():
        output = Path(plan["working_directory"]) / output
    gpu = previous[-1].get("gpu")
    return gpu if gpu in GPUS and (output / "train_state.json").is_file() else None


def job_records(root: Path, plan: dict) -> dict[str, dict]:
    result = {}
    for job in plan["jobs"]:
        path = root / "jobs" / f"{job['name']}.json"
        record = read_json(path) if path.exists() else {"name": job["name"], "status": "pending"}
        if record.get("specification_sha256", specification_hash(job)) != specification_hash(job):
            raise ValueError(f"Job definition changed after initialization: {job['name']}")
        if record.get("status") not in TERMINAL | {"pending", "running"}:
            raise ValueError(f"Invalid job status: {job['name']}")
        result[job["name"]] = record
    return result


def reconcile(root: Path, plan: dict, records: dict[str, dict]) -> None:
    for job in plan["jobs"]:
        record = records[job["name"]]
        changed = "specification_sha256" not in record
        record.setdefault("specification_sha256", specification_hash(job))
        if (record["status"] == "running" and record.get("host") == HOST
                and not process_exists(record["worker_pid"])):
            # 비정상 종료한 worker의 실행을 자동 재시작하지 않는다. 남은 GPU 프로세스도 건드리지 않는다.
            record.update(status="interrupted", reason="worker process disappeared", finished_at=timestamp())
            changed = True
        if changed:
            write_json(root / "jobs" / f"{job['name']}.json", record)
    # 실패 전파와 명시적 retry 후 blocked 해제를 의존 DAG 전체에 반영한다.
    for _ in plan["jobs"]:
        changed = False
        for job in plan["jobs"]:
            record = records[job["name"]]
            if record["status"] not in {"pending", "blocked"}:
                continue
            bad = [name for name in job.get("depends_on", [])
                   if records[name]["status"] in {"failed", "blocked", "interrupted"}]
            status = "blocked" if bad else "pending"
            if record["status"] != status or record.get("blocked_by", []) != bad:
                record.update(status=status, blocked_by=bad, updated_at=timestamp())
                write_json(root / "jobs" / f"{job['name']}.json", record)
                changed = True
        if not changed:
            break


def gpu_uuid(gpu: int) -> str:
    result = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid", "--format=csv,noheader"],
        text=True, timeout=20).strip()
    if not result.startswith("GPU-") or len(result.splitlines()) != 1:
        raise RuntimeError(f"Cannot identify physical GPU {gpu}: {result!r}")
    return result


def compute_pids(uuid: str) -> list[int]:
    result = subprocess.check_output(
        ["nvidia-smi", "-i", uuid, "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True, timeout=20)
    return sorted({int(line.strip()) for line in result.splitlines() if line.strip()})


def environment(root: Path, plan: dict, gpu: int) -> dict[str, str]:
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu),
               PYTHONUNBUFFERED="1")
    caches = {"XDG_CACHE_HOME": ".cache", "HF_HOME": ".cache/huggingface",
              "HF_HUB_CACHE": ".cache/huggingface/hub", "HF_DATASETS_CACHE": ".cache/huggingface/datasets",
              "TORCH_HOME": ".cache/torch", "TRITON_CACHE_DIR": f".cache/triton/gpu{gpu}",
              "TORCHINDUCTOR_CACHE_DIR": f".cache/torchinductor/gpu{gpu}",
              "TORCH_EXTENSIONS_DIR": ".cache/torch_extensions", "CUDA_CACHE_PATH": ".cache/cuda",
              "TMPDIR": f"tmp/gpu{gpu}", "PYTHONPYCACHEPREFIX": ".cache/pycache",
              "WANDB_DIR": ".cache/wandb"}
    for key, relative in caches.items():
        path = root / relative
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    interpreter = Path(plan["python"])
    env["PATH"] = str(interpreter.parent) + os.pathsep + env.get("PATH", "")
    env["VIRTUAL_ENV"] = str(interpreter.parent.parent)
    return env


def terminate_child(child: subprocess.Popen) -> None:
    # 자식은 새 session/group에서 시작한다. worker나 tmux 부모 셸의 그룹에는 signal을 보내지 않는다.
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        child.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    child.wait(timeout=5)


class Worker:
    def __init__(self, root: Path, gpu: int, *, poll_seconds: float = 15):
        self.root, self.gpu = root.resolve(), gpu
        self.plan = load_plan(self.root)
        self.deadline = parse_time(self.plan["deadline"])
        self.poll_seconds = poll_seconds
        self.stop = threading.Event()
        self.signal_received = None
        self.state_path = self.root / "workers" / f"gpu{gpu}.json"
        self.state = {"gpu": gpu, "pid": os.getpid(), "host": HOST, "status": "waiting",
                      "started_at": timestamp(), "deadline": self.plan["deadline"], "current_job": None}
        self.current = None
        self.child = None

    def save_state(self, **updates) -> None:
        self.state.update(updates, updated_at=timestamp())
        write_json(self.state_path, self.state)

    def on_signal(self, signum, _frame) -> None:
        self.signal_received = signum
        self.stop.set()

    def stop_reason(self) -> str | None:
        if self.stop.is_set():
            return f"received signal {self.signal_received}"
        if now() >= self.deadline:
            return "deadline reached"
        return None

    def pause(self) -> None:
        self.stop.wait(max(0, min(self.poll_seconds, (self.deadline - now()).total_seconds())))

    def claim(self) -> tuple[dict | None, bool]:
        # 선택과 running 기록을 한 lock 안에서 완료해 네 worker의 중복 실행을 막는다.
        with locked(self.root / ".queue.lock"):
            records = job_records(self.root, self.plan)
            reconcile(self.root, self.plan, records)
            if not self.stop_reason():
                for _, job in sorted(enumerate(self.plan["jobs"]), key=lambda pair: (pair[1]["priority"], pair[0])):
                    record = records[job["name"]]
                    assigned_gpu = retry_gpu(job, record, self.plan)
                    if assigned_gpu is not None and assigned_gpu != self.gpu:
                        continue
                    if (record["status"] == "pending" and all(
                            records[name]["status"] == "complete" for name in job.get("depends_on", []))):
                        for key in ("finished_at", "returncode", "error", "reason", "child_pid",
                                    "child_pgid", "execution_seconds", "blocked_by"):
                            record.pop(key, None)
                        record.update(status="running", gpu=self.gpu, worker_pid=os.getpid(), host=HOST,
                                      started_at=timestamp(), updated_at=timestamp(),
                                      attempt=record.get("attempt", 0) + 1,
                                      estimated_seconds=job["estimated_seconds"], output=job["output"],
                                      command=[argument.replace("{gpu}", str(self.gpu)) for argument in job["command"]])
                        write_json(self.root / "jobs" / f"{job['name']}.json", record)
                        self.current = record
                        return job, False
            return None, all(record["status"] in TERMINAL for record in records.values())

    def finish_current(self, status: str, **updates) -> None:
        if self.current is None:
            return
        with locked(self.root / ".queue.lock"):
            self.current.update(status=status, finished_at=timestamp(), updated_at=timestamp(), **updates)
            write_json(self.root / "jobs" / f"{self.current['name']}.json", self.current)
        self.current = None

    def execute(self, job: dict, env: dict[str, str]) -> None:
        name = job["name"]
        log_path = self.root / "logs" / f"{name}.log"
        output = Path(job["output"])
        if not output.is_absolute():
            output = Path(self.plan["working_directory"]) / output
        started = time.monotonic()
        self.save_state(status="running", current_job=name, waiting_for_pids=[], log=str(log_path))
        print(f"[GPU {self.gpu}] {name}: started; log={log_path}", flush=True)
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            output.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as log:
                log.write(json.dumps({"started_at": timestamp(), "command": self.current["command"]}) + "\n")
                log.flush()
                reason = self.stop_reason()
                if reason:
                    self.finish_current("interrupted", reason=reason)
                    return
                self.child = subprocess.Popen(self.current["command"], cwd=self.plan["working_directory"],
                                              env=env, stdout=log, stderr=subprocess.STDOUT,
                                              start_new_session=True)
                self.current.update(child_pid=self.child.pid, child_pgid=self.child.pid, log=str(log_path))
                with locked(self.root / ".queue.lock"):
                    write_json(self.root / "jobs" / f"{name}.json", self.current)
                while True:
                    reason = self.stop_reason()
                    if reason:
                        terminate_child(self.child)
                        self.finish_current("interrupted", reason=reason, returncode=self.child.returncode,
                                            execution_seconds=round(time.monotonic() - started, 3))
                        return
                    code = self.child.poll()
                    if code is not None:
                        status = "complete" if code == 0 else "failed"
                        self.finish_current(status, returncode=code,
                                            execution_seconds=round(time.monotonic() - started, 3))
                        print(f"[GPU {self.gpu}] {name}: {status} (exit {code})", flush=True)
                        return
                    elapsed = time.monotonic() - started
                    self.save_state(elapsed_seconds=round(elapsed, 3),
                                    estimated_remaining_seconds=max(0, round(job["estimated_seconds"] - elapsed, 3)))
                    self.pause()
        except Exception as error:
            if self.child is not None:
                terminate_child(self.child)
            self.finish_current("failed", error=repr(error),
                                execution_seconds=round(time.monotonic() - started, 3))
            print(f"[GPU {self.gpu}] {name}: failed: {error}", file=sys.stderr, flush=True)
        finally:
            self.child = None
            self.save_state(status="waiting", current_job=None, estimated_remaining_seconds=0)

    def run(self, *, retry_failed: bool = False) -> int:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        with locked(self.root / "workers" / f"gpu{self.gpu}.lock", nonblocking=True):
            old_handlers = {sig: signal.signal(sig, self.on_signal) for sig in (signal.SIGTERM, signal.SIGINT)}
            self.save_state()
            try:
                with locked(self.root / ".queue.lock"):
                    records = job_records(self.root, self.plan)
                    if retry_failed:
                        for name, record in records.items():
                            if record["status"] == "failed" and record.get("gpu") == self.gpu:
                                record.setdefault("previous_attempts", []).append(dict(
                                    (key, value) for key, value in record.items() if key != "previous_attempts"))
                                record.update(status="pending", retried_at=timestamp())
                                write_json(self.root / "jobs" / f"{name}.json", record)
                    reconcile(self.root, self.plan, records)
                env = environment(self.root, self.plan, self.gpu)
                uuid = None
                while not self.stop_reason():
                    with locked(self.root / ".queue.lock"):
                        records = job_records(self.root, self.plan)
                        reconcile(self.root, self.plan, records)
                        if all(record["status"] in TERMINAL for record in records.values()):
                            self.save_state(status="complete", current_job=None, finished_at=timestamp(),
                                            job_status_counts=dict(Counter(record["status"] for record in records.values())))
                            return 0
                    if uuid is None:
                        uuid = gpu_uuid(self.gpu)
                        self.save_state(gpu_uuid=uuid)
                    pids = compute_pids(uuid)
                    if pids:
                        self.save_state(status="waiting_for_gpu", current_job=None, waiting_for_pids=pids)
                        self.pause()
                        continue
                    job, done = self.claim()
                    if job is not None:
                        self.execute(job, env)
                    elif not done:
                        self.save_state(status="waiting_for_dependencies", current_job=None, waiting_for_pids=[])
                        self.pause()
                self.save_state(status="interrupted", current_job=None, reason=self.stop_reason(), finished_at=timestamp())
                return 130 if self.signal_received else 0
            except BaseException as error:
                if self.child is not None:
                    terminate_child(self.child)
                self.finish_current("interrupted", reason=repr(error))
                self.save_state(status="failed", current_job=None, error=repr(error), finished_at=timestamp())
                raise
            finally:
                for sig, handler in old_handlers.items():
                    signal.signal(sig, handler)


def status_snapshot(root: Path, plan: dict) -> dict:
    with locked(root / ".queue.lock"):
        records = job_records(root, plan)
        workers = {gpu: read_json(root / "workers" / f"gpu{gpu}.json")
                   if (root / "workers" / f"gpu{gpu}.json").exists() else {"status": "not_started"}
                   for gpu in GPUS}
    observed = now()
    ratios = [record["execution_seconds"] / record["estimated_seconds"] for record in records.values()
              if record["status"] == "complete" and record.get("estimated_seconds", 0) > 0
              and record.get("execution_seconds", 0) > 0]
    factor = statistics.median(ratios) if ratios else 1.0
    free = {gpu: 0.0 for gpu in GPUS}
    scheduled, assigned, current_remaining = {}, {gpu: [] for gpu in GPUS}, {}
    for job in plan["jobs"]:
        record = records[job["name"]]
        if record["status"] == "complete":
            scheduled[job["name"]] = 0.0
        elif record["status"] == "running":
            elapsed = max(0, (observed - parse_time(record["started_at"])).total_seconds())
            remaining = max(0, job["estimated_seconds"] * factor - elapsed)
            free[record["gpu"]] = remaining
            current_remaining[record["gpu"]] = remaining
            scheduled[job["name"]] = remaining
    pending = [(index, job) for index, job in enumerate(plan["jobs"])
               if records[job["name"]]["status"] == "pending"]
    while pending:
        ready = [(index, job) for index, job in pending if all(dep in scheduled for dep in job.get("depends_on", []))]
        if not ready:
            break
        index, job = min(ready, key=lambda pair: (pair[1]["priority"], pair[0]))
        earliest = max((scheduled[dep] for dep in job.get("depends_on", [])), default=0)
        assigned_gpu = retry_gpu(job, records[job["name"]], plan)
        gpu = assigned_gpu if assigned_gpu is not None else min(
            GPUS, key=lambda device: (max(free[device], earliest), device))
        free[gpu] = max(free[gpu], earliest) + job["estimated_seconds"] * factor
        scheduled[job["name"]] = free[gpu]
        assigned[gpu].append(job["name"])
        pending.remove((index, job))
    finish = observed + timedelta(seconds=max(free.values()))
    return {"observed_at": observed.isoformat(), "deadline": plan["deadline"],
            "job_status_counts": dict(Counter(record["status"] for record in records.values())),
            "estimated_finish_at": finish.isoformat(), "estimated_past_deadline": finish > parse_time(plan["deadline"]),
            "observed_runtime_factor": factor,
            "estimate_note": "Approximate list scheduling; assumes all four GPUs available. External GPU waits, overdue jobs, failures and startup delays are not predicted.",
            "unprojectable_pending_jobs": [job["name"] for _, job in pending],
            "workers": {str(gpu): {**workers[gpu], "current_estimated_remaining_seconds": current_remaining.get(gpu, 0),
                                   "projected_queue": assigned[gpu],
                                   "estimated_queue_finish_at": (observed + timedelta(seconds=free[gpu])).isoformat()}
                        for gpu in GPUS}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--gpu", type=int, choices=GPUS)
    parser.add_argument("--status", action="store_true", help="Print status and estimates without starting a worker")
    parser.add_argument("--retry-failed", action="store_true", help="Explicitly reset only failed jobs previously assigned to this GPU")
    parser.add_argument("--poll-seconds", type=float, default=15, help="Polling interval, greater than 0 and at most 30")
    args = parser.parse_args()
    if not 0 < args.poll_seconds <= 30:
        parser.error("--poll-seconds must be greater than 0 and at most 30")
    if args.status:
        if args.retry_failed:
            parser.error("--status cannot be combined with --retry-failed")
        root = args.root.resolve()
        print(json.dumps(status_snapshot(root, load_plan(root)), ensure_ascii=False, indent=2))
        return 0
    if args.gpu is None:
        parser.error("--gpu is required unless --status is used")
    return Worker(args.root, args.gpu, poll_seconds=args.poll_seconds).run(retry_failed=args.retry_failed)


if __name__ == "__main__":
    raise SystemExit(main())
