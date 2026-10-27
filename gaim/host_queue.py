"""GPU별 독립 작업 목록 실행과 해당 작업 그룹만 종료하는 도구."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import time

from .full_data import write_json


def now():
    return datetime.now(timezone.utc).isoformat()


def worker_path(plan: Path, gpu: int) -> Path:
    return plan.parent / 'workers' / f'gpu{gpu}.json'


def run(plan: Path, gpu: int) -> None:
    plan = plan.resolve()
    config = json.loads(plan.read_text())
    jobs = config['gpu_jobs'][str(gpu)]
    cwd = Path(config['working_directory']).resolve()
    if os.getpgrp() != os.getpid():
        raise RuntimeError('Start with setsid so this worker cannot terminate its tmux shell.')
    state = {'pid': os.getpid(), 'pgid': os.getpgrp(), 'host': socket.gethostname(),
             'gpu': gpu, 'plan': str(plan), 'status': 'running',
             'started_at': now(), 'current_job': None}
    state_path = worker_path(plan, gpu)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    child = None

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'signal {signum}')

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    # 잠금과 PID 파일이 GPU별로 분리되므로 다른 GPU의 작업에 영향을 주지 않는다.
    with (plan.parent / f'.gpu{gpu}.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_json(state_path, state)
        try:
            for job in jobs:
                name = job['name']
                if not re.fullmatch(r'[A-Za-z0-9_.-]+', name):
                    raise ValueError(f'Invalid job name: {name}')
                marker = Path(job['complete'])
                if not marker.is_absolute():
                    marker = cwd / marker
                state.update(current_job=name)
                write_json(state_path, state)
                if marker.exists():
                    print(f'[GPU {gpu}] {name}: already complete', flush=True)
                    continue
                job_path = Path(job.get('state_path', plan.parent / 'jobs' / f'gpu{gpu}_{name}.json'))
                log_path = Path(job.get('log_path', plan.parent / 'logs' / f'gpu{gpu}_{name}.log'))
                log_path.parent.mkdir(parents=True, exist_ok=True)
                record = {'name': name, 'gpu': gpu, 'status': 'running',
                          'started_at': now(), 'command': job['command']}
                started = time.perf_counter()
                write_json(job_path, record)
                print(f'[GPU {gpu}] {name}: started; log={log_path}', flush=True)
                try:
                    # 자식도 같은 프로세스 그룹에 둔다. 종료 명령은 이 그룹만 대상으로 한다.
                    with log_path.open('a') as log:
                        # 서로 다른 GPU 기종이 섞인 서버에서도 nvidia-smi 번호와 맞춘다.
                        env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(gpu))
                        child = subprocess.Popen(job['command'], cwd=cwd, env=env,
                                                 stdout=log, stderr=subprocess.STDOUT)
                        code = child.wait()
                        child = None
                        if code != 0 or not marker.exists():
                            raise RuntimeError(f'{name}: exit={code}, completion marker={marker.exists()}')
                        record.update(status='complete', exit_code=0, finished_at=now(),
                                      execution_seconds=round(time.perf_counter() - started, 3))
                        write_json(job_path, record)
                        if job.get('report_command'):
                            child = subprocess.Popen(job['report_command'], cwd=cwd, env=env,
                                                     stdout=log, stderr=subprocess.STDOUT)
                            code = child.wait()
                            child = None
                            if code != 0:
                                raise RuntimeError(f'{name}: report exit={code}')
                except BaseException as error:
                    if child is not None and child.poll() is None:
                        child.terminate()
                        try:
                            child.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            child.kill()
                            child.wait()
                    record.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                                  error=repr(error), finished_at=now(),
                                  execution_seconds=round(time.perf_counter() - started, 3))
                    write_json(job_path, record)
                    raise
                write_json(job_path, record)
                print(f'[GPU {gpu}] {name}: complete', flush=True)
            state.update(status='complete', current_job=None)
        except BaseException as error:
            state.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                         error=repr(error))
            raise
        finally:
            state.update(finished_at=now())
            write_json(state_path, state)


def validate_worker(state: dict, plan: Path, gpu: int) -> int:
    """PID 재사용이나 잘못된 GPU 선택으로 다른 작업을 종료하지 않도록 대상을 확인한다."""
    pid = int(state['pid'])
    if state['host'] != socket.gethostname() or int(state['gpu']) != gpu:
        raise ValueError('Worker host/GPU differs from the requested target')
    argv = Path(f'/proc/{pid}/cmdline').read_bytes().decode().split('\0')
    for flag, value in [('-m', 'gaim.host_queue'), ('--plan', str(plan.resolve())), ('--gpu', str(gpu))]:
        if flag not in argv or argv.index(flag) + 1 >= len(argv) or argv[argv.index(flag) + 1] != value:
            raise ValueError('PID does not match the requested GAIM worker')
    if 'run' not in argv or int(state['pgid']) != pid or os.getpgid(pid) != pid:
        raise ValueError('Worker is not the expected independent process group')
    return pid


def stop(plan: Path, gpu: int) -> None:
    plan = plan.resolve()
    path = worker_path(plan, gpu)
    state = json.loads(path.read_text())
    try:
        pgid = validate_worker(state, plan, gpu)
    except (FileNotFoundError, ProcessLookupError):
        print(f'[GPU {gpu}] worker is already stopped', flush=True)
        return
    os.killpg(pgid, signal.SIGTERM)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        # 응답하지 않는 자식까지 같은 그룹에 한해서 종료한다. 다른 GPU는 건드리지 않는다.
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    state = json.loads(path.read_text())
    state.update(status='stopped', stopped_at=now())
    write_json(path, state)
    print(f'[GPU {gpu}] stopped process group {pgid}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('run', 'stop'))
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--gpu', type=int, required=True)
    args = parser.parse_args()
    (run if args.command == 'run' else stop)(args.plan, args.gpu)


if __name__ == '__main__':
    main()
