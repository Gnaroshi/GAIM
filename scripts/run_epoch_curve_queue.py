#!/usr/bin/env python3
"""GPU 4에서 전체 epoch 곡선을 평가한 뒤 기존 주말 queue를 재개한다.

원래 plan·학습 설정은 수정하지 않는다. GPU lock과 종료 시각은 기존 worker와
공유하며, 중단한 원래 학습 작업 하나만 이력을 보존해 pending으로 되돌린다.
"""
from __future__ import annotations

import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import threading
import time

import run_weekend_queue as queue


EPOCHS = tuple(range(1, 11))
DATASETS = ('medqa_clean', 'medmcqa', 'mmlu_medical')


def primary_jobs(root: Path) -> list[dict]:
    jobs = [job for job in queue.read_json(root / 'preparation.json')['jobs'] if job.get('primary')]
    expected = {(lr, condition, seed) for lr in (1e-4, 3e-5)
                for condition in ('clean', 'joint') for seed in (20261023, 20261024, 20261025)}
    keys = [(float(job['lr']), job['condition'], int(job['seed'])) for job in jobs]
    if len(keys) != len(expected) or set(keys) != expected or any(job['epochs'] != 10 for job in jobs):
        raise ValueError('Expected twelve primary ten-epoch training runs')
    # 같은 LR·seed의 두 방법을 번갈아 평가해 비교 가능한 실제 곡선부터 남긴다.
    return sorted(jobs, key=lambda job: (-float(job['lr']), int(job['seed']),
                                       ('clean', 'joint').index(job['condition'])))


def checkpoints_ready(job: dict) -> bool:
    output = Path(job['output'])
    state = output / 'train_state.json'
    if not state.is_file() or queue.read_json(state).get('completed_epochs', 0) < 10:
        return False
    return all((output / f'epoch_{epoch}' / 'adapter' / filename).is_file()
               for epoch in EPOCHS for filename in ('adapter_config.json', 'adapter_model.safetensors'))


def completed_epochs(root: Path, jobs: list[dict]) -> dict[tuple[str, int], float]:
    completed = {}
    for job in jobs:
        for epoch in EPOCHS:
            folder = root / 'epoch_curves/evaluations' / job['name'] / f'epoch_{epoch}'
            marker = folder / 'COMPLETE.json'
            if not marker.is_file():
                continue
            value = queue.read_json(marker)
            if (value.get('status') != 'complete' or value.get('job') != job['name']
                    or value.get('epoch') != epoch or set(value.get('datasets', [])) != set(DATASETS)):
                raise ValueError(f'Invalid epoch completion marker: {marker}')
            summary = queue.read_json(folder / 'summary.json')
            duration = sum(max(0, float(summary['datasets'][name]['seconds_this_invocation']))
                           for name in DATASETS)
            completed[job['name'], epoch] = duration
    return completed


def restore_interrupted_job(root: Path, plan: dict, name: str, gpu: int) -> str:
    """기존 job 정의·GPU를 유지하고 완료 epoch 이후부터 다시 시작하게 한다."""
    with queue.locked(root / '.queue.lock'):
        jobs = {job['name']: job for job in plan['jobs']}
        if name not in jobs or jobs[name].get('category') != 'training':
            raise ValueError('Only the explicitly interrupted training job may be restored')
        records = queue.job_records(root, plan)
        record = records[name]
        if record.get('gpu') != gpu:
            raise ValueError('Interrupted job belongs to a different physical GPU')
        if record['status'] in ('pending', 'complete'):
            return record['status']
        if record['status'] != 'interrupted':
            raise ValueError(f'Cannot restore {name} from {record["status"]}')
        record.setdefault('previous_attempts', []).append(
            {key: value for key, value in record.items() if key != 'previous_attempts'})
        record.update(status='pending', retried_at=queue.timestamp(),
                      retry_reason='Resume original GPU after diagnostic epoch-curve evaluation')
        queue.write_json(root / 'jobs' / f'{name}.json', record)
        # 중단 때문에 blocked가 된 구성요소 선택·평가도 같은 lock에서 해제한다.
        queue.reconcile(root, plan, records)
        return 'pending'


class CurveWorker:
    def __init__(self, root: Path, gpu: int, interrupted_job: str, batch_size: int,
                 poll_seconds: float = 15):
        self.root, self.gpu = root.resolve(), gpu
        self.plan = queue.load_plan(self.root)
        self.jobs = primary_jobs(self.root)
        self.deadline = queue.parse_time(self.plan['deadline'])
        self.interrupted_job, self.batch_size = interrupted_job, batch_size
        self.poll_seconds = poll_seconds
        self.directory = self.root / 'epoch_curves'
        self.directory.mkdir(parents=True, exist_ok=True)
        self.state_path = self.directory / 'worker.json'
        self.stop = threading.Event()
        self.signal_received = None
        self.child = None
        self.last_plot_count = -1
        self.state = {'pid': os.getpid(), 'host': queue.HOST, 'gpu': gpu, 'status': 'starting',
                      'started_at': queue.timestamp(), 'deadline': self.plan['deadline'],
                      'current_job': None, 'interrupted_job': interrupted_job,
                      'jobs': [job['name'] for job in self.jobs], 'expected_epochs': 120,
                      'batch_size': batch_size,
                      'plan_sha256': hashlib.sha256((self.root / 'plan.json').read_bytes()).hexdigest(),
                      'selection_policy': 'Diagnostic test trajectories; original dev-only selection is unchanged.'}

    def save(self, **updates) -> None:
        self.state.update(updates, updated_at=queue.timestamp())
        queue.write_json(self.state_path, self.state)

    def on_signal(self, signum, _frame) -> None:
        self.signal_received = signum
        self.stop.set()

    def stop_reason(self) -> str | None:
        if self.stop.is_set():
            return f'received signal {self.signal_received}'
        if queue.now() >= self.deadline:
            return 'deadline reached'
        return None

    def pause(self) -> None:
        self.stop.wait(max(0, min(self.poll_seconds, (self.deadline - queue.now()).total_seconds())))

    def selection_provenance(self) -> dict:
        path = self.root / 'selection/primary.json'
        if path.is_file():
            return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                    'observed_at': queue.timestamp()}
        return {'status': 'not yet available; selection does not block diagnostic evaluation'}

    def refresh(self, *, plot: bool = True) -> dict:
        completed = completed_epochs(self.root, self.jobs)
        durations = [seconds for seconds in completed.values() if seconds > 0]
        seconds_per_epoch = statistics.mean(durations) if durations else None
        remaining = seconds_per_epoch * (120 - len(completed)) if durations else None
        self.save(completed_epochs=len(completed), completed_dataset_evaluations=3 * len(completed),
                  observed_mean_epoch_seconds=seconds_per_epoch, estimated_remaining_seconds=remaining,
                  estimated_finish_at=(queue.now() + timedelta(seconds=remaining)).isoformat()
                      if remaining is not None else None,
                  estimate_note='Mean completed full-epoch inference time; excludes model loading and checkpoint/GPU waits.',
                  primary_selection=self.selection_provenance())
        if plot and completed and len(completed) != self.last_plot_count and not self.stop_reason():
            self.plot()
            self.last_plot_count = len(completed)
        return completed

    def run_child(self, command: list[str], log_path: Path, *, monitor: bool) -> int:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open('a', encoding='utf-8') as log:
            log.write(json.dumps({'started_at': queue.timestamp(), 'command': command}) + '\n')
            log.flush()
            self.child = subprocess.Popen(command, cwd=self.plan['working_directory'], env=self.env,
                                          stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            self.save(child_pid=self.child.pid, child_pgid=self.child.pid, log=str(log_path))
            try:
                while self.child.poll() is None:
                    if self.stop_reason():
                        queue.terminate_child(self.child)
                        return self.child.returncode
                    if monitor:
                        self.refresh()
                    self.pause()
                return self.child.returncode
            finally:
                if self.child.poll() is None:
                    queue.terminate_child(self.child)
                self.child = None
                self.save(child_pid=None, child_pgid=None)

    def plot(self) -> None:
        # 평가 자식과 별개인 CPU plot만 실행한다. 실패해도 원본 예측은 보존한다.
        command = [self.plan['python'], str(self.root / 'code/scripts/plot_epoch_curves.py'),
                   '--root', str(self.root)]
        plot_child = None
        try:
            with (self.directory / 'plot.log').open('a', encoding='utf-8') as log:
                plot_child = subprocess.Popen(command, cwd=self.plan['working_directory'], env=self.env,
                                              stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                started = time.monotonic()
                while plot_child.poll() is None:
                    if self.stop_reason() or time.monotonic() - started >= 60:
                        queue.terminate_child(plot_child)
                        break
                    self.stop.wait(.25)
            self.save(plot_returncode=plot_child.returncode, plot_updated_at=queue.timestamp())
        except OSError as error:
            self.save(plot_error=repr(error))
        finally:
            if plot_child is not None and plot_child.poll() is None:
                queue.terminate_child(plot_child)

    def evaluate_jobs(self) -> None:
        self.env = queue.environment(self.root, self.plan, self.gpu)
        uuid = queue.gpu_uuid(self.gpu)
        pending = list(self.jobs)
        self.refresh()
        while pending and not self.stop_reason():
            completed = self.refresh()
            pending = [job for job in pending if not all((job['name'], epoch) in completed for epoch in EPOCHS)]
            if not pending:
                break
            ready = [job for job in pending if checkpoints_ready(job)]
            if not ready:
                records = queue.job_records(self.root, self.plan)
                bad = [job['name'] for job in pending
                       if records[job['name']]['status'] in queue.TERMINAL]
                if bad:
                    raise RuntimeError(f'Training ended without all requested saved checkpoints: {bad}')
                self.save(status='waiting_for_checkpoints', current_job=None,
                          waiting_for_jobs=[job['name'] for job in pending])
                self.pause()
                continue
            pids = queue.compute_pids(uuid)
            if pids:
                self.save(status='waiting_for_gpu', current_job=None, waiting_for_pids=pids)
                self.pause()
                continue
            job = ready[0]
            command = [self.plan['python'], '-u', '-m', 'gaim.epoch_curve_eval', '--root', str(self.root),
                       '--job', job['name'], '--epochs', *map(str, EPOCHS), '--gpu', str(self.gpu),
                       '--batch-size', str(self.batch_size)]
            self.save(status='running', current_job=job['name'], waiting_for_pids=[], waiting_for_jobs=[])
            code = self.run_child(command, self.directory / 'logs' / f'{job["name"]}.log', monitor=True)
            if self.stop_reason():
                break
            if code:
                raise RuntimeError(f'{job["name"]}: evaluator exited with {code}')
            completed = self.refresh()
            if not all((job['name'], epoch) in completed for epoch in EPOCHS):
                raise RuntimeError(f'{job["name"]}: evaluator exited without ten complete epochs')
            pending.remove(job)

    def run(self) -> int:
        (self.root / 'workers').mkdir(parents=True, exist_ok=True)
        old_handlers = {sig: signal.signal(sig, self.on_signal) for sig in (signal.SIGTERM, signal.SIGINT)}
        resume = False
        code = 0
        try:
            # 기존 worker와 같은 lock으로 GPU4의 소유권을 단독 유지한다.
            with queue.locked(self.root / 'workers' / f'gpu{self.gpu}.lock', nonblocking=True):
                self.save()
                try:
                    self.evaluate_jobs()
                    self.save(status='interrupted' if self.stop_reason() else 'complete',
                              reason=self.stop_reason(), current_job=None, finished_at=queue.timestamp())
                    code = 130 if self.signal_received else 0
                except Exception as error:
                    self.save(status='failed', error=repr(error), current_job=None, finished_at=queue.timestamp())
                    print(f'Epoch curve queue failed: {error}', file=sys.stderr, flush=True)
                    code = 1
                finally:
                    # 명시적인 중단 signal은 존중한다. 정상 완료·실패·마감은 원래 작업을 복원한다.
                    if self.signal_received is None:
                        restored = restore_interrupted_job(self.root, self.plan, self.interrupted_job, self.gpu)
                        self.save(original_job_status=restored, original_job_restored_at=queue.timestamp())
                        resume = queue.now() < self.deadline
            if resume and self.signal_received is None:
                self.save(original_queue_resumed_at=queue.timestamp())
                command = [self.plan['python'], str(self.root / 'code/scripts/run_weekend_queue.py'),
                           '--root', str(self.root), '--gpu', str(self.gpu)]
                # lock을 놓은 뒤 이 Python process만 교체한다. tmux 부모 shell은 계속 남는다.
                os.execv(command[0], command)
            return code
        finally:
            for sig, handler in old_handlers.items():
                signal.signal(sig, handler)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--gpu', type=int, choices=(4,), required=True)
    parser.add_argument('--interrupted-job', required=True)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--poll-seconds', type=float, default=15)
    args = parser.parse_args()
    if args.batch_size < 1 or not 0 < args.poll_seconds <= 30:
        parser.error('Positive batch size and poll interval in (0, 30] required')
    return CurveWorker(args.root, args.gpu, args.interrupted_job, args.batch_size, args.poll_seconds).run()


if __name__ == '__main__':
    raise SystemExit(main())
