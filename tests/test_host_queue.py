"""CPU 자식 프로세스로 GPU별 종료 격리와 실패 시 후속 작업 중단을 확인한다."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

from gaim import host_queue

ROOT = Path(__file__).resolve().parents[1]


def start(plan, gpu):
    return subprocess.Popen([sys.executable, '-m', 'gaim.host_queue', 'run',
                             '--plan', str(plan), '--gpu', str(gpu)],
                            cwd=ROOT, start_new_session=True,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def wait_for(path):
    deadline = time.monotonic() + 10
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert path.exists()


def job(name, marker, body):
    return {'name': name, 'complete': str(marker),
            'command': [sys.executable, '-c', body]}


def test_completed_marker_skips_and_failure_stops_queue(tmp_path):
    complete = tmp_path / 'complete'
    complete.touch()
    unexpected = tmp_path / 'unexpected'
    plan = tmp_path / 'plan.json'
    plan.write_text(json.dumps({'working_directory': str(ROOT), 'gpu_jobs': {'0': [
        job('skip', complete, 'raise RuntimeError("must skip")'),
        job('fail', tmp_path / 'failed_marker', 'raise SystemExit(7)'),
        job('never', unexpected, f'open({str(unexpected)!r}, "w").close()'),
    ]}}))
    process = start(plan, 0)
    assert process.wait(timeout=10) != 0
    assert not unexpected.exists()
    assert json.loads(host_queue.worker_path(plan, 0).read_text())['status'] == 'failed'
    assert not (tmp_path / 'jobs/gpu0_skip.json').exists()
    assert json.loads((tmp_path / 'jobs/gpu0_fail.json').read_text())['status'] == 'failed'


def test_job_custom_paths_and_report(tmp_path):
    marker, report_marker = tmp_path / 'done', tmp_path / 'report_done'
    state_path = tmp_path / 'legacy/jobs/train.json'
    custom = job('train', marker, f'open({str(marker)!r}, "w").close()')
    custom.update(state_path=str(state_path),
                  log_path=str(tmp_path / 'legacy/logs/train.log'),
                  report_command=[sys.executable, '-c',
                                  f'import json; assert json.load(open({str(state_path)!r}))["status"] == "complete"; '
                                  f'open({str(report_marker)!r}, "w").close()'])
    plan = tmp_path / 'plan.json'
    plan.write_text(json.dumps({'working_directory': str(ROOT), 'gpu_jobs': {'0': [custom]}}))
    assert start(plan, 0).wait(timeout=10) == 0
    assert report_marker.exists()
    record = json.loads(Path(custom['state_path']).read_text())
    assert record['status'] == 'complete'
    assert record['execution_seconds'] >= 0
    assert record['started_at'] <= record['finished_at']
    assert Path(custom['log_path']).exists()


@pytest.mark.skipif(not Path('/proc').exists(), reason='Linux process identity verification')
def test_stopping_gpu6_preserves_gpu0_and_skips_queued_child(tmp_path):
    plan = tmp_path / 'plan.json'
    jobs = {}
    for gpu in (0, 6):
        ready = tmp_path / f'ready{gpu}'
        jobs[str(gpu)] = [
            job('sleep', tmp_path / f'done{gpu}',
                f'import os,time; open({str(ready)!r}, "w").write(str(os.getpid())); time.sleep(60)'),
            job('never', tmp_path / f'next{gpu}',
                f'open({str(tmp_path / f"next{gpu}")!r}, "w").close()')]
    plan.write_text(json.dumps({'working_directory': str(ROOT), 'gpu_jobs': jobs}))
    workers = {gpu: start(plan, gpu) for gpu in (0, 6)}
    try:
        for gpu in (0, 6):
            wait_for(tmp_path / f'ready{gpu}')
        host_queue.stop(plan, 6)
        assert workers[6].wait(timeout=3) != 0
        assert workers[0].poll() is None
        assert not (tmp_path / 'next6').exists()
        assert json.loads(host_queue.worker_path(plan, 6).read_text())['status'] == 'stopped'
        child6 = int((tmp_path / 'ready6').read_text())
        assert not Path(f'/proc/{child6}').exists()
        with pytest.raises(ValueError, match='host/GPU'):
            host_queue.validate_worker(
                json.loads(host_queue.worker_path(plan, 0).read_text()), plan, 6)
    finally:
        for process in workers.values():
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def test_refuses_shared_tmux_process_group(tmp_path, monkeypatch):
    plan = tmp_path / 'plan.json'
    plan.write_text(json.dumps({'working_directory': str(ROOT), 'gpu_jobs': {'0': []}}))
    monkeypatch.setattr(host_queue.os, 'getpgrp', lambda: os.getpid() + 1)
    with pytest.raises(RuntimeError, match='setsid'):
        host_queue.run(plan, 0)
