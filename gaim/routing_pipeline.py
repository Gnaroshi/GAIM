"""두 GPU에서 출처 구분 학습을 실행하고 완료할 때마다 실제 결과를 기록한다."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

from .full_data import write_json


def now():
    return datetime.now(timezone.utc).isoformat()


def prepare(root: Path, source: Path, gpus=(2, 3)) -> dict:
    from .routing_data import prepare as prepare_data
    from .full_train import ROOT, file_sha
    root, source = root.resolve(), source.resolve()
    prepare_data(source, root, gpus=tuple(gpus))
    config = {
        'protocol': 'source_routing_v1', 'created_at': now(), 'source': str(source),
        'gpu_order': {str(gpus[0]): ['source_switch', 'clean'],
                      str(gpus[1]): ['reading_control', 'medical_augmentation']},
        'references': {str(gpus[0]): [{'name': 'public', 'adapter': None}],
                       str(gpus[1]): [{'name': 'old_clean_2ep',
                                       'adapter': str(source / 'arms/clean/adapter')}]},
        'epochs': 2,
        'code_sha256': {str(path.relative_to(ROOT)): file_sha(path)
                        for path in sorted((ROOT / 'gaim').glob('*.py'))},
    }
    write_json(root / 'pipeline.json', config)
    return config


def run(root: Path, gpu: int):
    from .full_pipeline import wait_for_gpu
    from .routing_report import report
    root = root.resolve()
    config = json.loads((root / 'pipeline.json').read_text())
    manifest = json.loads((root / 'experiment.json').read_text())
    if config.get('protocol') != 'source_routing_v1' or manifest.get('protocol') != 'source_routing_v1':
        raise ValueError('This worker only accepts source_routing_v1')
    if str(gpu) not in config['gpu_order']:
        raise ValueError('This GPU is not assigned to this experiment')
    for arm in config['gpu_order'][str(gpu)]:
        if int(manifest['physical_gpus'][arm]) != gpu:
            raise ValueError('Pipeline and training GPU assignment differ')
    logs, jobs = root / 'logs', root / 'jobs'
    logs.mkdir(exist_ok=True)
    jobs.mkdir(exist_ok=True)

    def job(name, command, complete):
        if complete.exists():
            print(f'[GPU {gpu}] {name}: already complete', flush=True)
            return True
        # GPU 확인은 worker가 수행한다. 다른 사용자의 작업은 중단하지 않는다.
        wait_for_gpu(gpu)
        state = {'status': 'running', 'gpu': gpu, 'started_at': now(), 'command': command}
        write_json(jobs / f'{name}.json', state)
        print(f'[GPU {gpu}] {name}: started; log={logs / (name + ".log")}', flush=True)
        start = time.perf_counter()
        try:
            with (logs / f'{name}.log').open('a') as handle:
                child = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT)
                try:
                    code = child.wait()
                except BaseException:
                    child.terminate()
                    child.wait()
                    raise
            success = code == 0 and complete.exists()
            state.update(status='complete' if success else 'failed', exit_code=code)
        except BaseException as error:
            state.update(status='interrupted', error=repr(error), finished_at=now(),
                         execution_seconds=round(time.perf_counter() - start, 3))
            write_json(jobs / f'{name}.json', state)
            report(root)
            raise
        state.update(finished_at=now(), execution_seconds=round(time.perf_counter() - start, 3))
        write_json(jobs / f'{name}.json', state)
        report(root)
        print(f'[GPU {gpu}] {name}: {state["status"]}', flush=True)
        return success

    # 같은 worker를 두 번 실행해 동일 GPU/출력에 중복 학습하지 않게 한다.
    with (root / f'.gpu{gpu}.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        results = []
        for arm in config['gpu_order'][str(gpu)]:
            results.append(job(arm, [sys.executable, '-u', '-m', 'gaim.full_train',
                '--experiment', str(root), '--arm', arm, '--gpu', str(gpu)],
                root / 'arms' / arm / 'EVAL_COMPLETE'))
        # 기준 모델 평가는 학습 뒤에 실행해 첫 학습 시작을 지연하지 않는다.
        for reference in config.get('references', {}).get(str(gpu), []):
            output = root / 'references' / reference['name']
            command = [sys.executable, '-u', '-m', 'gaim.semantic_pipeline', 'evaluate',
                       '--experiment', str(root), '--output', str(output), '--gpu', str(gpu)]
            if reference.get('adapter'):
                command += ['--adapter', reference['adapter']]
            results.append(job('ref_' + reference['name'], command, output / 'EVAL_COMPLETE'))
        report(root)
        if not all(results):
            raise RuntimeError('Some jobs failed; completed outputs were preserved. Inspect jobs/*.json')
        print(f'[GPU {gpu}] all assigned work complete: {root / "RESULTS_KO.md"}', flush=True)


def main():
    def stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--run-root', type=Path, required=True)
    prep.add_argument('--source-dir', type=Path, required=True)
    prep.add_argument('--gpus', type=int, nargs=2, default=(2, 3))
    worker = sub.add_parser('run')
    worker.add_argument('--run-root', type=Path, required=True)
    worker.add_argument('--gpu', type=int, required=True)
    summary = sub.add_parser('report')
    summary.add_argument('--run-root', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        print(json.dumps(prepare(args.run_root, args.source_dir, args.gpus), ensure_ascii=False, indent=2))
    elif args.command == 'run':
        run(args.run_root, args.gpu)
    else:
        from .routing_report import report
        report(args.run_root)


if __name__ == '__main__':
    main()
