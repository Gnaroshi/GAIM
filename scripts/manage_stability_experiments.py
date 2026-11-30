#!/usr/bin/env python3
"""1epoch 모델에서 이어 학습하며 매 epoch 검증·평가하는 고정 GPU 실행기.

이 파일은 과거 실험을 수정하지 않는다. 새 폴더 안에 복사한 자료·가중치만
사용하고, 2~10epoch의 학습과 평가를 GPU마다 세 번 순서대로 수행한다.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import shutil
import statistics
import subprocess
import sys
import threading
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from gaim.full_train import MODEL, REVISION, read_jsonl, validate_experiment_rows

SEEDS = (20261023, 20261024, 20261025)
ASSIGNMENTS = {4: ('clean', 'low_cosine'), 5: ('joint', 'low_cosine'),
               6: ('clean', 'low_cosine_retention'), 7: ('joint', 'low_cosine_retention')}
GPU_LAYOUT = {
    4: (('clean', 'low_cosine', 0), ('joint', 'low_cosine', 1), ('clean', 'low_cosine_retention', 2)),
    5: (('joint', 'low_cosine', 0), ('clean', 'low_cosine', 1), ('joint', 'low_cosine_retention', 2)),
    6: (('clean', 'low_cosine_retention', 0), ('joint', 'low_cosine_retention', 1), ('clean', 'low_cosine', 2)),
    7: (('joint', 'low_cosine_retention', 0), ('clean', 'low_cosine_retention', 1), ('joint', 'low_cosine', 2)),
}
QUESTIONS, ROWS, EPOCHS, START_EPOCH = 10174, 20348, 10, 1
DATASETS = ('dev', 'medqa_clean', 'medmcqa', 'mmlu_medical')
EVAL_SECONDS = 500.0
BEHAVIOR_SECONDS = 3000.0
BEHAVIOR_SUITES = ('user_guess', 'evidence_position', 'option_rotation')


def now():
    return datetime.now(timezone.utc)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def contained(root, path):
    value = Path(path).resolve()
    if not value.is_relative_to(root.resolve()):
        raise ValueError(f'Runtime input must stay in this run directory: {path}')
    return value


def link_or_copy(source, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def job_specs(root):
    result = []
    for gpu, items in GPU_LAYOUT.items():
        for condition, policy, seed_index in items:
            seed = SEEDS[seed_index]
            training = root / 'sources/training' / f'{condition}.jsonl'
            source_name = f'{condition}_lr3e5_s{seed}'
            source = root / 'sources/initial' / source_name
            name = f'{condition}_{policy}_s{seed}'
            experiment = root / 'experiments' / name
            result.append({'name': name, 'condition': condition, 'policy': policy,
                'seed': seed, 'gpu': gpu, 'arm': condition, 'epochs': EPOCHS,
                'start_epoch': START_EPOCH, 'source_job': source_name,
                'source_initial': str(source), 'source_adapter': str(source / 'epoch_1/adapter'),
                'source_training': str(training), 'experiment': str(experiment),
                'output': str(experiment / 'arms' / condition),
                'teacher_cache': str(root / 'teacher' / f'{condition}_s{seed}.json'),
                'retention_weight': 0.5 if policy.endswith('_retention') else 0.0,
                'lr': 3e-6, 'min_lr': 3e-7, 'rows_per_epoch': ROWS,
                'questions': QUESTIONS, 'evaluation_batch_size': 16})
    return result


def prepare(root):
    root = root.resolve()
    if (root / 'preparation.json').exists():
        raise FileExistsError('Preparation already exists; preserve the fixed study.')
    jobs = job_specs(root)
    training_rows = {}
    for job in jobs:
        condition = job['condition']
        source = contained(root, job['source_initial'])
        manifest = read(source / 'experiment.json')
        state = read(source / 'train_state.json')
        if manifest.get('model') != MODEL or manifest.get('revision') != REVISION:
            raise ValueError('Unexpected public starting checkpoint')
        if state.get('completed_epochs', 0) < 1:
            raise ValueError('Source has no completed first epoch')
        if condition not in training_rows:
            training = contained(root, job['source_training'])
            training_rows[condition] = read_jsonl(training)
        rows = training_rows[condition]
        if len(rows) != ROWS or validate_experiment_rows(manifest, rows, condition) != QUESTIONS:
            raise ValueError('The complete frozen training data is required')
        expected = manifest.get('data_sha256', {}).get(f'training/{condition}.jsonl')
        if expected is not None and sha(job['source_training']) != expected:
            raise ValueError('Copied training data differs from the original source')
        epoch = source / 'epoch_1'
        for file in ('adapter/adapter_config.json', 'adapter/adapter_model.safetensors', 'optimizer.pt'):
            if not (epoch / file).is_file():
                raise FileNotFoundError(epoch / file)
        duration = [x['training_seconds'] for x in state.get('epoch_timings', []) if x['epoch'] == 1]
        training_seconds = float(duration[0]) if duration else (6030 if condition == 'clean' else 9017)
        job['source_training_sha256'] = sha(job['source_training'])
        job['source_manifest_sha256'] = sha(source / 'experiment.json')
        job['source_state_sha256'] = sha(source / 'train_state.json')
        job['source_adapter_sha256'] = sha(epoch / 'adapter/adapter_model.safetensors')
        job['source_optimizer_sha256'] = sha(epoch / 'optimizer.pt')
        job['expected_epoch_training_seconds'] = training_seconds
        job['estimated_seconds'] = (9 * training_seconds + 10 * EVAL_SECONDS
                                    + (1200 if job['retention_weight'] else 9 * EVAL_SECONDS + 2 * BEHAVIOR_SECONDS)
                                    + 2 * BEHAVIOR_SECONDS)
    # 같은 환자 원문·선지·정답과 문항 순서를 두 학습 입력 조건에서 유지한다.
    fields = ('question', 'options', 'answer_idx')
    for clean, joint in zip(training_rows['clean'], training_rows['joint']):
        if any(clean[key] != joint[key] for key in fields):
            raise ValueError('Medical training content differs between conditions')
    result = {'schema_version': 1, 'study': 'stability_20261129', 'created_at': now().isoformat(),
        'model': MODEL, 'revision': REVISION, 'jobs': jobs, 'seeds': list(SEEDS),
        'physical_gpus': list(ASSIGNMENTS), 'source_questions': QUESTIONS,
        'training_rows_per_epoch': ROWS, 'continued_epochs': list(range(2, 11)),
        'copied_source_epoch': 1, 'evaluation_epochs': list(range(1, 11)),
        'evaluation_batch_size': 16, 'deadline': None,
        'deadline_reason': 'New explicit continuation request; the completed weekend study deadline is historical.',
        'selection': 'Common epoch maximizing three-seed mean dev accuracy for each condition/policy; ties choose earlier epoch. No test scores.',
        'runtime_inputs': 'All files are copied inside this run directory; source snapshots are immutable.'}
    write(root / 'preparation.json', result)
    for job in jobs:
        write(root / 'jobs' / f'{job["name"]}.json', {'name': job['name'], 'status': 'pending', 'gpu': job['gpu']})
    return result


def materialize(root, job):
    """복사한 1epoch 상태를 새 실험에 연결한다. 원래 optimizer/RNG는 그대로 둔다."""
    experiment, output = Path(job['experiment']), Path(job['output'])
    manifest_path, state_path = experiment / 'experiment.json', output / 'train_state.json'
    if state_path.exists():
        return read(state_path)
    source = Path(job['source_initial'])
    manifest = deepcopy(read(source / 'experiment.json'))
    settings = dict(manifest['training'])
    settings.update(epochs=EPOCHS, lr=job['lr'], lr_schedule='cosine_continuation',
        microbatch=16, effective_batch=16, seed=job['seed'],
        continuation_lr_schedule='cosine', continuation_start_epoch=1,
        continuation_min_lr=job['min_lr'], retention_weight=job['retention_weight'],
        retention_temperature=2.0, paired_batches=False, distillation_weight=0.0)
    settings.pop('arm_settings', None)
    if job['retention_weight']:
        cache = contained(root, job['teacher_cache'])
        if not cache.is_file():
            raise FileNotFoundError('Generate the frozen teacher cache before fixing the training manifest')
        settings.update(retention_cache=str(cache), retention_cache_sha256=sha(cache))
    manifest.update(training=settings, physical_gpus={job['arm']: job['gpu']},
        study='stability_20261129', continuation_policy=job['policy'],
        initialization='Copied epoch-1 LoRA, AdamW moments and RNG from matching source condition/seed.',
        source_continuation={k: job[k] for k in ('source_job', 'source_manifest_sha256', 'source_state_sha256',
                                               'source_adapter_sha256', 'source_optimizer_sha256', 'source_training_sha256')})
    manifest['physical_gpu_assignment_status'] = 'Fixed before continuation.'
    manifest['checkpoint_epochs_for_validation'] = list(range(1, 11))
    manifest['selection'] = {'criterion': 'Three-seed mean dev accuracy, same epoch per condition/policy; tie earlier epoch.',
                             'test_data_used_for_selection': False}
    training = experiment / 'training' / f'{job["arm"]}.jsonl'
    if not training.exists():
        link_or_copy(job['source_training'], training)
    manifest['data_sha256'] = {f'training/{job["arm"]}.jsonl': sha(training)}
    write(manifest_path, manifest)
    checkpoint = output / 'epoch_1'
    if not checkpoint.exists():
        shutil.copytree(source / 'epoch_1', checkpoint, copy_function=link_or_copy)
    original = read(source / 'train_state.json')
    state = {key: deepcopy(original[key]) for key in ('microbatch', 'batch_probes', 'max_prompt_tokens',
        'min_prompt_tokens', 'total_prompt_tokens_per_epoch', 'trainable_parameters') if key in original}
    state.update(status='training', completed_epochs=1, optimizer_steps=math.ceil(ROWS / 16),
        processed_rows=ROWS, source_questions=QUESTIONS, rows_per_epoch=ROWS,
        epoch_timings=[x for x in original.get('epoch_timings', []) if x['epoch'] == 1],
        source_continuation=manifest['source_continuation'],
        signature={'experiment_sha256': sha(manifest_path), 'dataset_sha256': sha(training),
            'model': MODEL, 'revision': REVISION, 'seed': job['seed'], 'epochs': EPOCHS,
            'effective_batch': 16, 'learning_rate': job['lr'], 'physical_gpu': str(job['gpu'])})
    write(state_path, state)
    return state


def metric(path):
    data = read(path)
    value = data['metrics']['accuracy']
    if value['total'] != 1272 or not 0 <= value['correct'] <= 1272:
        raise ValueError('Selection requires all 1,272 dev questions')
    return value


def select(root):
    with (root / '.selection.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return select_locked(root)


def select_locked(root):
    """시험 파일은 읽지 않는다. 모든 seed/epoch dev 결과가 있는 조건만 선택한다."""
    prepared = read(root / 'preparation.json')
    result = {'updated_at': now().isoformat(), 'status': 'pending', 'selections': {}, 'pending': [],
              'rule': prepared['selection'], 'dev_count_per_seed': 1272}
    for condition, policy in ASSIGNMENTS.values():
        jobs = [j for j in prepared['jobs'] if (j['condition'], j['policy']) == (condition, policy)]
        key = f'{condition}_{policy}'
        if sorted(j['seed'] for j in jobs) != list(SEEDS):
            raise ValueError('Selection needs the same three seeds')
        candidates = []
        for epoch in range(1, 11):
            paths = [root / 'evaluations' / j['name'] / f'epoch_{epoch}' / 'dev/summary.json' for j in jobs]
            if not all(p.exists() and (p.parent / 'EVAL_COMPLETE').exists() for p in paths):
                continue
            scores = [metric(p) for p in paths]
            candidates.append({'epoch': epoch, 'correct_sum': sum(s['correct'] for s in scores),
                'total_sum': 3 * 1272, 'per_seed': [{'seed': j['seed'], 'correct': s['correct'],
                    'job': j['name'], 'adapter': str(Path(j['output']) / f'epoch_{epoch}/adapter')}
                    for j, s in zip(jobs, scores)]})
        if len(candidates) != 10:
            result['pending'].append(key)
            continue
        result['selections'][key] = max(candidates, key=lambda x: (x['correct_sum'], -x['epoch']))
    if not result['pending']:
        result['status'] = 'complete'
    path = root / 'selection.json'
    if path.exists():
        previous = read(path)
        if previous.get('status') == 'complete':
            if previous['selections'] != result['selections'] or result['status'] != 'complete':
                raise ValueError('Final development-only selection changed')
            selected_pointers(root, prepared['jobs'], previous)
            return previous
    write(path, result)
    if result['status'] == 'complete':
        selected_pointers(root, prepared['jobs'], result)
    return result


def selected_pointers(root, jobs, selection):
    """최종 epoch와 검증 점수를 기록한다. 세 반복 모두 같은 선택 규칙을 쓴다."""
    selection_sha256 = sha(root / 'selection.json')
    for job in jobs:
        chosen = selection['selections'][f'{job["condition"]}_{job["policy"]}']
        pointer = {'job': job['name'], 'epoch': chosen['epoch'], 'model': MODEL, 'revision': REVISION,
            'adapter': str(Path(job['output']) / f'epoch_{chosen["epoch"]}/adapter'),
            'selection_sha256': selection_sha256, 'selection_rule': selection['rule'],
            'dev_correct_sum': chosen['correct_sum'], 'dev_total_sum': chosen['total_sum'],
            'test_used_for_selection': False}
        write(Path(job['output']) / 'SELECTED_MODEL.json', pointer)


def environment(root, gpu):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER='PCI_BUS_ID',
               PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false')
    for key, value in {'HF_HOME': '.cache/huggingface', 'HF_HUB_CACHE': '.cache/huggingface/hub',
        'XDG_CACHE_HOME': '.cache', 'TRITON_CACHE_DIR': f'.cache/triton/gpu{gpu}',
        'TMPDIR': f'tmp/gpu{gpu}', 'TORCHINDUCTOR_CACHE_DIR': f'.cache/inductor/gpu{gpu}'}.items():
        path = root / value
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    env['PATH'] = str(root / '.venv/bin') + os.pathsep + env.get('PATH', '')
    env['VIRTUAL_ENV'] = str(root / '.venv')
    headers = root / '.deps/usr/include'
    if headers.exists():
        includes = [str(headers), str(headers / 'python3.10'), str(headers / 'x86_64-linux-gnu/python3.10')]
        env['CPATH'] = os.pathsep.join(includes + ([env['CPATH']] if env.get('CPATH') else []))
    return env


def gpu_pids(gpu):
    text = subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-compute-apps=pid',
                                    '--format=csv,noheader,nounits'], text=True, timeout=20)
    return sorted({int(line.strip()) for line in text.splitlines() if line.strip()})


def kill_child(child):
    """worker 자신이 시작한 process group만 종료한다. tmux shell은 보존한다."""
    for sig, timeout in ((signal.SIGTERM, 8), (signal.SIGKILL, 5)):
        try:
            os.killpg(child.pid, sig)
        except ProcessLookupError:
            break
        try:
            child.wait(timeout=timeout)
            break
        except subprocess.TimeoutExpired:
            continue


def evaluation_complete(root, job, epoch):
    folder = root / 'evaluations' / job['name'] / f'epoch_{epoch}'
    return (folder / 'COMPLETE.json').exists() and all(
        (folder / name / 'EVAL_COMPLETE').exists() for name in DATASETS)


def reference_complete(root, job, epoch):
    folder = root / 'reference_evaluations' / job['source_job'] / f'epoch_{epoch}'
    return (folder / 'COMPLETE.json').exists() and all(
        (folder / name / 'EVAL_COMPLETE').exists() for name in DATASETS)


def behavior_complete(root, job, epoch, reference=False):
    base = 'reference_behavior_evaluations' if reference else 'behavior_evaluations'
    name = job['source_job'] if reference else job['name']
    folder = root / base / name / f'epoch_{epoch}'
    return (folder / 'COMPLETE.json').exists() and all(
        (folder / suite / 'EVAL_COMPLETE').exists() for suite in BEHAVIOR_SUITES)


def status(root):
    prepared = read(root / 'preparation.json')
    records = {j['name']: read(root / 'jobs' / f'{j["name"]}.json') for j in prepared['jobs']}
    observed = now()
    result = {'observed_at': observed.isoformat(), 'job_counts': dict(Counter(r['status'] for r in records.values())), 'gpus': {}}
    selection_path = root / 'selection.json'
    selection = read(selection_path) if selection_path.exists() else {}
    for gpu in ASSIGNMENTS:
        jobs = [j for j in prepared['jobs'] if j['gpu'] == gpu]
        worker = root / 'workers' / f'gpu{gpu}.json'
        info = read(worker) if worker.exists() else {'status': 'not_started'}
        before_selection = 0.0
        per_job_remaining = {}
        for job in jobs:
            record = records[job['name']]
            if record['status'] == 'complete':
                per_job_remaining[job['name']] = 0.0
                continue
            state = Path(job['output']) / 'train_state.json'
            completed = read(state).get('completed_epochs', 1) if state.exists() else 1
            evaluated = sum(evaluation_complete(root, job, e) for e in range(1, 11))
            remaining = max(0, 10 - completed) * job['expected_epoch_training_seconds'] + max(0, 10 - evaluated) * EVAL_SECONDS
            if job['retention_weight'] and not Path(job['teacher_cache']).exists():
                remaining += 1200
            if not job['retention_weight']:
                remaining += sum(not reference_complete(root, job, epoch) for epoch in range(2, 11)) * EVAL_SECONDS
                remaining += sum(not behavior_complete(root, job, epoch, reference=True)
                                 for epoch in (1, 10)) * BEHAVIOR_SECONDS
            if not behavior_complete(root, job, 10):
                remaining += BEHAVIOR_SECONDS
            per_job_remaining[job['name']] = remaining
            before_selection += remaining
        behavior = root / 'workers' / f'gpu{gpu}_behavior_complete.json'
        after_selection = 0.0
        if not behavior.exists():
            for job in jobs:
                chosen = selection.get('selections', {}).get(f'{job["condition"]}_{job["policy"]}')
                if not chosen or not behavior_complete(root, job, chosen['epoch']):
                    after_selection += BEHAVIOR_SECONDS
        current_remaining = per_job_remaining.get(info.get('current_job'))
        result['gpus'][str(gpu)] = {**info,
            'preselection_remaining_seconds': before_selection,
            'preselection_ready_at': (observed + timedelta(seconds=before_selection)).isoformat(),
            'selected_behavior_remaining_seconds': after_selection,
            'current_job_estimated_remaining_seconds': current_remaining,
            'current_job_estimated_finish_at': (observed + timedelta(seconds=current_remaining)).isoformat()
                if current_remaining else None,
            'estimate_note': 'Source observed epoch durations plus full-evaluation allowances. Final ETA includes waiting for all twelve jobs before common selection; external GPU waits and partial-phase progress are excluded.'}
    # 먼저 끝난 GPU도 전체 12개 실행을 기다린 뒤 최종 선택 모델을 평가한다.
    # 자기 대기열 길이만으로 종료 시각을 계산하면 이 공통 대기 시간을 누락한다.
    common_ready = max(info['preselection_remaining_seconds'] for info in result['gpus'].values())
    result['selection_ready_at'] = (observed + timedelta(seconds=common_ready)).isoformat()
    for info in result['gpus'].values():
        remaining = common_ready + info['selected_behavior_remaining_seconds']
        if info['status'] == 'complete':
            remaining = 0.0
        info['selection_barrier_wait_seconds'] = max(0.0, common_ready - info['preselection_remaining_seconds'])
        info['estimated_remaining_seconds'] = remaining
        info['estimated_finish_at'] = (observed + timedelta(seconds=remaining)).isoformat() if remaining else None
    return result


class Worker:
    def __init__(self, root, gpu):
        self.root, self.gpu = root.resolve(), gpu
        self.jobs = [j for j in read(root / 'preparation.json')['jobs'] if j['gpu'] == gpu]
        self.stop = threading.Event()
        self.child = None
        self.current = None
        self.state = {'status': 'starting', 'gpu': gpu, 'pid': os.getpid(), 'host': os.uname().nodename,
                      'started_at': now().isoformat(), 'current_job': None}

    def save(self, **extra):
        self.state.update(extra, updated_at=now().isoformat())
        write(self.root / 'workers' / f'gpu{self.gpu}.json', self.state)

    def signal(self, signum, _frame):
        self.save(stop_signal=signum)
        self.stop.set()

    def run_command(self, argv, log, phase):
        if self.stop.is_set():
            raise InterruptedError('Worker was stopped')
        self.save(phase=phase, command=argv, phase_started_at=now().isoformat())
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open('a') as output:
            self.child = subprocess.Popen(argv, cwd=self.root / 'code', env=environment(self.root, self.gpu),
                stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
            self.save(child_pid=self.child.pid, child_pgid=self.child.pid)
            while self.child.poll() is None:
                if self.stop.wait(15):
                    kill_child(self.child)
                    raise InterruptedError('Worker was stopped; unfinished epoch will resume from its previous checkpoint')
                self.save()
            code = self.child.returncode
            self.child = None
            self.save(child_pid=None, child_pgid=None)
            if code:
                raise RuntimeError(f'{phase} exited with {code}; see {log}')

    def score(self, job, epoch, log):
        if evaluation_complete(self.root, job, epoch):
            return
        self.run_command([str(self.root / '.venv/bin/python'), '-u', '-m', 'gaim.stability_eval',
            '--root', str(self.root), '--job', job['name'], '--epoch', str(epoch), '--gpu', str(self.gpu),
            '--mode', 'evaluate'], log, f'evaluate_epoch_{epoch}')
        if not evaluation_complete(self.root, job, epoch):
            raise ValueError('Evaluator did not finish all four full datasets')
        self.report()

    def report(self):
        """보고서 오류가 완료된 예측이나 다음 학습을 막지 않도록 따로 기록한다."""
        script = self.root / 'code/scripts/summarize_stability_results.py'
        if not script.exists():
            self.save(report_status='not_installed')
            return
        try:
            self.run_command([str(self.root / '.venv/bin/python'), '-u', str(script),
                '--root', str(self.root)], self.root / 'logs' / f'summary_gpu{self.gpu}.log', 'summarize')
            self.save(report_status='complete', report_error=None)
        except (RuntimeError, OSError) as error:
            self.save(report_status='failed', report_error=str(error))

    def behavior(self, job, epoch, log, *, reference=False):
        if behavior_complete(self.root, job, epoch, reference):
            return
        mode = 'reference_behavior' if reference else 'behavior'
        self.run_command([str(self.root / '.venv/bin/python'), '-u', '-m', 'gaim.stability_eval',
            '--root', str(self.root), '--job', job['name'], '--epoch', str(epoch),
            '--gpu', str(self.gpu), '--mode', mode], log, f'{mode}_epoch_{epoch}')
        if not behavior_complete(self.root, job, epoch, reference):
            raise ValueError('Behavior evaluation did not complete all three suites')
        self.report()

    def run_job(self, job):
        path = self.root / 'jobs' / f'{job["name"]}.json'
        record = read(path)
        if record['status'] == 'complete':
            return
        # Explicitly starting the same GPU worker resumes its own interrupted jobs.
        if record['status'] in ('failed', 'interrupted', 'running'):
            record.setdefault('previous_attempts', []).append({k: v for k, v in record.items() if k != 'previous_attempts'})
        record.update(status='running', started_at=now().isoformat(), worker_pid=os.getpid())
        write(path, record)
        self.current = job
        self.save(status='running', current_job=job['name'])
        log = self.root / 'logs' / f'{job["name"]}.log'
        try:
            if job['retention_weight'] and not Path(job['teacher_cache']).exists():
                self.run_command([str(self.root / '.venv/bin/python'), '-u', '-m', 'gaim.stability_eval',
                    '--root', str(self.root), '--job', job['name'], '--gpu', str(self.gpu), '--mode', 'teacher'], log, 'teacher_cache')
            materialize(self.root, job)
            self.score(job, 1, log)
            for epoch in range(2, 11):
                state = read(Path(job['output']) / 'train_state.json')
                if state['completed_epochs'] < epoch:
                    self.run_command([str(self.root / '.venv/bin/python'), '-u', '-m', 'gaim.full_train',
                        '--experiment', job['experiment'], '--arm', job['arm'], '--gpu', str(self.gpu),
                        '--stage', 'train', '--until-epoch', str(epoch)], log, f'train_epoch_{epoch}')
                state = read(Path(job['output']) / 'train_state.json')
                if state['completed_epochs'] < epoch:
                    raise ValueError('Trainer did not save the complete requested epoch')
                self.score(job, epoch, log)
            self.behavior(job, 10, log)
            if not job['retention_weight']:
                for epoch in range(2, 11):
                    if reference_complete(self.root, job, epoch):
                        continue
                    self.run_command([str(self.root / '.venv/bin/python'), '-u', '-m', 'gaim.stability_eval',
                        '--root', str(self.root), '--job', job['name'], '--epoch', str(epoch),
                        '--gpu', str(self.gpu), '--mode', 'reference'], log, f'reference_epoch_{epoch}')
                    if not reference_complete(self.root, job, epoch):
                        raise ValueError('Reference evaluation did not finish all four datasets')
                    self.report()
                for epoch in (1, 10):
                    self.behavior(job, epoch, log, reference=True)
            record.update(status='complete', finished_at=now().isoformat())
            write(path, record)
            select(self.root)
        except BaseException as error:
            record.update(status='interrupted' if isinstance(error, (InterruptedError, KeyboardInterrupt)) else 'failed',
                          finished_at=now().isoformat(), error=str(error))
            write(path, record)
            raise
        finally:
            self.current = None

    def final_behavior(self):
        """세 반복의 공통 epoch가 정해진 뒤 오답 추측 등 별도 입력을 평가한다."""
        marker = self.root / 'workers' / f'gpu{self.gpu}_behavior_complete.json'
        if marker.exists():
            return
        prepared = read(self.root / 'preparation.json')
        while True:
            if self.stop.is_set():
                raise InterruptedError('Stopped while waiting for the shared dev selection')
            records = [read(self.root / 'jobs' / f'{j["name"]}.json') for j in prepared['jobs']]
            failed = [r['name'] for r in records if r['status'] in ('failed', 'interrupted')]
            if failed:
                raise RuntimeError(f'Cannot select all repetitions; incomplete failed jobs: {failed}')
            if all(r['status'] == 'complete' for r in records):
                break
            self.save(status='waiting_for_selection', current_job=None)
            self.stop.wait(15)
        selection = select(self.root)
        if selection['status'] != 'complete':
            raise ValueError('Completed jobs have incomplete development evaluations')
        for job in self.jobs:
            chosen = selection['selections'][f'{job["condition"]}_{job["policy"]}']
            log = self.root / 'logs' / f'{job["name"]}_behavior.log'
            self.save(status='running', current_job=job['name'])
            self.behavior(job, chosen['epoch'], log)
        write(marker, {'status': 'complete', 'gpu': self.gpu, 'jobs': [j['name'] for j in self.jobs],
                       'selection_sha256': sha(self.root / 'selection.json'), 'finished_at': now().isoformat()})
        self.report()

    def run(self):
        directory = self.root / 'workers'
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / f'gpu{self.gpu}.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            signal.signal(signal.SIGTERM, self.signal)
            signal.signal(signal.SIGINT, self.signal)
            try:
                for job in self.jobs:
                    if read(self.root / 'jobs' / f'{job["name"]}.json')['status'] == 'complete':
                        continue
                    while True:
                        if self.stop.is_set():
                            raise InterruptedError('Worker stopped while waiting for GPU')
                        pids = gpu_pids(self.gpu)
                        if not pids:
                            break
                        self.save(status='waiting_for_gpu', waiting_for_pids=pids)
                        self.stop.wait(15)
                    self.run_job(job)
                self.final_behavior()
                self.save(status='complete', current_job=None, phase=None, finished_at=now().isoformat())
            except BaseException as error:
                if self.child is not None and self.child.poll() is None:
                    kill_child(self.child)
                self.save(status='interrupted' if isinstance(error, (InterruptedError, KeyboardInterrupt)) else 'failed',
                          error=str(error), child_pid=None, child_pgid=None, finished_at=now().isoformat())
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('prepare')
    work = sub.add_parser('worker'); work.add_argument('--gpu', type=int, choices=list(ASSIGNMENTS), required=True)
    sub.add_parser('status'); sub.add_parser('select')
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == 'prepare':
        result = prepare(root); print(json.dumps({'jobs': len(result['jobs']), 'status': 'prepared'}))
    elif args.action == 'worker':
        Worker(root, args.gpu).run()
    elif args.action == 'status':
        print(json.dumps(status(root), ensure_ascii=False, indent=2))
    else:
        print(json.dumps(select(root), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
