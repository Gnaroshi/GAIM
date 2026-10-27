"""고정된 2×2 의료 개념/비유 학습을 GPU별 독립 queue로 실행한다."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .full_data import read_jsonl, write_json
from .full_train import MODEL, REVISION

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ('base', 'knowledge', 'cue', 'joint')
SEEDS = (20261023, 20261024, 20261025)
GPUS = (4, 5, 6, 7)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def arm_name(condition, seed):
    return f'{condition}_s{seed}'


def assignments():
    # 각 조건을 세 seed에서 서로 다른 GPU에 배정한다.
    return {arm_name(condition, seed): GPUS[(index + offset) % 4]
            for offset, seed in enumerate(SEEDS) for index, condition in enumerate(CONDITIONS)}


def prepare(output: Path, source: Path, gloss: Path, common: Path, external: Path):
    from .factorial_data import initialize
    output, source, gloss, common, external = [p.resolve() for p in (output, source, gloss, common, external)]
    if (output / 'plan.json').exists():
        raise FileExistsError('Prepared plan already exists; preserve it and use its existing queue.')
    initialize(source, gloss / 'training/gloss_contrast.jsonl', output, data_seed=SEEDS[0])
    # 내부 검토 기록은 공개 재현의 필수 자료가 아니다. 기존 실행 hash는 그대로 보존한다.
    review = ROOT / 'codex/publication-private/docs/reviews/20261023_loop3.md'
    config = {'created_at': datetime.now(timezone.utc).isoformat(), 'source': str(source),
              'gloss': str(gloss), 'common': str(common), 'external': str(external),
              'seeds': list(SEEDS), 'physical_gpus': assignments(), 'generator_gpu': 5,
              'epochs': 2, 'evaluation_selection': 'fixed final epoch 2; no external score-based selection',
              'design_sha256': sha(ROOT / 'docs/EXPERIMENT_V2_20261023_KO.md'),
              'generation_refinement_sha256': sha(ROOT / 'docs/EXPERIMENT_V3_20261023_KO.md'),
              'review_sha256': sha(review) if review.is_file() else None,
              'code_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted((ROOT / 'gaim').glob('*.py'))}}
    write_json(output / 'pipeline.json', config)
    python = str(ROOT / '.venv/bin/python')
    plan = {'working_directory': str(ROOT), 'gpu_jobs': {str(g): [] for g in GPUS}}
    def job(gpu, name, command, marker):
        plan['gpu_jobs'][str(gpu)].append({'name': name, 'command': command, 'complete': str(marker),
            'report_command': [python, '-m', 'gaim.factorial_pipeline', 'report', '--output', str(output)]})
    for gpu in GPUS:
        if gpu == 7:
            job(gpu, 'public_external', [python, '-u', '-m', 'gaim.factorial_pipeline',
                'public-external', '--output', str(output), '--gpu', str(gpu)], output / 'PUBLIC_EXTERNAL_READY')
        command = [python, '-u', '-m', 'gaim.factorial_pipeline', 'generate' if gpu == 5 else 'await-data',
                   '--output', str(output), '--gpu', str(gpu)]
        job(gpu, 'generate_data' if gpu == 5 else 'await_data', command,
            output / ('DATA_READY' if gpu == 5 else f'GPU{gpu}_READY'))
        if gpu == 4:
            job(gpu, 'public_reference', [python, '-u', '-m', 'gaim.factorial_pipeline',
                'public', '--output', str(output), '--gpu', str(gpu)],
                output / 'references/public/ALL_EVAL_COMPLETE')
        for seed in SEEDS:
            arm = next(a for a, g in assignments().items() if g == gpu and a.endswith(str(seed)))
            job(gpu, arm, [python, '-u', '-m', 'gaim.factorial_pipeline', 'arm',
                          '--output', str(output), '--gpu', str(gpu), '--arm', arm],
                output / 'arms' / arm / 'ALL_EVAL_COMPLETE')
    write_json(output / 'plan.json', plan)
    report(output)
    return config


def await_common(config, gpu):
    worker = Path(config['common']) / 'workers' / f'gpu{gpu}.json'
    print(f'Waiting for the preceding common evaluation on GPU {gpu}.', flush=True)
    while True:
        if worker.exists():
            state = json.loads(worker.read_text())
            if state['status'] == 'complete':
                return
            if state['status'] in ('failed', 'interrupted', 'stopped'):
                raise RuntimeError(f'Preceding common evaluation stopped: {state}')
        time.sleep(5)


def assert_gpu_free(gpu):
    info = subprocess.check_output(['nvidia-smi', '-i', str(gpu),
        '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True).strip()
    if info:
        raise RuntimeError(f'GPU {gpu} has an existing compute process: {info}. No process was terminated.')


def generate(output, gpu):
    if gpu != 5:
        raise ValueError('The shared frozen generator is assigned GPU 5.')
    from .factorial_data import generate as generate_data, assemble
    config = json.loads((output / 'pipeline.json').read_text())
    await_common(config, gpu)
    assert_gpu_free(gpu)
    generate_data(output, gpu=gpu, batch_size=128)
    summary = assemble(output, seeds=SEEDS)
    source_manifest = json.loads((Path(config['source']) / 'experiment.json').read_text())
    manifest = {key: source_manifest[key] for key in ('dataset_id', 'dataset_revision', 'source_sha256',
                 'raw_counts', 'excluded') if key in source_manifest}
    manifest.update({'schema_version': 1, 'protocol': 'knowledge_cue_factorial_v1',
        'model': MODEL, 'revision': REVISION, 'arms': list(assignments()), 'physical_gpus': assignments(),
        'counts': {'train': 10174, 'test': 1273, 'rows_per_arm': 20348},
        'training': {'epochs': 2, 'effective_batch': 16, 'lr': 1e-4, 'seed': SEEDS[0],
                     'paired_batches': False, 'distillation_weight': 0.0,
                     'arm_settings': {arm_name(c, s): {'seed': s} for s in SEEDS for c in CONDITIONS}},
        'data_summary': summary, 'source_manifest_sha256': sha(Path(config['source']) / 'experiment.json'),
        'initialization': 'Independent public frozen checkpoint for every condition and seed.',
        'selection': 'Final epoch 2 fixed before any external evaluation.',
        'external_manifest_sha256': sha(Path(config['external']) / 'manifest.json'),
        'design_sha256': config['design_sha256'], 'review_sha256': config['review_sha256'],
        'generation_refinement_sha256': config['generation_refinement_sha256']})
    evaluation = output / 'evaluation'
    evaluation.mkdir(exist_ok=True)
    shutil.copy2(Path(config['common']) / 'evaluation/test_cases.jsonl', evaluation / 'test_cases.jsonl')
    manifest['data_sha256'] = {str(p.relative_to(output)): sha(p)
                             for folder in ('training', 'evaluation') for p in sorted((output / folder).glob('*.jsonl'))}
    write_json(output / 'experiment.json', manifest)
    semantic = output / 'semantic_diagnostic'
    (semantic / 'evaluation').mkdir(parents=True, exist_ok=True)
    shutil.copy2(output / 'experiment.json', semantic / 'experiment.json')
    shutil.copy2(evaluation / 'semantic_cases.jsonl', semantic / 'evaluation/test_cases.jsonl')
    (output / 'DATA_READY').write_text(datetime.now(timezone.utc).isoformat() + '\n')
    report(output)


def await_data(output, gpu):
    config = json.loads((output / 'pipeline.json').read_text())
    await_common(config, gpu)
    print('Waiting for the shared generation/data assembly, without allocating GPU memory.', flush=True)
    while not (output / 'DATA_READY').exists():
        state_file = output / 'workers/gpu5.json'
        if state_file.exists():
            state = json.loads(state_file.read_text())
            if state['status'] in ('failed', 'interrupted', 'stopped'):
                raise RuntimeError('Shared generation worker stopped; inspect GPU 5 log.')
        time.sleep(5)
    (output / f'GPU{gpu}_READY').write_text('ready\n')


def run_arm(output, arm, gpu):
    config = json.loads((output / 'pipeline.json').read_text())
    if assignments().get(arm) != gpu:
        raise ValueError('This arm is assigned to another physical GPU.')
    assert_gpu_free(gpu)
    python = str(ROOT / '.venv/bin/python')
    folder = output / 'arms' / arm
    commands = [
        [python, '-u', '-m', 'gaim.full_train', '--experiment', str(output), '--arm', arm, '--gpu', str(gpu)],
        [python, '-u', '-m', 'gaim.semantic_pipeline', 'evaluate', '--experiment', str(output / 'semantic_diagnostic'),
         '--output', str(folder / 'semantic'), '--gpu', str(gpu), '--adapter', str(folder / 'adapter')],
    ]
    for dataset in ('medmcqa', 'medeinst'):
        commands.append([python, '-u', '-m', 'gaim.external_medical_eval', 'evaluate',
            '--data', config['external'], '--dataset', dataset, '--gpu', str(gpu),
            '--adapter', str(folder / 'adapter'), '--output', str(folder / dataset), '--batch-size', '8'])
    for command in commands:
        print(json.dumps({'command': command}), flush=True)
        subprocess.run(command, check=True, cwd=ROOT)
    (folder / 'ALL_EVAL_COMPLETE').write_text('complete\n')
    report(output)


def public_reference(output, gpu):
    config = json.loads((output / 'pipeline.json').read_text())
    assert_gpu_free(gpu)
    python = str(ROOT / '.venv/bin/python')
    folder = output / 'references/public'
    for dataset_root, result in ((output, folder), (output / 'semantic_diagnostic', folder / 'semantic')):
        subprocess.run([python, '-u', '-m', 'gaim.semantic_pipeline', 'evaluate',
                        '--experiment', str(dataset_root), '--output', str(result), '--gpu', str(gpu)], check=True)
    while not (output / 'PUBLIC_EXTERNAL_READY').exists():
        state_path = output / 'workers/gpu7.json'
        if state_path.exists() and json.loads(state_path.read_text())['status'] in ('failed', 'stopped', 'interrupted'):
            raise RuntimeError('Public external evaluation stopped; see GPU 7 log.')
        time.sleep(5)
    (folder / 'ALL_EVAL_COMPLETE').write_text('complete\n')
    report(output)


def public_external(output, gpu):
    config = json.loads((output / 'pipeline.json').read_text())
    await_common(config, gpu)
    assert_gpu_free(gpu)
    python = str(ROOT / '.venv/bin/python')
    folder = output / 'references/public'
    for dataset in ('medmcqa', 'medeinst'):
        subprocess.run([python, '-u', '-m', 'gaim.external_medical_eval', 'evaluate',
            '--data', config['external'], '--dataset', dataset, '--gpu', str(gpu),
            '--output', str(folder / dataset), '--batch-size', '8'], check=True)
    (output / 'PUBLIC_EXTERNAL_READY').write_text('complete\n')
    report(output)


def report(output):
    config = json.loads((output / 'pipeline.json').read_text())
    models = {}
    for arm, gpu in config['physical_gpus'].items():
        folder = output / 'arms' / arm
        state_path = folder / 'train_state.json'
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        entry = {'gpu': gpu, 'status': 'complete' if (folder / 'ALL_EVAL_COMPLETE').exists() else state.get('status', 'queued'),
                 'training': state}
        if (folder / 'EVAL_COMPLETE').exists():
            from .routing_report import summarize
            entry['common_evaluation'] = summarize(read_jsonl(folder / 'test_predictions.jsonl'))
        for dataset in ('medmcqa', 'medeinst'):
            path = folder / dataset / 'summary.json'
            if path.exists():
                entry[dataset] = json.loads(path.read_text())
        models[arm] = entry
    # 독립 worker가 동시에 완료할 수 있으므로 고유 임시 파일을 쓴다.
    payload = {'updated_at': datetime.now(timezone.utc).isoformat(), 'data_ready': (output / 'DATA_READY').exists(), 'models': models}
    tmp = output / f'.results.{os.getpid()}.json'
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(output / 'RESULTS.json')
    lines = ['# 의료 개념 학습 × 의미 연상 학습', '', '2 epoch · 전체 MedQA train 10,174 · 각 조건 seed 3개.',
             '', '상태와 원자료를 먼저 보존합니다. 미완료 결과는 최종 성능으로 비교하지 않습니다.', '',
             '| 조건 | GPU | 상태 | 완료 epoch |', '|---|---:|---|---:|']
    for arm, row in models.items():
        lines.append(f"| {arm} | {row['gpu']} | {row['status']} | {row['training'].get('completed_epochs', 0)} |")
    tmpmd = output / f'.results.{os.getpid()}.md'
    tmpmd.write_text('\n'.join(lines) + '\n')
    tmpmd.replace(output / 'RESULTS_KO.md')
    from .factorial_report import report as detailed_report
    detailed_report(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'generate', 'await-data', 'arm', 'public', 'public-external', 'report'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--gloss', type=Path)
    parser.add_argument('--common', type=Path)
    parser.add_argument('--external', type=Path)
    parser.add_argument('--gpu', type=int)
    parser.add_argument('--arm')
    args = parser.parse_args()
    output = args.output.resolve()
    if args.command == 'prepare':
        prepare(output, args.source, args.gloss, args.common, args.external)
    elif args.command == 'generate':
        generate(output, args.gpu)
    elif args.command == 'await-data':
        await_data(output, args.gpu)
    elif args.command == 'arm':
        run_arm(output, args.arm, args.gpu)
    elif args.command == 'public':
        public_reference(output, args.gpu)
    elif args.command == 'public-external':
        public_external(output, args.gpu)
    else:
        report(output)


if __name__ == '__main__':
    main()
