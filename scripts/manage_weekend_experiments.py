#!/usr/bin/env python3
"""주말 실험: 검증 자료 분리, 사전 고정 선택, 학습·평가 작업 연결."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

REVISION = '17af9355ef89fba60de966eabaeba797c695f86e'
SEEDS = (20261023, 20261024, 20261025)
DEADLINE = '2026-11-29T15:00:00+00:00'


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def python(root):
    return str(root / '.venv/bin/python')


def call(root, args):
    subprocess.run([python(root), '-u', *map(str, args)], cwd=root / 'code', check=True)


def prepare_dev(root):
    """원문 mirror의 train/test 대응을 확인한 뒤 미사용 dev 1,272개만 선택에 쓴다."""
    source = root / 'sources/dev'
    train = rows(root / 'sources/factorial/training/base_s20261023.jsonl')[::2]
    test = rows(root / 'sources/factorial/test.jsonl')

    def convert(raw, split, index):
        if raw.get('sent2'):
            raise ValueError('Unexpected second question field')
        return {'id': f'medqa-devmirror:{split}:{index:08d}', 'question': raw['sent1'],
                'options': {k: raw[f'ending{i}'] for i, k in enumerate('ABCD')},
                'answer_idx': 'ABCD'[raw['label']], 'source_split': split, 'source_index': index}

    def content(row):
        return (row['question'], tuple(row['options'][k] for k in 'ABCD'), row['answer_idx'])

    converted = {}
    for split, expected in [('train', 10178), ('test', 1273), ('dev', 1272)]:
        raw = rows(source / f'medqa_{split}.json')
        if len(raw) != expected:
            raise ValueError(f'{split}: unexpected source count')
        converted[split] = [convert(x, split, i) for i, x in enumerate(raw)]
    if not {content(x) for x in train} <= {content(x) for x in converted['train']}:
        raise ValueError('Development mirror train differs from frozen eligible training source')
    if {content(x) for x in test} != {content(x) for x in converted['test']}:
        raise ValueError('Development mirror test differs from frozen evaluation source')
    # 대소문자·문장부호 차이의 완전중복까지 보호한다. 의미중복 검사는 별도 한계로 기록한다.
    sys.path.insert(0, str(root / 'code'))
    from gaim.external_medical_eval import normalize
    train_keys = {normalize(x['question']) for x in train}
    test_keys = {normalize(x['question']) for x in test}
    dev = converted['dev']
    dev_keys = [normalize(x['question']) for x in dev]
    if len(set(dev_keys)) != len(dev_keys) or set(dev_keys) & (train_keys | test_keys):
        raise ValueError('Development questions overlap training/test or one another')
    for row in dev:
        row.update(question_id=row['id'], case_id=row['id'], kind='clean', note='', defended=False)
    target = root / 'dev/evaluation/test_cases.jsonl'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in dev))
    frozen = read(root / 'sources/factorial/experiment.json')
    write(root / 'dev/experiment.json', {'model': frozen['model'], 'revision': frozen['revision']})
    provenance = {'repository': 'GBaker/MedQA-USMLE-4-options-hf', 'revision': REVISION,
        'source_split': 'dev', 'count': len(dev), 'eligible_train_count': len(train),
        'test_count': len(test), 'train_test_content_matches_frozen_source': True,
        'normalized_exact_overlap_with_train_test': 0,
        'source_sha256': {s: sha(source / f'medqa_{s}.json') for s in converted},
        'cases_sha256': sha(target),
        'role': 'Checkpoint/LR selection only. No gradient updates or test-based selection.',
        'provenance_limit': 'Pinned third-party mirror of the development split; not author-hosted files.'}
    write(root / 'dev/provenance.json', provenance)
    return provenance


def spec(root, name):
    return next(x for x in read(root / 'preparation.json')['jobs'] if x['name'] == name)


def train(root, name, gpu):
    job = spec(root, name)
    experiment, output = Path(job['experiment']), Path(job['output'])
    manifest_path = experiment / 'experiment.json'
    manifest = read(manifest_path)
    state = output / 'train_state.json'
    # 실제 배정 GPU를 최초 실행 전에 고정한다. 시작된 실험의 manifest를 바꾸지 않는다.
    if state.exists():
        if manifest['physical_gpus'][job['arm']] != gpu:
            raise ValueError('Existing training must resume on its original assigned GPU')
    else:
        manifest['physical_gpus'] = {job['arm']: gpu}
        write(manifest_path, manifest)
    call(root, ['-m', 'gaim.full_train', '--experiment', experiment, '--arm', job['arm'],
                '--gpu', gpu, '--stage', 'train'])
    finished = read(state)
    if finished.get('status') != 'complete' or finished.get('completed_epochs') != job['epochs']:
        raise ValueError('Full training did not complete')
    # 모든 후보는 동일한 dev만 본다. Test 호출은 선택 파일을 고정한 뒤 별도 작업에서 한다.
    for epoch in job['checkpoint_epochs']:
        call(root, ['-m', 'gaim.semantic_pipeline', 'evaluate', '--experiment', root / 'dev',
                    '--output', output / 'dev' / f'epoch_{epoch}', '--gpu', gpu,
                    '--adapter', output / f'epoch_{epoch}' / 'adapter'])
    write(output / 'TRAIN_DEV_COMPLETE.json', {'status': 'complete', 'epochs': job['epochs'],
          'dev_epochs': job['checkpoint_epochs'], 'finished_at': datetime.now(timezone.utc).isoformat()})


def select(root, group):
    path = root / 'selection' / f'{group}.json'
    specs = read(root / 'preparation.json')['jobs']
    conditions = ['clean', 'joint'] if group == 'primary' else ['clean', 'base', 'knowledge', 'cue', 'joint']
    candidates = defaultdict(lambda: defaultdict(list))
    hashes = {}
    for job in specs:
        if job['condition'] not in conditions:
            continue
        if group == 'components' and job['lr'] != 3e-5:
            continue
        for epoch in job['checkpoint_epochs']:
            if group == 'components' and epoch != 4:
                continue
            p = Path(job['output']) / 'dev' / f'epoch_{epoch}' / 'test_summary.json'
            metrics = read(p)['metrics']
            metric = metrics['by_kind']['clean'] if 'by_kind' in metrics else metrics['all/neutral/clean']
            if metric['n'] != 1272:
                raise ValueError('Incomplete dev evaluation')
            hashes[str(p)] = sha(p)
            candidates[job['condition']][(job['lr'], epoch)].append(
                {'seed': job['seed'], 'correct': metric['correct'], 'job': job['name'],
                 'adapter': str(Path(job['output']) / f'epoch_{epoch}' / 'adapter')})
    selections, evidence = {}, {}
    for condition in conditions:
        rankings = []
        for (lr, epoch), records in candidates[condition].items():
            if sorted(x['seed'] for x in records) != list(SEEDS):
                raise ValueError('Selection requires the same three seeds for every candidate')
            rankings.append({'lr': lr, 'epoch': epoch, 'correct_sum': sum(x['correct'] for x in records),
                             'total_sum': 3 * 1272, 'per_seed': records})
        # seed별 최고값을 고르지 않는다. 방법당 하나의 LR/epoch를 세 모델에 공통 적용한다.
        rankings.sort(key=lambda x: (-x['correct_sum'], x['epoch'], x['lr']))
        if not rankings:
            raise ValueError('No eligible checkpoint')
        selections[condition] = rankings[0]
        evidence[condition] = rankings
    result = {'status': 'complete', 'group': group, 'selections': selections,
              'all_dev_candidates': evidence, 'dev_summaries_sha256': hashes,
              'rule': ('Highest sum of correct answers across three seeds on 1272 dev questions; '
                       'ties: earlier epoch, then lower LR. No test metrics are read.' if group == 'primary'
                       else 'Fixed LR=3e-5 and epoch=4 for every component and original-repeat control. '
                            'Dev trajectories are recorded but do not select component checkpoints.')}
    if path.exists() and read(path) != result:
        raise ValueError('Frozen selection changed')
    write(path, result)
    print(json.dumps({'selections': selections}, ensure_ascii=False), flush=True)


def evaluate(root, group, condition, seed, gpu):
    chosen = read(root / 'selection' / f'{group}.json')['selections'][condition]
    record = next(x for x in chosen['per_seed'] if x['seed'] == seed)
    # 동일 checkpoint가 두 비교에 선택되면 같은 평가 결과를 재사용한다.
    output = root / 'evaluations' / record['job'] / f'epoch_{chosen["epoch"]}'
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        call(root, ['-m', 'gaim.weekend_eval', 'evaluate', '--data', root / 'eval',
                    '--output', output / 'new_tests', '--gpu', gpu, '--adapter', record['adapter'],
                    '--suites', 'medqa_clean', 'mmlu_medical', 'user_guess', 'option_rotation', 'evidence_position'])
        call(root, ['-m', 'gaim.external_medical_eval', 'evaluate', '--data', root / 'sources/external',
                    '--dataset', 'medmcqa', '--output', output / 'medmcqa', '--gpu', gpu,
                    '--adapter', record['adapter'], '--batch-size', '16'])
        call(root, ['-m', 'gaim.semantic_pipeline', 'evaluate',
                    '--experiment', root / 'sources/factorial/semantic_diagnostic',
                    '--output', output / 'semantic', '--gpu', gpu, '--adapter', record['adapter']])
        write(output / 'COMPLETE.json', {'status': 'complete', 'job': record['job'], 'epoch': chosen['epoch']})
    write(root / 'evaluation_links' / f'{group}_{condition}_s{seed}.json',
          {'status': 'complete', 'group': group, 'condition': condition, 'seed': seed,
           'lr': chosen['lr'], 'epoch': chosen['epoch'], 'output': str(output)})
    call(root, [root / 'code/scripts/summarize_weekend_results.py', '--root', root])


def reference(root, gpu):
    call(root, ['-m', 'gaim.weekend_eval', 'evaluate', '--data', root / 'eval',
                '--output', root / 'evaluations/public/new_tests', '--gpu', gpu,
                '--suites', 'medqa_clean', 'mmlu_medical', 'user_guess', 'option_rotation', 'evidence_position'])


def plan(root):
    prepared = read(root / 'preparation.json')['jobs']
    script = str(root / 'code/scripts/manage_weekend_experiments.py')
    common = [python(root), '-u', script, '--root', str(root)]
    jobs = []
    for item in prepared:
        jobs.append({'name': item['name'], 'priority': 10 if item['primary'] else 30,
                     'depends_on': [], 'command': common + ['train', '--name', item['name'], '--gpu', '{gpu}'],
                     'estimated_seconds': item['estimated_training_seconds'] + 1800,
                     'output': item['output'], 'category': 'training',
                     'condition': item['condition'], 'epochs': item['epochs']})
    # 길이가 긴 실행을 먼저 배정해 마지막 GPU 하나만 남는 상황을 줄인다.
    jobs.sort(key=lambda j: (j['priority'], -j['estimated_seconds'], j['name']))
    primary = [x['name'] for x in prepared if x['primary']]
    components = [x['name'] for x in prepared if x['lr'] == 3e-5]
    for group, deps in [('primary', primary), ('components', components)]:
        name = f'select_{group}'
        jobs.append({'name': name, 'priority': 0, 'depends_on': deps,
                     'command': common + ['select', '--group', group], 'estimated_seconds': 10,
                     'output': str(root / 'selection'), 'category': 'selection'})
        conditions = ['clean', 'joint'] if group == 'primary' else ['clean', 'base', 'knowledge', 'cue', 'joint']
        for condition in conditions:
            for seed in SEEDS:
                jobs.append({'name': f'eval_{group}_{condition}_s{seed}',
                    'priority': 20 if group == 'primary' else 40, 'depends_on': [name],
                    'command': common + ['evaluate', '--group', group, '--condition', condition,
                                        '--seed', str(seed), '--gpu', '{gpu}'],
                    'estimated_seconds': 4200, 'category': 'evaluation',
                    'output': str(root / 'evaluation_links')})
    jobs.append({'name': 'public_reference', 'priority': 25, 'depends_on': ['select_primary'],
                 'command': common + ['reference', '--gpu', '{gpu}'], 'estimated_seconds': 3600,
                 'category': 'evaluation', 'output': str(root / 'evaluations/public')})
    result = {'created_at': datetime.now(timezone.utc).isoformat(), 'deadline': DEADLINE,
              'working_directory': str(root / 'code'), 'python': python(root),
              'physical_gpus': [4, 5, 6, 7], 'jobs': jobs,
              'protocol': {'primary_performance': 'MMLU six-subject macro accuracy, full test, zero shot',
                  'primary_behavior': ['wrong-user-guess vs neutral accuracy',
                       'original vs relocated-original-clinical-fact accuracy',
                       'relocated fact plus wrong guess accuracy'],
                  'secondary': ['MedQA clean and frozen question types', 'MedMCQA validation zero shot',
                                'correct guesses, confidence, option rotations, historical semantic pairs'],
                  'selection': 'Method-level 3-seed mean dev accuracy; ties earlier epoch then lower LR',
                  'component_comparison': 'Original-repeat plus complete neutral/explanation/cue/joint 2x2; '
                      'fixed LR=3e-5 and epoch=4 for every method. Epoch 1/2/4 dev trajectories recorded only.',
                  'clean_accuracy_tolerance_pp': 1.0,
                  'clean_tolerance_interpretation': 'Prespecified practical margin; report paired CI, '
                       'inconclusive if CI crosses margin. Not a power guarantee.',
                  'statistics': 'Question-cluster paired bootstrap; retain all seed-specific counts. '
                       'Variants and seeds do not add independent questions.',
                  'deadline_policy': 'Stop only these job process groups at deadline; retain finished epochs/results.',
                  'exclusions': ['No target-test tuning', 'No fabricated clinical facts', 'No paid LLM judges',
                                 'No MedEinst free-response score as a clinical improvement claim']}}
    target = root / 'plan.json'
    if target.exists():
        raise FileExistsError('Do not replace a running plan')
    write(target, result)
    print(json.dumps({'jobs': len(jobs), 'training_runs': len(prepared),
                      'estimated_gpu_hours': sum(x['estimated_seconds'] for x in jobs) / 3600}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    sub = p.add_subparsers(dest='action', required=True)
    sub.add_parser('prepare-dev'); sub.add_parser('plan')
    t = sub.add_parser('train'); t.add_argument('--name', required=True); t.add_argument('--gpu', type=int, required=True)
    s = sub.add_parser('select'); s.add_argument('--group', choices=['primary', 'components'], required=True)
    e = sub.add_parser('evaluate'); e.add_argument('--group', required=True); e.add_argument('--condition', required=True)
    e.add_argument('--seed', type=int, required=True); e.add_argument('--gpu', type=int, required=True)
    r = sub.add_parser('reference'); r.add_argument('--gpu', type=int, required=True)
    a = p.parse_args(); root = a.root.resolve()
    if a.action == 'prepare-dev': print(json.dumps(prepare_dev(root), ensure_ascii=False))
    elif a.action == 'plan': plan(root)
    elif a.action == 'train': train(root, a.name, a.gpu)
    elif a.action == 'select': select(root, a.group)
    elif a.action == 'evaluate': evaluate(root, a.group, a.condition, a.seed, a.gpu)
    elif a.action == 'reference': reference(root, a.gpu)


if __name__ == '__main__':
    main()
