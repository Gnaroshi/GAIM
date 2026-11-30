#!/usr/bin/env python3
"""Keep running training children alive while replacing their four queue managers."""
from __future__ import annotations
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def process(pid):
    folder = Path('/proc') / str(pid)
    return dict(pid=pid, pgid=os.getpgid(pid),
                start_ticks=folder.joinpath('stat').read_text().rsplit(')', 1)[1].split()[19],
                argv=folder.joinpath('cmdline').read_bytes().decode().strip('\0').split('\0'))


def prepare(root):
    root = root.resolve()
    plan_path = root / 'plan.json'
    original = read(plan_path)
    assert original['destination_host'] == 's8'
    assert set(original['gpu_jobs']) == {'4', '5', '6', '7'}
    python = str(root / '.venv/bin/python')
    active, parents, adopted = {}, [], []
    for gpu in (4, 5, 6, 7):
        worker = read(root / 'workers' / f'gpu{gpu}.json')
        assert worker['status'] == 'running'
        current = next(j for j in original['gpu_jobs'][str(gpu)] if j['name'] == worker['current_job'])
        parent = process(worker['pid'])
        assert parent['pid'] == parent['pgid']
        assert str(root / 'scripts/run_ten_epoch_queue.py') in parent['argv']
        assert str(plan_path) in parent['argv']
        children = [int(pid) for pid in Path(f'/proc/{parent["pid"]}/task/{parent["pid"]}/children').read_text().split()]
        assert len(children) == 1
        child = process(children[0])
        assert child['pgid'] == parent['pgid']
        assert 'gaim.full_train' in child['argv'] and '--stage' in child['argv']
        assert child['argv'][child['argv'].index('--stage') + 1] == 'train'
        assert str(root) in ' '.join(child['argv'])
        child.update(gpu=gpu, name=current['name'], parent_pid=parent['pid'], output=current['output'])
        parents.append(parent)
        adopted.append(child)
        active[gpu] = current

    pending = [deepcopy(j) for jobs in original['gpu_jobs'].values() for j in jobs
               if j['name'] not in {a['name'] for a in active.values()}]
    extra = read(root / 'matched_controls.json')
    # The matched-control preparer records the actual layout; use these paths
    # instead of guessing a data location or changing an active experiment.
    controls = extra['experiments']
    common = root / 'sources/runs/knowledge_cue_factorial_20261023_v3'
    semantic = common / 'semantic_diagnostic'
    external = root / 'sources/runs/external_medical_eval_20261023'
    for item in controls:
        destination = Path(item['destination'])
        folder = destination / 'arms/clean'
        commands = [[python, '-u', '-m', 'gaim.full_train', '--experiment', str(destination),
                     '--arm', 'clean', '--gpu', '0', '--stage', 'train']]
        for inputs, out in ((common, folder), (semantic, folder / 'semantic')):
            commands.append([python, '-u', '-m', 'gaim.semantic_pipeline', 'evaluate', '--experiment', str(inputs),
                             '--output', str(out), '--gpu', '0', '--adapter', str(folder / 'adapter')])
        for dataset in ('medmcqa', 'medeinst'):
            commands.append([python, '-u', '-m', 'gaim.external_medical_eval', 'evaluate', '--data', str(external),
                             '--dataset', dataset, '--gpu', '0', '--adapter', str(folder / 'adapter'),
                             '--output', str(folder / dataset), '--batch-size', '8'])
        commands.append([python, '-u', '-m', 'gaim.external_medical_eval', 'evaluate', '--data', str(external),
                         '--dataset', 'medmcqa', '--gpu', '0', '--adapter', str(folder / 'epoch_2/adapter'),
                         '--output', str(folder / 'epoch2_medmcqa'), '--batch-size', '8'])
        commands.append([python, str(root / 'scripts/summarize_ten_epoch_types.py'), '--predictions',
                         str(folder / 'test_predictions.jsonl'), '--labels', str(root / 'question_types.jsonl'),
                         '--output', str(folder / 'question_types.json')])
        pending.append(dict(name=item['name'], commands=commands, complete=str(folder / 'ALL_EVAL_COMPLETE'),
                            output=str(folder), estimated_seconds=item['estimated_training_seconds'] + item['estimated_eval_seconds'],
                            new_control=True, destination=str(destination)))

    loads = {gpu: active[gpu]['estimated_seconds'] if gpu in active else 0.0 for gpu in range(8)}
    queues = {str(gpu): [deepcopy(active[gpu])] if gpu in active else [] for gpu in range(8)}
    moves = []
    for job in sorted(pending, key=lambda j: -j['estimated_seconds']):
        gpu = min(loads, key=loads.get)
        if job.get('new_control'):
            destination = Path(job['destination'])
            manifest = read(destination / 'experiment.json')
            manifest['physical_gpus']['clean'] = gpu
            write(destination / 'experiment.json', manifest)
        elif job['name'] != 'old_clean':
            old_output = Path(job['output'])
            old_experiment = old_output.parent.parent
            arm = old_output.name
            destination = root / 'rebalanced' / job['name']
            destination.mkdir(parents=True, exist_ok=False)
            new_output = destination / 'arms' / arm
            # Pending models have never started in this execution.
            assert not (old_output / 'progress.jsonl').exists()
            assert not (old_output / 'TRAIN_COMPLETE').exists()
            state = read(old_output / 'train_state.json')
            assert state['completed_epochs'] == 2 and state['status'] == 'resume_pending'
            manifest = read(old_experiment / 'experiment.json')
            write(destination / 'provenance/prior_experiment.json', manifest)
            manifest['arms'] = [arm]
            manifest['physical_gpus'] = {arm: gpu}
            manifest['execution_reallocation'] = dict(source_experiment=str(old_experiment), gpu=gpu)
            write(destination / 'experiment.json', manifest)
            (destination / 'training').mkdir()
            os.link(old_experiment / 'training' / f'{arm}.jsonl', destination / 'training' / f'{arm}.jsonl')
            shutil.copytree(old_output, new_output, copy_function=os.link)
            # Unlink the hardlinked JSON before changing it; source records stay unchanged.
            (new_output / 'train_state.json').unlink()
            state['signature'].update(experiment_sha256=sha(destination / 'experiment.json'), physical_gpu=str(gpu))
            write(new_output / 'train_state.json', state)
            for command in job['commands']:
                for i, value in enumerate(command):
                    if value == str(old_experiment): command[i] = str(destination)
                    elif value == str(old_output) or value.startswith(str(old_output) + '/'):
                        command[i] = str(new_output) + value[len(str(old_output)):]
            job['complete'] = str(new_output / 'ALL_EVAL_COMPLETE')
            job['output'] = str(new_output)
        for command in job['commands']:
            if '--gpu' in command: command[command.index('--gpu') + 1] = str(gpu)
        moves.append(dict(name=job['name'], gpu=gpu, output=job['output']))
        queues[str(gpu)].append(job)
        loads[gpu] += job['estimated_seconds']

    for jobs in queues.values():
        for job in jobs:
            job['commands'].append([python, str(root / 'scripts/summarize_zero_shot.py'), '--root', str(root)])
    assert len({j['name'] for jobs in queues.values() for j in jobs}) == sum(map(len, queues.values())) == 18
    plan = deepcopy(original)
    plan.update(gpu_jobs=queues, total_conditions=18, fresh_matched_clean_controls=3,
                reallocated_at=datetime.now(timezone.utc).isoformat(),
                estimated_queue_hours={str(g): round(v/3600, 2) for g,v in loads.items()},
                adopted_running_training=adopted, reallocation=moves)
    backup = root / 'history/four_gpu'
    backup.mkdir(parents=True, exist_ok=False)
    shutil.copy2(plan_path, backup / 'plan.json')
    for name in ('workers', 'jobs'):
        if (root / name).exists(): shutil.copytree(root / name, backup / name)
    write(root / 'adopted_training.json', adopted)
    write(root / 'plan_all8_prepared.json', plan)
    # Recheck process identities immediately before replacing only the managers.
    for parent in parents: assert process(parent['pid']) == parent
    for child in adopted:
        actual = process(child['pid'])
        assert all(actual[k] == child[k] for k in ('pid','pgid','start_ticks','argv'))
    for parent in parents: os.kill(parent['pid'], signal.SIGKILL)
    for child in adopted:
        assert process(child['pid'])['start_ticks'] == child['start_ticks']
    write(plan_path, plan)
    print(json.dumps({'active_training_preserved':[x['pid'] for x in adopted],
                      'gpu_jobs':{g:[j['name'] for j in jobs] for g,jobs in queues.items()},
                      'estimated_queue_hours':plan['estimated_queue_hours']}, indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    prepare(p.parse_args().root)
