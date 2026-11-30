#!/usr/bin/env python3
"""Preserve the completed two-epoch runs and prepare their ten-epoch continuation."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
from statistics import median


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def link_file(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    os.link(source, target)


def prepare(repo, output, host):
    repo, output = repo.resolve(), output.resolve()
    if (output / 'plan.json').exists():
        raise FileExistsError('An execution plan already exists; do not overwrite a running plan.')
    sources = output / 'sources'
    factorial = sources / 'runs/knowledge_cue_factorial_20261023_v3'
    common = factorial
    semantic = factorial / 'semantic_diagnostic'
    external = sources / 'runs/external_medical_eval_20261023'
    python = str(repo / '.venv/bin/python')
    for name in ('.cache', '.deps', '.venv'):
        if (repo / name).exists() and not (sources / name).exists():
            (sources / name).symlink_to(repo / name, target_is_directory=True)
    created = datetime.now(timezone.utc).isoformat()
    evaluations = []
    specifications = []
    for arm in read(factorial / 'experiment.json')['arms']:
        folder = factorial / 'arms' / arm
        state = read(folder / 'train_state.json')
        elapsed = sum(t['training_seconds'] + t.get('checkpoint_seconds', 0)
                      for t in state['epoch_timings'])
        eval_seconds = 0
        for relative in ('test_summary.json', 'semantic/test_summary.json',
                         'medmcqa/summary.json', 'medeinst/summary.json'):
            metric = read(folder / relative)
            eval_seconds += metric.get('evaluation_seconds_this_invocation', metric.get('seconds_this_invocation', 0))
        evaluations.append(eval_seconds)
        specifications.append(dict(name=arm, source=factorial, arm=arm,
                                   destination=output / 'factorial', remaining_training_seconds=elapsed * 4,
                                   evaluation_seconds=eval_seconds))
    for name, relative in (
        ('gloss_clean', 'runs/option_semantics_20261019_ep2_sd2_20261020/gloss'),
        ('routing_clean', 'runs/source_routing_20261020_ep2_sd2_20261020'),
    ):
        source = sources / relative
        state = read(source / 'arms/clean/train_state.json')
        elapsed = sum(t['training_seconds'] + t.get('checkpoint_seconds', 0)
                      for t in state['epoch_timings'])
        specifications.append(dict(name=name, source=source, arm='clean',
                                   destination=output / name, remaining_training_seconds=elapsed * 4,
                                   evaluation_seconds=median(evaluations)))

    # The historical continuation already contains the exact original epoch-2
    # adapter AND optimizer. Re-evaluate its completed epoch-10 adapter.
    original = sources / 'runs/full_medqa_20260922'
    existing = sources / 'runs/full_medqa_20260929_ep10'
    for relative in ('adapter/adapter_model.safetensors', 'optimizer.pt'):
        assert sha(original / 'arms/clean/epoch_2' / relative) == sha(existing / 'arms/clean/epoch_2' / relative), relative
    existing_state = read(existing / 'arms/clean/train_state.json')
    assert existing_state['completed_epochs'] == 10
    old_state = read(original / 'arms/clean/train_state.json')
    for key in ('dataset_sha256', 'model', 'revision', 'seed', 'effective_batch', 'learning_rate'):
        assert old_state['signature'][key] == existing_state['signature'][key], key
    specifications.append(dict(name='old_clean', source=existing, arm='clean',
                               destination=output / 'old_clean', reuse_completed=True,
                               remaining_training_seconds=0, evaluation_seconds=median(evaluations)))

    # Longest jobs first; no coupling between GPUs or dependency on another queue.
    loads = {gpu: 0.0 for gpu in range(4, 8)}
    queues = {str(gpu): [] for gpu in loads}
    for spec in sorted(specifications, key=lambda x: -(x['remaining_training_seconds'] + x['evaluation_seconds'])):
        gpu = min(loads, key=loads.get)
        spec['gpu'] = gpu
        spec['estimated_seconds'] = spec['remaining_training_seconds'] + spec['evaluation_seconds']
        loads[gpu] += spec['estimated_seconds']
        queues[str(gpu)].append(spec)

    manifests = {}
    for spec in specifications:
        destination = spec['destination']
        if destination not in manifests:
            source_manifest = read(spec['source'] / 'experiment.json')
            manifest = deepcopy(source_manifest)
            write(destination / 'provenance/source_experiment.json', source_manifest)
            manifest['training']['epochs'] = 10
            manifest['selection'] = 'Fixed final epoch 10, requested on 2026-11-23; no test-based checkpoint selection.'
            manifest['initialization'] = 'Continue the saved epoch-2 adapter, AdamW state and RNG states; the historical completed ten-epoch control is reused.'
            manifest['execution_continuation'] = dict(created_at=created, source=str(spec['source']),
                source_manifest_sha256=sha(spec['source'] / 'experiment.json'),
                target_epochs=10, dataset_unchanged=True, destination_host=host)
            manifest['arms'] = []
            manifest['physical_gpus'] = {}
            manifests[destination] = manifest
        manifest = manifests[destination]
        arm = spec['arm']
        manifest['arms'].append(arm)
        manifest['physical_gpus'][arm] = spec['gpu']
        if 'epochs' in manifest['training'].get('arm_settings', {}).get(arm, {}):
            manifest['training']['arm_settings'][arm]['epochs'] = 10
    for destination, manifest in manifests.items():
        write(destination / 'experiment.json', manifest)

    migrations = []
    for spec in specifications:
        source, destination, arm, gpu = (spec[k] for k in ('source', 'destination', 'arm', 'gpu'))
        folder = destination / 'arms' / arm
        folder.mkdir(parents=True)
        state = read(source / 'arms' / arm / 'train_state.json')
        write(folder / 'provenance/source_train_state.json', state)
        before = deepcopy(state['signature'])
        if spec.get('reuse_completed'):
            shutil.copytree(source / 'arms' / arm / 'adapter', folder / 'adapter', copy_function=os.link)
            write(folder / 'train_state.json', state)
            write(folder / 'TRAIN_COMPLETE', {'epochs': 10, 'reused_from': str(source / 'arms' / arm)})
        else:
            data = source / 'training' / f'{arm}.jsonl'
            assert sha(data) == state['signature']['dataset_sha256'], str(data)
            assert state['completed_epochs'] == 2
            assert state['processed_rows'] == 40696 and state['optimizer_steps'] == 2544
            settings = dict(manifests[destination]['training'])
            settings.update(settings.get('arm_settings', {}).get(arm, {}))
            assert settings.get('lr', settings.get('learning_rate')) == before['learning_rate']
            assert settings['effective_batch'] == before['effective_batch']
            assert settings.get('seed', manifests[destination].get('seed')) == before['seed']
            checkpoint = source / 'arms' / arm / 'epoch_2'
            assert (checkpoint / 'optimizer.pt').stat().st_size > 0
            assert (checkpoint / 'adapter/adapter_model.safetensors').stat().st_size > 0
            link_file(data, destination / 'training' / f'{arm}.jsonl')
            shutil.copytree(checkpoint, folder / 'epoch_2', copy_function=os.link)
            state['signature'].update(experiment_sha256=sha(destination / 'experiment.json'), epochs=10, physical_gpu=str(gpu))
            state['execution_continuation'] = dict(source_signature=before,
                source=str(source / 'arms' / arm), resume_from_epoch=2, added_epochs=8,
                source_microbatch=state.get('microbatch'), note='Re-probe microbatch on the destination GPU; effective batch remains unchanged.')
            state.update(status='resume_pending', microbatch=0, batch_probes=[])
            write(folder / 'train_state.json', state)
        commands = []
        if not spec.get('reuse_completed'):
            commands.append([python, '-u', '-m', 'gaim.full_train', '--experiment', str(destination),
                             '--arm', arm, '--gpu', str(gpu), '--stage', 'train'])
        for inputs, target in ((common, folder), (semantic, folder / 'semantic')):
            commands.append([python, '-u', '-m', 'gaim.semantic_pipeline', 'evaluate', '--experiment', str(inputs),
                             '--output', str(target), '--gpu', str(gpu), '--adapter', str(folder / 'adapter')])
        for dataset in ('medmcqa', 'medeinst'):
            commands.append([python, '-u', '-m', 'gaim.external_medical_eval', 'evaluate', '--data', str(external),
                             '--dataset', dataset, '--gpu', str(gpu), '--adapter', str(folder / 'adapter'),
                             '--output', str(folder / dataset), '--batch-size', '8'])
        commands.append([python, str(output / 'scripts/summarize_ten_epoch_types.py'),
                         '--predictions', str(folder / 'test_predictions.jsonl'),
                         '--labels', str(output / 'question_types.jsonl'), '--output', str(folder / 'question_types.json')])
        spec['commands'] = commands
        spec['complete'] = str(folder / 'ALL_EVAL_COMPLETE')
        spec['output'] = str(folder)
        migrations.append({key: str(value) if isinstance(value, Path) else value
                           for key, value in spec.items() if key != 'commands'})

    gpu_jobs = {gpu: [{k: s[k] for k in ('name', 'commands', 'complete', 'output', 'estimated_seconds')}
                     for s in specs] for gpu, specs in queues.items()}
    plan = dict(created_at=created, working_directory=str(sources), gpu_jobs=gpu_jobs,
                destination_host=host, total_conditions=15, training_continuations=14,
                existing_ten_epoch_reused=1, target_epochs=10, migrations=migrations,
                estimated_queue_hours={str(k): round(v / 3600, 2) for k, v in loads.items()},
                timing_basis='8 additional epochs estimated as four times each historical 2-epoch duration, plus previous evaluation duration; GPU waiting excluded.',
                evaluation=['unchanged common evaluation', 'unchanged semantic cue evaluation', 'MedMCQA', 'MedEinst', 'frozen question-type breakdown'],
                medeinst_note='Retain the previous protocol for comparability; free-response formatting failures must be reported separately from clinical errors.')
    write(output / 'plan.json', plan)
    print(json.dumps({k: plan[k] for k in ('total_conditions', 'training_continuations', 'existing_ten_epoch_reused', 'estimated_queue_hours')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--host', default='s8')
    args = parser.parse_args()
    prepare(args.repo, args.output, args.host)
