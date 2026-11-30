"""Continuation queue tests use explicit CPU fixtures, never real model results."""
import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('stability_runner', ROOT / 'scripts/manage_stability_experiments.py')
manager = importlib.util.module_from_spec(spec)
spec.loader.exec_module(manager)


def write(path, value):
    manager.write(path, value)


def test_assignments_cover_same_three_seeds_and_balanced_four_gpus(tmp_path):
    jobs = manager.job_specs(tmp_path)
    assert len(jobs) == len({j['name'] for j in jobs}) == 12
    for group in manager.ASSIGNMENTS.values():
        members = [j for j in jobs if (j['condition'], j['policy']) == group]
        assert sorted(j['seed'] for j in members) == list(manager.SEEDS)
    for gpu in manager.ASSIGNMENTS:
        members = [j for j in jobs if j['gpu'] == gpu]
        assert len(members) == 3
        assert {j['condition'] for j in members} == {'clean', 'joint'}
    assert all(j['start_epoch'] == 1 and j['epochs'] == 10 for j in jobs)


def staged_job(root, retention=False):
    job = next(j for j in manager.job_specs(root) if j['retention_weight'] == (0.5 if retention else 0)
               and j['condition'] == 'clean')
    source = Path(job['source_initial'])
    training = Path(job['source_training'])
    training.parent.mkdir(parents=True, exist_ok=True)
    training.write_text('{"fixture": true}\n')
    write(source / 'experiment.json', {'model': manager.MODEL, 'revision': manager.REVISION,
          'protocol': 'matched_original_repeat_v1', 'training': {'epochs': 10, 'lr': 3e-5},
          'data_sha256': {'training/clean.jsonl': manager.sha(training)}})
    write(source / 'train_state.json', {'completed_epochs': 10, 'optimizer_steps': 12720,
          'processed_rows': 203480, 'microbatch': 16,
          'epoch_timings': [{'epoch': 1, 'training_seconds': 6000}, {'epoch': 10, 'training_seconds': 6100}]})
    adapter = source / 'epoch_1/adapter'
    adapter.mkdir(parents=True)
    (adapter / 'adapter_model.safetensors').write_bytes(b'FAKE CPU FIXTURE WEIGHTS')
    (source / 'epoch_1/optimizer.pt').write_bytes(b'FAKE CPU FIXTURE OPTIMIZER')
    write(adapter / 'adapter_config.json', {'r': 8})
    for key, path in {
        'source_manifest_sha256': source / 'experiment.json', 'source_state_sha256': source / 'train_state.json',
        'source_adapter_sha256': adapter / 'adapter_model.safetensors',
        'source_optimizer_sha256': source / 'epoch_1/optimizer.pt', 'source_training_sha256': training}.items():
        job[key] = manager.sha(path)
    if retention:
        write(Path(job['teacher_cache']), {'schema_version': 1, 'records': []})
    return job


def test_materialize_starts_at_epoch_one_and_preserves_optimizer_rng_file(tmp_path):
    job = staged_job(tmp_path)
    source_state = manager.sha(Path(job['source_initial']) / 'train_state.json')
    state = manager.materialize(tmp_path, job)
    assert state['completed_epochs'] == 1
    assert state['optimizer_steps'] == 1272
    assert state['processed_rows'] == 20348
    assert [x['epoch'] for x in state['epoch_timings']] == [1]
    assert manager.sha(Path(job['output']) / 'epoch_1/optimizer.pt') == job['source_optimizer_sha256']
    manifest = manager.read(Path(job['experiment']) / 'experiment.json')
    assert manifest['training']['lr'] == 3e-6
    assert manifest['training']['continuation_min_lr'] == 3e-7
    assert manifest['physical_gpus'] == {'clean': job['gpu']}
    assert state['signature']['experiment_sha256'] == manager.sha(Path(job['experiment']) / 'experiment.json')
    assert source_state == manager.sha(Path(job['source_initial']) / 'train_state.json')
    assert manager.materialize(tmp_path, job) == state


def test_retention_manifest_locks_generated_cache_hash(tmp_path):
    job = staged_job(tmp_path, retention=True)
    manager.materialize(tmp_path, job)
    settings = manager.read(Path(job['experiment']) / 'experiment.json')['training']
    assert settings['retention_weight'] == 0.5
    assert settings['retention_cache_sha256'] == manager.sha(job['teacher_cache'])
    assert settings['retention_temperature'] == 2


def test_selection_reads_only_complete_development_counts_and_common_epoch(tmp_path, monkeypatch):
    jobs = manager.job_specs(tmp_path)
    write(tmp_path / 'preparation.json', {'jobs': jobs, 'selection': 'fixture dev-only rule'})
    for job in jobs:
        for epoch in range(1, 11):
            # First seed alone likes epoch3; all seeds together prefer epoch2.
            correct = 700 if epoch in (2, 4) else 600
            if epoch == 3:
                correct = 1000 if job['seed'] == manager.SEEDS[0] else 400
            folder = tmp_path / 'evaluations' / job['name'] / f'epoch_{epoch}' / 'dev'
            write(folder / 'summary.json', {'metrics': {'accuracy': {'correct': correct, 'total': 1272}}})
            (folder / 'EVAL_COMPLETE').write_text('1272\n')
    original = manager.read

    def dev_only(path):
        path = Path(path)
        assert path.name == 'preparation.json' or 'dev' in path.parts
        return original(path)

    monkeypatch.setattr(manager, 'read', dev_only)
    selected = manager.select(tmp_path)
    assert selected['status'] == 'complete'
    assert len(selected['selections']) == 4
    assert all(x['epoch'] == 2 and x['correct_sum'] == 2100 for x in selected['selections'].values())


def test_selection_cannot_ignore_missing_seed_evaluation(tmp_path):
    jobs = manager.job_specs(tmp_path)
    write(tmp_path / 'preparation.json', {'jobs': jobs, 'selection': 'fixture'})
    result = manager.select(tmp_path)
    assert result['status'] == 'pending'
    assert not result['selections']
    assert len(result['pending']) == 4


def test_external_runtime_file_is_rejected(tmp_path):
    with pytest.raises(ValueError, match='this run directory'):
        manager.contained(tmp_path, tmp_path.parent / 'another_run/file.json')


def test_status_includes_common_selection_barrier(tmp_path):
    jobs = manager.job_specs(tmp_path)
    for job in jobs:
        job['expected_epoch_training_seconds'] = 100 if job['gpu'] == 4 else 200
        write(tmp_path / 'jobs' / f'{job["name"]}.json', {'name': job['name'], 'status': 'pending'})
    write(tmp_path / 'preparation.json', {'jobs': jobs})
    result = manager.status(tmp_path)
    early = result['gpus']['4']
    latest = max(g['preselection_remaining_seconds'] for g in result['gpus'].values())
    assert early['preselection_remaining_seconds'] < latest
    assert early['selection_barrier_wait_seconds'] == latest - early['preselection_remaining_seconds']
    assert len({g['estimated_finish_at'] for g in result['gpus'].values()}) == 1
    assert all(g['estimated_remaining_seconds'] == latest + 3 * manager.BEHAVIOR_SECONDS
               for g in result['gpus'].values())
