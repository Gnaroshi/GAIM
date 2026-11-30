"""Selection tests use explicit fake dev counts and never model predictions."""
import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / filename)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


manager = module('weekend_selection_manager', 'manage_weekend_experiments.py')
preparer = module('weekend_selection_preparer', 'prepare_weekend_experiments.py')


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture_study(root):
    jobs = preparer.specifications()
    for job in jobs:
        job['output'] = str(root / 'experiments' / job['name'] / 'arms' / job['arm'])
        for epoch in job['checkpoint_epochs']:
            correct = 500
            # A seed-specific peak must lose to a consistently better shared setting.
            if job['condition'] == 'clean' and job['lr'] == 1e-4 and epoch == 1:
                correct = 900 if job['seed'] == manager.SEEDS[0] else 400
            if job['condition'] == 'clean' and job['lr'] == 3e-5 and epoch == 2:
                correct = 600
            # All three ties must resolve by earlier epoch, then lower LR.
            if job['condition'] == 'joint' and epoch in (2, 4):
                correct = 650
            path = Path(job['output']) / 'dev' / f'epoch_{epoch}' / 'test_summary.json'
            write(path, {'metrics': {'all/neutral/clean': {'correct': correct, 'n': 1272}}})
    write(root / 'preparation.json', {'jobs': jobs})
    return jobs


def test_selection_uses_shared_three_seed_dev_setting_and_never_reads_test(tmp_path, monkeypatch):
    fixture_study(tmp_path)
    actual_read = manager.read
    reads = []

    def dev_only_read(path):
        path = Path(path)
        assert path.name == 'preparation.json' or 'dev' in path.parts or 'selection' in path.parts
        reads.append(path)
        return actual_read(path)

    monkeypatch.setattr(manager, 'read', dev_only_read)
    manager.select(tmp_path, 'primary')
    chosen = actual_read(tmp_path / 'selection/primary.json')
    assert set(chosen['selections']) == {'clean', 'joint'}
    assert all(len(candidates) == 12 for candidates in chosen['all_dev_candidates'].values())
    clean = chosen['selections']['clean']
    assert (clean['lr'], clean['epoch'], clean['correct_sum']) == (3e-5, 2, 1800)
    assert sorted(x['seed'] for x in clean['per_seed']) == list(manager.SEEDS)
    assert len({Path(x['adapter']).parent.name for x in clean['per_seed']}) == 1
    joint = chosen['selections']['joint']
    assert (joint['lr'], joint['epoch']) == (3e-5, 2)
    assert reads and all('evaluations' not in p.parts and 'eval' not in p.parts for p in reads)

    manager.select(tmp_path, 'components')
    components = actual_read(tmp_path / 'selection/components.json')
    assert set(components['selections']) == {'clean', 'base', 'knowledge', 'cue', 'joint'}
    assert all(len(candidates) == 1 for candidates in components['all_dev_candidates'].values())
    assert all(c['lr'] == 3e-5 and c['epoch'] == 4
               for candidates in components['all_dev_candidates'].values() for c in candidates)
    # clean의 dev 최고점은 epoch 2지만, 구성요소 비교는 학습량을 맞춘 epoch 4를 사용한다.
    assert components['selections']['clean']['epoch'] == 4
    assert components['selections']['clean']['correct_sum'] == 1500


@pytest.mark.parametrize('failure', ['missing_seed', 'incomplete_questions'])
def test_selection_refuses_incomplete_candidates_without_creating_selection(tmp_path, failure):
    jobs = fixture_study(tmp_path)
    if failure == 'missing_seed':
        jobs = [j for j in jobs if not (j['condition'] == 'joint' and j['lr'] == 1e-4
                                        and j['seed'] == manager.SEEDS[-1])]
        write(tmp_path / 'preparation.json', {'jobs': jobs})
        expected = 'same three seeds'
    else:
        path = Path(jobs[0]['output']) / 'dev/epoch_1/test_summary.json'
        write(path, {'metrics': {'all/neutral/clean': {'correct': 500, 'n': 1271}}})
        expected = 'Incomplete dev'
    with pytest.raises(ValueError, match=expected):
        manager.select(tmp_path, 'primary')
    assert not (tmp_path / 'selection/primary.json').exists()
