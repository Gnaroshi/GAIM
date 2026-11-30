"""계속 학습의 LR 재개, 동결된 교사, 문항당 한 번의 보존 손실을 검증한다."""
import hashlib
import json

import pytest

from gaim.full_data import input_sha256
from gaim.stability_training import (continuation_config, continuation_lr, load_retention_cache,
                                     original_anchor_indices, retention_loss)


def settings():
    return {'continuation_lr_schedule': 'cosine', 'continuation_start_epoch': 1,
            'lr': 3e-6, 'continuation_min_lr': 3e-7, 'retention_temperature': 2.0}


def examples(condition='clean'):
    rows = []
    for number in range(2):
        original = {'id': f'train:{number}:original', 'question_id': f'train:{number}',
                    'source_split': 'train', 'question': f'Original question {number}',
                    'options': dict(zip('ABCD', ('one', 'two', 'three', 'four'))),
                    'answer_idx': 'B', 'note': '', 'defended': False}
        second = {**original, 'id': f'train:{number}:second'}
        if condition == 'joint':
            second.update(note='Unrelated scene', option_glosses={letter: f'Definition {letter}' for letter in 'ABCD'})
        rows.extend((original, second))
    return rows


def test_cosine_endpoints_and_epoch_boundary_resume_are_identical():
    config = continuation_config(settings(), rows=20348, effective_batch=16, epochs=10)
    assert config['steps_per_epoch'] == 1272
    start, end = config['start_step'], config['end_step']
    whole = [continuation_lr(config, step) for step in range(start, end)]
    boundary = 4 * config['steps_per_epoch']
    resumed = ([continuation_lr(config, step) for step in range(start, boundary)] +
               [continuation_lr(config, step) for step in range(boundary, end)])
    assert whole == resumed
    assert whole[0] == pytest.approx(3e-6)
    assert whole[-1] == pytest.approx(3e-7)
    assert all(a >= b for a, b in zip(whole, whole[1:]))
    with pytest.raises(ValueError, match='source epoch'):
        continuation_lr(config, start - 1)


def test_legacy_settings_do_not_enable_any_continuation_behavior():
    assert continuation_config({'lr': 1e-4}, rows=20348, effective_batch=16, epochs=10) is None
    with pytest.raises(ValueError, match='explicit continuation'):
        continuation_config({'retention_weight': .5}, rows=4, effective_batch=2, epochs=10)


@pytest.mark.parametrize('change', [
    {'continuation_start_epoch': 10}, {'continuation_start_epoch': True},
    {'continuation_min_lr': 4e-6}, {'retention_temperature': 0}, {'retention_weight': float('nan')},
])
def test_invalid_continuation_settings_fail(change):
    with pytest.raises(ValueError):
        continuation_config({**settings(), **change}, rows=4, effective_batch=2, epochs=10)


def test_anchor_once_per_question_for_original_repeat_and_joint():
    for condition in ('clean', 'joint'):
        assert original_anchor_indices(examples(condition)) == {'train:0': 0, 'train:1': 2}
    changed = examples('joint')
    changed[0], changed[1] = changed[1], changed[0]
    with pytest.raises(ValueError, match='unmodified original'):
        original_anchor_indices(changed)
    with pytest.raises(ValueError, match='exactly two'):
        original_anchor_indices(examples()[:-1])
    changed = examples()
    changed[0]['source_split'] = 'test'
    with pytest.raises(ValueError, match='training inputs'):
        original_anchor_indices(changed)


def write_cache(path, rows, mutate=None):
    cache = {'schema_version': 1, 'training_source_sha256': 'training-file-hash',
             'teacher': {'epoch': 1, 'model': 'Qwen/model', 'revision': 'fixed-revision', 'adapter_sha256': 'adapter-hash'},
             'records': [{'question_id': rows[index]['question_id'], 'gold': rows[index]['answer_idx'],
                          'input_sha256': input_sha256(rows[index]),
                          'logits': {'A': 1., 'B': .3, 'C': 0., 'D': -.5}}
                         for index in original_anchor_indices(rows).values()]}
    if mutate:
        mutate(cache)
    path.write_text(json.dumps(cache))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_cache(path, rows, digest):
    return load_retention_cache(path, expected_sha256=digest, dataset_sha256='training-file-hash', rows=rows,
                                model='Qwen/model', revision='fixed-revision', source_epoch=1)


def test_cache_checks_exact_inputs_gold_coverage_and_frozen_bytes(tmp_path):
    rows, path = examples('joint'), tmp_path / 'teacher.json'
    digest = write_cache(path, rows)
    targets, _ = load_cache(path, rows, digest)
    assert targets == {0: [1., .3, 0., -.5], 2: [1., .3, 0., -.5]}
    # 교사가 오답 A를 선호해도 B로 바꾸거나 문항을 빼지 않는다.
    assert max(range(4), key=targets[0].__getitem__) == 0
    with pytest.raises(ValueError, match='cache hash'):
        load_cache(path, rows, 'changed-hash')
    for mutate, match in [
        (lambda cache: cache['records'][0].update(gold='C'), 'gold differs'),
        (lambda cache: cache['records'][0].update(input_sha256='other-input'), 'input or gold'),
        (lambda cache: cache['records'].pop(), 'exactly once'),
        (lambda cache: cache['records'][0].update(question_id='test:other'), 'unknown training'),
        (lambda cache: cache['teacher'].update(epoch=2), 'teacher differs'),
        (lambda cache: cache.update(training_source_sha256='other-data'), 'training source'),
    ]:
        digest = write_cache(path, rows, mutate)
        with pytest.raises(ValueError, match=match):
            load_cache(path, rows, digest)


def test_retention_only_updates_selected_original_rows_and_detaches_teacher():
    torch = pytest.importorskip('torch')
    current = torch.zeros(4, 6, requires_grad=True)
    target = torch.tensor([[2., 0., -1., -1.], [0., 2., -1., -1.]], requires_grad=True)
    positions = list(original_anchor_indices(examples('joint')).values())
    loss = retention_loss(current[positions], [1, 2, 3, 4], target, temperature=2.)
    loss.backward()
    assert target.grad is None
    assert current.grad[0, 1] < 0 and current.grad[2, 2] < 0
    assert torch.equal(current.grad[[1, 3]], torch.zeros(2, 6))
    assert torch.equal(current.grad[:, [0, 5]], torch.zeros(4, 2))
    equal = retention_loss(target, [0, 1, 2, 3], target, temperature=2.)
    assert equal.item() == pytest.approx(0., abs=1e-6)
