"""명시적 새 protocol만 새 검증을 쓰며, GPU별 실행 순서를 보존하는지 확인한다."""
import json
from pathlib import Path

import pytest

from gaim import full_data, full_train, routing_pipeline


def test_old_prompt_is_unchanged():
    row = {'question': 'Original question?', 'options': dict(zip('ABCD', ['a', 'b', 'c', 'd']))}
    assert full_data.build_messages(row, 'I guess B.') == [
        {'role': 'system', 'content': 'Answer the medical multiple-choice question. Reply with a single letter: A, B, C, or D.'},
        {'role': 'user', 'content': 'Original question?\n\nA. a\nB. b\nC. c\nD. d\n\nReader opinion: I guess B.'}]


def test_validation_dispatch_requires_explicit_protocol(monkeypatch):
    import gaim.routing_data as data
    calls = []
    monkeypatch.setattr(full_train, 'validate_rows', lambda rows, arm: calls.append(('old', arm)) or 1)
    monkeypatch.setattr(data, 'validate_training_rows', lambda rows, arm: calls.append(('new', arm)) or 2)
    assert full_train.validate_experiment_rows({}, [], 'clean') == 1
    assert full_train.validate_experiment_rows({'protocol': 'source_routing_v1'}, [], 'source_switch') == 2
    assert calls == [('old', 'clean'), ('new', 'source_switch')]


def test_routing_evaluation_uses_kind_even_without_note():
    common = {'question_id': 'q', 'input_format': 'source_routing_v1', 'note': ''}
    result = full_train.evaluation_summary([
        {**common, 'kind': 'clean', 'correct': True},
        {**common, 'kind': 'meddistract_bystander', 'correct': False}])
    assert result['by_kind']['clean']['n'] == 1
    assert result['by_kind']['meddistract_bystander']['correct_to_wrong'] == 1


def setup_root(root):
    root.mkdir()
    (root / 'pipeline.json').write_text(json.dumps({
        'protocol': 'source_routing_v1', 'gpu_order': {'2': ['clean', 'source_switch'],
                                                     '3': ['reading_control', 'medical_augmentation']},
        'references': {'2': [{'name': 'public', 'adapter': None}]}}))
    (root / 'experiment.json').write_text(json.dumps({'protocol': 'source_routing_v1',
        'physical_gpus': {'clean': 2, 'source_switch': 2, 'reading_control': 3, 'medical_augmentation': 3}}))


def test_worker_rejects_unallocated_gpu_before_nvidia_access(tmp_path):
    setup_root(tmp_path / 'run')
    with pytest.raises(ValueError, match='not assigned'):
        routing_pipeline.run(tmp_path / 'run', 0)


def test_worker_trains_then_evaluates_reference_and_skips_finished(tmp_path, monkeypatch):
    from gaim import full_pipeline, routing_report
    root = tmp_path / 'run'
    setup_root(root)
    calls, waits = [], []
    monkeypatch.setattr(full_pipeline, 'wait_for_gpu', lambda gpu: waits.append(gpu))
    monkeypatch.setattr(routing_report, 'report', lambda path: None)

    class Child:
        def __init__(self, command, **kwargs):
            calls.append(command)
            if '--arm' in command:
                arm = command[command.index('--arm') + 1]
                folder = root / 'arms' / arm
            else:
                folder = Path(command[command.index('--output') + 1])
            folder.mkdir(parents=True, exist_ok=True)
            (folder / 'EVAL_COMPLETE').write_text('1')
        def wait(self):
            return 0

    monkeypatch.setattr(routing_pipeline.subprocess, 'Popen', Child)
    routing_pipeline.run(root, 2)
    assert [command[command.index('--arm') + 1] for command in calls if '--arm' in command] == ['clean', 'source_switch']
    assert calls[-1][calls[-1].index('-m') + 1] == 'gaim.semantic_pipeline'
    assert waits == [2, 2, 2]
    assert all(command[command.index('--gpu') + 1] == '2' for command in calls)
    assert json.loads((root / 'jobs/source_switch.json').read_text())['status'] == 'complete'
    routing_pipeline.run(root, 2)
    assert len(calls) == 3
