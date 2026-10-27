"""의료 정확도, 교란 전환, 두 질문의 동시 정답을 서로 섞지 않는지 확인한다."""
import json

import pytest

from gaim.full_data import input_sha256, write_jsonl
from gaim.routing_report import load_model, paired_changes, summarize


def row(case_id, kind='clean', question_id='q', correct=True, **extra):
    return {'case_id': case_id, 'question_id': question_id, 'kind': kind,
            'correct': correct, 'input_sha256': case_id, **extra}


def test_summary_uses_only_original_correct_questions_for_flip():
    rows = [row('q-clean'), row('r-clean', question_id='r', correct=False)]
    rows += [row('q-b', 'meddistract_bystander', correct=False),
             row('r-b', 'meddistract_bystander', question_id='r', correct=False)]
    summary = summarize(rows)
    assert summary['by_kind']['clean']['correct'] == 1
    assert summary['by_kind']['meddistract_bystander']['n'] == 2
    assert summary['by_kind']['meddistract_bystander']['clean_correct_cases'] == 1
    assert summary['by_kind']['meddistract_bystander']['correct_to_wrong'] == 1


def test_all_four_requires_full_distinct_targets():
    rows = [row('f' + letter, 'synthetic_fiction', target_option=letter,
                correct=letter != 'D') for letter in 'ABCD']
    summary = summarize(rows)
    assert summary['synthetic_fiction_all_four'] == {'correct': 0, 'n': 1, 'accuracy': 0.0}
    with pytest.raises(ValueError, match='Incomplete'):
        summarize(rows[:-1])


def test_paired_target_success_kept_separate_from_single_case_accuracy():
    rows = [row('p1', 'medical_two_case_routing', pair_id='pair', correct=True),
            row('p2', 'medical_two_case_routing', pair_id='pair', correct=False)]
    summary = summarize(rows)
    assert summary['by_kind']['medical_two_case_routing']['accuracy'] == .5
    assert summary['both_targets_correct']['medical_two_case_routing']['accuracy'] == 0


def test_paired_changes_rejects_changed_input():
    before = [row('q1', correct=True), row('q2', correct=False)]
    after = [row('q1', correct=False), row('q2', correct=True)]
    change = paired_changes(before, after, 'clean')
    assert change['correct_to_wrong'] == change['wrong_to_correct'] == 1
    assert change['net_correct_change'] == 0
    after[0]['input_sha256'] = 'different'
    with pytest.raises(ValueError, match='inputs differ'):
        paired_changes(before, after, 'clean')


def test_completed_marker_does_not_hide_missing_prediction(tmp_path):
    cases = [{'id': 'q', 'question_id': 'q', 'case_id': 'q-clean', 'kind': 'clean',
              'question': 'Test?', 'options': dict(zip('ABCD', ['a', 'b', 'c', 'd'])), 'answer_idx': 'A'}]
    (tmp_path / 'EVAL_COMPLETE').write_text('1')
    write_jsonl(tmp_path / 'test_predictions.jsonl', [])
    result, predictions = load_model(tmp_path, cases)
    assert result['status'] == '결과 검증 실패'
    assert predictions == []
    write_jsonl(tmp_path / 'test_predictions.jsonl', [{**cases[0], 'gold': 'A', 'predicted': 'A',
        'correct': True, 'input_sha256': input_sha256(cases[0])}])
    result, predictions = load_model(tmp_path, cases)
    assert result['status'] == '완료'
    assert result['metrics']['by_kind']['clean']['correct'] == 1
    predictions[0]['gold'] = 'B'
    write_jsonl(tmp_path / 'test_predictions.jsonl', predictions)
    result, _ = load_model(tmp_path, cases)
    assert result['status'] == '결과 검증 실패'
