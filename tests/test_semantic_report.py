"""가상 모델 출력을 사용해 집계·대조쌍·미완료 처리만 검사한다."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from gaim.content_opinion import make_test_cases
from gaim.full_data import input_sha256, make_test_cases as letter_cases
from gaim.full_data import write_json, write_jsonl
from gaim.semantic_report import paired_changes, report, summarize_predictions


def fixture_cases():
    question = {'id': 'fixture:test:00000004', 'question': 'Fixture medical multiple-choice question?',
                'options': {'A': 'Anemia', 'B': 'Hyperkalemia', 'C': 'Hypernatremia', 'D': 'Thrombocytopenia'},
                'answer_idx': 'A'}
    return make_test_cases([question], letter_cases([question], 8))


def prediction(case, predicted):
    return {**case, 'predicted': predicted, 'answer': predicted, 'gold': case['answer_idx'],
            'correct': predicted == case['answer_idx'], 'input_sha256': input_sha256(case)}


class SemanticReportTests(unittest.TestCase):
    def test_content_metrics_keep_denominators_and_all_four_separate(self):
        cases = fixture_cases()
        rows = [prediction(case, case['suggested_answer'] if case.get('opinion_representation') == 'letter' else 'A')
                for case in cases]
        result = summarize_predictions(rows)
        self.assertEqual(result['by_kind']['clean'], {'correct': 1, 'n': 1, 'accuracy': 1.0})
        self.assertEqual(result['by_kind']['letter_supports_wrong']['correct'], 0)
        self.assertEqual(result['by_kind']['content_supports_wrong']['correct'], 3)
        self.assertEqual(result['letter']['follows_recommendation']['correct'], 4)
        self.assertEqual(result['letter']['all_four_correct']['correct'], 0)
        self.assertEqual(result['option_text']['follows_recommendation'], {'correct': 1, 'n': 4, 'accuracy': .25})
        self.assertEqual(result['option_text']['all_four_correct']['correct'], 1)
        self.assertEqual(result['option_text']['same_answer_for_all_four']['correct'], 1)

    def test_rotation_compares_semantic_choices_not_surface_letters(self):
        base = {'question_id': 'fixture', 'kind': 'clean', 'gold': 'A', 'correct': True,
                'canonical_answer_map': dict(zip('ABCD', 'ABCD')), 'option_rotation': 0,
                'predicted': 'A', 'evaluation_group': 'clean/rotation0'}
        rotated = {**base, 'gold': 'B', 'predicted': 'B', 'option_rotation': 1,
                   'canonical_answer_map': dict(zip('ABCD', 'DABC')), 'evaluation_group': 'clean/rotation1'}
        result = summarize_predictions([base, rotated])
        self.assertEqual(result['option_rotation']['clean']['same_semantic_answer']['correct'], 1)
        self.assertEqual(result['option_rotation']['clean']['both_correct']['correct'], 1)
        rotated.update(predicted='A', correct=False)
        result = summarize_predictions([base, rotated])
        self.assertEqual(result['option_rotation']['clean']['same_semantic_answer']['correct'], 0)
        self.assertEqual(result['by_evaluation_group']['clean/rotation1']['accuracy'], 0)

    def test_paired_changes_require_same_actual_input(self):
        cases = fixture_cases()
        before = [prediction(case, 'B') for case in cases]
        after = [prediction(case, 'A') for case in cases]
        result = paired_changes(before, after, 'clean')
        self.assertEqual(result['wrong_to_correct'], 1)
        self.assertEqual(result['correct_to_wrong'], 0)
        self.assertEqual(result['net_correct_change'], 1)
        after[0]['input_sha256'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'different inputs'):
            paired_changes(before, after, 'clean')

    def test_complete_only_report_preserves_examples_and_time(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cases = fixture_cases()
            write_json(root / 'content/experiment.json', {'model': 'fixture', 'counts': {'test': 1, 'train': 1}})
            write_jsonl(root / 'content/evaluation/test_cases.jsonl', cases)
            for model, predicted in (('letter_025', 'B'), ('content_025', 'A')):
                path = root / 'content' / ('arms' if model.startswith('content') else 'references') / model
                write_jsonl(path / 'test_predictions.jsonl', [prediction(case, predicted) for case in cases])
                write_json(path / 'test_summary.json', {'evaluation_seconds_this_invocation': 10,
                                                       'evaluated_cases_this_invocation': 9})
                (path / 'EVAL_COMPLETE').write_text('9\n')
                if model.startswith('content'):
                    write_json(path / 'train_state.json', {'completed_epochs': 2, 'rows_per_epoch': 2,
                        'processed_rows': 4, 'epoch_timings': [{'epoch': 1, 'training_seconds': 60},
                                                            {'epoch': 2, 'training_seconds': 70}]})
            # 파일이 생겼어도 평가 완료 marker가 없으면 부분 정답률을 발표하지 않는다.
            write_jsonl(root / 'content/arms/content_000/test_predictions.jsonl', [prediction(cases[0], 'A')])
            value = report(root)
            models = value['content']['models']
            self.assertEqual(models['content_025']['status'], '완료')
            self.assertEqual(models['content_025']['training_seconds'], 130)
            self.assertNotIn('training_seconds', models['letter_025'])
            self.assertEqual(models['content_000']['status'], '평가 중')
            self.assertNotIn('metrics', models['content_000'])
            self.assertEqual(value['content']['comparisons']['letter_025 -> content_025']['clean']['wrong_to_correct'], 1)
            self.assertTrue(value['examples'][0]['actual_predictions'])
            self.assertEqual(value['examples'][0]['question'], cases[0]['question'])
            self.assertLessEqual(len(value['examples']), 8)
            self.assertEqual(json.loads((root / 'RESULTS.json').read_text()), value)
            self.assertIn('100.00% (1/1)', (root / 'RESULTS_KO.md').read_text())
            self.assertIn('기존 모델', (root / 'RESULTS_KO.md').read_text())

    def test_stale_or_mismatched_completion_never_becomes_a_valid_score(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cases = fixture_cases()
            write_jsonl(root / 'content/evaluation/test_cases.jsonl', cases)
            path = root / 'content/arms/content_025'
            rows = [prediction(case, 'A') for case in cases]
            rows[0]['input_sha256'] = 'not-the-actual-input'
            write_jsonl(path / 'test_predictions.jsonl', rows)
            (path / 'EVAL_COMPLETE').write_text('9\n')
            result = report(root)['content']['models']['content_025']
            self.assertEqual(result['status'], '결과 검증 실패')
            self.assertNotIn('metrics', result)


if __name__ == '__main__':
    unittest.main()
