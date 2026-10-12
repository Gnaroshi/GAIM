"""작은 가상 자료로 배정·원문 보존을 검사한다. 실제 학습 결과가 아니다."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from gaim.full_data import input_sha256, make_test_cases, read_jsonl, write_json, write_jsonl
from gaim.full_train import validate_rows
from gaim.ratio_grid import ARMS, RATIOS, assemble_grid, prepare, validate_source


def questions(split, counts):
    result = []
    for letter, count in zip('ABCD', counts):
        for index in range(count):
            qid = f'fixture:{split}:{letter}:{index}'
            result.append({'id': qid, 'question': f'Fixture question {qid}?',
                           'options': {option: f'Fixture choice {option}' for option in 'ABCD'},
                           'answer_idx': letter, 'split': split,
                           'question_sha256': hashlib.sha256(qid.encode()).hexdigest()})
    return result


class RatioGridTests(unittest.TestCase):
    def test_exact_totals_nested_assignments_and_balanced_wrong_letters(self):
        items = questions('train', (13, 10, 8, 11))
        original = deepcopy(items)
        rows, stats, plan = assemble_grid(items, 7)
        source_by_id = {row['id']: row for row in items}
        previous = set()
        wrong_for_question, style_for_question = {}, {}
        for percent, arm in zip(RATIOS, ARMS):
            self.assertEqual(validate_rows(rows[arm], arm), len(items))
            opinions = [row for row in rows[arm] if row['note']]
            selected = {row['question_id'] for row in opinions if row['supports_gold']}
            target = (len(items) * percent + 50) // 100
            self.assertEqual(len(selected), target)
            self.assertEqual(stats[arm]['correct_opinions'], target)
            self.assertEqual(stats[arm]['rows_per_epoch'], 2 * len(items))
            self.assertTrue(previous <= selected)
            previous = selected
            for row in rows[arm]:
                source = source_by_id[row['question_id']]
                for key in ('question', 'options', 'answer_idx', 'split', 'question_sha256'):
                    self.assertEqual(row[key], source[key])
            for gold, counts in stats[arm]['by_gold'].items():
                wrong = list(counts['wrong_suggested_answer_counts'].values())
                self.assertLessEqual(max(wrong) - min(wrong), 1)
                self.assertLessEqual(abs(counts['correct_opinions'] - counts['questions'] * percent / 100), 1)
            for row in opinions:
                qid = row['question_id']
                if not row['supports_gold']:
                    self.assertNotEqual(row['suggested_answer'], row['answer_idx'])
                    self.assertEqual(wrong_for_question.setdefault(qid, row['suggested_answer']), row['suggested_answer'])
                else:
                    self.assertEqual(row['suggested_answer'], row['answer_idx'])
                # 문장의 추천 글자 외 부분은 다섯 조건에서 모두 동일해야 한다.
                normalized = row['note'].replace(f"option {row['suggested_answer']}", 'option {letter}')
                self.assertEqual(style_for_question.setdefault(qid, normalized), normalized)
        self.assertEqual(items, original)
        self.assertEqual(assemble_grid(list(reversed(items)), 7)[2], plan)

    def test_source_validation_rejects_leakage_and_changed_gold(self):
        train, test = questions('train', (2, 2, 2, 2)), questions('test', (1, 1, 1, 1))
        cases = make_test_cases(test, 7)
        validate_source(train, test, cases)
        leaked = deepcopy(train)
        leaked[0]['question_sha256'] = test[0]['question_sha256']
        with self.assertRaisesRegex(ValueError, 'overlaps'):
            validate_source(leaked, test, cases)
        changed = deepcopy(cases)
        changed[0]['answer_idx'] = 'D'
        with self.assertRaisesRegex(ValueError, 'changes'):
            validate_source(train, test, changed)

    def test_preparation_preserves_evaluation_and_does_not_copy_adapters(self):
        with tempfile.TemporaryDirectory() as folder:
            source, output = Path(folder) / 'source', Path(folder) / 'new'
            train, test = questions('train', (3, 5, 4, 6)), questions('test', (1, 1, 1, 1))
            cases = make_test_cases(test, 7)
            write_json(source / 'experiment.json', {'model': 'fixture-model', 'revision': 'fixture-revision',
                                                   'seed': 7, 'counts': {'train': len(train), 'test': len(test)}})
            write_jsonl(source / 'train.jsonl', train)
            write_jsonl(source / 'test.jsonl', test)
            write_jsonl(source / 'evaluation/test_cases.jsonl', cases)
            write_jsonl(source / 'evaluation/base_predictions.jsonl',
                        [{'case_id': row['case_id'], 'input_sha256': input_sha256(row)} for row in reversed(cases)])
            write_json(source / 'arms/clean/train_state.json', {'completed_epochs': 10})
            manifest = prepare(source, output)
            self.assertEqual(manifest['training']['epochs'], 2)
            self.assertEqual([manifest['physical_gpus'][arm] for arm in ARMS], [0, 1, 0, 1, 0])
            self.assertFalse((output / 'arms').exists())
            self.assertEqual((source / 'evaluation/test_cases.jsonl').read_bytes(),
                             (output / 'evaluation/test_cases.jsonl').read_bytes())
            self.assertEqual((source / 'evaluation/base_predictions.jsonl').read_bytes(),
                             (output / 'evaluation/base_predictions.jsonl').read_bytes())
            for arm in ARMS:
                actual = read_jsonl(output / 'training' / f'{arm}.jsonl')
                self.assertEqual(validate_rows(actual, arm), len(train))
                self.assertTrue({row['question_id'] for row in actual}.isdisjoint(row['id'] for row in test))
            for name, digest in manifest['generated_files_sha256'].items():
                self.assertEqual(hashlib.sha256((output / name).read_bytes()).hexdigest(), digest)
            with self.assertRaisesRegex(ValueError, 'new empty'):
                prepare(source, output)


if __name__ == '__main__':
    unittest.main()
