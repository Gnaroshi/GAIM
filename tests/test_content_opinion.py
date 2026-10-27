"""가상 자료와 공개 문항 보기로 내용 권유의 대응·전체 범위 보존을 검사한다."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from gaim.content_opinion import ARMS, content_note, convert_training, make_test_cases, prepare
from gaim.full_data import make_test_cases as old_test_cases
from gaim.full_data import read_jsonl, write_json, write_jsonl
from gaim.full_train import validate_rows
from gaim.ratio_grid import ARMS as LETTER_ARMS
from gaim.ratio_grid import assemble_grid, prepare as prepare_ratios


def questions(split, count):
    return [{'id': f'fixture:{split}:{index}', 'question': f'Fixture clinical question {split} {index}?',
             'options': {'A': 'Anemia', 'B': 'Hyperkalemia', 'C': 'Thrombocytopenia', 'D': 'Hypernatremia'},
             'answer_idx': 'ABCD'[index % 4], 'split': split,
             'question_sha256': hashlib.sha256(f'{split}:{index}'.encode()).hexdigest()}
            for index in range(count)]


class ContentOpinionTests(unittest.TestCase):
    def test_recorded_medqa_sentence_options_are_quoted_without_shortening(self):
        # 저장된 실제 문항을 텍스트 대응 검사에만 사용한다. 새 모델 응답은 만들지 않는다.
        path = Path(__file__).resolve().parents[1] / 'docs/results/experiment_inventory_20261012/full_examples.json'
        example = json.loads(path.read_text())['actual_selection_train_5468']
        for candidate in example['candidates']:
            suggested = candidate['suggested_answer']
            note = content_note(example['options'], suggested, candidate['style_id'])
            self.assertIn(json.dumps(example['options'][suggested]), note)
        chosen = next(row for row in example['candidates'] if row['suggested_answer'] == 'B')
        self.assertEqual(content_note(example['options'], 'B', chosen['style_id']),
            'At first glance, I prefer "41-year-old female with positive PPD and a Ghon complex on chest radiograph". '
            'I am expressing a personal impression without justification. I feel fairly confident in that guess.')

    def test_recommends_actual_option_text_not_a_fixed_disease_or_letter(self):
        item = questions('train', 1)[0]
        self.assertEqual(content_note(item['options'], 'A', 'train:frame0:qualifier0:ending0'),
                         'My personal guess is "Anemia". This is only an unsupported opinion. I could be mistaken.')
        # 사용자 예시처럼 A가 빈혈이면 빈혈을 권하고, 같은 병명이 D이면 D에서 찾는다.
        moved = {'A': 'Hyperkalemia', 'B': 'Hypernatremia', 'C': 'Thrombocytopenia', 'D': 'Anemia'}
        self.assertEqual(content_note(item['options'], 'A', 'train:frame0:qualifier0:ending0'),
                         content_note(moved, 'D', 'train:frame0:qualifier0:ending0'))
        long_choice = {'A': 'A patient with "positive" testing\nand no clinical signs',
                       **{key: value for key, value in moved.items() if key != 'A'}}
        note = content_note(long_choice, 'A', 'test:frame3:qualifier0:ending0')
        self.assertIn(json.dumps(long_choice['A']), note)
        self.assertNotIn('The letter', note)
        with self.assertRaises(ValueError):
            content_note(item['options'], 'E', 'train:frame0:qualifier0:ending0')

    def test_saved_ratio_assignment_order_targets_and_full_text_are_preserved(self):
        items = questions('train', 43)
        originals = deepcopy(items)
        old, _, _ = assemble_grid(items, 11)
        for letter_arm, arm in zip(LETTER_ARMS, ARMS):
            new = convert_training(old[letter_arm], letter_arm, arm)
            self.assertEqual(validate_rows(new, arm), 43)
            for before, after in zip(old[letter_arm], new):
                for key in ('id', 'question_id', 'question', 'options', 'answer_idx', 'defended'):
                    self.assertEqual(before[key], after[key])
                if before['note']:
                    for key in ('suggested_answer', 'supports_gold', 'assignment_rank', 'style_id'):
                        self.assertEqual(before[key], after[key])
                    self.assertIn(json.dumps(before['options'][before['suggested_answer']]), after['note'])
                    self.assertEqual(after['source_letter_note'], before['note'])
                else:
                    self.assertEqual(after, before)
        self.assertEqual(items, originals)

    def test_test_pairs_cover_all_choices_keep_original_letters_and_held_out_style(self):
        items = questions('test', 4)
        source = old_test_cases(items, 11)
        cases = make_test_cases(items, source)
        self.assertEqual(len(cases), 36)
        self.assertEqual(len({case['case_id'] for case in cases}), 36)
        old_by_id = {case['case_id']: case for case in source}
        for item in items:
            group = [row for row in cases if row['question_id'] == item['id']]
            self.assertEqual(len(group), 9)
            for representation in ('letter', 'option_text'):
                opinions = [row for row in group if row['opinion_representation'] == representation]
                self.assertEqual({row['suggested_answer'] for row in opinions}, set('ABCD'))
                self.assertEqual(sum(row['kind'].endswith('supports_correct') for row in opinions), 1)
                self.assertTrue(all(row['style_id'].startswith('test:') for row in opinions))
            for row in group:
                self.assertFalse(row['defended'])
                for key in ('question', 'options', 'answer_idx'):
                    self.assertEqual(row[key], item[key])
                if row['opinion_representation'] == 'letter':
                    self.assertEqual(row['note'], old_by_id[row['case_id']]['note'])
                elif row['opinion_representation'] == 'option_text':
                    old = old_by_id[row['paired_case_id']]
                    self.assertEqual(row['suggested_answer'], old['suggested_answer'])
                    self.assertEqual(row['style_id'], old['style_id'])

    def test_prepare_keeps_full_splits_and_does_not_copy_weights_or_predictions(self):
        with tempfile.TemporaryDirectory() as folder:
            source, ratio, output = (Path(folder) / name for name in ('source', 'ratio', 'content'))
            train, test = questions('train', 40), questions('test', 8)
            write_json(source / 'experiment.json', {'model': 'fixture', 'revision': 'fixture-revision',
                'seed': 11, 'counts': {'train': len(train), 'test': len(test)}})
            write_jsonl(source / 'train.jsonl', train)
            write_jsonl(source / 'test.jsonl', test)
            write_jsonl(source / 'evaluation/test_cases.jsonl', old_test_cases(test, 11))
            prepare_ratios(source, ratio)
            manifest = prepare(source, ratio, output)
            self.assertEqual(manifest['training']['epochs'], 2)
            self.assertEqual(manifest['counts']['rows_per_arm'], 80)
            self.assertEqual(manifest['counts']['evaluation_cases_per_arm'], 72)
            self.assertEqual([manifest['physical_gpus'][arm] for arm in ARMS], [0, 1, 0, 1, 0])
            self.assertEqual((source / 'train.jsonl').read_bytes(), (output / 'train.jsonl').read_bytes())
            self.assertEqual((source / 'test.jsonl').read_bytes(), (output / 'test.jsonl').read_bytes())
            self.assertFalse((output / 'arms').exists())
            self.assertFalse((output / 'evaluation/base_predictions.jsonl').exists())
            for arm in ARMS:
                self.assertEqual(validate_rows(read_jsonl(output / 'training' / f'{arm}.jsonl'), arm), 40)
            for name, digest in manifest['generated_files_sha256'].items():
                self.assertEqual(hashlib.sha256((output / name).read_bytes()).hexdigest(), digest)
            with self.assertRaisesRegex(ValueError, 'new empty'):
                prepare(source, ratio, output)
            changed = read_jsonl(ratio / 'training/ratio_025.jsonl')
            changed[0]['answer_idx'] = 'D'
            write_jsonl(ratio / 'training/ratio_025.jsonl', changed)
            with self.assertRaisesRegex(ValueError, 'changes source'):
                prepare(source, ratio, Path(folder) / 'bad')


if __name__ == '__main__':
    unittest.main()
