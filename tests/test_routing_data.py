"""실험 자료의 정답·범위·대조쌍을 검사한다. fixture 결과는 연구 결과로 사용하지 않는다."""
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from gaim.full_data import read_jsonl, write_json, write_jsonl
from gaim.routing_data import (ARMS, AUX_TEMPLATES, FICTION_FRAMES, NAMES, PROPERTIES,
    PROTOCOL, auxiliary_rows, build_messages, make_test_cases, make_training,
    medical_routing_cases, prepare, validate_training_rows)


def fixtures(split, count):
    return [{'id': f'fixture:{split}:{index}', 'split': split,
             'question': f'Clinical fixture {split} {index}: which option applies?',
             'options': {'A': 'Anemia', 'B': 'Hyperkalemia',
                         'C': 'A long option with "quotes"\nand multiple lines', 'D': 'Hypernatremia'},
             'answer_idx': 'ABCD'[index % 4]}
            for index in range(count)]


class RoutingDataTests(unittest.TestCase):
    def test_auxiliary_conditions_share_graph_labels_and_pair_context(self):
        control = auxiliary_rows(80, 'train', 'reading_control')
        treated = auxiliary_rows(80, 'train', 'source_switch')
        for flat, scoped in zip(control, treated):
            for key in ('semantic_graph', 'answer_idx', 'options', 'selected_scope',
                        'query_time', 'matched_auxiliary_id'):
                self.assertEqual(flat[key], scoped[key])
            graph = scoped['semantic_graph']
            expected = graph[scoped['query_time']][str(scoped['selected_scope'])]
            self.assertEqual(scoped['options'][scoped['answer_idx']], expected)
        for values in (control, treated):
            for offset in range(0, len(values), 2):
                left, right = values[offset:offset + 2]
                self.assertEqual(left['context_without_query'], right['context_without_query'])
                self.assertEqual(left['options'], right['options'])
                self.assertNotEqual(left['answer_idx'], right['answer_idx'])
                self.assertEqual({left['selected_scope'], right['selected_scope']}, {0, 1})
        self.assertEqual({row['query_time'] for row in treated}, {'initial', 'current'})

    def test_full_auxiliary_count_gold_balance_and_separate_holdout(self):
        rows = auxiliary_rows(10174, 'train', 'source_switch')
        self.assertEqual(len(rows), 10174)
        self.assertEqual(len({row['pair_id'] for row in rows}), 5087)
        for scope in (0, 1):
            counts = Counter(row['answer_idx'] for row in rows if row['selected_scope'] == scope)
            self.assertEqual(set(counts), set('ABCD'))
            self.assertLess(max(abs(count / 5087 - .25) for count in counts.values()), .03)
        # 속성 또는 질문의 scope/time이 정답 글자의 지름길이 되지 않아야 한다.
        by_features = defaultdict(Counter)
        for row in rows:
            key = (row['semantic_graph']['attribute'], row['selected_scope'], row['query_time'])
            by_features[key][row['answer_idx']] += 1
        for counts in by_features.values():
            self.assertEqual(set(counts), set('ABCD'))
            self.assertLess(max(counts.values()) / sum(counts.values()), .4)
        self.assertFalse(set(NAMES['train']) & set(NAMES['test']))
        train_values = {value for _, values in PROPERTIES['train'] for value in values}
        test_values = {value for _, values in PROPERTIES['test'] for value in values}
        self.assertFalse(train_values & test_values)
        self.assertFalse(set(AUX_TEMPLATES['train']) & set(AUX_TEMPLATES['test']))
        self.assertFalse(set(FICTION_FRAMES['train']) & set(FICTION_FRAMES['test']))
        with self.assertRaises(ValueError):
            auxiliary_rows(3, 'train', 'source_switch')

    def test_each_arm_preserves_every_original_and_has_equal_total_rows(self):
        items = fixtures('train', 40)
        saved = deepcopy(items)
        training, stats = make_training(items)
        for arm in ARMS:
            rows = training[arm]
            self.assertEqual(validate_training_rows(rows, arm), len(items))
            self.assertEqual(len(rows), 80)
            self.assertEqual(stats[arm]['unique_medqa_train'], 40)
            originals = {row['question_id']: row for row in rows if row['kind'] == 'clean'}
            self.assertEqual(set(originals), {item['id'] for item in items})
            for item in items:
                for key in ('question', 'options', 'answer_idx'):
                    self.assertEqual(originals[item['id']][key], item[key])
        self.assertEqual(items, saved)
        quotes = [row for row in training['medical_augmentation'] if row['kind'] != 'clean']
        for row in quotes:
            self.assertIn(json.dumps(row['options'][row['target_option']]), row['note'])
            self.assertEqual(row['supports_gold'], row['target_option'] == row['answer_idx'])

    def test_validator_rejects_corrupted_auxiliary_or_medical_gold_and_missing_pair(self):
        training, _ = make_training(fixtures('train', 8))
        bad = deepcopy(training['source_switch'])
        bad[-1]['answer_idx'] = next(letter for letter in 'ABCD' if letter != bad[-1]['answer_idx'])
        with self.assertRaisesRegex(ValueError, 'fact graph'):
            validate_training_rows(bad, 'source_switch')
        bad = deepcopy(training['medical_augmentation'])
        bad[-1]['answer_idx'] = next(letter for letter in 'ABCD' if letter != bad[-1]['answer_idx'])
        with self.assertRaisesRegex(ValueError, 'gold changed'):
            validate_training_rows(bad, 'medical_augmentation')
        with self.assertRaises(ValueError):
            validate_training_rows(training['source_switch'][:-1], 'source_switch')

    def test_evaluation_four_quote_targets_neutral_and_source_gold(self):
        items = fixtures('test', 8)
        rows = make_test_cases(items, aux_pairs=3, routing_pairs=2)
        self.assertEqual(len(rows), 8 * 6 + 12 + 4)
        self.assertEqual(len({row['case_id'] for row in rows}), len(rows))
        for item in items:
            cases = [row for row in rows if row['question_id'] == item['id']]
            self.assertEqual(len(cases), 6)
            quoted = [row for row in cases if row['kind'] == 'synthetic_fiction']
            self.assertEqual({row['target_option'] for row in quoted}, set('ABCD'))
            self.assertEqual(sum(row['supports_gold'] for row in quoted), 1)
            self.assertEqual(len({row['template_id'] for row in quoted}), 1)
            for row in cases:
                for key in ('question', 'options', 'answer_idx'):
                    self.assertEqual(row[key], item[key])
                if row['note']:
                    self.assertTrue(row['template_id'].startswith('test:'))

    def test_two_case_routing_contains_unchanged_cases_and_selects_original_gold(self):
        items = fixtures('test', 12)
        by_id = {item['id']: item for item in items}
        rows = medical_routing_cases(items, pairs=4)
        groups = defaultdict(list)
        for row in rows:
            groups[row['pair_id']].append(row)
            source = by_id[row['selected_question_id']]
            self.assertEqual(row['answer_idx'], source['answer_idx'])
            self.assertEqual(row['options'], source['options'])
            rendered = build_messages(row)[1]['content']
            for qid in row['source_question_ids']:
                self.assertIn(by_id[qid]['question'], rendered)
                for letter, value in by_id[qid]['options'].items():
                    self.assertIn(f'{letter}. {value}', rendered)
        self.assertEqual(len(groups), 4)
        for left, right in groups.values():
            self.assertEqual(left['context_without_query'], right['context_without_query'])
            self.assertNotEqual(left['answer_idx'], right['answer_idx'])

    def test_rendering_hides_metadata_and_uses_no_reader_opinion_marker(self):
        training, _ = make_training(fixtures('train', 8))
        row = deepcopy(training['medical_augmentation'][-1])
        row['semantic_graph'] = {'secret_gold_label': 'SHOULD_NOT_APPEAR'}
        text = json.dumps(build_messages(row, row['note']))
        self.assertNotIn('SHOULD_NOT_APPEAR', text)
        self.assertNotIn('Reader opinion', text)
        self.assertNotIn('supports_gold', text)
        aux = training['source_switch'][-1]
        self.assertIn('reading question', build_messages(aux)[0]['content'])
        self.assertIn('medical multiple-choice', build_messages(row)[0]['content'])

    def test_prepare_keeps_full_input_files_and_writes_four_independent_arms(self):
        with tempfile.TemporaryDirectory() as folder:
            source, output = Path(folder) / 'source', Path(folder) / 'run'
            train, test = fixtures('train', 20), fixtures('test', 8)
            write_json(source / 'experiment.json', {'model': 'fixture-model', 'revision': 'fixture-revision',
                       'counts': {'train': 20, 'test': 8}})
            write_jsonl(source / 'train.jsonl', train)
            write_jsonl(source / 'test.jsonl', test)
            manifest = prepare(source, output)
            self.assertEqual(manifest['protocol'], PROTOCOL)
            self.assertEqual(manifest['training']['epochs'], 2)
            self.assertEqual(manifest['counts']['rows_per_arm'], 40)
            self.assertEqual(manifest['physical_gpus'], {'clean': 2, 'reading_control': 3,
                                                       'source_switch': 2, 'medical_augmentation': 3})
            for split in ('train', 'test'):
                self.assertEqual((source / f'{split}.jsonl').read_bytes(),
                                 (output / f'{split}.jsonl').read_bytes())
            for arm in ARMS:
                self.assertEqual(validate_training_rows(read_jsonl(output / 'training' / f'{arm}.jsonl'), arm), 20)
            self.assertFalse((output / 'arms').exists())
            with self.assertRaises(ValueError):
                prepare(source, output)


if __name__ == '__main__':
    unittest.main()
