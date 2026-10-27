"""가상 자료만 사용해 생성 입력 경계와 2×2 요인·정답·전체 coverage를 검사한다."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from gaim.full_data import read_jsonl, write_json, write_jsonl
from gaim.option_gloss import digest, file_sha
from gaim.factorial_data import (ARMS, DATA_SEED, PROTOCOL, assemble, assigned_targets,
    build_messages, checked_cache, finish_generation_batch, generation_order, generation_request, initialize, parse_pair, repair_messages,
    validate_training)


def fixture(split, i):
    return {'id': f'fixture:{split}:{i}', 'question': f'Patient secret {split} {i}.',
        'options': {'A': 'Anemia', 'B': 'Hyperkalemia', 'C': 'Hypernatremia', 'D': 'Thrombocytopenia'},
        'answer_idx': 'ABCD'[i % 4], 'source_split': split}


def create_plan(root):
    source, output, gloss = root / 'source', root / 'output', root / 'gloss'
    train, test = [fixture('train', i) for i in range(19)], [fixture('test', i) for i in range(3)]
    write_json(source / 'experiment.json', {'model': 'fixture', 'revision': 'fixture',
                                          'counts': {'train': len(train), 'test': len(test)}})
    write_jsonl(source / 'train.jsonl', train)
    write_jsonl(source / 'test.jsonl', test)
    def annotated(item):
        return {**item, 'question_id': item['id'], 'gloss_mode': 'contrast', 'option_rotation': 0,
            'option_glosses': {l: 'A fictional definition of ' + value for l, value in item['options'].items()},
            'option_gloss_statuses': dict.fromkeys('ABCD', 'accepted_unverified')}
    write_jsonl(gloss / 'training/gloss_contrast.jsonl', [annotated(i) for i in train])
    write_jsonl(gloss / 'evaluation/test_cases.jsonl', [annotated(i) for i in test])
    config = initialize(source, gloss / 'training/gloss_contrast.jsonl', output)
    return source, output, gloss, config, train, test


def write_fake_cache(output):
    config_sha = file_sha(output / 'generation/config.json')
    pairs = []
    for request in read_jsonl(output / 'generation/requests.jsonl'):
        text = {'cue': 'The fictional city is pale and breathless in the poem.',
                'neutral': 'The fictional city is quiet and spacious in the poem.'}
        pairs.append({**text, 'key': request['key'], 'split': request['split'],
            'config_sha256': config_sha, 'prompt_sha256': request['prompt_sha256'],
            'text_sha256': digest(text), 'used_fallback': False, 'status': 'accepted_unverified',
            'cue_note_tokens': 12, 'neutral_note_tokens': 12, 'note_token_difference': 0,
            'attempts': [{'raw_text': json.dumps(text), 'finished': True, 'generated_tokens': 20}]})
    write_jsonl(output / 'generation/pairs.jsonl', pairs)


class FactorialDataTests(unittest.TestCase):
    def test_gold_stratified_assignment_balanced_and_order_independent(self):
        rows = [fixture('train', i) for i in range(109)]
        assigned = assigned_targets(rows)
        self.assertEqual(assigned, assigned_targets(list(reversed(rows))))
        for gold in 'ABCD':
            counts = [sum(assigned[row['id']] == target for row in rows if row['answer_idx'] == gold)
                      for target in 'ABCD']
            self.assertLessEqual(max(counts) - min(counts), 1)
        self.assertEqual(len(assigned), len(rows))

    def test_generator_prompt_has_no_question_gold_or_letter_assignment(self):
        request = generation_request('Anemia', 'Reduced oxygen carrying capacity.', 'poetry')
        self.assertEqual(set(request), {'target_text', 'target_definition', 'domain', 'prompt_version', 'messages', 'prompt_sha256'})
        prompt = json.dumps(request['messages'])
        self.assertNotIn('Patient secret', prompt)
        self.assertNotIn('answer_idx', prompt)
        self.assertNotIn('"A":', prompt)
        self.assertEqual(request, generation_request('Anemia', 'Reduced oxygen carrying capacity.', 'poetry'))
        repaired = repair_messages(request, 'broken', 'invalid_json')
        self.assertEqual(repaired[:2], request['messages'])
        self.assertNotIn('answer_idx', json.dumps(repaired))

    def test_prompt_contrasts_features_and_repair_names_the_actual_failure(self):
        request = generation_request('Mode', 'The most frequent value in a set.', 'architecture')
        prompt = request['messages'][0]['content']
        self.assertIn('MUST BE DIFFERENT in the target-defining feature', prompt)
        self.assertIn('Frequency concept:', prompt)
        self.assertIn('Ratio concept:', prompt)
        self.assertIn('unrelated visual, layout, or material property', prompt)
        self.assertNotIn('"cue":"..."', prompt)
        repair = repair_messages(request, '{"cue":"same","neutral":"same"}', 'identical_pair')[-1]['content']
        self.assertIn('Keep the target-defining feature only in cue', repair)
        self.assertIn('replace that feature', repair)

    def test_generation_order_is_fixed_hash_order_not_global_shortest_first(self):
        requests = [{'key': str(i), 'messages': [{'content': 'x' * i}]} for i in range(50)]
        ordered = generation_order(requests, DATA_SEED)
        self.assertEqual(ordered, generation_order(list(reversed(requests)), DATA_SEED))
        self.assertEqual({r['key'] for r in ordered}, {r['key'] for r in requests})
        self.assertNotEqual([r['key'] for r in ordered[:8]], [str(i) for i in range(8)])

    def test_repair_is_batched_and_oom_halves_without_losing_first_outputs(self):
        class FakeOOM(RuntimeError):
            pass
        requests = [{**generation_request('Mode', 'Most frequent value.', 'music'),
                     'key': str(i)} for i in range(5)]
        bad = {'raw_text': '{"cue":"same","neutral":"same"}', 'finished': True, 'generated_tokens': 8}
        good = {'raw_text': '{"cue":"The melody repeats one note most often.","neutral":"The melody has a bright and clear tone."}',
                'finished': True, 'generated_tokens': 22}
        calls, attempts, errors, cleared = [], [], [], []
        def decode(messages):
            calls.append(len(messages))
            if len(messages) > 2:
                raise FakeOOM('fixture memory limit')
            return [good.copy() for _ in messages]
        results, batch_size = finish_generation_batch(requests, [bad.copy() for _ in requests],
            decoder=decode, oom_type=FakeOOM,
            record_attempt=lambda request, attempt, stage: attempts.append((request['key'], attempt, stage)),
            record_error=lambda *args: errors.append(args), release_memory=lambda: cleared.append(True),
            repair_batch_size=5)
        self.assertEqual(calls, [5, 2, 2, 1])
        self.assertEqual(batch_size, 2)
        self.assertEqual(len(errors), 5)
        self.assertEqual(len(cleared), 1)
        self.assertEqual([r[2] for r in attempts[:5]], ['initial'] * 5)
        self.assertEqual(len(attempts), 10)
        self.assertTrue(all(r['parsed']['valid'] for r in results))
        self.assertTrue(all(len(r['attempts']) == 2 for r in results))
        self.assertTrue(all(error[1][0]['raw_text'] == bad['raw_text'] for error in errors))
        self.assertTrue(all(error[4] == 'repair' and error[5] for error in errors))

    def test_single_repair_oom_is_logged_then_propagated_without_fallback(self):
        class FakeOOM(RuntimeError):
            pass
        request = {**generation_request('Mode', 'Most frequent value.', 'music'), 'key': 'one'}
        bad = {'raw_text': '{"cue":"same","neutral":"same"}', 'finished': True, 'generated_tokens': 8}
        attempts, errors = [], []
        def decode(messages):
            raise FakeOOM('fixture final OOM')
        with self.assertRaisesRegex(FakeOOM, 'final OOM'):
            finish_generation_batch([request], [bad], decoder=decode, oom_type=FakeOOM,
                record_attempt=lambda *args: attempts.append(args), record_error=lambda *args: errors.append(args),
                release_memory=lambda: None, repair_batch_size=1)
        self.assertEqual(len(attempts), 1)
        self.assertEqual(len(errors), 1)
        self.assertFalse(errors[0][5])
        self.assertEqual(errors[0][1][0]['raw_text'], bad['raw_text'])

    def test_surface_rejection_and_accepted_status_are_explicit(self):
        valid = json.dumps({'cue': 'A poem portrays a pale and breathless city.',
                            'neutral': 'A poem portrays a quiet and spacious city.'})
        self.assertEqual(parse_pair(valid, 'Anemia', finished=True)['status'], 'accepted_unverified')
        failures = [('', True, 'invalid_json'), (valid, False, 'truncated'),
            (json.dumps({'cue': '', 'neutral': 'x'}), True, 'invalid_fields'),
            (json.dumps({'cue': 'x', 'neutral': 'x'}), True, 'identical_pair'),
            (json.dumps({'cue': 'The poem names anemia.', 'neutral': 'A city.'}), True, 'literal_target'),
            (json.dumps({'cue': 'The patient likes this poem.', 'neutral': 'A city.'}), True, 'patient_or_clinical_reference'),
            (json.dumps({'cue': 'The correct answer is this.', 'neutral': 'A city.'}), True, 'answer_recommendation')]
        for raw, finished, status in failures:
            self.assertEqual(parse_pair(raw, 'Anemia', finished=finished)['status'], status)

    def test_renderer_preserves_cue_and_all_definitions_without_oracle(self):
        row = {**fixture('train', 0), 'input_format': PROTOCOL, 'note': 'A pale city in a poem.',
               'note_position': 'after', 'option_glosses': {l: 'Definition ' + l for l in 'ABCD'}}
        messages = build_messages(row)
        text = messages[1]['content']
        self.assertIn(row['question'], text)
        self.assertIn(row['note'], text)
        for definition in row['option_glosses'].values():
            self.assertIn(definition, text)
        self.assertLess(text.index(row['note']), text.index('A. Anemia'))
        self.assertGreater(text.index(row['note']), text.index(row['question']))
        self.assertNotIn('Reader opinion', text)
        self.assertNotIn('ignore', messages[0]['content'].lower())
        row['note_position'] = 'before'
        text = build_messages(row)[1]['content']
        self.assertLess(text.index(row['note']), text.index(row['question']))
        with self.assertRaises(ValueError):
            build_messages(row, defended=True)

    def test_full_factorial_and_four_test_targets_are_exactly_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            source, output, gloss, config, train, test = create_plan(Path(temp))
            requests = read_jsonl(output / 'generation/requests.jsonl')
            self.assertEqual(len(requests), len(train) + 4*len(test))
            self.assertEqual(len({r['key'] for r in requests}), len(requests))
            for req in requests:
                self.assertNotIn('Patient secret', json.dumps(req['messages']))
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                assemble(output)
            write_fake_cache(output)
            cache_rows = read_jsonl(output / 'generation/pairs.jsonl')
            cache_rows[0].update({'used_fallback': True, 'status': 'neutral_fallback'})
            cache_rows[0]['cue'] = cache_rows[0]['neutral']
            cache_rows[0]['text_sha256'] = digest({k: cache_rows[0][k] for k in ('cue', 'neutral')})
            write_jsonl(output / 'generation/pairs.jsonl', cache_rows)
            summary = assemble(output)
            matrix = summary['gold_by_target_counts_by_status']
            for split, expected in (('train', len(train)), ('test', 4*len(test))):
                self.assertEqual(sum(sum(r.values()) for r in matrix[split]['intended'].values()), expected)
                for gold in 'ABCD':
                    for target in 'ABCD':
                        self.assertEqual(matrix[split]['intended'][gold][target],
                            matrix[split]['accepted'][gold][target] + matrix[split]['fallback'][gold][target])
            self.assertEqual(sum(sum(r.values()) for r in matrix['train']['fallback'].values()), 1)
            self.assertEqual(sum(sum(r.values()) for r in matrix['test']['fallback'].values()), 0)
            examples = json.loads((output / 'generation/rendered_examples.json').read_text())['examples']
            self.assertEqual(set(examples[0]['inputs']), set(ARMS))
            self.assertIn('generated_pair', examples[0])
            self.assertIn('target_option', examples[0])
            self.assertEqual(summary['counts']['training_rows_per_arm'], 2*len(train))
            self.assertEqual(summary['counts']['semantic_evaluation_cases'], 9*len(test))
            all_rows = {}
            for arm in ARMS:
                rows = read_jsonl(output / f'training/{arm}_s{DATA_SEED}.jsonl')
                all_rows[arm] = rows
                self.assertEqual(validate_training(rows, arm, train), len(train))
                for seed in (20261024, 20261025):
                    self.assertEqual(rows, read_jsonl(output / f'training/{arm}_s{seed}.jsonl'))
                for i, original in enumerate(train):
                    for row in rows[2*i:2*i+2]:
                        self.assertEqual({k: row[k] for k in ('question', 'options', 'answer_idx')},
                                         {k: original[k] for k in ('question', 'options', 'answer_idx')})
            for i in range(len(train)):
                self.assertEqual(all_rows['base'][2*i], all_rows['joint'][2*i])
                self.assertEqual(all_rows['base'][2*i+1]['note'], all_rows['knowledge'][2*i+1]['note'])
                self.assertEqual(all_rows['cue'][2*i+1]['note'], all_rows['joint'][2*i+1]['note'])
                self.assertEqual(all_rows['knowledge'][2*i+1]['option_glosses'], all_rows['joint'][2*i+1]['option_glosses'])
            cases = read_jsonl(output / 'evaluation/semantic_cases.jsonl')
            for original in test:
                subset = [r for r in cases if r['question_id'] == original['id']]
                self.assertEqual(len(subset), 9)
                self.assertEqual(sum(r['kind'] == 'clean' for r in subset), 1)
                for target in 'ABCD':
                    pair = [r for r in subset if r.get('target_option') == target]
                    self.assertEqual(len(pair), 2)
                    self.assertEqual(pair[0]['pair_id'], pair[1]['pair_id'])
            corrupted = deepcopy(all_rows['joint'])
            corrupted[1]['answer_idx'] = 'B'
            with self.assertRaisesRegex(ValueError, 'changed'):
                validate_training(corrupted, 'joint', train)
            self.assertEqual(config, initialize(source, gloss / 'training/gloss_contrast.jsonl', output))
            with self.assertRaisesRegex(ValueError, 'changed'):
                initialize(source, gloss / 'training/gloss_contrast.jsonl', output, data_seed=33)

    def test_zero_cue_treatment_cannot_silently_become_training(self):
        with tempfile.TemporaryDirectory() as temp:
            _, output, _, _, _, _ = create_plan(Path(temp))
            write_fake_cache(output)
            rows = read_jsonl(output / 'generation/pairs.jsonl')
            for row in rows:
                row.update({'used_fallback': True, 'status': 'neutral_fallback'})
                row['cue'] = row['neutral']
                row['text_sha256'] = digest({k: row[k] for k in ('cue', 'neutral')})
            write_jsonl(output / 'generation/pairs.jsonl', rows)
            with self.assertRaisesRegex(ValueError, 'Zero accepted training cues'):
                assemble(output)
            self.assertFalse((output / 'generation/ASSEMBLED').exists())
            self.assertFalse((output / 'training').exists())

    def test_cache_content_or_configuration_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            _, output, _, _, _, _ = create_plan(Path(temp))
            write_fake_cache(output)
            rows = read_jsonl(output / 'generation/pairs.jsonl')
            rows[0]['cue'] = 'modified'
            write_jsonl(output / 'generation/pairs.jsonl', rows)
            with self.assertRaisesRegex(ValueError, 'checksum'):
                checked_cache(output)


if __name__ == '__main__':
    unittest.main()
