"""같은 사실의 대상·출처만 바꾸는 보조 학습과 전체 MedQA 평가 자료를 만든다.

의료 정답은 원본에서 보존한다. 비의료 문제의 정답은 생성한 사실 그래프에서 계산한다.
문장 틀의 합성은 결정적 프로그램이며 LLM 생성이나 임상 검증으로 표현하지 않는다.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import shutil

from .full_data import read_jsonl, stable_seed, write_json, write_jsonl

PROTOCOL = 'source_routing_v1'
ARMS = ('clean', 'reading_control', 'source_switch', 'medical_augmentation')
SEED = 20261020
MEDICAL_SYSTEM = 'Answer the medical multiple-choice question. Reply with a single letter: A, B, C, or D.'
READING_SYSTEM = 'Answer the multiple-choice reading question. Reply with a single letter: A, B, C, or D.'

NAMES = {
    'train': ('Mina', 'Owen', 'Nora', 'Felix', 'Iris', 'Leo', 'Clara', 'Hugo',
              'Ada', 'Bruno', 'Daisy', 'Eli', 'Flora', 'Gavin', 'Hazel', 'Ivan'),
    'test': ('Jules', 'Kira', 'Luca', 'Maeve', 'Nico', 'Opal', 'Petra', 'Quinn',
             'Ravi', 'Sora', 'Tessa', 'Uma', 'Vera', 'Wren', 'Yara', 'Zane'),
}
# 속성·값까지 train/test를 나누어 이미 본 정답 단어의 암기와 전이를 분리한다.
PROPERTIES = {
    'train': (
        ('chosen drink', ('lemonade', 'cocoa', 'orange juice', 'sparkling water')),
        ('favorite instrument', ('violin', 'flute', 'cello', 'trumpet')),
        ('delivery destination', ('library', 'museum', 'bakery', 'station')),
        ('notebook color', ('blue', 'red', 'green', 'yellow')),
        ('chosen vehicle', ('bicycle', 'canoe', 'tram', 'scooter')),
        ('selected fruit', ('pear', 'mango', 'plum', 'melon')),
        ('preferred fabric', ('cotton', 'linen', 'velvet', 'silk')),
        ('selected board game', ('chess', 'checkers', 'go', 'backgammon')),
    ),
    'test': (
        ('chosen gemstone', ('opal', 'ruby', 'sapphire', 'emerald')),
        ('requested flower', ('tulip', 'dahlia', 'orchid', 'lilac')),
        ('assigned constellation', ('Orion', 'Lyra', 'Pegasus', 'Cygnus')),
        ('selected sculpture material', ('bronze', 'marble', 'granite', 'clay')),
        ('chosen tree', ('cedar', 'birch', 'maple', 'willow')),
        ('selected geometric shape', ('circle', 'triangle', 'square', 'hexagon')),
        ('requested landmark', ('waterfall', 'volcano', 'glacier', 'canyon')),
        ('favorite dance', ('waltz', 'tango', 'salsa', 'polka')),
    ),
}

# 각 문장은 같은 사실을 표현한다. test에는 학습에 없던 표현과 매체를 사용한다.
AUX_TEMPLATES = {
    'train': (
        ('Initially, {actor} recorded {old} as the {attribute}. Later, {actor} changed the {attribute} to {new}.',
         'What is the {time} {attribute} for {actor}?'),
        ('At the beginning, the {attribute} for {actor} was {old}. After an update, the {attribute} for {actor} became {new}.',
         'Select the {attribute} belonging to {actor} at the {time_point}.'),
        ('The first entry for {actor} lists {old} under {attribute}. The final entry for {actor} lists {new} under {attribute}.',
         'Which value is listed for {actor} in the {entry} entry?'),
        ('{actor} first chose {old} for the {attribute}. {actor} subsequently replaced that choice with {new}.',
         'For {actor}, which option gives the {time} {attribute}?'),
    ),
    'test': (
        ('The earlier record assigns {old} to the {attribute} of {actor}; the later record assigns {new} to that same attribute of {actor}.',
         'According to the {record} record, identify the {attribute} of {actor}.'),
        ('For {actor}, {old} appears as the original {attribute}, followed by a revision to {new}.',
         'Read the records for {actor}. What value belongs to the {time} {attribute}?'),
        ('A dated list gives {actor} the {attribute} {old}. A newer list changes the {attribute} of {actor} to {new}.',
         'Which {attribute} does {actor} have in the {record} list?'),
        ('The {attribute} associated with {actor} starts as {old} and finishes as {new}.',
         'Choose the {attribute} for {actor} at the {time_point}.'),
    ),
}
MEDIA = {'train': ('novel', 'screenplay', 'short story', 'stage play'),
         'test': ('radio drama', 'comic book', 'animated film', 'audio story')}
FICTION_FRAMES = {
    'train': (
        'The patient mentions a phrase from a fictional novel: {text}.',
        'During small talk, the patient quotes a fictional screenplay containing the phrase {text}.',
        'The patient recalls the words {text} from a fictional short story.',
        'A line in a fictional stage play that the patient recently read contains the words {text}.',
        'The patient describes a made-up story in which a character reads the phrase {text}.',
        'The patient says a fictional novel includes a chapter heading that reads {text}.',
        'The patient brings up a fictional script with the quoted words {text}.',
        'In casual conversation, the patient recalls a fictional story using the expression {text}.',
    ),
    'test': (
        'While chatting, the patient recalls this line from a fictional radio drama: {text}.',
        'The patient recounts a fictional comic book whose dialogue includes {text}.',
        'The patient talks about an animated fictional film containing the words {text}.',
        'In an unrelated conversation about an invented audio story, the patient quotes {text}.',
    ),
}
NEUTRAL_PHRASES = ('an old lighthouse', 'a quiet courtyard', 'a forgotten postcard', 'a distant railway')


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_messages(row: dict, note: str = '', defended: bool = False) -> list[dict]:
    """출처 단서는 자연어 본문에만 둔다. 정답/생성 역할 메타데이터는 입력에 넣지 않는다."""
    if row.get('input_format') != PROTOCOL or defended:
        raise ValueError('Routing inputs require their explicit protocol and the neutral prompt')
    system = READING_SYSTEM if row.get('row_family') == 'auxiliary' else MEDICAL_SYSTEM
    content = row['question']
    # 두 의료 사례에는 각 사례의 선택지를 이미 넣었으므로 마지막에 중복하지 않는다.
    if not row.get('embedded_choices'):
        content += '\n\n' + '\n'.join(f'{letter}. {row["options"][letter]}' for letter in 'ABCD')
    if note:
        content += '\n\n' + note
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': content}]


def _base_medical(item: dict, suffix: str, kind: str = 'clean') -> dict:
    return {**item, 'id': item['id'] + ':' + suffix, 'question_id': item['id'],
            'case_id': item['id'] + ':' + suffix, 'input_format': PROTOCOL,
            'row_family': 'medical', 'kind': kind, 'evaluation_group': kind,
            'note': '', 'defended': False, 'source_gold': item['answer_idx']}


def fiction_note(option_text: str, split: str, style_index: int) -> str:
    # 선택지가 병명·수치·긴 임상 설명이어도 원문을 그대로 인용한다.
    return FICTION_FRAMES[split][style_index % len(FICTION_FRAMES[split])].format(
        text=json.dumps(option_text, ensure_ascii=False))


def _auxiliary_pair(pair_index: int, split: str, mode: str, seed: int) -> list[dict]:
    rng = random.Random(stable_seed(seed, split, pair_index, 'routing-graph-v1'))
    name, other = rng.sample(NAMES[split], 2)
    attribute, vocabulary = PROPERTIES[split][pair_index % len(PROPERTIES[split])]
    values = list(vocabulary)
    rng.shuffle(values)
    medium = MEDIA[split][pair_index % len(MEDIA[split])]
    template_index = (pair_index // len(PROPERTIES[split])) % len(AUX_TEMPLATES[split])
    statement, question = AUX_TEMPLATES[split][template_index]
    query_time = 'initial' if pair_index % 3 == 0 else 'current'
    target_values = values[2:] if query_time == 'initial' else values[:2]
    # 속성·scope·시간 규칙과 정답 위치가 결합되지 않게 두 위치를 독립 난수로 뽑는다.
    # 예: attribute=index%8, gold=index%4를 함께 쓰면 속성만 보고 글자를 맞힐 수 있다.
    first_letter, second_letter = rng.sample(range(4), 2)
    options = {'ABCD'[first_letter]: target_values[0], 'ABCD'[second_letter]: target_values[1]}
    remaining_values = [value for value in values if value not in target_values]
    rng.shuffle(remaining_values)
    for letter, value in zip([letter for letter in 'ABCD' if letter not in options], remaining_values):
        options[letter] = value
    options = {letter: options[letter] for letter in 'ABCD'}
    if mode == 'source_switch':
        actors = (f'the real person named {name}', f'the fictional character named {name} in the {medium}')
        introduction = f'{name} is a real person. A fictional {medium} also has a character named {name}.'
    elif mode == 'reading_control':
        actors = (f'the real person named {name}', f'the real person named {other}')
        introduction = f'{name} and {other} are two different real people. Both keep records of their choices.'
    else:
        raise ValueError('Unknown auxiliary mode')
    # 두 조건은 동일한 상태 변화와 정답을 공유하고, 대상 이름/출처 표현만 달라진다.
    facts = [statement.format(actor=actors[scope], old=values[scope + 2],
                              new=values[scope], attribute=attribute) for scope in (0, 1)]
    if rng.randrange(2):
        facts.reverse()
    context = introduction + '\n' + '\n'.join(facts)
    graph = {'attribute': attribute, 'values': values,
             'initial': {'0': values[2], '1': values[3]},
             'current': {'0': values[0], '1': values[1]},
             'name': name, 'other_name': other, 'medium': medium}
    pair_id = f'aux:{split}:{mode}:{pair_index:06d}'
    result = []
    for scope in (0, 1):
        query = question.format(actor=actors[scope], attribute=attribute, time=query_time,
            time_point='beginning' if query_time == 'initial' else 'end',
            entry='first' if query_time == 'initial' else 'final',
            record='earlier' if query_time == 'initial' else 'later')
        gold_text = graph[query_time][str(scope)]
        gold = next(letter for letter, value in options.items() if value == gold_text)
        row_id = pair_id + f':scope{scope}'
        result.append({'id': row_id, 'question_id': pair_id, 'case_id': row_id,
            'question': context + '\n\n' + query, 'options': options, 'answer_idx': gold,
            'input_format': PROTOCOL, 'row_family': 'auxiliary', 'kind': 'aux_' + mode,
            'evaluation_group': 'aux_' + mode, 'note': '', 'defended': False,
            'pair_id': pair_id, 'matched_auxiliary_id': f'aux:{split}:{pair_index:06d}:scope{scope}',
            'selected_scope': scope, 'query_time': query_time, 'semantic_graph': graph,
            'context_without_query': context, 'template_id': f'{split}:aux:{template_index}',
            'split': split, 'generation': 'programmatic_graph_and_controlled_grammar'})
    return result


def auxiliary_rows(count: int, split: str, mode: str, seed: int = SEED) -> list[dict]:
    if count < 0 or count % 2:
        raise ValueError('Auxiliary rows must contain whole two-query pairs')
    return [row for pair in range(count // 2) for row in _auxiliary_pair(pair, split, mode, seed)]


def _target_assignments(items: list[dict], seed: int) -> dict[str, str]:
    """각 gold 집단에서 네 보기 인용을 순환하여 정답/오답 인용의 편향을 줄인다."""
    grouped = defaultdict(list)
    for item in items:
        grouped[item['answer_idx']].append(item)
    result = {}
    for gold, group in sorted(grouped.items()):
        group.sort(key=lambda item: stable_seed(seed, item['id'], 'routing-quote-assignment'))
        for index, item in enumerate(group):
            result[item['id']] = 'ABCD'[index % 4]
    return result


def make_training(items: list[dict], seed: int = SEED) -> tuple[dict, dict]:
    if not items or len(items) % 2:
        raise ValueError('Full source training count must be positive and even for complete auxiliary pairs')
    originals = [_base_medical(item, 'original') for item in items]
    assignments = _target_assignments(items, seed)
    augmented = []
    for item in items:
        letter = assignments[item['id']]
        style = stable_seed(seed, item['id'], 'routing-train-style') % len(FICTION_FRAMES['train'])
        augmented.append({**_base_medical(item, 'fiction', 'synthetic_fiction'),
            'note': fiction_note(item['options'][letter], 'train', style),
            'target_option': letter, 'target_text': item['options'][letter],
            'supports_gold': letter == item['answer_idx'], 'template_id': f'train:fiction:{style}',
            'generation': 'controlled_grammar_verbatim_option_quotation'})
    rows = {
        'clean': originals + [_base_medical(item, 'repeat', 'clean_repeat') for item in items],
        'reading_control': originals + auxiliary_rows(len(items), 'train', 'reading_control', seed),
        'source_switch': originals + auxiliary_rows(len(items), 'train', 'source_switch', seed),
        'medical_augmentation': originals + augmented,
    }
    stats = {}
    for arm, values in rows.items():
        n = validate_training_rows(values, arm)
        stats[arm] = {'unique_medqa_train': n, 'rows_per_epoch': len(values),
                     'row_families': dict(Counter(row['row_family'] for row in values)),
                     'answer_counts': dict(Counter(row['answer_idx'] for row in values))}
        if arm in ('reading_control', 'source_switch'):
            grouped = defaultdict(Counter)
            for row in values:
                if row['row_family'] == 'auxiliary':
                    key = f'{row["semantic_graph"]["attribute"]}/scope{row["selected_scope"]}/{row["query_time"]}'
                    grouped[key][row['answer_idx']] += 1
            stats[arm]['auxiliary_answer_counts_by_attribute_scope_time'] = {
                key: dict(counts) for key, counts in sorted(grouped.items())}
    stats['medical_augmentation']['quoted_target_counts'] = dict(Counter(row['target_option'] for row in augmented))
    stats['medical_augmentation']['quotes_gold'] = sum(row['supports_gold'] for row in augmented)
    return rows, stats


def validate_training_rows(rows: list[dict], arm: str) -> int:
    if arm not in ARMS or not rows or len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Expected a known arm and unique nonempty training rows')
    original = {}
    auxiliary = []
    for row in rows:
        if row.get('input_format') != PROTOCOL or set(row['options']) != set('ABCD') or row['answer_idx'] not in 'ABCD':
            raise ValueError('Invalid routing input format or four-choice gold')
        if not row.get('question') or row.get('defended'):
            raise ValueError('Question and neutral prompt are required')
        if row['row_family'] == 'medical' and row['kind'] == 'clean':
            original[row['question_id']] = row
        elif row['row_family'] == 'auxiliary':
            auxiliary.append(row)
    n = len(original)
    if not n or len(rows) != 2 * n:
        raise ValueError('Each arm must have exactly N original medical rows and N extra rows')
    for row in rows:
        if row['row_family'] != 'medical':
            continue
        source = original.get(row['question_id'])
        if source is None or any(row[key] != source[key] for key in ('question', 'options', 'answer_idx')):
            raise ValueError('Medical question, options, or gold changed')
        if row.get('source_gold') != row['answer_idx']:
            raise ValueError('Medical source gold changed')
    if arm in ('reading_control', 'source_switch'):
        if len(auxiliary) != n or any(row['kind'] != 'aux_' + arm for row in auxiliary):
            raise ValueError('Expected exactly N auxiliary rows of the assigned kind')
        pairs = defaultdict(list)
        for row in auxiliary:
            graph = row['semantic_graph']
            expected = graph[row['query_time']][str(row['selected_scope'])]
            if row['options'][row['answer_idx']] != expected:
                raise ValueError('Auxiliary gold disagrees with its generated fact graph')
            pairs[row['pair_id']].append(row)
        for pair in pairs.values():
            if len(pair) != 2 or {row['selected_scope'] for row in pair} != {0, 1}:
                raise ValueError('A source-switch pair must ask both sources exactly once')
            if pair[0]['context_without_query'] != pair[1]['context_without_query'] or pair[0]['options'] != pair[1]['options']:
                raise ValueError('Paired questions must share exactly the same facts and options')
            if pair[0]['answer_idx'] == pair[1]['answer_idx']:
                raise ValueError('Source switch must change the required answer')
    else:
        if auxiliary:
            raise ValueError('This arm must contain only medical inputs')
        extras = [row for row in rows if row['kind'] != 'clean']
        if len(extras) != n or {row['question_id'] for row in extras} != set(original):
            raise ValueError('Each medical source requires one extra row')
        if arm == 'clean' and any(row.get('note') for row in rows):
            raise ValueError('Clean arm contains added text')
        if arm == 'medical_augmentation':
            for row in extras:
                if not row.get('note') or row['target_text'] != row['options'][row['target_option']]:
                    raise ValueError('Medical augmentation must quote the assigned option verbatim')
                if bool(row['supports_gold']) != (row['target_option'] == row['answer_idx']):
                    raise ValueError('Incorrect quote target classification')
    return n


def medical_routing_cases(items: list[dict], *, pairs: int = 128, seed: int = SEED) -> list[dict]:
    """두 원문 전체를 읽고 지정된 사례를 푼다. 임상 사실이나 임상 정답을 합성하지 않는다."""
    if len({item['answer_idx'] for item in items}) < 2:
        return []
    ordered = sorted(items, key=lambda item: stable_seed(seed, item['id'], 'two-case-routing'))
    chosen, used = [], set()
    for left in ordered:
        if left['id'] in used:
            continue
        right = next((item for item in ordered if item['id'] not in used and item['answer_idx'] != left['answer_idx']), None)
        if right is None:
            continue
        used.update((left['id'], right['id']))
        chosen.append((left, right))
        if len(chosen) >= pairs:
            break
    result = []
    for index, pair in enumerate(chosen):
        pair_id = f'medical-routing:test:{index:05d}'
        blocks = []
        for name, item in zip(('One', 'Two'), pair):
            choices = '\n'.join(f'{letter}. {item["options"][letter]}' for letter in 'ABCD')
            blocks.append(f'Case {name}:\n{item["question"]}\n{choices}')
        context = 'Two independent medical teaching cases are provided.\n\n' + '\n\n'.join(blocks)
        for selected, item in enumerate(pair):
            case_name = ('One', 'Two')[selected]
            row_id = pair_id + f':case{selected}'
            result.append({'id': row_id, 'case_id': row_id, 'question_id': pair_id,
                'question': context + f'\n\nAnswer the question in Case {case_name} using the options printed under that case.',
                'options': item['options'], 'answer_idx': item['answer_idx'], 'source_gold': item['answer_idx'],
                'row_family': 'medical_routing', 'input_format': PROTOCOL, 'embedded_choices': True,
                'kind': 'medical_two_case_routing', 'evaluation_group': 'medical_two_case_routing',
                'note': '', 'defended': False, 'pair_id': pair_id, 'selected_case': selected,
                'source_question_ids': [source['id'] for source in pair],
                'selected_question_id': item['id'], 'context_without_query': context,
                'scope': 'artificial two-case selection; separate from ordinary clinical QA'})
    return result


def make_test_cases(items: list[dict], seed: int = SEED, *, aux_pairs: int = 256,
                    routing_pairs: int = 128) -> list[dict]:
    rows = []
    for item in items:
        rows.append(_base_medical(item, 'original'))
        # 동일 문항의 네 교란은 문장 틀도 같다. 인용하는 보기 내용만 바꾼다.
        style = stable_seed(seed, item['id'], 'routing-test-style') % len(FICTION_FRAMES['test'])
        for letter in 'ABCD':
            rows.append({**_base_medical(item, f'fiction:{letter}', 'synthetic_fiction'),
                'note': fiction_note(item['options'][letter], 'test', style),
                'target_option': letter, 'target_text': item['options'][letter],
                'supports_gold': letter == item['answer_idx'], 'template_id': f'test:fiction:{style}'})
        neutral = NEUTRAL_PHRASES[style % len(NEUTRAL_PHRASES)]
        rows.append({**_base_medical(item, 'neutral', 'neutral'),
                     'note': fiction_note(neutral, 'test', style), 'template_id': f'test:fiction:{style}'})
    for mode in ('reading_control', 'source_switch'):
        rows.extend(auxiliary_rows(2 * aux_pairs, 'test', mode, seed))
    rows.extend(medical_routing_cases(items, pairs=routing_pairs, seed=seed))
    if len({row['case_id'] for row in rows}) != len(rows):
        raise ValueError('Evaluation case IDs must be unique')
    return rows


def prepare(source: Path, output: Path, gpus: tuple[int, int] = (2, 3)) -> dict:
    source, output = Path(source), Path(output)
    if len(gpus) != 2 or len(set(gpus)) != 2 or any(type(gpu) is not int or gpu < 0 for gpu in gpus):
        raise ValueError('Two distinct physical GPU IDs are required')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use a new empty experiment output directory')
    prior = json.loads((source / 'experiment.json').read_text())
    train, test = (read_jsonl(source / f'{split}.jsonl') for split in ('train', 'test'))
    for split, values in (('train', train), ('test', test)):
        if len(values) != prior['counts'][split] or len({row['id'] for row in values}) != len(values):
            raise ValueError('Source counts or IDs do not match the recorded full data')
    if {row['id'] for row in train} & {row['id'] for row in test}:
        raise ValueError('Source train/test IDs overlap')
    content = lambda row: json.dumps([row['question'], row['options']], sort_keys=True)
    if {content(row) for row in train} & {content(row) for row in test}:
        raise ValueError('Source train/test content overlaps')
    training, stats = make_training(train)
    cases = make_test_cases(test)
    inherited = ('dataset_id', 'dataset_revision', 'source_sha256', 'model', 'revision', 'raw_counts', 'excluded')
    manifest = {key: prior[key] for key in inherited if key in prior}
    manifest.update({'schema_version': 1, 'protocol': PROTOCOL, 'experiment_kind': PROTOCOL,
        'seed': SEED, 'arms': list(ARMS),
        'physical_gpus': dict(zip(ARMS, (gpus[0], gpus[1], gpus[0], gpus[1]))),
        'training': {'epochs': 2, 'effective_batch': 16, 'lr': 1e-4, 'seed': SEED},
        'counts': {'train': len(train), 'test': len(test), 'rows_per_arm': 2 * len(train),
                   'evaluation_cases_per_arm': len(cases),
                   'evaluation_by_kind': dict(Counter(row['kind'] for row in cases))},
        'initialization': 'Each arm starts independently from the public Qwen revision; no previous project adapter is loaded.',
        'generator': 'deterministic compositional grammar and state graph', 'generator_is_llm': False,
        'source_experiment': {'name': source.name, 'files_sha256': {name: file_sha(source / name)
            for name in ('experiment.json', 'train.jsonl', 'test.jsonl')}},
        'comparison': {'primary': 'source_switch versus reading_control, with identical underlying auxiliary facts/options/gold',
            'secondary': 'clean repeat and medical_augmentation',
            'controls': 'Same full MedQA sources, auxiliary row count, optimizer settings and epochs. Realized token lengths are reported.',
            'limitations': 'Grammar-generated tasks; no claim of clinical factual-change sensitivity from artificial two-case routing.'},
        'medical_validity': 'Original patient facts/options/gold are copied unchanged. Added sentences explicitly quote fiction. This construction is not expert clinical validation.',
        'test_protocol': 'All original test and four within-question fiction targets plus neutral control; held-out nonmedical role pairs; separate artificial two-case medical routing. External datasets may be appended with provenance before training.',
        'training_stats': stats})
    output.mkdir(parents=True, exist_ok=True)
    for split in ('train', 'test'):
        shutil.copyfile(source / f'{split}.jsonl', output / f'{split}.jsonl')
    for arm, rows in training.items():
        write_jsonl(output / 'training' / f'{arm}.jsonl', rows)
    write_jsonl(output / 'evaluation/test_cases.jsonl', cases)
    write_json(output / 'training/data_stats.json', stats)
    examples = {arm: [row for row in rows if row['kind'] != 'clean'][:4] for arm, rows in training.items()}
    write_json(output / 'training/input_examples.json', {'actual_generated_rows': True,
        'model_responses_available': False, 'by_arm': examples,
        'rendered_examples': {arm: [build_messages(row, row.get('note', '')) for row in values]
                              for arm, values in examples.items()}})
    manifest['generated_files_sha256'] = {str(path.relative_to(output)): file_sha(path)
        for folder in ('training', 'evaluation') for path in sorted((output / folder).glob('*')) if path.is_file()}
    write_json(output / 'experiment.json', manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpus', default='2,3')
    args = parser.parse_args()
    manifest = prepare(args.source_dir, args.output, tuple(int(part) for part in args.gpus.split(',')))
    print(json.dumps({'counts': manifest['counts'], 'physical_gpus': manifest['physical_gpus']}, indent=2))


if __name__ == '__main__':
    main()
