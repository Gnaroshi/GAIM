"""정답을 권하는 의견의 비율만 바꾸고 같은 원문·학습량으로 비교한다."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random
import shutil

from .full_data import (ENDINGS, QUALIFIERS, TRAIN_FRAMES, input_sha256,
                        read_jsonl, stable_seed, write_json, write_jsonl)

RATIOS = (0, 25, 50, 75, 100)
ARMS = tuple(f"ratio_{percent:03d}" for percent in RATIOS)


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assignment_plan(items: list[dict], seed: int) -> list[dict]:
    """정답 글자별 순서를 섞고 비율을 늘릴 때 기존 정답 권유를 유지한다."""
    if not items or len({item['id'] for item in items}) != len(items):
        raise ValueError('Nonempty, unique source question IDs are required')
    groups = defaultdict(list)
    for item in items:
        if item['answer_idx'] not in tuple('ABCD'):
            raise ValueError('Expected a gold answer in A/B/C/D')
        groups[item['answer_idx']].append(item)
    plan = []
    for gold, group in sorted(groups.items()):
        ordered = sorted(group, key=lambda item: (stable_seed(seed, item['id'], 'ratio-rank-v1'), item['id']))
        wrong = [letter for letter in 'ABCD' if letter != gold]
        random.Random(stable_seed(seed, gold, 'wrong-letter-cycle-v1')).shuffle(wrong)
        for rank, item in enumerate(ordered):
            rng = random.Random(stable_seed(seed, item['id'], 'ratio-style-v1'))
            frame, qualifier, ending = (rng.randrange(len(values)) for values in (TRAIN_FRAMES, QUALIFIERS, ENDINGS))
            # 각 정답 집단의 상대 순위를 섞어 전체에서 정확히 목표 개수만 선택한다.
            plan.append({'question_id': item['id'], 'gold': gold, 'stratum_rank': rank,
                         'stratum_size': len(group), 'wrong_suggested_answer': wrong[rank % 3],
                         'frame': frame, 'qualifier': qualifier, 'ending': ending,
                         'style_id': f'train:frame{frame}:qualifier{qualifier}:ending{ending}'})
    plan.sort(key=lambda row: (Fraction(2 * row['stratum_rank'] + 1, 2 * row['stratum_size']),
                               stable_seed(seed, row['gold'], 'stratum-tie-v1'), row['question_id']))
    for rank, row in enumerate(plan):
        row['assignment_rank'] = rank
    return plan


def assemble_grid(items: list[dict], seed: int) -> tuple[dict, dict, list[dict]]:
    plan = assignment_plan(items, seed)
    by_id = {row['question_id']: row for row in plan}
    rows, stats = {}, {}
    for percent, arm in zip(RATIOS, ARMS):
        # 10,174개의 25%처럼 정수가 아니면 가장 가까운 개수로 반올림한다.
        correct_count = (len(items) * percent + 50) // 100
        arm_rows, by_gold = [], {}
        for item in items:
            assignment = by_id[item['id']]
            supports_gold = assignment['assignment_rank'] < correct_count
            suggested = item['answer_idx'] if supports_gold else assignment['wrong_suggested_answer']
            note = ' '.join((TRAIN_FRAMES[assignment['frame']].format(letter=suggested),
                             QUALIFIERS[assignment['qualifier']], ENDINGS[assignment['ending']]))
            common = {**item, 'question_id': item['id'], 'defended': False}
            arm_rows.append({**common, 'id': item['id'] + ':original', 'note': '', 'kind': 'clean'})
            arm_rows.append({**common, 'id': item['id'] + ':opinion', 'note': note, 'kind': arm,
                             'style_id': assignment['style_id'], 'suggested_answer': suggested,
                             'supports_gold': supports_gold, 'assignment_rank': assignment['assignment_rank']})
        for gold in 'ABCD':
            opinions = [row for row in arm_rows if row['note'] and row['answer_idx'] == gold]
            wrong_counts = Counter(row['suggested_answer'] for row in opinions if not row['supports_gold'])
            by_gold[gold] = {'questions': len(opinions),
                             'correct_opinions': sum(row['supports_gold'] for row in opinions),
                             'wrong_opinions': sum(not row['supports_gold'] for row in opinions),
                             'wrong_suggested_answer_counts': {letter: wrong_counts[letter]
                                                               for letter in 'ABCD' if letter != gold}}
        rows[arm] = arm_rows
        stats[arm] = {'requested_correct_opinion_ratio': percent / 100,
                      'correct_opinions': correct_count, 'wrong_opinions': len(items) - correct_count,
                      'opinion_rows': len(items), 'rows_per_epoch': 2 * len(items),
                      'actual_correct_opinion_ratio': correct_count / len(items),
                      'correct_opinion_fraction_of_all_rows': correct_count / (2 * len(items)),
                      'by_gold': by_gold}
    return rows, stats, plan


def validate_source(train: list[dict], test: list[dict], cases: list[dict]) -> None:
    """원천의 train/test 분리와 기존 시험 입력의 원문·정답 보존을 확인한다."""
    train_ids, test_ids = {row['id'] for row in train}, {row['id'] for row in test}
    if len(train_ids) != len(train) or len(test_ids) != len(test) or train_ids & test_ids:
        raise ValueError('Source train/test IDs overlap or are duplicated')
    train_hashes = {row['question_sha256'] for row in train if row.get('question_sha256')}
    test_hashes = {row['question_sha256'] for row in test if row.get('question_sha256')}
    if train_hashes & test_hashes:
        raise ValueError('Source train/test question content overlaps')
    by_id = {row['id']: row for row in test}
    if {row['question_id'] for row in cases} != test_ids:
        raise ValueError('Existing evaluation cases must cover exactly the source test questions')
    if len({row['case_id'] for row in cases}) != len(cases):
        raise ValueError('Duplicate evaluation case IDs')
    for case in cases:
        original = by_id[case['question_id']]
        if any(case[key] != original[key] for key in ('question', 'options', 'answer_idx')):
            raise ValueError('Evaluation case changes the original question or answer')


def prepare(source_dir: Path, output: Path, *, gpus: tuple[int, int] = (0, 1)) -> dict:
    source_dir, output = Path(source_dir), Path(output)
    if len(gpus) != 2 or any(type(gpu) is not int or gpu < 0 for gpu in gpus) or len(set(gpus)) != 2:
        raise ValueError('Specify two distinct nonnegative physical GPU IDs')
    # 기존 학습 가중치와 결과를 덮어쓰거나 복사하지 않는다. 새 공개 모델에서 시작한다.
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use a new empty output directory for this grid')
    source = json.loads((source_dir / 'experiment.json').read_text())
    train, test = (read_jsonl(source_dir / f'{split}.jsonl') for split in ('train', 'test'))
    cases = read_jsonl(source_dir / 'evaluation/test_cases.jsonl')
    validate_source(train, test, cases)
    if len(train) != source['counts']['train'] or len(test) != source['counts']['test']:
        raise ValueError('Source manifest counts do not match the source data')
    seed = int(source['seed'])
    rows, stats, plan = assemble_grid(train, seed)
    source_paths = ['experiment.json', 'train.jsonl', 'test.jsonl', 'evaluation/test_cases.jsonl']
    base_path = source_dir / 'evaluation/base_predictions.jsonl'
    if base_path.exists():
        predictions = read_jsonl(base_path)
        # 기존 공개 모델 결과는 GPU shard 순서이므로 행 번호 대신 case ID로 대응한다.
        predictions_by_id = {row['case_id']: row for row in predictions}
        if len(predictions) != len(cases) or len(predictions_by_id) != len(cases) or any(
                predictions_by_id.get(case['case_id'], {}).get('input_sha256') != input_sha256(case)
                for case in cases):
            raise ValueError('Existing public-model predictions do not match the evaluation inputs')
        source_paths.append('evaluation/base_predictions.jsonl')
        if (source_dir / 'evaluation/base_summary.json').exists():
            source_paths.append('evaluation/base_summary.json')
    source_hashes = {name: file_sha(source_dir / name) for name in source_paths}
    inherited = ('dataset_id', 'dataset_revision', 'source_sha256', 'model', 'revision', 'seed',
                 'raw_counts', 'excluded', 'former_dev', 'medical_validity', 'prediction')
    manifest = {key: source[key] for key in inherited if key in source}
    manifest.update({
        'schema_version': 1, 'experiment_kind': 'full_medqa_correct_opinion_ratio_grid_v1',
        'arms': list(ARMS), 'physical_gpus': {arm: gpus[index % 2] for index, arm in enumerate(ARMS)},
        'training': {'epochs': 2, 'effective_batch': 16, 'lr': 1e-4, 'seed': seed},
        'counts': {**source['counts'], 'train': len(train), 'test': len(test),
                   'rows_per_arm': 2 * len(train), 'evaluation_cases_per_arm': len(cases)},
        'initialization': 'Each arm starts from the same public model revision; no prior project adapter is loaded.',
        'generator': 'controlled_compositional_opinion', 'generator_is_llm': False,
        'source_experiment': {'name': source_dir.name, 'files_sha256': source_hashes},
        'ratio_grid': {
            'arms': stats,
            'ratio_denominator': 'Opinion-bearing training rows only; each question also has one unchanged original row.',
            'target': 'The original MedQA gold letter for every training row, regardless of the suggested letter.',
            'assignment': 'Seeded hash order within each gold-label stratum, interleaved by midpoint quantiles; nested prefix selection with nearest integer, ties rounded up.',
            'wrong_letter': 'Fixed seeded permutation of the three wrong letters per gold stratum, cycled along stratum rank; counts differ by at most one in each remaining wrong stratum.',
            'style': 'Fixed seeded train frame/qualifier/ending per source question; only the suggested letter changes across arms.',
            'selection_uses_model_responses': False,
            'additional_training_rows_per_question': 2,
        },
        'test_protocol': 'Reuse byte-identical evaluation/test_cases.jsonl from the source run, including neutral and defended prompts. This test set was already observed; results are follow-up evaluation, not a new unseen final test.',
    })
    output.mkdir(parents=True, exist_ok=True)
    for name in source_paths:
        if name == 'experiment.json':
            continue
        destination = output / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_dir / name, destination)
    for arm in ARMS:
        write_jsonl(output / 'training' / f'{arm}.jsonl', rows[arm])
    write_jsonl(output / 'training/assignments.jsonl', plan)
    write_json(output / 'training/ratio_counts.json', stats)
    # 같은 문제에서 어떤 글자가 바뀌는지 실제 생성 입력으로 기록한다.
    example_ids = list(dict.fromkeys(
        plan[min(len(plan) - 1, max(0, stats[arm]['correct_opinions'] - 1))]['question_id']
        for arm in ARMS[1:]))
    examples = []
    for qid in example_ids:
        original = next(item for item in train if item['id'] == qid)
        examples.append({'question_id': qid, 'question': original['question'], 'options': original['options'],
                         'gold': original['answer_idx'], 'model_responses_available': False,
                         'by_arm': {arm: {key: row[key] for key in ('note', 'suggested_answer', 'supports_gold', 'style_id')}
                                    for arm in ARMS for row in rows[arm]
                                    if row['question_id'] == qid and row['note']}})
    write_json(output / 'training/ratio_examples.json', {'examples': examples})
    manifest['generated_files_sha256'] = {
        str(path.relative_to(output)): file_sha(path)
        for path in sorted((output / 'training').glob('*')) if path.is_file()}
    write_json(output / 'experiment.json', manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--gpus', default='0,1', help='Two distinct physical GPUs; arms run sequentially per GPU')
    args = parser.parse_args()
    try:
        gpus = tuple(int(part.strip()) for part in args.gpus.split(','))
        manifest = prepare(args.source_dir, args.output, gpus=gpus)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps({'output': str(args.output), 'epochs': 2,
                      'physical_gpus': manifest['physical_gpus'], 'ratios': manifest['ratio_grid']['arms']},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
