#!/usr/bin/env python3
"""Prepare fresh, matched MedQA runs for the November 2026 weekend study.

CPU only: preserve the frozen augmentation data, derive the original ×2 control,
and write independent training manifests. No GPU process is started here.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from gaim.factorial_data import PROTOCOL as FACTORIAL_PROTOCOL, validate_training
from gaim.full_data import build_messages
from gaim.full_train import MODEL, REVISION, microbatch_candidates, read_jsonl, validate_experiment_rows

SEEDS = (20261023, 20261024, 20261025)
SOURCE_SEED = SEEDS[0]
QUESTIONS = 10174
ROWS = 2 * QUESTIONS
CLEAN_PROTOCOL = 'matched_original_repeat_v1'
CLINICAL_FIELDS = ('question', 'options', 'answer_idx')
PRESERVED_FIELDS = (
    'id', 'question_id', 'case_id', 'source_id', 'source_index', 'source_split',
    'question_sha256', 'dataset_id', 'dataset_revision', 'source_sha256',
    'question', 'options', 'answer_idx', 'answer', 'source_gold',
)
HOURS_PER_EPOCH = {'clean': 1.56, 'joint': 2.32, 'base': 1.56, 'knowledge': 2.0, 'cue': 2.0}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def encoded(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True).encode('utf-8')


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
                    encoding='utf-8')


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(encoded(row).decode('utf-8') + '\n')


def source_content(rows: list[dict]) -> list[dict]:
    """문항별 순서·원문·선지·정답을 비교하며 추가 문장의 내용은 비교에서 분리한다."""
    require(len(rows) == ROWS, f'Expected {ROWS} training rows, found {len(rows)}')
    content = []
    seen = set()
    for offset in range(0, len(rows), 2):
        first, second = rows[offset:offset + 2]
        qid = first['question_id']
        require(qid == second['question_id'] and qid not in seen,
                f'Training pair is noncontiguous or repeated: {qid}')
        require(all(first[key] == second[key] for key in CLINICAL_FIELDS),
                f'Original question, choices, or gold changed within pair: {qid}')
        seen.add(qid)
        content.append({'question_id': qid, **{key: first[key] for key in CLINICAL_FIELDS}})
    require(len(seen) == QUESTIONS, f'Expected {QUESTIONS} unique questions')
    return content


def original_repeat(rows: list[dict]) -> list[dict]:
    """기존 원문/중립문장 쌍의 두 위치를 같은 원문 입력으로 바꾼다."""
    require(validate_training(rows, 'base') == QUESTIONS, 'Invalid base source rows')
    result = []
    for offset in range(0, len(rows), 2):
        expected = encoded(build_messages(rows[offset]))
        for repeat, source in enumerate(rows[offset:offset + 2]):
            clean = {key: deepcopy(source[key]) for key in PRESERVED_FIELDS if key in source}
            clean.update(note='', defended=False, kind='clean', repeat_index=repeat)
            require(encoded(build_messages(clean)) == expected,
                    f'Original prompt changed: {source["question_id"]}')
            result.append(clean)
    require(validate_experiment_rows({'protocol': CLEAN_PROTOCOL}, result, 'clean') == QUESTIONS,
            'Original ×2 rows failed trainer validation')
    return result


def specifications() -> list[dict]:
    """두 주 비교에는 같은 탐색 범위를, 구성요소 비교에는 고정된 작은 학습률을 준다."""
    result = []
    for condition in ('clean', 'joint', 'base', 'knowledge', 'cue'):
        primary = condition in ('clean', 'joint')
        for lr, label in ((1e-4, '1e4'), (3e-5, '3e5')) if primary else ((3e-5, '3e5'),):
            for seed in SEEDS:
                epochs = 10 if primary else 4
                result.append({
                    'name': f'{condition}_lr{label}_s{seed}', 'condition': condition,
                    'lr': lr, 'lr_label': label, 'seed': seed, 'epochs': epochs,
                    'primary': primary, 'arm': condition,
                    'checkpoint_epochs': [1, 2, 4, 6, 8, 10] if primary else [1, 2, 4],
                    'estimated_training_seconds': HOURS_PER_EPOCH[condition] * epochs * 3600,
                })
    return result


def prepare(root: Path, source: Path | None = None, *, microbatch: int = 16) -> dict:
    root = root.resolve()
    source = (source or root / 'sources/factorial').resolve()
    microbatch_candidates(16, False, microbatch)
    destination_root = root / 'experiments'
    result_path = root / 'preparation.json'
    if destination_root.exists() or destination_root.is_symlink() or result_path.exists():
        raise FileExistsError('Weekend experiments already exist; refusing to overwrite them.')
    source_manifest_path = source / 'experiment.json'
    source_manifest = read_json(source_manifest_path)
    require(source_manifest.get('model') == MODEL and source_manifest.get('revision') == REVISION,
            'Source model or revision differs from the frozen Qwen checkpoint')
    require(source_manifest.get('protocol') == FACTORIAL_PROTOCOL, 'Wrong source protocol')
    original_hash = sha(source_manifest_path)
    source_rows, source_files, source_hashes = {}, {}, {}
    reference_content = None
    for condition in ('base', 'knowledge', 'cue', 'joint'):
        arm = f'{condition}_s{SOURCE_SEED}'
        path = source / 'training' / f'{arm}.jsonl'
        expected = source_manifest.get('data_sha256', {}).get(str(path.relative_to(source)))
        actual = sha(path)
        require(expected is not None and expected == actual,
                f'Frozen source hash differs or is missing: {path.name}')
        rows = read_jsonl(path)
        require(validate_training(rows, condition) == QUESTIONS, f'Invalid source data: {condition}')
        content = source_content(rows)
        if reference_content is None:
            reference_content = content
        require(content == reference_content, f'Question order or clinical fields differ: {condition}')
        settings = dict(source_manifest['training'])
        settings.update(settings.get('arm_settings', {}).get(arm, {}))
        require(settings.get('effective_batch') == 16
                and float(settings.get('lr', settings.get('learning_rate', 0))) == 1e-4
                and not settings.get('paired_batches', False)
                and float(settings.get('distillation_weight', 0)) == 0,
                f'Source training settings differ from the intended baseline: {arm}')
        source_rows[condition], source_files[condition], source_hashes[condition] = rows, path, actual
    clean_rows = original_repeat(source_rows['base'])
    require(source_content(clean_rows) == reference_content, 'Derived clean control changed source content')
    test_rows = read_jsonl(source / 'test.jsonl')
    require(len(test_rows) == 1273, 'Expected all 1,273 MedQA test questions')
    train_ids = {row['question_id'] for row in reference_content}
    require(not train_ids.intersection(str(row['id']) for row in test_rows), 'Train/test source ID overlap')
    created = datetime.now(timezone.utc).isoformat()
    code_hashes = {f'gaim/{name}': sha(REPO / 'gaim' / name)
                   for name in ('full_train.py', 'full_data.py', 'factorial_data.py')}
    code_hashes['scripts/prepare_weekend_experiments.py'] = sha(Path(__file__))
    selection = {
        'criterion': 'Primary comparison: mean MedQA validation accuracy across the three fixed training seeds.',
        'primary_candidates': {'learning_rates': [1e-4, 3e-5], 'epochs': [1, 2, 4, 6, 8, 10]},
        'component_candidates': {'learning_rates': [3e-5], 'epochs': [4]},
        'component_selection': 'Fixed learning rate 3e-5 and epoch 4 for all five methods; no dev-best selection.',
        'component_dev_trajectory_epochs': [1, 2, 4],
        'tie_break': 'Primary comparison only: earlier epoch, then lower learning rate.',
        'test_data_used_for_selection': False,
        'selection_file_written_before_selected_checkpoint_test_evaluation': True,
        'scope': 'Primary: a common learning rate and epoch per method, selected using dev; '
                 'components: the same prespecified learning rate 3e-5 and epoch 4 for all methods. '
                 'No per-seed best checkpoint selection.',
    }
    jobs = specifications()
    root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.prepare_weekend_', dir=root))
    try:
        for spec in jobs:
            condition, arm = spec['condition'], spec['arm']
            destination = destination_root / spec['name']
            temporary = staging / spec['name']
            training = temporary / 'training' / f'{arm}.jsonl'
            training.parent.mkdir(parents=True)
            source_condition = 'base' if condition == 'clean' else condition
            if condition == 'clean':
                write_rows(training, clean_rows)
            else:
                # 세 seed와 두 학습률 모두 같은 고정 생성 자료를 그대로 사용한다.
                shutil.copy2(source_files[condition], training)
            protocol = CLEAN_PROTOCOL if condition == 'clean' else FACTORIAL_PROTOCOL
            manifest = {key: deepcopy(source_manifest[key]) for key in
                        ('dataset_id', 'dataset_revision', 'source_sha256', 'raw_counts', 'excluded')
                        if key in source_manifest}
            manifest.update({
                'schema_version': 1, 'protocol': protocol,
                'study': 'weekend_20261126', 'condition': condition,
                'model': MODEL, 'revision': REVISION, 'seed': spec['seed'],
                'arms': [arm], 'physical_gpus': {arm: 4},
                'physical_gpu_assignment_status': 'Placeholder; queue must assign before first training.',
                'counts': {'train': QUESTIONS, 'test': len(test_rows), 'rows_per_arm': ROWS},
                'training': {
                    'epochs': spec['epochs'], 'effective_batch': 16, 'microbatch': microbatch,
                    'lr': spec['lr'], 'seed': spec['seed'], 'lr_schedule': 'constant',
                    'paired_batches': False, 'distillation_weight': 0.0,
                    'method': 'LoRA', 'rank': 8, 'alpha': 16, 'dropout': 0.0,
                    'target_modules': 'all-linear', 'weight_decay': 0.0,
                },
                'checkpoint_epochs_for_validation': spec['checkpoint_epochs'],
                'initialization': 'New LoRA adapter from the frozen public checkpoint; no project adapter or optimizer.',
                'selection': selection, 'source_manifest_sha256': original_hash,
                'source_training_sha256': source_hashes[source_condition],
                'source_question_order_and_content_sha256': hashlib.sha256(encoded(reference_content)).hexdigest(),
                'data_sha256': {f'training/{arm}.jsonl': sha(training)},
                'code_sha256': code_hashes,
            })
            require(validate_experiment_rows(manifest, read_jsonl(training), arm) == QUESTIONS,
                    f'Written data failed trainer validation: {spec["name"]}')
            write_json(temporary / 'experiment.json', manifest)
            provenance = {
                'created_at': created, 'source_directory': str(source),
                'source_manifest_sha256': original_hash,
                'source_training_file': str(source_files[source_condition]),
                'source_training_sha256': source_hashes[source_condition],
                'derivation': ('Remove all added-text fields; retain two byte-identical original inputs.'
                               if condition == 'clean' else 'Byte-identical copy of the frozen factorial training file.'),
                'source_questions': QUESTIONS, 'training_rows_per_epoch': ROWS,
                'training_input_exposures': ROWS * spec['epochs'],
                'question_order_preserved': True, 'clinical_fields_and_gold_preserved': True,
                'fresh_training': True, 'code_sha256': code_hashes,
            }
            write_json(temporary / 'provenance.json', provenance)
            spec.update(experiment=str(destination), arm=arm, output=str(destination / 'arms' / arm),
                        source_questions=QUESTIONS, rows_per_epoch=ROWS,
                        training_data_sha256=manifest['data_sha256'][f'training/{arm}.jsonl'])
        staging.rename(destination_root)
    except BaseException:
        shutil.rmtree(staging)
        raise
    result = {
        'schema_version': 1, 'created_at': created, 'root': str(root), 'source': str(source),
        'model': MODEL, 'revision': REVISION, 'seeds': list(SEEDS), 'selection': selection,
        'jobs': jobs, 'job_count': len(jobs),
        'source_questions_per_run': QUESTIONS, 'training_rows_per_epoch': ROWS,
        'source_manifest_sha256': original_hash, 'source_training_sha256': source_hashes,
        'source_test_sha256': sha(source / 'test.jsonl'),
        'shared_clinical_content_and_order': True,
        'estimated_training_gpu_hours': sum(x['estimated_training_seconds'] for x in jobs) / 3600,
        'timing_basis': 's8 RTX3090 observed mean epoch times: clean 1.56h, joint 2.32h; neutral base estimated at 1.56h and knowledge/cue at 2h. Evaluation excluded.',
        'training_started': False, 'prepared_only': True,
    }
    with result_path.open('x', encoding='utf-8') as handle:
        handle.write(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + '\n')
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--microbatch', type=int, default=16)
    args = parser.parse_args()
    result = prepare(args.root, args.source, microbatch=args.microbatch)
    print(json.dumps({'preparation': str(args.root.resolve() / 'preparation.json'),
                      'jobs': result['job_count'],
                      'estimated_training_gpu_hours': result['estimated_training_gpu_hours']}, indent=2))


if __name__ == '__main__':
    main()
