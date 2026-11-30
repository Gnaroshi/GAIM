#!/usr/bin/env python3
"""Prepare three fresh, seed-matched original-question ×2 controls on CPU.

This only creates new data, manifests, and provenance. It never launches a
training process, copies a checkpoint, or changes an existing experiment.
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
if (REPO / 'sources/gaim').is_dir():
    REPO = REPO / 'sources'
sys.path.insert(0, str(REPO))

from gaim.full_data import build_messages, read_jsonl
from gaim.full_train import MODEL, REVISION, validate_experiment_rows

SEEDS = (20261023, 20261024, 20261025)
QUESTIONS = 10174
ROWS = 2 * QUESTIONS
PROTOCOL = 'matched_original_repeat_v1'
# 기존 행 ID와 원천 provenance는 유지하고 입력을 바꾸는 확장 필드는 이관하지 않는다.
PRESERVED_FIELDS = (
    'id', 'question_id', 'case_id', 'source_id', 'source_index', 'source_split',
    'question_sha256', 'dataset_id', 'dataset_revision', 'source_sha256',
    'question', 'options', 'answer_idx', 'answer', 'source_gold',
)
CLINICAL_FIELDS = ('question', 'options', 'answer_idx')


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_bytes(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True).encode('utf-8')


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
                    encoding='utf-8')


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json_bytes(row).decode('utf-8') + '\n')


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def derive_rows(source: list[dict]) -> tuple[list[dict], dict]:
    """같은 문항의 두 위치를 보존하면서 두 입력 모두 정확한 원문으로 바꾼다."""
    require(len(source) == ROWS, f'Expected {ROWS} source rows, found {len(source)}')
    rows, question_ids, removed_fields = [], [], set()
    prompt_digest = hashlib.sha256()
    source_content_digest = hashlib.sha256()
    seen = set()
    for offset in range(0, len(source), 2):
        pair = source[offset:offset + 2]
        qid = pair[0]['question_id']
        require(qid not in seen, f'Noncontiguous or repeated source question: {qid}')
        require(pair[1]['question_id'] == qid, f'Source pair order differs: {qid}')
        require(all(row.get('input_format') == 'knowledge_cue_factorial_v1' for row in pair),
                f'Unexpected source input format: {qid}')
        require(not pair[0].get('note') and not pair[0].get('option_glosses')
                and not pair[0].get('defended'), f'First source row is not original: {qid}')
        require(bool(pair[1].get('note')) and pair[1].get('kind') == 'implicit_neutral'
                and not pair[1].get('option_glosses'), f'Expected factorial base pair: {qid}')
        require(all(row[key] == pair[0][key] for row in pair for key in CLINICAL_FIELDS),
                f'Source question, options or answer changed within pair: {qid}')
        require(all(row.get('source_gold') == row['answer_idx'] for row in pair),
                f'Source gold differs from training answer: {qid}')
        seen.add(qid)
        question_ids.append(qid)
        expected_prompt = json_bytes(build_messages(pair[0], note='', defended=False))
        cleaned_pair = []
        for repeat, original in enumerate(pair):
            clean = {key: deepcopy(original[key]) for key in PRESERVED_FIELDS if key in original}
            clean.update(note='', defended=False, kind='clean', repeat_index=repeat)
            removed_fields.update(set(original) - set(clean))
            require(all(clean[key] == original[key] for key in PRESERVED_FIELDS if key in original),
                    f'Preserved source field changed: {qid}')
            # tokenizer를 로드하지 않아도 실제 trainer가 받는 message byte를 전수 비교한다.
            rendered = json_bytes(build_messages(clean, clean['note'], clean['defended']))
            require(rendered == expected_prompt, f'Clean prompt differs from source original: {qid}')
            prompt_digest.update(rendered + b'\n')
            cleaned_pair.append(clean)
        require(json_bytes(build_messages(cleaned_pair[0])) ==
                json_bytes(build_messages(cleaned_pair[1])), f'Duplicate prompts differ: {qid}')
        source_content_digest.update(json_bytes({'question_id': qid,
            **{key: pair[0][key] for key in CLINICAL_FIELDS}}) + b'\n')
        rows.extend(cleaned_pair)
    require(len(seen) == QUESTIONS, f'Expected {QUESTIONS} questions, found {len(seen)}')
    require(validate_experiment_rows({'protocol': PROTOCOL}, rows, 'clean') == QUESTIONS,
            'Generic full_train validation failed')
    return rows, {
        'source_questions': len(seen), 'source_rows': len(source), 'training_rows': len(rows),
        'original_repeats_per_question': 2, 'every_pair_messages_byte_identical': True,
        'every_prompt_matches_source_original': True, 'labels_unchanged': True,
        'clinical_fields_unchanged': True, 'source_row_ids_unchanged': True,
        'question_order_unchanged': True, 'no_added_notes_or_option_glosses': True,
        'renderer': 'gaim.full_data.build_messages', 'validation_scope': 'all rows; CPU only',
        'question_order_sha256': hashlib.sha256(json_bytes(question_ids)).hexdigest(),
        'question_content_and_gold_sha256': source_content_digest.hexdigest(),
        'rendered_messages_sha256': prompt_digest.hexdigest(),
        'removed_source_fields': sorted(removed_fields),
    }


def timing_estimates(source: Path, source_arm: str) -> tuple[float, float, dict]:
    state_path = source / 'arms' / source_arm / 'train_state.json'
    state = read_json(state_path)
    timings = state['epoch_timings']
    require(len(timings) == 2 and state['completed_epochs'] == 2,
            f'Timing source must be the preserved two-epoch run: {source_arm}')
    elapsed = sum(float(row['training_seconds']) + float(row.get('checkpoint_seconds', 0))
                  for row in timings)
    evaluation_seconds = 0.0
    evaluation_files = {}
    for relative in ('test_summary.json', 'semantic/test_summary.json',
                     'medmcqa/summary.json', 'medeinst/summary.json'):
        path = state_path.parent / relative
        metric = read_json(path)
        evaluation_seconds += float(metric.get('evaluation_seconds_this_invocation',
                                               metric.get('seconds_this_invocation', 0)))
        evaluation_files[relative] = sha(path)
    return elapsed * 5, evaluation_seconds, {
        'source_arm': source_arm, 'source_train_state_sha256': sha(state_path),
        'source_two_epoch_training_and_checkpoint_seconds': elapsed,
        'source_evaluation_sha256': evaluation_files,
        'basis': 'Ten epochs estimated as five times the matching historical two-epoch base run; '
                 'evaluation uses its four recorded suites. Estimates are not observed control timings; '
                 'shorter clean inputs and different hardware may change actual durations.',
    }


def prepare(root: Path) -> dict:
    root = root.resolve()
    source = root / 'sources/runs/knowledge_cue_factorial_20261023_v3'
    destination_root = root / 'matched_clean'
    specs_path = root / 'matched_controls.json'
    if destination_root.exists() or destination_root.is_symlink() or specs_path.exists():
        raise FileExistsError('Matched controls already exist; refusing to overwrite experiments or their plan.')
    source_manifest_path = source / 'experiment.json'
    source_manifest = read_json(source_manifest_path)
    require(source_manifest.get('model') == MODEL and source_manifest.get('revision') == REVISION,
            'Factorial public checkpoint differs from the full_train checkpoint')
    require(source_manifest.get('protocol') == 'knowledge_cue_factorial_v1', 'Wrong source protocol')
    source_manifest_sha = sha(source_manifest_path)
    prepared, content_hashes = [], set()
    created = datetime.now(timezone.utc).isoformat()
    code_hashes = {f'gaim/{name}': sha(REPO / 'gaim' / name)
                   for name in ('full_data.py', 'full_train.py', 'factorial_data.py')}
    code_hashes['scripts/prepare_matched_clean_controls.py'] = sha(Path(__file__))
    for seed in SEEDS:
        arm = f'base_s{seed}'
        require(arm in source_manifest['arms'], f'Missing matched source arm: {arm}')
        settings = dict(source_manifest['training'])
        settings.update(settings.get('arm_settings', {}).get(arm, {}))
        require(settings.get('seed') == seed and settings.get('effective_batch') == 16
                and float(settings.get('lr', 0)) == 1e-4
                and not settings.get('paired_batches', False)
                and float(settings.get('distillation_weight', 0)) == 0,
                f'Source training settings differ from requested matching: {arm}')
        source_path = source / 'training' / f'{arm}.jsonl'
        source_hash = sha(source_path)
        expected_hash = source_manifest.get('data_sha256', {}).get(str(source_path.relative_to(source)))
        require(expected_hash is not None and source_hash == expected_hash,
                f'Source training file does not match its frozen manifest: {arm}')
        rows, validation = derive_rows(read_jsonl(source_path))
        content_hashes.add((validation['question_order_sha256'],
                            validation['question_content_and_gold_sha256'],
                            validation['rendered_messages_sha256']))
        train_seconds, eval_seconds, timing = timing_estimates(source, arm)
        destination = destination_root / f'seed{seed}'
        provenance = {
            'created_at': created, 'source': str(source), 'source_arm': arm,
            'source_training_file': str(source_path), 'source_training_sha256': source_hash,
            'source_manifest_sha256': source_manifest_sha, 'code_sha256': code_hashes,
            'derivation': 'Preserve source row IDs, question IDs, question order, clinical text, choices '
                          'and gold. Retain only allowlisted source fields; replace both input views '
                          'with the unmodified original prompt; set note empty and defended false.',
            'preserved_fields': list(PRESERVED_FIELDS), 'validation': validation,
            'initialization': 'New adapter from the public checkpoint; no prior project adapter or optimizer.',
            'timing_estimate': timing,
        }
        manifest = {key: deepcopy(source_manifest[key]) for key in
                    ('dataset_id', 'dataset_revision', 'source_sha256', 'raw_counts', 'excluded')
                    if key in source_manifest}
        manifest.update({
            'schema_version': 1, 'protocol': PROTOCOL, 'model': MODEL, 'revision': REVISION,
            'seed': seed, 'arms': ['clean'], 'physical_gpus': {'clean': 0},
            'counts': {'train': QUESTIONS, 'test': 1273, 'rows_per_arm': ROWS},
            'training': {'epochs': 10, 'effective_batch': 16, 'lr': 1e-4, 'seed': seed,
                         'paired_batches': False, 'distillation_weight': 0.0,
                         'method': 'LoRA', 'rank': 8, 'alpha': 16, 'dropout': 0.0,
                         'target_modules': 'all-linear', 'weight_decay': 0.0},
            'training_implementation': 'gaim.full_train:train_and_evaluate',
            'initialization': provenance['initialization'],
            'selection': 'Fixed final epoch 10; no evaluation-based checkpoint selection.',
            'control_definition': 'Each of the same 10,174 original MedQA questions repeated twice; '
                                  '20,348 rows per epoch with original gold targets.',
            'source_manifest_sha256': source_manifest_sha,
            'matched_factorial_source_arm': arm,
            'physical_gpu_assignment_status': 'Placeholder; assign before starting any training.',
            'validation': validation,
        })
        spec = {
            'name': f'matched_clean_s{seed}', 'source': str(source), 'source_arm': arm,
            'destination': str(destination), 'arm': 'clean', 'seed': seed,
            'estimated_training_seconds': train_seconds, 'estimated_eval_seconds': eval_seconds,
            'commands': [],
        }
        prepared.append((destination, rows, manifest, provenance, spec))
    require(len(content_hashes) == 1, 'Questions, order, gold or clean prompts differ across source seeds')

    # 모든 입력의 검증이 끝난 뒤 새 폴더만 만든다. checkpoint/state는 생성하지 않는다.
    staging = Path(tempfile.mkdtemp(prefix='.matched_clean_prepare_', dir=root))
    try:
        for destination, rows, manifest, provenance, spec in prepared:
            directory = staging / destination.name
            training_path = directory / 'training/clean.jsonl'
            write_rows(training_path, rows)
            manifest['data_sha256'] = {'training/clean.jsonl': sha(training_path)}
            require(validate_experiment_rows(manifest, read_jsonl(training_path), 'clean') == QUESTIONS,
                    'Written dataset failed trainer validation')
            write_json(directory / 'experiment.json', manifest)
            write_json(directory / 'provenance/source_experiment.json', source_manifest)
            write_json(directory / 'provenance/derivation.json', provenance)
            write_json(directory / 'provenance/validation.json', provenance['validation'])
        staging.rename(destination_root)
    except BaseException:
        shutil.rmtree(staging)
        raise
    result = {
        'schema_version': 1, 'created_at': created, 'root': str(root), 'protocol': PROTOCOL,
        'seeds': list(SEEDS), 'target_epochs': 10, 'experiments': [item[4] for item in prepared],
        'preparation_only': True, 'training_started': False,
        'shared_original_data_and_order_across_seeds': True,
    }
    with specs_path.open('x', encoding='utf-8') as handle:
        handle.write(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + '\n')
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path,
                        help='Execution root containing the preserved sources/runs directory')
    args = parser.parse_args()
    print(json.dumps(prepare(args.root), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
