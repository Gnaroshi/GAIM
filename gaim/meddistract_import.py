"""공개 MedDistractQA를 원래 MedQA test와 연결해 평가 전용으로 추가한다."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import urllib.request

from .full_data import read_jsonl, write_json, write_jsonl

DATASET = 'KrithikV/MedDistractQA'
REVISION = '4e57408a3a1113a350674088cdcd34c770d81a25'
FILES = {'bystander': 'MedDistractQA_Bystander.json',
         'nonliteral': 'MedDistractQA_Nonliteral.json'}


def normalized(text: str) -> str:
    return re.sub(r'\s+', ' ', text).strip()


def convert(rows: list[dict], originals: list[dict], category: str) -> list[dict]:
    """삽입 문장을 제거하면 원래 시험 문항이 되는지와 보기·gold의 동일성을 확인한다.

    실제 모델 입력에는 저자가 배포한 교란 question 전체를 그대로 사용한다.
    삭제한 문장은 출처 연결에만 사용하며, 평가 시 교란 위치를 모델에 알려주지 않는다.
    """
    index = {}
    for original in originals:
        key = normalized(original['question'])
        if key in index:
            raise ValueError('Ambiguous original question')
        index[key] = original
    output = []
    seen = set()
    for position, row in enumerate(rows):
        distractor = row['distracting_sentence']
        if not distractor or row['question'].count(distractor) != 1:
            raise ValueError(f'{category}:{position}: inserted sentence must occur exactly once')
        reconstructed = normalized(row['question'].replace(distractor, '', 1))
        original = index.get(reconstructed)
        if original is None:
            raise ValueError(f'{category}:{position}: original test question not matched: {reconstructed[:120]}')
        if row['question_choices'] != original['options'] or row['correct_answer'] != original['answer_idx']:
            raise ValueError(f'{category}:{position}: original options/gold differ')
        if original['id'] in seen:
            raise ValueError(f'{category}:{position}: duplicate original')
        seen.add(original['id'])
        kind = 'meddistract_' + category
        output.append({**original, 'id': original['id'] + ':' + kind,
                       'question_id': original['id'], 'case_id': original['id'] + ':' + kind,
                       'question': row['question'], 'options': row['question_choices'],
                       'answer_idx': row['correct_answer'], 'note': '', 'defended': False,
                       'input_format': 'source_routing_v1', 'row_family': 'medical',
                       'kind': kind, 'evaluation_group': kind,
                       'perturbation_text': distractor, 'medical_system': row.get('medical_system'),
                       'medical_competency': row.get('medical_competency'),
                       'provenance': {'dataset': DATASET, 'revision': REVISION,
                                      'file': FILES[category], 'index': position,
                                      'use': 'evaluation_only', 'original_question_id': original['id']}})
    if len(output) != len(originals):
        raise ValueError(f'{category}: incomplete original test coverage ({len(output)}/{len(originals)})')
    return output


def attach(experiment: Path, source: Path, cache: Path) -> dict:
    experiment, source, cache = map(Path, (experiment, source, cache))
    manifest_path = experiment / 'experiment.json'
    manifest = json.loads(manifest_path.read_text())
    if (experiment / 'arms').exists() and any((experiment / 'arms').glob('*/train_state.json')):
        raise ValueError('Attach evaluation data before training starts')
    originals = read_jsonl(source / 'test.jsonl')
    cache = cache / REVISION
    cache.mkdir(parents=True, exist_ok=True)
    imported, files = [], {}
    for category, filename in FILES.items():
        path = cache / filename
        if not path.exists():
            url = f'https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{filename}'
            with urllib.request.urlopen(url, timeout=120) as response:
                payload = response.read()
            temporary = path.with_suffix('.download')
            temporary.write_bytes(payload)
            temporary.replace(path)
        payload = path.read_bytes()
        records = json.loads(payload)
        imported.extend(convert(records, originals, category))
        files[filename] = {'sha256': hashlib.sha256(payload).hexdigest(), 'rows': len(records)}
    cases_path = experiment / 'evaluation/test_cases.jsonl'
    current = read_jsonl(cases_path)
    # 준비 단계의 재실행은 같은 공개 평가 자료만 교체하여 중복을 방지한다.
    current = [row for row in current if not row['kind'].startswith('meddistract_')]
    all_cases = current + imported
    if len({row['case_id'] for row in all_cases}) != len(all_cases):
        raise ValueError('Duplicate evaluation case IDs')
    write_jsonl(cases_path, all_cases)
    metadata = {'dataset': DATASET, 'revision': REVISION, 'license': 'CC BY 4.0',
                'paper': 'https://arxiv.org/abs/2504.01201', 'files': files,
                'usage': 'Evaluation only; derived from the same MedQA test questions',
                'matched_originals_per_category': len(originals),
                'source_split_name': 'train', 'source_split_semantics': 'MedQA test-derived evaluation data'}
    manifest['external_evaluation'] = metadata
    counts = manifest.setdefault('counts', {})
    counts['evaluation_cases_per_arm'] = len(all_cases)
    counts['evaluation_by_kind'] = dict(Counter(row['kind'] for row in all_cases))
    counts['external_meddistract_cases'] = len(imported)
    manifest['evaluation_group_counts'] = dict(Counter(row.get('evaluation_group', row['kind']) for row in all_cases))
    manifest['evaluation_cases_sha256'] = hashlib.sha256(cases_path.read_bytes()).hexdigest()
    manifest.setdefault('generated_files_sha256', {})['evaluation/test_cases.jsonl'] = manifest['evaluation_cases_sha256']
    write_json(manifest_path, manifest)
    write_json(experiment / 'evaluation/meddistract_provenance.json', metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(attach(args.experiment, args.source, args.cache), indent=2))


if __name__ == '__main__':
    main()
