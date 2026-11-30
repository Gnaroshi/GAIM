#!/usr/bin/env python3
"""기존 원문 예측만 추출한다. 학습·모델 추론·GPU 접근을 수행하지 않는다."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path):
    with path.open() as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def export(root: Path, common_audit: Path | None = None) -> dict:
    # 같은 test 원문과 정답으로 채점된 모델의 예측만 모은다.
    questions = {row['id']: row for row in read_jsonl(root / 'test.jsonl')}
    if len(questions) != 1273:
        raise ValueError('Expected all 1,273 MedQA test questions')
    folders = {'public': root / 'references/public'}
    folders.update({f'{arm}_s{seed}': root / 'arms' / f'{arm}_s{seed}'
                    for arm in ('base', 'knowledge', 'cue', 'joint')
                    for seed in (20261023, 20261024, 20261025)})
    clean_repeat_metadata = {}
    if common_audit is not None:
        audit = json.loads((common_audit / 'audit.json').read_text())
        for name in ('old_clean_2ep', 'gloss_clean', 'routing_clean'):
            config = audit['models'][name]
            folders[name] = Path(config['evaluation_output'])
            identity = config.get('checkpoint_identity', {})
            adapter = config.get('adapter', identity.get('adapter'))
            state = identity if 'signature' in identity else {}
            if adapter:
                state_path = Path(adapter).parent / 'train_state.json'
                if state_path.exists():
                    state = json.loads(state_path.read_text())
            signature = state.get('signature', {})
            clean_repeat_metadata[name] = {
                'description_ko': config['description_ko'],
                'source_audit_sha256': sha(common_audit / 'audit.json'),
                'completed_epochs': state.get('completed_epochs'),
                'rows_per_epoch': state.get('rows_per_epoch'),
                'processed_rows': state.get('processed_rows'),
                'training_seed': signature.get('seed'),
                'learning_rate': signature.get('learning_rate'),
                'effective_batch': signature.get('effective_batch'),
                'training': state.get('training'),
                'scope': 'Historical separate clean-repeat run; not a replicate of the factorial design',
            }
    data = {qid: {'id': qid, 'source_index': q['source_index'],
                  'question_sha256': q['question_sha256'], 'gold': q['answer_idx'],
                  'predictions': {}}
            for qid, q in questions.items()}
    source_files = {}
    for name, folder in folders.items():
        path = folder / 'test_predictions.jsonl'
        if not (folder / 'EVAL_COMPLETE').exists():
            raise ValueError(f'Incomplete evaluation: {name}')
        rows = [r for r in read_jsonl(path) if r['kind'] == 'clean']
        if len(rows) != 1273 or {r['question_id'] for r in rows} != set(questions):
            raise ValueError(f'Missing or duplicate original questions: {name}')
        for row in rows:
            dest = data[row['question_id']]
            predicted = row['predicted']
            if predicted not in 'ABCD' or len(predicted) != 1:
                raise ValueError(f'Invalid prediction: {name}')
            if row['gold'] != dest['gold'] or row['question_sha256'] != dest['question_sha256']:
                raise ValueError(f'Question or gold mismatch: {name}')
            if bool(row['correct']) != (predicted == dest['gold']):
                raise ValueError(f'Stored correctness mismatch: {name}')
            # 모든 모델에 제공된 원문 입력이 동일한지도 확인한다.
            if 'input_sha256' in dest and dest['input_sha256'] != row['input_sha256']:
                raise ValueError(f'Clean rendered input mismatch: {name}')
            dest['input_sha256'] = row['input_sha256']
            dest['predictions'][name] = predicted
        source_files[name] = {'path': os.path.relpath(path, root),
                              'sha256': sha(path), 'clean_rows': len(rows)}
    return {'experiment': root.name, 'source_test_sha256': sha(root / 'test.jsonl'),
            'source_files': source_files, 'clean_repeat_metadata': clean_repeat_metadata,
            'rows': sorted(data.values(), key=lambda x: x['source_index'])}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--common-audit', type=Path)
    args = parser.parse_args()
    print(json.dumps(export(args.experiment, args.common_audit), ensure_ascii=False))
