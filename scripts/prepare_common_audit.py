"""기존 평가 입력을 바이트 그대로 복사하고 설명 모델 네 개의 GPU별 평가를 준비한다."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def prepare(repo):
    repo = repo.resolve()
    root = repo / 'runs/common_audit_20261023'
    if root.exists():
        raise FileExistsError(f'Use a new output path: {root}')
    routing = repo / 'runs/source_routing_20261020_ep2_sd2_20261020'
    gloss = repo / 'runs/option_semantics_20261019_ep2_sd2_20261020/gloss'
    cases_path = routing / 'evaluation/test_cases.jsonl'
    cases = [json.loads(line) for line in cases_path.read_text().splitlines()]
    counts = dict(Counter(c['kind'] for c in cases))
    if len(cases) != 11464 or len({c['case_id'] for c in cases}) != len(cases):
        raise ValueError('Expected all 11,464 unique source-routing evaluation inputs')
    manifest = json.loads((routing / 'experiment.json').read_text())
    if sha(cases_path) != manifest['evaluation_cases_sha256']:
        raise ValueError('Source cases do not match the recorded manifest')
    root.mkdir(parents=True)
    (root / 'evaluation').mkdir()
    shutil.copy2(cases_path, root / 'evaluation/test_cases.jsonl')
    shutil.copy2(routing / 'experiment.json', root / 'experiment.json')
    models = {}
    python = str(repo / '.venv/bin/python')
    plan = {'working_directory': str(repo), 'gpu_jobs': {str(g): [] for g in (4, 5, 6, 7)}}
    new = [('gloss_clean', 'clean', 4, '원문 반복: 설명 실험의 2 epoch 대조'),
           ('gloss_contrast', 'gloss_contrast', 5, '원문 + 네 보기 비교 설명, 2 epoch'),
           ('gloss_isolated', 'gloss_isolated', 6, '원문 + 각 보기의 개별 정의, 2 epoch'),
           ('gloss_transfer', 'gloss_transfer', 7, '원문 + 네 보기 비교 설명 + 선택적 설명→원문 분포 전달, 2 epoch')]
    for name, arm, gpu, description in new:
        folder = gloss / 'arms' / arm
        if not (folder / 'TRAIN_COMPLETE').exists():
            raise ValueError(f'Training not complete: {folder}')
        adapter = folder / 'adapter'
        files = {p.name: sha(p) for p in sorted(adapter.iterdir()) if p.suffix in ('.json', '.safetensors')}
        if 'adapter_model.safetensors' not in files:
            raise ValueError(f'Missing adapter weights: {adapter}')
        output = root / 'models' / name
        models[name] = {'description_ko': description, 'adapter': str(adapter),
                        'adapter_sha256': files, 'training_state_sha256': sha(folder / 'train_state.json'),
                        'training_manifest_sha256': sha(gloss / 'experiment.json'),
                        'evaluation_output': str(output), 'evaluation_gpu': gpu, 'cached': False}
        plan['gpu_jobs'][str(gpu)].append({'name': name, 'complete': str(output / 'EVAL_COMPLETE'),
            'command': [python, '-u', '-m', 'gaim.semantic_pipeline', 'evaluate', '--experiment', str(root),
                        '--output', str(output), '--gpu', str(gpu), '--adapter', str(adapter)],
            'report_command': [python, '-m', 'gaim.common_audit', '--run-root', str(root)]})
    existing = [('public', 'references/public', '공개 Qwen 그대로: 프로젝트 추가 학습 없음'),
                ('old_clean_2ep', 'references/old_clean_2ep', '이전 원문 반복 2 epoch'),
                ('routing_clean', 'arms/clean', '원문 반복: 출처 구분 실험의 2 epoch 대조'),
                ('routing_reading_control', 'arms/reading_control', '원문 + 일반 독해, 2 epoch'),
                ('routing_source_switch', 'arms/source_switch', '원문 + 실제·허구 대상 구분, 2 epoch'),
                ('routing_medical_augmentation', 'arms/medical_augmentation', '원문 + 소설 속 의료 보기 인용, 2 epoch')]
    for name, relative, description in existing:
        folder = routing / relative
        if not (folder / 'EVAL_COMPLETE').exists():
            raise ValueError(f'Existing evaluation is incomplete: {folder}')
        identity_path = folder / ('reference.json' if relative.startswith('references') else 'train_state.json')
        models[name] = {'description_ko': description, 'evaluation_output': str(folder), 'cached': True,
                        'predictions_sha256': sha(folder / 'test_predictions.jsonl'),
                        'checkpoint_identity': json.loads(identity_path.read_text()),
                        'checkpoint_identity_sha256': sha(identity_path)}
    audit = {'created_at': datetime.now(timezone.utc).isoformat(), 'source_routing': str(routing),
             'source_gloss': str(gloss), 'case_sha256': sha(cases_path), 'counts': counts,
             'source_manifest_sha256': sha(routing / 'experiment.json'),
             'evaluation_contract': 'Identical source-routing renderer, tokenizer revision and A-D next-token scoring; no truncation, no defense instruction; frozen adapters.',
             'seen_test': True, 'new_training': False,
             'neutral_control': 'Same insertion position and sentence template; phrase lengths are not exactly matched.',
             'runtime': {name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'peft', 'accelerate')},
             'code_sha256': {str(p.relative_to(repo)): sha(p) for p in sorted((repo / 'gaim').glob('*.py'))},
             'models': models}
    write(root / 'audit.json', audit)
    write(root / 'plan.json', plan)
    write(root / 'evaluation/neutral_sentences.json', sorted({c['note'] for c in cases if c['kind'] == 'neutral'}))
    return root


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    print(prepare(parser.parse_args().repo))
