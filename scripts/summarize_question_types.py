#!/usr/bin/env python3
"""고정한 문항 라벨과 저장된 원문 예측으로 유형별 정답 수를 재집계한다."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean

TYPES = {
    'patient_diagnosis': '환자 진단',
    'patient_management': '환자 치료·검사',
    'medical_knowledge': '일반 의학 지식·기전/기타',
}
ARMS = {
    'base': '원문 + 중립 문장 학습',
    'knowledge': '원문 + 중립 문장 + 보기 설명 학습',
    'cue': '원문 + 연상 문장 학습',
    'joint': '원문 + 연상 문장 + 보기 설명 학습',
}
SEEDS = (20261023, 20261024, 20261025)
SHORT = {'base': '중립 문장 학습', 'knowledge': '중립 문장+보기 설명 학습',
         'cue': '연상 문장 학습', 'joint': '연상 문장+보기 설명 학습'}
CLEAN_REPEAT = {
    'old_clean_2ep': '원문×2 — 초기 전체 실험',
    'gloss_clean': '원문×2 — 보기 설명 실험의 대조',
    'routing_clean': '원문×2 — 출처 구분 실험의 대조',
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def metric(rows, name):
    correct = sum(r['predictions'][name] == r['gold'] for r in rows)
    return {'correct': correct, 'n': len(rows), 'accuracy_percent': 100 * correct / len(rows)}


def summarize(rows):
    result = {'public': metric(rows, 'public'), 'arms': {}, 'clean_repeat_runs': {}}
    for name in CLEAN_REPEAT:
        if name in rows[0]['predictions']:
            result['clean_repeat_runs'][name] = metric(rows, name)
    for arm in ARMS:
        per_seed = {str(seed): metric(rows, f'{arm}_s{seed}') for seed in SEEDS}
        values = [m['accuracy_percent'] for m in per_seed.values()]
        result['arms'][arm] = {'per_seed': per_seed, 'mean_accuracy_percent': mean(values),
                              'min_accuracy_percent': min(values), 'max_accuracy_percent': max(values),
                              'total_correct_across_three_runs': sum(m['correct'] for m in per_seed.values()),
                              'evaluations_across_three_runs': len(rows) * len(SEEDS),
                              'unique_questions': len(rows)}
    return result


def main(args):
    labels = read_lines(args.labels)
    manifest = json.loads(args.freeze.read_text())
    if sha(args.labels) != manifest['labels_sha256'] or sha(args.protocol) != manifest['protocol_sha256']:
        raise ValueError('Labels or protocol changed after freezing')
    if len(labels) != 1273 or len({r['id'] for r in labels}) != 1273:
        raise ValueError('Labels must cover 1,273 distinct questions')
    for row in labels:
        if row['category'] not in TYPES or type(row['has_patient_case']) is not bool:
            raise ValueError('Invalid type annotation')
    label_map = {r['id']: r for r in labels}
    evidence = json.loads(args.predictions.read_text())
    rows = evidence['rows']
    if len(rows) != 1273 or {r['id'] for r in rows} != set(label_map):
        raise ValueError('Prediction and annotation question sets differ')
    for row in rows:
        label = label_map[row['id']]
        if row['question_sha256'] != label['question_sha256']:
            raise ValueError('Prediction and annotation question hashes differ')
        row['category'] = label['category']
        row['has_patient_case'] = label['has_patient_case']
        row['borderline'] = label['borderline']
    overall = summarize(rows)
    # 기존 전체 결과와 일치해야 유형별 결과를 발표 자료로 쓸 수 있다.
    reference = json.loads(args.reference.read_text())
    if overall['public']['correct'] != 671:
        raise ValueError('Public-model result differs from the published reference')
    for arm in ARMS:
        for seed in SEEDS:
            name = f'{arm}_s{seed}'
            actual = overall['arms'][arm]['per_seed'][str(seed)]['correct']
            expected = reference['arm_means'][arm]['clean_correct_per_seed'][name]
            if actual != expected:
                raise ValueError(f'Published total mismatch: {name}')
    if overall['clean_repeat_runs']:
        if args.common_reference is None:
            raise ValueError('--common-reference is needed to validate historical clean-repeat runs')
        common_reference = json.loads(args.common_reference.read_text())
        if set(overall['clean_repeat_runs']) != set(CLEAN_REPEAT):
            raise ValueError('Include all three comparable historical clean-repeat runs')
        for name, value in overall['clean_repeat_runs'].items():
            expected = common_reference['models'][name]['metrics']['by_kind']['clean']
            if (value['correct'], value['n']) != (expected['correct'], expected['n']):
                raise ValueError(f'Historical clean-repeat total mismatch: {name}')
    model_count = len(evidence['source_files'])
    output = {'scope': 'Existing clean MedQA test predictions; no model inference or training',
              'model': 'Qwen/Qwen3-4B-Instruct-2507', 'n_unique_questions': 1273,
              'seeds': list(SEEDS), 'labeling': 'AI-assisted question-only annotation; no clinician review',
              'labels_sha256': sha(args.labels), 'protocol_sha256': sha(args.protocol),
              'source_test_sha256': evidence['source_test_sha256'],
              'source_prediction_files': evidence['source_files'],
              'clean_repeat_metadata': evidence.get('clean_repeat_metadata', {}),
              'scope_extension': 'Historical original-only repeated-input baselines added without changing frozen question labels.',
              'overall': overall, 'types': {}, 'patient_case_presence': {},
              'label_review': manifest.get('review', {})}
    for category, title in TYPES.items():
        selected = [r for r in rows if r['category'] == category]
        output['types'][category] = {'label': title, 'n': len(selected),
            'share_percent': 100 * len(selected) / len(rows),
            'patient_case_counts': dict(Counter(str(r['has_patient_case']).lower() for r in selected)),
            'borderline_count': sum(r['borderline'] for r in selected),
            **summarize(selected)}
    for present in (True, False):
        selected = [r for r in rows if r['has_patient_case'] == present]
        output['patient_case_presence'][str(present).lower()] = {'n': len(selected), **summarize(selected)}
    output['descriptive_differences_vs_base_pp'] = {}
    for arm in ('knowledge', 'cue', 'joint'):
        output['descriptive_differences_vs_base_pp'][arm] = {
            key: group['arms'][arm]['mean_accuracy_percent'] - group['arms']['base']['mean_accuracy_percent']
            for key, group in {**output['types'], 'overall': overall}.items()}
    output['descriptive_differences_vs_clean_repeat_pp'] = {
        name: {arm: {key: group['arms'][arm]['mean_accuracy_percent'] - group['clean_repeat_runs'][name]['accuracy_percent']
                     for key, group in {**output['types'], 'overall': overall}.items()}
               for arm in ARMS}
        for name in overall['clean_repeat_runs']}
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    (out / 'RESULTS.json').write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')
    # 문항 단위 출력을 남겨, 집계표의 숫자를 원자료에서 재계산할 수 있게 한다.
    (out / 'question_predictions.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    cue_diff = output['descriptive_differences_vs_base_pp']['cue']
    repeat_values = [m['accuracy_percent'] for m in overall['clean_repeat_runs'].values()]
    repeat_intro = (f"**원문×2 세 실행의 전체 정답률은 {min(repeat_values):.2f}~{max(repeat_values):.2f}%였다. "
                    f"연상 문장 학습은 {overall['arms']['cue']['mean_accuracy_percent']:.2f}%, "
                    f"연상+보기 설명 학습은 {overall['arms']['joint']['mean_accuracy_percent']:.2f}%였다.** "
                    '기존 원문×2까지 포함하면 추가 문장 학습의 일관된 정확도 우위는 확보하지 못했다. '
                    '아래는 같은 원문 평가 입력에서의 관측값이며, 과거 단일 실행과 최신 세 실행 평균의 비교다.'
                    if repeat_values else '')
    lines = ['# MedQA 문항 유형별 기존 정답률', '',
        f'원문 test 1,273문항 전체를 분류하고, 저장된 {model_count}개 모델의 예측을 다시 집계했다. 새 학습이나 추론은 수행하지 않았다.', '',
        '**보완:** 최초 표에서 빠졌던 원문×2 학습 모델 세 실행을 모두 추가했다. 원문×2는 한 epoch 안에서 각 원문을 두 번 제공하는 방식이며, '
        '세 실행 모두 2 epoch 학습했다. 고정한 문항 분류와 기존 13개 모델의 수치는 유지했다.', '',
        repeat_intro, '',
        f"**연상 문장 학습의 전체 평균 정답률은 중립 문장 학습보다 {cue_diff['overall']:+.2f}%p 높았다. "
        f"유형별 차이는 진단 {cue_diff['patient_diagnosis']:+.2f}%p, 치료·검사 {cue_diff['patient_management']:+.2f}%p, "
        f"지식·기전 {cue_diff['medical_knowledge']:+.2f}%p였다.** 이번 전체 평균의 상승은 지식 유형에서 나온 차이로 설명된다. "
        '유형별 통계적 우위나 실제 환자 대화에서의 효과를 검증한 결과는 아직 없다.', '',
        '## 유형별 문항 수', '',
        '| 유형 | 문항 수 | 전체 비율 | 환자 사례 있음 | 환자 사례 없음 |', '|---|---:|---:|---:|---:|']
    for row in output['types'].values():
        counts = row['patient_case_counts']
        lines.append(f"| {row['label']} | {row['n']:,} | {row['share_percent']:.2f}% | {counts.get('true',0):,} | {counts.get('false',0):,} |")
    lines += ['', '유형은 질문이 요구하는 답의 역할로 정했다. 일반 의학 지식 유형에도 환자 사례가 포함된다. '
              '예를 들어 이미 사용한 약의 작용기전을 묻는 문항은 환자 사례가 있는 지식 문제다.', '',
              '## 실제 분류 예시', '',
              '아래는 test 문항의 한국어 요약이다. 번호는 원본 source_index이며 0부터 시작한다.', '',
              '| 실제 문항 | 질문 요약 | 분류 이유 |', '|---|---|---|',
              '| test 359 | 계단을 오르기 힘든 근력 저하와 근육 조직검사 소견을 보고 가장 가능성 높은 진단을 고른다. | 환자 진단: 이 환자의 질병 식별 |',
              '| test 4 | 눈 가려움·눈물·재채기와 진찰 결과를 제시하고 적절한 치료를 고른다. | 환자 치료·검사: 이 환자에게 적용할 치료 선택 |',
              '| test 27 | 피임약을 복용하던 환자가 결핵약을 사용한 뒤 임신했다. 피임 효과가 떨어진 기전을 묻는다. | 지식·기전: 환자 사례가 있지만 질문은 약물 상호작용 기전 |',
              '| test 884 | 단백질을 분비하는 세포에서 필요한 리보솜의 위치를 묻는다. | 지식·기전: 특정 환자 없이 세포 기능 질문 |', '',
              '[예시 네 문항의 원문·보기·분류·저장된 답](actual_examples.json)', '',
              '## 원문 정답률', '',
              '평가 입력에는 추가 설명이나 교란 문장이 없다. 학습 조건은 원문과 아래의 추가 입력을 함께 학습한 방식이다. '
              '공개 모델은 프로젝트 추가 학습 전 체크포인트다. 원문×2는 과거 실험별 한 실행씩, '
              '중립·설명·연상 네 조건은 각 조건 세 실행의 정답률 평균이다.', '',
              '| 모델·추가 학습 입력 | 환자 진단 | 환자 치료·검사 | 일반 의학 지식·기전/기타 | 전체 |',
              '|---|---:|---:|---:|---:|']
    groups = [output['types'][key] for key in TYPES] + [overall]
    lines.append('| 공개 모델 | ' + ' | '.join(f"{g['public']['accuracy_percent']:.2f}%" for g in groups) + ' |')
    for name in overall['clean_repeat_runs']:
        lines.append('| ' + CLEAN_REPEAT[name] + ' (1회) | ' +
                     ' | '.join(f"{g['clean_repeat_runs'][name]['accuracy_percent']:.2f}%" for g in groups) + ' |')
    for arm, title in ARMS.items():
        lines.append('| ' + title + ' | ' + ' | '.join(f"{g['arms'][arm]['mean_accuracy_percent']:.2f}%" for g in groups) + ' |')
    lines += ['', '학습 모델들은 모두 전체 train 10,174문항, epoch당 20,348입력, 2 epoch를 사용했다. '
              '모든 조건은 공개 Qwen/Qwen3-4B-Instruct-2507에서 별도로 시작했다. '
              '원문×2의 세 행은 서로 다른 기존 실험의 대조 실행이므로 각각 제시했다.', '',
              '원문×2 초기 모델은 과거 평가에서 806/1,273이었고, 이번 표와 같은 공통 원문 입력으로 재평가한 기록에서는 807/1,273이다. '
              '이번 집계는 공통 평가에 저장된 예측을 사용했다.', '',
              '## 중립 문장 학습과의 평균 차이', '',
              '| 비교 | 환자 진단 | 환자 치료·검사 | 지식·기전/기타 | 전체 |', '|---|---:|---:|---:|---:|']
    for arm in ('knowledge', 'cue', 'joint'):
        diff = output['descriptive_differences_vs_base_pp'][arm]
        lines.append('| ' + SHORT[arm] + ' − 중립 문장 학습 | ' +
                     ' | '.join(f'{diff[k]:+.2f}%p' for k in (*TYPES, 'overall')) + ' |')
    lines += ['', '## 실행별 정답 수', '',
              '각 칸은 맞힌 수/해당 유형의 문항 수다. 세 실행은 같은 문항을 반복 평가했으므로 독립된 시험 문항 수가 세 배가 되지 않는다.', '',
              '| 모델·실행 | 환자 진단 | 환자 치료·검사 | 일반 의학 지식·기전/기타 | 전체 |', '|---|---:|---:|---:|---:|']
    lines.append('| 공개 모델 | ' + ' | '.join(f"{g['public']['correct']}/{g['public']['n']}" for g in groups) + ' |')
    for name in overall['clean_repeat_runs']:
        lines.append('| ' + CLEAN_REPEAT[name] + ' | ' + ' | '.join(
            f"{g['clean_repeat_runs'][name]['correct']}/{g['clean_repeat_runs'][name]['n']}" for g in groups) + ' |')
    for arm in ARMS:
        for seed in SEEDS:
            lines.append(f'| {SHORT[arm]} · {seed} | ' + ' | '.join(
                f"{g['arms'][arm]['per_seed'][str(seed)]['correct']}/{g['arms'][arm]['per_seed'][str(seed)]['n']}" for g in groups) + ' |')
    lines += ['', '## 해석 범위와 재현', '',
              '- 원문 정답률을 문항 유형별로 재집계했다. 교란 후의 답 변경률은 별도 분석 대상이다.',
              '- 분류는 AI가 원문과 보기만 읽고 수행했다. 의학 전문가의 독립 분류는 받지 않았다.',
              f"- 독립 AI 검토에서 49문항을 점검해 3개 라벨 항목을 수정했다. 경계 표시 문항은 {manifest['review']['borderline_marked_count']}개이며 고정 기준에 따라 전부 포함했다.",
              '- 유형별 모델 결과를 계산하기 전에 라벨과 분류 기준의 해시를 고정했다. 기존 전체 결과는 이미 알려져 있었으며 탐색적 분석이다.',
              f'- 전체 정답 수는 표에 포함된 {model_count}개 모델 모두 기존 발표 집계와 일치했다.',
              '- 최초 분류 기준 문서의 모델 범위는 13개였다. 이후 누락한 원문×2 세 실행을 추가했으며 분류 기준·라벨의 고정 해시는 그대로 보존했다.',
              '- 원문×2 실행과 최신 네 조건 사이의 차이는 기존 실행의 비교다. 단일 실행과 세 실행 평균을 비교한 차이만으로 학습법의 우열을 확정하지 않는다.',
              '- 세 실행 간 변동과 문항 분류의 경계가 있으므로 작은 평균 차이만으로 우위를 확정하지 않는다.',
              '', '[분류 기준](CLASSIFICATION_KO.md) · [문항별 라벨](question_types.jsonl) · '
              '[문항별 예측](question_predictions.jsonl) · [전체 집계](RESULTS.json)', '',
              '저장된 예측을 추출하는 명령:', '', '```bash',
              'python3 scripts/export_question_type_predictions.py --experiment runs/knowledge_cue_factorial_20261023_v3 --common-audit runs/common_audit_20261023 > predictions_export.json',
              '```', '', '고정된 라벨로 재집계하는 명령:', '', '```bash',
              'python3 scripts/summarize_question_types.py \\\n  --labels docs/results/question_types_20261123/question_types.jsonl \\\n  --freeze docs/results/question_types_20261123/label_freeze.json \\\n  --protocol docs/results/question_types_20261123/CLASSIFICATION_KO.md \\\n  --predictions predictions_export.json \\\n  --reference docs/results/knowledge_cue_20261026/presentation_numbers.json \\\n  --common-reference docs/results/common_audit_20261023/RESULTS.json \\\n  --output docs/results/question_types_20261123', '```', '']
    (out / 'REPORT_KO.md').write_text('\n'.join(lines))
    print(json.dumps({'n': len(rows), 'type_counts': {k:v['n'] for k,v in output['types'].items()},
                      'verified_existing_totals': model_count}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('labels', 'freeze', 'protocol', 'predictions', 'reference', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--common-reference', type=Path)
    main(parser.parse_args())
