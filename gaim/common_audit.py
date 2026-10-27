"""완료한 서로 다른 학습 모델을 동일한 의료 입력에서 비교한다."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path

from .full_data import read_jsonl, write_json
from .routing_report import load_model, paired_changes


def within_model_changes(rows):
    """원문 정답 여부와 교란 정답 여부를 공통 전체 분모에서 함께 센다."""
    clean = {r['question_id']: r for r in rows if r['kind'] == 'clean'}
    groups = defaultdict(list)
    for row in rows:
        if row['kind'] != 'clean' and row['question_id'] in clean:
            groups[row['kind']].append(row)
    result = {}
    for kind, values in groups.items():
        counts = dict(n=len(values), both_correct=0, correct_to_wrong=0,
                      wrong_to_correct=0, both_wrong_same_answer=0, both_wrong_changed_answer=0)
        shifts = []
        token_changes = []
        for row in values:
            base = clean[row['question_id']]
            old, new = bool(base['correct']), bool(row['correct'])
            if old:
                key = 'both_correct' if new else 'correct_to_wrong'
            elif new:
                key = 'wrong_to_correct'
            else:
                key = ('both_wrong_same_answer' if base['predicted'] == row['predicted']
                       else 'both_wrong_changed_answer')
            counts[key] += 1
            if 'input_tokens' in row and 'input_tokens' in base:
                token_changes.append(row['input_tokens'] - base['input_tokens'])
            # 목표 보기를 알고 있는 합성 인용만 사용한다. 외부 교란의 목표는 추정하지 않는다.
            target = row.get('target_option', row.get('suggested_answer'))
            if kind == 'synthetic_fiction' and target in ('A', 'B', 'C', 'D'):
                shifts.append((row['probabilities'][target] - base['probabilities'][target],
                               target == row['gold']))
        counts['additional_tokens_mean'] = sum(token_changes) / len(token_changes) if token_changes else None
        for label, selected in [('all', shifts), ('quotes_gold', [x for x in shifts if x[1]]),
                                ('quotes_wrong', [x for x in shifts if not x[1]])]:
            if selected:
                counts['target_probability_shift_' + label] = {
                    'n': len(selected), 'mean': sum(x[0] for x in selected) / len(selected)}
        result[kind] = counts
    return result


def clustered_difference(left, right, kind, samples=2000):
    """교란 네 개를 독립 표본으로 부풀리지 않고 원문 ID를 함께 재표집한다."""
    import numpy as np
    before = {r['case_id']: r for r in left if r['kind'] == kind}
    groups = defaultdict(list)
    for row in right:
        if row['kind'] == kind:
            old = before[row['case_id']]
            groups[row['question_id']].append(int(row['correct']) - int(old['correct']))
    sums = np.array([sum(v) for v in groups.values()], dtype=float)
    sizes = np.array([len(v) for v in groups.values()], dtype=float)
    rng = np.random.default_rng(20261023)
    estimates = []
    for _ in range(samples):
        picked = rng.integers(0, len(sums), len(sums))
        estimates.append(sums[picked].sum() / sizes[picked].sum())
    low, high = np.quantile(estimates, [.025, .975]).tolist()
    return {'difference': float(sums.sum() / sizes.sum()), 'ci95': [low, high],
            'resampling_unit': 'question_id', 'groups': len(groups), 'samples': samples,
            'scope': 'paired test-item uncertainty; no estimate of training-seed variability'}


def report(root: Path):
    root = root.resolve()
    with (root / '.report.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        audit = json.loads((root / 'audit.json').read_text())
        cases = read_jsonl(root / 'evaluation/test_cases.jsonl')
        result = {'generated_at': datetime.now(timezone.utc).isoformat(),
                  'purpose': 'Exploratory common evaluation of existing checkpoints; no new training',
                  'case_sha256': audit['case_sha256'], 'models': {}, 'comparisons': {}}
        predictions = {}
        for name, config in audit['models'].items():
            entry, rows = load_model(Path(config['evaluation_output']), cases)
            entry['provenance'] = config
            if rows:
                entry['clean_to_perturbed'] = within_model_changes(rows)
                predictions[name] = rows
            result['models'][name] = entry
        for left, right in [('gloss_clean', 'gloss_isolated'), ('gloss_clean', 'gloss_contrast'),
                            ('gloss_clean', 'gloss_transfer'), ('gloss_contrast', 'gloss_transfer'),
                            ('routing_clean', 'routing_medical_augmentation'),
                            ('routing_reading_control', 'routing_source_switch')]:
            if left in predictions and right in predictions:
                result['comparisons'][left + ' -> ' + right] = {}
                for kind in ['clean', 'meddistract_nonliteral', 'meddistract_bystander', 'synthetic_fiction', 'neutral']:
                    change = paired_changes(predictions[left], predictions[right], kind)
                    change['paired_bootstrap'] = clustered_difference(predictions[left], predictions[right], kind)
                    result['comparisons'][left + ' -> ' + right][kind] = change
        write_json(root / 'RESULTS.json', result)
        def show(entry, kind):
            value = entry.get('metrics', {}).get('by_kind', {}).get(kind)
            return f"{value['correct']:,}/{value['n']:,} ({value['accuracy'] * 100:.2f}%)" if value else '—'
        lines = ['# 기존 학습 모델의 공통 평가', '',
                 '모든 모델에 같은 11,464개 입력을 사용합니다. 가중치는 갱신하지 않습니다. 기존에 관찰한 MedQA test와 파생 교란의 탐색 비교입니다.', '',
                 '| 모델과 추가 학습 자료 | 상태 | 원문 | 비의학적 용어 사용 | 다른 대상 이야기 | 네 인용 모두 정답 |',
                 '|---|---|---|---|---|---|']
        for name, entry in result['models'].items():
            four = entry.get('metrics', {}).get('synthetic_fiction_all_four')
            value = f"{four['correct']:,}/{four['n']:,} ({four['accuracy'] * 100:.2f}%)" if four else '—'
            lines.append(f"| {audit['models'][name]['description_ko']} | {entry['status']} | {show(entry, 'clean')} | {show(entry, 'meddistract_nonliteral')} | {show(entry, 'meddistract_bystander')} | {value} |")
        lines += ['', '## 원문에서 교란으로 바뀔 때', '',
                  '각 행의 분모는 해당 종류의 전체 입력입니다. 원문부터 틀렸던 답을 그대로 유지한 수도 따로 표시합니다.', '',
                  '| 모델 | 교란 | 전체 | 둘 다 정답 | 정답→오답 | 오답→정답 | 같은 오답 유지 | 다른 오답 |',
                  '|---|---|---|---|---|---|---|---|']
        for name, entry in result['models'].items():
            for kind, c in entry.get('clean_to_perturbed', {}).items():
                lines.append(f"| {name} | {kind} | {c['n']} | {c['both_correct']} | {c['correct_to_wrong']} | {c['wrong_to_correct']} | {c['both_wrong_same_answer']} | {c['both_wrong_changed_answer']} |")
        lines += ['', '## 같은 입력에서 모델을 바꾼 차이', '',
                  '| 비교 | 입력 | 오답→정답 | 정답→오답 | 정답 순증가 | 정확도 차이와 95% 구간 |',
                  '|---|---|---|---|---|---|']
        for pair, kinds in result['comparisons'].items():
            for kind, c in kinds.items():
                b = c['paired_bootstrap']
                lines.append(f"| {pair} | {kind} | {c['wrong_to_correct']} | {c['correct_to_wrong']} | {c['net_correct_change']:+d}/{c['n']} | {100*b['difference']:+.2f}pp [{100*b['ci95'][0]:+.2f}, {100*b['ci95'][1]:+.2f}] |")
        lines += ['', '## 해석 범위', '',
                  '- 출발 모델은 공개 Qwen/Qwen3-4B-Instruct-2507입니다. 각 추가 학습 checkpoint와 파일 hash는 audit.json에 기록합니다.',
                  '- 중립문장은 동일한 삽입 위치와 소설 문장 틀을 사용합니다. 보기 용어와 길이가 정확히 같지는 않습니다. 실제 추가 token 수와 인용 대상 확률 변화는 RESULTS.json에 기록합니다.',
                  '- A–D 확률은 네 답 토큰 점수를 정규화한 값입니다. 외부 교란이 겨냥한 보기는 사후 추정하지 않습니다.',
                  '- 원문 ID 단위 bootstrap 구간은 시험 문항 변동을 나타냅니다. 학습 seed 변동은 측정하지 않습니다.',
                  '- 공개 benchmark의 정답과 대조합니다. 모든 교란에 대한 별도 임상 전문가 검수는 수행하지 않았습니다.',
                  '- 원래 두 의료 사례를 한 입력에 배치한 보조 평가와 비의료 독해는 별도 점수로 보존합니다. 모든 종류의 상세 점수는 RESULTS.json에 있습니다.', '']
        temporary = root / 'RESULTS_KO.md.tmp'
        temporary.write_text('\n'.join(lines))
        temporary.replace(root / 'RESULTS_KO.md')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    args = parser.parse_args()
    report(args.run_root)


if __name__ == '__main__':
    main()
