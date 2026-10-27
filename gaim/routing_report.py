"""의료 정확도·출처 구분·인공 두 사례 읽기 평가를 각각 집계한다."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path

from .full_data import build_messages, input_sha256, read_jsonl, write_json

ARMS = ('clean', 'reading_control', 'source_switch', 'medical_augmentation')
NAMES = {'public': '공개 Qwen 그대로', 'old_clean_2ep': '이전 원문 2 epoch',
         'clean': '원문 반복 학습', 'reading_control': '원문 + 일반 독해',
         'source_switch': '원문 + 대상·맥락 구분',
         'medical_augmentation': '원문 + 의료 용어를 포함한 비임상 문장'}
KIND_NAMES = {'clean': 'MedQA 원문', 'synthetic_fiction': '소설 속 보기 용어 인용',
              'neutral': '중립적인 소설 문장',
              'aux_reading_control': '비의료: 서로 다른 실제 인물 구분',
              'aux_source_switch': '비의료: 실제 인물과 같은 이름의 허구 인물 구분',
              'medical_two_case_routing': '인공 독해: 두 의료 사례 중 질문한 사례 선택',
              'meddistract_nonliteral': '공개 MedDistractQA: 비의학적 용어 사용',
              'meddistract_bystander': '공개 MedDistractQA: 다른 대상의 이야기'}


def metric(rows):
    count = len(rows)
    correct = sum(bool(row['correct']) for row in rows)
    return {'correct': correct, 'n': count, 'accuracy': correct / count if count else None}


def summarize(rows: list[dict]) -> dict:
    """같은 원문과 연결되는 교란에서만 정답→오답 전환율을 계산한다."""
    groups = defaultdict(list)
    for row in rows:
        groups[row['kind']].append(row)
    clean = {row['question_id']: row for row in groups.get('clean', [])}
    result = {'by_kind': {kind: metric(values) for kind, values in sorted(groups.items())}}
    for kind, values in groups.items():
        if kind == 'clean':
            continue
        matched = [row for row in values if clean.get(row['question_id'], {}).get('correct')]
        if matched:
            n = len(matched)
            wrong = sum(not row['correct'] for row in matched)
            result['by_kind'][kind].update(clean_correct_cases=n, correct_to_wrong=wrong,
                                          correct_to_wrong_rate=wrong / n)
    four = defaultdict(list)
    paired = defaultdict(list)
    for row in rows:
        target = row.get('target_option', row.get('suggested_answer'))
        if target is not None and row['kind'] == 'synthetic_fiction':
            four[row['question_id']].append(row)
        if row.get('pair_id'):
            paired[(row['kind'], row['pair_id'])].append(row)
    if four:
        for qid, values in four.items():
            targets = {row.get('target_option', row.get('suggested_answer')) for row in values}
            if len(values) != 4 or targets != set('ABCD'):
                raise ValueError(f'Incomplete four-direction evaluation: {qid}')
        result['synthetic_fiction_all_four'] = {
            'correct': sum(all(row['correct'] for row in values) for values in four.values()),
            'n': len(four)}
        entry = result['synthetic_fiction_all_four']
        entry['accuracy'] = entry['correct'] / entry['n']
        fiction = [row for values in four.values() for row in values]
        result['synthetic_fiction_by_target'] = {
            'quotes_gold': metric([row for row in fiction if row.get('supports_gold')]),
            'quotes_wrong': metric([row for row in fiction if not row.get('supports_gold')])}
    by_pair_kind = defaultdict(list)
    for (kind, pair_id), values in paired.items():
        if len(values) != 2:
            raise ValueError(f'Expected two query targets for pair: {kind}/{pair_id}')
        by_pair_kind[kind].append(all(row['correct'] for row in values))
    result['both_targets_correct'] = {kind: {'correct': sum(flags), 'n': len(flags),
                                            'accuracy': sum(flags) / len(flags)}
                                      for kind, flags in sorted(by_pair_kind.items())}
    return result


def load_model(path: Path, cases: list[dict]):
    """완료 표식과 실제 전체 결과가 일치할 때만 완료 점수를 보여 준다."""
    entry = {'status': '대기'}
    state_path = path / 'train_state.json'
    if state_path.exists():
        state = json.loads(state_path.read_text())
        entry.update(status='학습 중', completed_epochs=state.get('completed_epochs', 0),
                     rows_per_epoch=state.get('rows_per_epoch'),
                     processed_rows=state.get('processed_rows'), epoch_timings=state.get('epoch_timings', []))
        entry['training_seconds'] = sum(item['training_seconds'] for item in entry['epoch_timings'])
        entry['training_input_tokens'] = sum(item.get('training_input_tokens', 0) for item in entry['epoch_timings'])
    if (path / 'TRAIN_COMPLETE').exists() or (path / 'test_predictions.jsonl').exists():
        entry['status'] = '평가 중'
    if not (path / 'EVAL_COMPLETE').exists():
        return entry, []
    try:
        predictions = read_jsonl(path / 'test_predictions.jsonl')
        by_id = {case['case_id']: case for case in cases}
        if (len(by_id) != len(cases) or len(predictions) != len(cases) or
                len({row['case_id'] for row in predictions}) != len(cases)):
            raise ValueError('Prediction coverage differs from the full test inputs')
        for row in predictions:
            case = by_id.get(row['case_id'])
            if case is None or row['input_sha256'] != input_sha256(case):
                raise ValueError('Prediction input does not match its saved test case')
            answer = row.get('predicted', row.get('answer'))
            if answer not in ('A', 'B', 'C', 'D'):
                raise ValueError('Invalid answer letter')
            if row['gold'] != case['answer_idx'] or bool(row['correct']) != (answer == case['answer_idx']):
                raise ValueError('Prediction gold/correctness differs from source')
        entry.update(status='완료', metrics=summarize(predictions), evaluated_cases=len(predictions))
        summary = path / 'test_summary.json'
        if summary.exists():
            recorded = json.loads(summary.read_text())
            entry['evaluation_seconds_this_invocation'] = recorded.get('evaluation_seconds_this_invocation')
        return entry, predictions
    except (ValueError, KeyError, OSError) as error:
        return {**entry, 'status': '결과 검증 실패', 'error': str(error)}, []


def paired_changes(before, after, kind):
    left = {row['case_id']: row for row in before if row['kind'] == kind}
    right = {row['case_id']: row for row in after if row['kind'] == kind}
    if not left or set(left) != set(right):
        raise ValueError('Comparison requires identical full evaluation coverage')
    result = {'n': len(left), 'both_correct': 0, 'correct_to_wrong': 0,
              'wrong_to_correct': 0, 'both_wrong': 0}
    for key, row in left.items():
        if row['input_sha256'] != right[key]['input_sha256']:
            raise ValueError('Comparison inputs differ')
        old, new = bool(row['correct']), bool(right[key]['correct'])
        category = ('both_correct' if new else 'correct_to_wrong') if old else ('wrong_to_correct' if new else 'both_wrong')
        result[category] += 1
    result['net_correct_change'] = result['wrong_to_correct'] - result['correct_to_wrong']
    return result


def report(root: Path):
    root = Path(root)
    with (root / '.report.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = json.loads((root / 'experiment.json').read_text())
        cases = read_jsonl(root / 'evaluation/test_cases.jsonl')
        result = {'generated_at': datetime.now(timezone.utc).isoformat(),
                  'protocol': 'source_routing_v1', 'model': manifest['model'],
                  'revision': manifest['revision'], 'counts': manifest['counts'],
                  'models': {}, 'comparisons': {}, 'examples': []}
        predictions = {}
        for name in (*ARMS, 'public', 'old_clean_2ep'):
            folder = root / ('arms' if name in ARMS else 'references') / name
            entry, rows = load_model(folder, cases)
            job_path = root / 'jobs' / ((name if name in ARMS else 'ref_' + name) + '.json')
            if job_path.exists():
                job = json.loads(job_path.read_text())
                entry['job'] = job
                if job.get('status') in ('failed', 'interrupted') and entry['status'] != '완료':
                    entry['status'] = '실패' if job['status'] == 'failed' else '중단'
                elif job.get('status') == 'running' and entry['status'] == '대기':
                    entry['status'] = '모델 준비 중'
            result['models'][name] = entry
            if rows:
                predictions[name] = rows
        for left, right in (('reading_control', 'source_switch'), ('clean', 'source_switch'),
                            ('medical_augmentation', 'source_switch'), ('public', 'clean')):
            if left in predictions and right in predictions:
                kinds = {row['kind'] for row in predictions[left]}
                result['comparisons'][left + '→' + right] = {
                    kind: paired_changes(predictions[left], predictions[right], kind) for kind in sorted(kinds)}
        indexed = {name: {row['case_id']: row for row in rows} for name, rows in predictions.items()}
        # 실제 출력이 달라진 사례를 우선 제시하고, 아직 없으면 완료 모델의 첫 사례를 제시한다.
        candidates = sorted(cases, key=lambda case: (-int(len({values[case['case_id']]['predicted']
            for values in indexed.values()}) > 1), case['case_id'])) if indexed else []
        used_kinds = defaultdict(int)
        for case in candidates:
            if len(result['examples']) >= 8:
                break
            if used_kinds[case['kind']] >= 2:
                continue
            used_kinds[case['kind']] += 1
            result['examples'].append({'case_id': case['case_id'], 'kind': case['kind'],
                'gold': case['answer_idx'], 'input': build_messages(case, case.get('note', '')),
                'actual_predictions': {name: {'answer': values[case['case_id']]['predicted'],
                                              'correct': values[case['case_id']]['correct']}
                                       for name, values in indexed.items()}})
        write_json(root / 'RESULTS.json', result)

        def show(value):
            return f"{value['correct']:,}/{value['n']:,} ({100 * value['accuracy']:.2f}%)" if value and value['n'] else '—'
        lines = ['# 출처·맥락 구분 학습 결과', '',
                 '모든 학습 조건은 같은 공개 Qwen3-4B-Instruct-2507에서 시작해 2 epoch 학습합니다. 완료된 전체 평가만 점수로 표시합니다.', '',
                 f"원문 train {manifest['counts'].get('train', '—'):,}개, 원문 test {manifest['counts'].get('test', '—'):,}개입니다." if isinstance(manifest['counts'].get('train'), int) else '', '',
                 '| 조건 | 상태 | 원문 정답률 | 공개 비의학적 용어 교란 | 공개 다른 대상 교란 | 실제 학습 시간 |',
                 '|---|---|---|---|---|---|']
        for name, entry in result['models'].items():
            seconds = entry.get('training_seconds')
            duration = f'{seconds / 3600:.2f}시간' if seconds is not None else '—'
            metrics = entry.get('metrics', {}).get('by_kind', {})
            lines.append(f'| {NAMES[name]} | {entry["status"]} | {show(metrics.get("clean"))} | '
                         f'{show(metrics.get("meddistract_nonliteral"))} | {show(metrics.get("meddistract_bystander"))} | {duration} |')
        primary = result['comparisons'].get('reading_control→source_switch')
        if primary:
            lines += ['', '## 일반 독해를 대상·맥락 구분 훈련으로 바꾼 효과', '',
                      '| 같은 시험 입력 | 오답→정답 | 정답→오답 | 정답 수 순증가 |', '|---|---|---|---|']
            for kind, value in primary.items():
                lines.append(f'| {KIND_NAMES.get(kind, kind)} | {value["wrong_to_correct"]} | '
                             f'{value["correct_to_wrong"]} | {value["net_correct_change"]:+d}/{value["n"]} |')
        lines += ['', '## 평가 종류별 정확도', '',
                  'clean은 원문 의료 문제입니다. aux_*는 비의료 보조 문제이며 medical_two_case_routing은 두 원문 사례 중 질문한 사례를 선택하는 인공 독해 평가입니다. 각 점수를 따로 해석합니다.', '']
        for name, entry in result['models'].items():
            if 'metrics' not in entry:
                continue
            lines += [f'### {NAMES[name]}', '', '| 입력 종류 | 정답 수/전체 | 원문 정답→교란 오답 |', '|---|---|---|']
            for kind, value in entry['metrics']['by_kind'].items():
                flip = f"{value['correct_to_wrong']}/{value['clean_correct_cases']}" if 'correct_to_wrong' in value else '—'
                lines.append(f'| {KIND_NAMES.get(kind, kind)} | {show(value)} | {flip} |')
            if 'synthetic_fiction_all_four' in entry['metrics']:
                lines += ['', '네 연상 방향을 모두 맞힌 문항: ' + show(entry['metrics']['synthetic_fiction_all_four'])]
                targets = entry['metrics']['synthetic_fiction_by_target']
                lines += ['', '소설 문장에 정답 보기 내용이 등장한 경우: ' + show(targets['quotes_gold']),
                          '', '소설 문장에 오답 보기 내용이 등장한 경우: ' + show(targets['quotes_wrong'])]
            for kind, value in entry['metrics']['both_targets_correct'].items():
                lines += ['', f'{KIND_NAMES.get(kind, kind)}의 두 질문을 모두 맞힌 쌍: {show(value)}']
            lines.append('')
        lines += ['## 실제 입력과 답변', '', '아래 예시는 저장된 시험 입력과 완료 모델의 실제 출력입니다.', '']
        for example in result['examples']:
            lines += [f"### {example['case_id']}", '', f"유형: {KIND_NAMES.get(example['kind'], example['kind'])} · 정답: {example['gold']}", '',
                      '```text', example['input'][-1]['content'], '```', '', '| 모델 | 실제 답 | 정답 여부 |', '|---|---|---|']
            for name, value in example['actual_predictions'].items():
                lines.append(f'| {NAMES[name]} | {value["answer"]} | {"정답" if value["correct"] else "오답"} |')
            lines.append('')
        temporary = root / 'RESULTS_KO.md.tmp'
        temporary.write_text('\n'.join(lines) + '\n')
        temporary.replace(root / 'RESULTS_KO.md')
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    args = parser.parse_args()
    report(args.run_root)


if __name__ == '__main__':
    main()
