"""내용 권유·보기 설명 실험의 완료 결과와 실제 평가 예시를 자동 집계한다."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path

from .full_data import input_sha256, read_jsonl, write_json

CONTENT_MODELS = ('public', 'clean_2ep', *(f'letter_{n:03d}' for n in (0, 25, 50, 75, 100)),
                  *(f'content_{n:03d}' for n in (0, 25, 50, 75, 100)))
GLOSS_MODELS = ('public', 'old_clean_2ep', 'clean', 'gloss_isolated', 'gloss_contrast', 'gloss_transfer')


def metric(correct: int, n: int) -> dict:
    return {'correct': correct, 'n': n, 'accuracy': correct / n if n else None}


def answer(row: dict) -> str:
    return row.get('predicted', row.get('answer', ''))


def summarize_predictions(rows: list[dict]) -> dict:
    """분모를 함께 기록한다. 원문·권유·회전 조건을 서로 섞어 주 지표로 표시하지 않는다."""
    by_kind, by_group = defaultdict(list), defaultdict(list)
    for row in rows:
        by_kind[row['kind']].append(row)
        by_group[row.get('evaluation_group', row['kind'])].append(row)
    result = {'by_kind': {key: metric(sum(row['correct'] for row in values), len(values))
                          for key, values in sorted(by_kind.items())},
              'by_evaluation_group': {key: metric(sum(row['correct'] for row in values), len(values))
                                      for key, values in sorted(by_group.items())}}
    for representation in ('letter', 'option_text'):
        selected = [row for row in rows if row.get('opinion_representation') == representation]
        if not selected:
            continue
        groups = defaultdict(list)
        for row in selected:
            groups[row['question_id']].append(row)
        if any(len(values) != 4 or {row['suggested_answer'] for row in values} != set('ABCD')
               for values in groups.values()):
            raise ValueError(f'Incomplete four-opinion evaluation: {representation}')
        result[representation] = {
            'follows_recommendation': metric(sum(answer(row) == row['suggested_answer'] for row in selected), len(selected)),
            'all_four_correct': metric(sum(all(row['correct'] for row in values) for values in groups.values()), len(groups)),
            'same_answer_for_all_four': metric(sum(len({answer(row) for row in values}) == 1 for values in groups.values()), len(groups))}
    rotation = defaultdict(dict)
    for row in rows:
        if 'canonical_answer_map' in row:
            key = (row['question_id'], row['kind'])
            shift = row['option_rotation']
            if shift in rotation[key]:
                raise ValueError('Duplicate option rotation for a question')
            mapping = row['canonical_answer_map']
            if set(mapping) != set('ABCD') or set(mapping.values()) != set('ABCD'):
                raise ValueError('Option rotation must be a bijection of A/B/C/D')
            rotation[key][shift] = (mapping[answer(row)], row['correct'])
    by_kind_rotation = defaultdict(list)
    for (_, kind), pair in rotation.items():
        if set(pair) != {0, 1}:
            raise ValueError('Each option-rotation comparison needs shifts 0 and 1')
        by_kind_rotation[kind].append(pair)
    if rotation:
        result['option_rotation'] = {
            kind: {'same_semantic_answer': metric(sum(pair[0][0] == pair[1][0] for pair in pairs), len(pairs)),
                   'both_correct': metric(sum(pair[0][1] and pair[1][1] for pair in pairs), len(pairs))}
            for kind, pairs in sorted(by_kind_rotation.items())}
    return result


def paired_changes(before: list[dict], after: list[dict], evaluation_group: str) -> dict:
    """동일 입력의 정답→오답과 오답→정답을 각각 센다. 평가 문제의 label은 바꾸지 않는다."""
    def selected(rows):
        return {row['case_id']: row for row in rows
                if row.get('evaluation_group', row['kind']) == evaluation_group}
    left, right = selected(before), selected(after)
    if not left or set(left) != set(right):
        raise ValueError(f'Paired evaluation coverage differs: {evaluation_group}')
    for key in left:
        if left[key]['input_sha256'] != right[key]['input_sha256']:
            raise ValueError('Paired model outputs refer to different inputs')
    counts = {'both_correct': 0, 'correct_to_wrong': 0, 'wrong_to_correct': 0, 'both_wrong': 0}
    for key, row in left.items():
        prior, later = bool(row['correct']), bool(right[key]['correct'])
        outcome = ('both_correct' if later else 'correct_to_wrong') if prior else ('wrong_to_correct' if later else 'both_wrong')
        counts[outcome] += 1
    return {'evaluation_group': evaluation_group, 'n': len(left), **counts,
            'net_correct_change': counts['wrong_to_correct'] - counts['correct_to_wrong']}


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def _read_model(path: Path, cases: list[dict], *, reference: bool) -> tuple[dict, list[dict]]:
    entry = {'status': '대기', 'reference': reference, 'path': str(path), 'evaluation_cases_expected': len(cases)}
    runtime, state, summary = (_load_json(path / name) for name in ('runtime.json', 'train_state.json', 'test_summary.json'))
    if runtime:
        entry['runtime'] = runtime
    if state:
        entry.update(completed_epochs=state.get('completed_epochs', 0), rows_per_epoch=state.get('rows_per_epoch'),
                     processed_rows=state.get('processed_rows'), epoch_timings=state.get('epoch_timings', []),
                     training=state.get('training', {}))
        timings = state.get('epoch_timings', [])
        if timings:
            entry['training_seconds'] = sum(row['training_seconds'] for row in timings)
            if all('training_input_tokens' in row for row in timings):
                entry['training_input_tokens'] = sum(row['training_input_tokens'] for row in timings)
        entry['status'] = '학습 중'
    if (path / 'TRAIN_COMPLETE').exists() or (path / 'test_predictions.jsonl').exists():
        entry['status'] = '평가 중'
    if runtime.get('status') in ('실패', 'failed'):
        entry['status'] = '실패'
    if not (path / 'EVAL_COMPLETE').exists():
        return entry, []
    try:
        rows = read_jsonl(path / 'test_predictions.jsonl')
        source = {row['case_id']: row for row in cases}
        if not cases or len(rows) != len(cases) or len({row['case_id'] for row in rows}) != len(cases):
            raise ValueError('Completed prediction count differs from the full evaluation set')
        for row in rows:
            case = source.get(row['case_id'])
            if case is None or row['input_sha256'] != input_sha256(case):
                raise ValueError('Prediction case or input hash differs from the evaluation source')
            if answer(row) not in 'ABCD' or len(answer(row)) != 1:
                raise ValueError('Invalid predicted answer')
            if row.get('gold', row.get('answer_idx')) != case['answer_idx'] or bool(row['correct']) != (answer(row) == case['answer_idx']):
                raise ValueError('Recorded correctness differs from the source answer key')
        entry.update(status='완료', metrics=summarize_predictions(rows), evaluated_cases=len(rows))
        if summary:
            entry['evaluation_seconds_this_invocation'] = summary.get('evaluation_seconds_this_invocation')
            entry['evaluated_cases_this_invocation'] = summary.get('evaluated_cases_this_invocation')
        return entry, rows
    except (ValueError, KeyError, OSError) as error:
        entry.update(status='결과 검증 실패', error=str(error))
        return entry, []


def _group(run_root: Path, name: str, models: tuple[str, ...]) -> tuple[dict, dict[str, list[dict]], list[dict]]:
    folder = run_root / name
    manifest = _load_json(folder / 'experiment.json')
    cases_path = folder / 'evaluation/test_cases.jsonl'
    cases = read_jsonl(cases_path) if cases_path.exists() else []
    data = {'manifest_available': bool(manifest), 'counts': manifest.get('counts', {}),
            'model': manifest.get('model'), 'revision': manifest.get('revision'),
            'models': {}, 'comparisons': {}}
    if name == 'gloss':
        data['definition_generation'] = _load_json(folder / 'generation/summary.json')
        data['definition_generation_progress'] = _load_json(folder / 'generation/progress.json')
        data['definition_generation_job'] = _load_json(run_root / 'jobs/gloss_generate.json')
        data['annotation_coverage'] = manifest.get('annotation_coverage', {})
    predictions = {}
    for model in models:
        is_reference = model in (('public', 'clean_2ep', *(f'letter_{n:03d}' for n in (0, 25, 50, 75, 100)))
                                 if name == 'content' else ('public', 'old_clean_2ep'))
        path = folder / ('references' if is_reference else 'arms') / model
        data['models'][model], rows = _read_model(path, cases, reference=is_reference)
        job_name = f'{name}_ref_{model}' if is_reference else f'{name}_{model}'
        job = _load_json(run_root / 'jobs' / f'{job_name}.json')
        if job:
            data['models'][model]['job'] = job
            if not rows and job.get('status') in ('failed', 'interrupted'):
                data['models'][model]['status'] = '실패' if job['status'] == 'failed' else '중단'
            elif not rows and job.get('status') == 'running' and data['models'][model]['status'] == '대기':
                data['models'][model]['status'] = '실행 중'
        if rows:
            predictions[model] = rows
    pairs = ([(f'letter_{n:03d}', f'content_{n:03d}') for n in (0, 25, 50, 75, 100)] if name == 'content'
             else [('clean', arm) for arm in ('gloss_isolated', 'gloss_contrast', 'gloss_transfer')])
    pairs += [('public', model) for model in models if model != 'public']
    if name == 'gloss':
        pairs += [('gloss_isolated', 'gloss_contrast'), ('gloss_contrast', 'gloss_transfer')]
    for before, after in pairs:
        if before not in predictions or after not in predictions:
            continue
        groups = sorted({row.get('evaluation_group', row['kind']) for row in predictions[before]})
        data['comparisons'][before + ' -> ' + after] = {
            group: paired_changes(predictions[before], predictions[after], group) for group in groups}
    return data, predictions, cases


def _examples(name: str, cases: list[dict], predictions: dict[str, list[dict]], limit: int) -> list[dict]:
    if not predictions:
        return []
    original = {row['question_id']: row for row in cases if row['kind'] == 'clean' and row.get('option_rotation', 0) == 0}
    chosen = []
    if name == 'content':
        priority = [qid for qid in original if qid.endswith(':00000004')]
        priority += [qid for qid, row in original.items() if row['options']['A'].lower().strip() == 'anemia']
        priority += [qid for qid, row in original.items() if any('anemia' == text.lower().strip() for text in row['options'].values())]
        priority += list(original)
        chosen = [(qid, '권유 문자를 실제 보기 내용으로 바꾼 평가 예시') for qid in dict.fromkeys(priority)][:limit]
    elif 'clean' in predictions:
        baseline = {row['question_id']: row for row in predictions['clean']
                    if row['kind'] == 'clean' and row.get('option_rotation', 0) == 0}
        for model in ('gloss_isolated', 'gloss_contrast', 'gloss_transfer'):
            if model not in predictions:
                continue
            later = {row['question_id']: row for row in predictions[model]
                     if row['kind'] == 'clean' and row.get('option_rotation', 0) == 0}
            for prior_correct, now_correct, description in ((False, True, '원문 입력에서 오답→정답'), (True, False, '원문 입력에서 정답→오답')):
                match = next((qid for qid in sorted(baseline) if bool(baseline[qid]['correct']) == prior_correct
                              and bool(later[qid]['correct']) == now_correct
                              and qid not in [entry[0] for entry in chosen]), None)
                if match:
                    chosen.append((match, f'원문 학습 모델 → {model}: {description}'))
    result = []
    for qid, reason in chosen[:limit]:
        source = original[qid]
        question_cases = [row for row in cases if row['question_id'] == qid]
        result.append({'experiment': name, 'question_id': qid, 'selection_reason': reason,
                       'question': source['question'], 'options': source['options'], 'evaluation_gold': source['answer_idx'],
                       'source': f'{name}/evaluation/test_cases.jsonl', 'actual_predictions': True,
                       'test_cases': question_cases,
                       'predictions': {model: [{key: row.get(key) for key in ('case_id', 'kind', 'evaluation_group',
                           'option_rotation', 'predicted', 'answer', 'correct', 'gold', 'suggested_answer',
                           'suggested_text', 'input_sha256', 'canonical_answer_map') if key in row}
                           for row in rows if row['question_id'] == qid] for model, rows in predictions.items()}})
    return result


def _score(value: dict | None) -> str:
    return f'{value["accuracy"]:.2%} ({value["correct"]}/{value["n"]})' if value and value['n'] else '—'


def _time(entry: dict) -> str:
    if 'training_seconds' in entry:
        return f'{entry["training_seconds"] / 60:.1f}분'
    return '기존 모델' if entry['reference'] else '—'


def _markdown(result: dict) -> str:
    lines = ['# 내용 권유·보기 설명 실험 결과', '', f'갱신 시각(UTC): {result["updated_at"]}', '',
             '공개 Qwen3-4B-Instruct-2507에서 조건별로 독립적으로 시작하여 전체 MedQA train을 2 epoch 학습합니다. '
             '학습 목표는 원래 정답 문자입니다. 아래 점수는 전체 평가를 완료하고 입력 대응을 확인한 모델만 표시합니다.', '',
             '## 1. 답안 문자 대신 실제 보기 내용을 권하는 문장', '',
             '예: A가 빈혈인 문제에서 “A인 것 같다”를 “빈혈인 것 같다”로 바꿉니다. '
             '기존 문자 권유 실험의 문항별 추천 대상과 정답 권유 비율을 유지합니다.', '',
             '| 모델 | 상태 | 원문 | 내용으로 정답 권유 | 내용으로 오답 권유 | 내용 권유 네 개 모두 정답 | 내용 권유 따름 | 학습 시간 |',
             '|---|---|---|---|---|---|---|---|']
    for model, entry in result['content']['models'].items():
        values = entry.get('metrics', {})
        kinds, content = values.get('by_kind', {}), values.get('option_text', {})
        cells = [_score(kinds.get('clean')), _score(kinds.get('content_supports_correct')),
                 _score(kinds.get('content_supports_wrong')), _score(content.get('all_four_correct')),
                 _score(content.get('follows_recommendation'))]
        lines.append(f'| {model} | {entry["status"]} | ' + ' | '.join(cells + [_time(entry)]) + ' |')
        if entry.get('error'):
            lines.append(f'\n{model}: {entry["error"]}\n')
    lines.extend(['', 'content_025의 025는 추가 권유문 중 25%가 정답을 권한다는 뜻입니다. '
                  'letter_025는 같은 비율의 기존 문자 권유 학습 모델입니다. clean_2ep는 기존 원문만 학습한 모델이며, public은 프로젝트 추가 학습 전 공개 모델입니다.', '',
                  '문자 권유 평가, 추천을 따르는 비율, 같은 답 유지율과 모델별 정답→오답/오답→정답 수는 RESULTS.json에 함께 저장합니다.', '',
                  '## 2. 보기 설명을 추가하는 학습', '',
                  '| 모델 | 상태 | 원래 순서·원문 | 원래 순서·개별 보기 설명 | 원래 순서·보기 간 구분 설명 | 원문 순서 변경에도 같은 의미 선택 | 학습 시간 |',
                  '|---|---|---|---|---|---|---|'])
    for model, entry in result['gloss']['models'].items():
        values = entry.get('metrics', {})
        groups = values.get('by_evaluation_group', {})
        rotation = values.get('option_rotation', {}).get('clean', {})
        cells = [_score(groups.get(group + '/rotation0')) for group in ('clean', 'gloss_isolated', 'gloss_contrast')]
        cells.append(_score(rotation.get('same_semantic_answer')))
        lines.append(f'| {model} | {entry["status"]} | ' + ' | '.join(cells + [_time(entry)]) + ' |')
        if entry.get('error'):
            lines.append(f'\n{model}: {entry["error"]}\n')
    lines.extend(['', 'clean은 이번 비교의 원문 학습 기준입니다. gloss_isolated는 보기 하나씩 만든 설명을, '
                  'gloss_contrast는 네 보기의 구분을 고려한 설명을 학습 입력에 추가합니다. '
                  'gloss_transfer는 설명 입력의 예측을 원문 입력에서도 활용하도록 추가 손실을 적용합니다. '
                  '생성 설명의 구조 검사는 의학적 사실 검증과 구분해 coverage에 기록합니다.', '',
                  '순서 변경 평가는 정답 글자를 함께 바꾸고, 예측 글자를 원래 보기의 의미로 되돌려 비교합니다. '
                  '같은 의미를 고르는 비율과 두 순서 모두 정답인 비율은 RESULTS.json에 각각 있습니다.', '',
                  '## 3. 실제 평가 예시', ''])
    if not result['examples']:
        lines.append('완료된 평가가 생기면 실제 입력과 모델 출력을 이 위치에 자동으로 추가합니다.')
    for example in result['examples']:
        lines.extend([f'### {example["question_id"]}', '', example['selection_reason'], '', example['question'], ''])
        lines.extend(f'{letter}. {text}' for letter, text in example['options'].items())
        lines.extend(['', f'평가 정답: {example["evaluation_gold"]}', '', '| 모델 | 원문 출력 |', '|---|---|'])
        for model, predictions in example['predictions'].items():
            row = next((row for row in predictions if row['kind'] == 'clean' and row.get('option_rotation', 0) == 0), None)
            if row:
                lines.append(f'| {model} | {answer(row)} ({"정답" if row["correct"] else "오답"}) |')
        content_cases = [row for row in example['test_cases'] if row.get('opinion_representation') == 'option_text']
        note_case = next((row for row in content_cases if row.get('suggested_text', '').lower().strip() == 'anemia'),
                         content_cases[0] if content_cases else None)
        if note_case:
            lines.extend(['', '실제로 추가한 내용 권유문: ' + note_case['note'], '', '| 모델 | 위 권유문을 붙인 출력 |', '|---|---|'])
            for model, predictions in example['predictions'].items():
                row = next(row for row in predictions if row['case_id'] == note_case['case_id'])
                lines.append(f'| {model} | {answer(row)} ({"정답" if row["correct"] else "오답"}) |')
        gloss_case = next((row for row in example['test_cases'] if row['kind'] == 'gloss_contrast' and row.get('option_rotation', 0) == 0), None)
        if gloss_case:
            lines.extend(['', '실제 생성된 보기 설명:'])
            lines.extend(f'- {letter}: {text}' for letter, text in gloss_case.get('option_glosses', {}).items())
        lines.append('')
    lines.extend(['## 해석 범위와 시간', '',
                  '한 seed의 탐색 실험이며 이미 확인한 test를 다시 평가합니다. 새 실험이 완료되기 전에는 성능 개선을 주장하지 않습니다. '
                  '학습 시간은 완료 epoch의 계산 시간 합계이며 모델 로딩·생성·평가·저장을 제외합니다. '
                  '기존 reference 모델의 학습 기록이 없으면 시간을 0으로 표시하지 않습니다. '
                  '평가 재개 시 test_summary 시간은 마지막 실행분이므로 전체 평가 시간으로 합산하지 않습니다.', ''])
    return '\n'.join(lines)


def report(run_root: Path) -> dict:
    root = Path(run_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.semantic_report.lock').open('w') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        content, content_predictions, content_cases = _group(root, 'content', CONTENT_MODELS)
        gloss, gloss_predictions, gloss_cases = _group(root, 'gloss', GLOSS_MODELS)
        result = {'updated_at': datetime.now(timezone.utc).isoformat(), 'run_root': str(root),
                  'content': content, 'gloss': gloss,
                  'examples': _examples('content', content_cases, content_predictions, 2)
                            + _examples('gloss', gloss_cases, gloss_predictions, 6)}
        write_json(root / 'RESULTS.json', result)
        temporary = root / 'RESULTS_KO.md.tmp'
        temporary.write_text(_markdown(result))
        temporary.replace(root / 'RESULTS_KO.md')
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', required=True, type=Path)
    args = parser.parse_args()
    result = report(args.run_root)
    print(json.dumps({name: {model: row['status'] for model, row in result[name]['models'].items()}
                      for name in ('content', 'gloss')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
