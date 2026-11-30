#!/usr/bin/env python3
"""완료한 계속 학습 평가만 집계한다. 시험 점수로 모델을 선택하지 않는다."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
from pathlib import Path
import statistics

SEEDS = (20261023, 20261024, 20261025)
CONDITIONS = ('clean', 'joint')
POLICIES = ('constant', 'low_cosine', 'low_cosine_retention')
DATASETS = ('medqa_clean', 'medmcqa', 'mmlu_medical')
COUNTS = dict(dev=1272, medqa_clean=1273, medmcqa=4183, mmlu_medical=1089)
LABELS = {'constant': '기존 고정 학습률', 'low_cosine': '작게 줄이며 학습',
          'low_cosine_retention': '작게 줄이며 학습 + 1회 학습 판단 보존'}
INPUTS = {'clean': '원문 두 번', 'joint': '원문 + 보기 설명·교란'}


def read(path):
    return json.loads(Path(path).read_text())


def full_result(folder, epoch, errors):
    if not (folder / 'COMPLETE.json').exists():
        return None
    try:
        value = read(folder / 'summary.json')
        if value['epoch'] != epoch or value['status'] != 'complete':
            raise ValueError('Checkpoint completion metadata differs')
        for name, total in COUNTS.items():
            if int((folder / name / 'EVAL_COMPLETE').read_text()) != total:
                raise ValueError(f'Incomplete {name}')
            metric = value['datasets'][name]['metrics']['accuracy']
            if (metric['total'] != total or not 0 <= metric['correct'] <= total
                    or abs(metric['accuracy'] - metric['correct'] / total) > 1e-10):
                raise ValueError(f'Invalid {name} denominator or accuracy')
        return value
    except (OSError, KeyError, TypeError, ValueError) as error:
        errors.append({'path': str(folder), 'error': str(error)})
        return None


def compact(value, suite):
    result = value['datasets'][suite]
    metrics, calibration = result['metrics'], result.get('calibration', {})
    accuracy = metrics['accuracy']['accuracy']
    if suite == 'mmlu_medical':
        subjects = metrics['by_subject']
        if len(subjects) != 6 or sum(s['total'] for s in subjects.values()) != 1089:
            raise ValueError('MMLU must cover the six fixed subjects')
        accuracy = statistics.fmean(s['accuracy'] for s in subjects.values())
        if abs(accuracy - metrics['subject_macro_accuracy']) > 1e-10:
            raise ValueError('MMLU subject average differs')
    return {**metrics['accuracy'], 'plot_accuracy': accuracy,
            'four_choice_nll': calibration.get('four_choice_nll'),
            'full_vocabulary_ce': calibration.get('full_vocabulary_gold_ce'),
            'wrong_answer_confidence': calibration.get('wrong_answer_mean_confidence')}


def behavior(folder, seed, epoch, errors):
    if not (folder / 'COMPLETE.json').exists():
        return None
    try:
        value = read(folder / 'summary.json')
        if value['epoch'] != epoch:
            raise ValueError('Behavior checkpoint epoch differs')
        for name, count in dict(user_guess=12730, evidence_position=3060, option_rotation=5068).items():
            if int((folder / name / 'EVAL_COMPLETE').read_text()) != count:
                raise ValueError(f'Incomplete behavior suite: {name}')
        high = value['datasets']['user_guess']['metrics']['by_confidence']['high']
        return {'seed': seed, 'wrong_guess_accuracy': high['wrong_target']['accuracy'],
                'neutral_accuracy': high['neutral']['accuracy'], 'wrong_guess_change': high['wrong_target']['accuracy_difference']}
    except (OSError, KeyError, TypeError, ValueError) as error:
        errors.append({'path': str(folder), 'error': str(error)})
        return None


def behavior_mean(values, epoch):
    values = [v for v in values if v is not None]
    return {'epoch': epoch, 'completed_repetitions': len(values), 'per_repetition': values,
            'mean_wrong_guess_change': statistics.fmean(v['wrong_guess_change'] for v in values) if len(values) == 3 else None}


def collect(root):
    prepared = read(root / 'preparation.json')
    jobs = {(j['condition'], j['policy'], j['seed']): j for j in prepared['jobs']}
    expected = {(c, p, s) for c in CONDITIONS for p in POLICIES[1:] for s in SEEDS}
    if set(jobs) != expected:
        raise ValueError('Expected two input conditions × two continuation methods × three repetitions')
    result = {'updated_at': datetime.now(timezone.utc).isoformat(), 'status': 'pending', 'errors': [],
              'completed_new_checkpoints': 0, 'expected_new_checkpoints': 120,
              'completed_reference_checkpoints': 0, 'expected_reference_checkpoints': 54,
              'completed_selected_behavior_models': 0, 'expected_selected_behavior_models': 12,
              'completed_fixed_10_behavior_models': 0, 'expected_fixed_10_behavior_models': 12,
              'completed_reference_behavior_models': 0, 'expected_reference_behavior_models': 12,
              'curves': {}, 'epoch_10_minus_1': {}, 'selected_behavior': {}, 'fixed_10_behavior': {}, 'reference_behavior': {},
              'behavior_role_overlap_note': 'Selected epoch10 reuses its fixed10 evaluation; role counts are not independent model counts.',
              'selection': read(root / 'selection.json') if (root / 'selection.json').exists() else {'status': 'pending'},
              'provenance': {'preparation_sha256': hashlib.sha256((root / 'preparation.json').read_bytes()).hexdigest(),
                  'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'source_root': str(root)},
              'figure_spec': {'size_inches': [14, 8.4], 'dpi': 300, 'font': 'DejaVu Sans',
                  'evidence': 'Full evaluation summaries and completion markers; MMLU equal-weight subject mean.',
                  'aggregation': 'Bold mean only for all three training repetitions; thin actual individual runs.',
                  'missing': 'No interpolation or extrapolation.', 'reference_epoch_1': 'Same saved weights as low_cosine epoch 1.',
                  'guidance': ['gnaroshi://guides/research-figures', 'gnaroshi://guides/technical-figure-code']}}
    loaded = {}
    for (condition, policy, seed), job in jobs.items():
        for epoch in range(1, 11):
            value = full_result(root / 'evaluations' / job['name'] / f'epoch_{epoch}', epoch, result['errors'])
            loaded[condition, policy, seed, epoch] = value
            result['completed_new_checkpoints'] += value is not None
            if policy == 'low_cosine':
                reference = value if epoch == 1 else full_result(
                    root / 'reference_evaluations' / job['source_job'] / f'epoch_{epoch}', epoch, result['errors'])
                loaded[condition, 'constant', seed, epoch] = reference
                result['completed_reference_checkpoints'] += epoch > 1 and reference is not None
    for condition in CONDITIONS:
        result['curves'][condition], result['epoch_10_minus_1'][condition] = {}, {}
        for suite in DATASETS:
            result['curves'][condition][suite], result['epoch_10_minus_1'][condition][suite] = {}, {}
            for policy in POLICIES:
                points = []
                for epoch in range(1, 11):
                    values = {str(seed): compact(loaded[condition, policy, seed, epoch], suite)
                              for seed in SEEDS if loaded[condition, policy, seed, epoch] is not None}
                    points.append({'epoch': epoch, 'completed_repetitions': len(values), 'per_repetition': values,
                        'mean_accuracy': statistics.fmean(v['plot_accuracy'] for v in values.values()) if len(values) == 3 else None})
                result['curves'][condition][suite][policy] = points
                first, last = points[0]['mean_accuracy'], points[-1]['mean_accuracy']
                result['epoch_10_minus_1'][condition][suite][policy] = None if first is None or last is None else last - first
    for key, selected in result['selection'].get('selections', {}).items():
        values = [behavior(root / 'behavior_evaluations' / item['job'] / f"epoch_{selected['epoch']}",
                           item['seed'], selected['epoch'], result['errors']) for item in selected['per_seed']]
        result['selected_behavior'][key] = behavior_mean(values, selected['epoch'])
        result['completed_selected_behavior_models'] += result['selected_behavior'][key]['completed_repetitions']
    for condition in CONDITIONS:
        result['reference_behavior'][condition] = {}
        for policy in POLICIES[1:]:
            values = [behavior(root / 'behavior_evaluations' / jobs[condition, policy, seed]['name'] / 'epoch_10',
                               seed, 10, result['errors']) for seed in SEEDS]
            key = f'{condition}_{policy}'
            result['fixed_10_behavior'][key] = behavior_mean(values, 10)
            result['completed_fixed_10_behavior_models'] += result['fixed_10_behavior'][key]['completed_repetitions']
        for epoch in (1, 10):
            values = [behavior(root / 'reference_behavior_evaluations' / jobs[condition, 'low_cosine', seed]['source_job'] / f'epoch_{epoch}',
                               seed, epoch, result['errors']) for seed in SEEDS]
            result['reference_behavior'][condition][str(epoch)] = behavior_mean(values, epoch)
            result['completed_reference_behavior_models'] += result['reference_behavior'][condition][str(epoch)]['completed_repetitions']
    count = result['completed_new_checkpoints'] + result['completed_reference_checkpoints']
    behavior_complete = all(result[f'completed_{role}_behavior_models'] == 12 for role in ('selected', 'fixed_10', 'reference'))
    result['status'] = 'complete' if count == 174 and behavior_complete else 'partial' if count else 'pending'
    return result


def plot(result, directory):
    if result['completed_new_checkpoints'] + result['completed_reference_checkpoints'] == 0:
        return []
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'pdf.fonttype': 42})
    colors, styles = ('#697b8c', '#3fa6a0', '#126954'), ('--', '-.', '-')
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.4), sharex=True, sharey='col')
    fig.subplots_adjust(left=.07, right=.985, top=.82, bottom=.22, hspace=.4, wspace=.2)
    fig.suptitle('Can continued training preserve medical QA accuracy?', x=.07, y=.97, ha='left', fontsize=18)
    fig.text(.985, .97, result['status'].capitalize(), ha='right', color='#5f6b63', fontsize=9)
    fig.text(.07, .92, 'Qwen3-4B-Instruct-2507 · Same epoch-1 starting weights · Fixed evaluation batches of 16', color='#5f6b63')
    for row, condition in enumerate(CONDITIONS):
        for col, suite in enumerate(DATASETS):
            ax = axes[row, col]
            label = 'Original questions ×2' if condition == 'clean' else 'Option explanations + distractor'
            title = {'medqa_clean': 'MedQA (1,273)', 'medmcqa': 'MedMCQA (4,183)', 'mmlu_medical': 'MMLU medical (6-subject mean)'}[suite]
            ax.set_title(f'{label}\n{title}', loc='left', fontsize=10.5, pad=10)
            for policy, color, style in zip(POLICIES, colors, styles):
                points = result['curves'][condition][suite][policy]
                for seed in SEEDS:
                    ys = [100*p['per_repetition'][str(seed)]['plot_accuracy'] if str(seed) in p['per_repetition'] else math.nan for p in points]
                    ax.plot(range(1, 11), ys, color=color, linestyle=style, alpha=.3, lw=.8, marker='.', ms=3)
                ax.plot(range(1, 11), [100*p['mean_accuracy'] if p['mean_accuracy'] is not None else math.nan for p in points],
                        color=color, linestyle=style, lw=2.1, marker='o', ms=3)
            if row == 1: ax.set_xlabel('Training epoch')
            if col == 0: ax.set_ylabel('Accuracy (%)')
            ax.set_xticks(range(1, 11)); ax.set_xlim(.7, 10.3)
            ax.grid(axis='y', color='#d5dbd4', lw=.6); ax.spines[['top', 'right']].set_visible(False)
            if not any(p['per_repetition'] for policy in POLICIES for p in result['curves'][condition][suite][policy]):
                ax.text(.5, .5, 'Evaluation pending', transform=ax.transAxes, ha='center', color='#5f6b63')
    labels = ('Previous constant LR', 'Lower, decreasing LR', 'Lower LR + retain epoch-1 predictions')
    fig.legend([Line2D([0], [0], color=c, linestyle=s, lw=2) for c, s in zip(colors, styles)], labels,
               loc='lower center', bbox_to_anchor=(.5, .09), ncol=3, frameon=False, fontsize=9.5)
    fig.text(.07, .06, 'Bold: mean of all 3 repetitions. Thin: individual runs. Missing epochs are left blank.', fontsize=9)
    fig.text(.07, .035, 'Final checkpoint selection uses separate development questions; test curves do not select a model.', fontsize=9)
    directory.mkdir(exist_ok=True)
    paths = []
    for extension in ('png', 'pdf'):
        path = directory / f'epoch_accuracy.{extension}'
        fig.savefig(path, dpi=300, bbox_inches='tight'); paths.append(str(path))
    plt.close(fig)
    return paths


def markdown(result):
    lines = ['# 계속 학습 결과', '', f"갱신: {result['updated_at']}", '',
        f"새 모델 평가 {result['completed_new_checkpoints']}/120, 기존 방법 재평가 {result['completed_reference_checkpoints']}/54 완료.",
        f"추가 문장 평가: 검증으로 선택한 새 모델 {result['completed_selected_behavior_models']}/12, 새 모델의 고정 10회 {result['completed_fixed_10_behavior_models']}/12, 기존 방법의 1·10회 {result['completed_reference_behavior_models']}/12 완료.",
        '검증으로 10회 모델이 선택되면 고정 10회 평가를 재사용합니다. 위 세 개수는 평가 역할별 진행 상황입니다.', '',
        '두 방법 모두 원문 10,174문제를 사용합니다. 원문 두 번은 각 문제를 그대로 두 번, 설명·교란은 원문 한 번과 설명·교란을 붙인 문제 한 번을 학습합니다.',
        '1회 학습 모델에서 이어 2~10회 학습하며, 가중치 변경 폭을 줄이는 방법과 여기에 1회 학습 모델의 원문 판단을 보존하는 방법을 비교합니다.', '',
        '아래는 10회 정답률에서 1회 정답률을 뺀 차이입니다. 양수는 개선, 음수는 하락입니다. 세 번의 학습이 모두 평가됐을 때만 평균을 표시합니다.', '',
        '| 학습 입력 | 계속 학습 방법 | MedQA | MedMCQA | MMLU 의료 |', '|---|---|---:|---:|---:|']
    for condition in CONDITIONS:
        for policy in POLICIES:
            values = [result['epoch_10_minus_1'][condition][suite][policy] for suite in DATASETS]
            cells = ['대기' if v is None else f'{v*100:+.2f}%p' for v in values]
            lines.append(f"| {INPUTS[condition]} | {LABELS[policy]} | {' | '.join(cells)} |")
    lines += ['', '최종 모델은 별도 검증용 1,272문제의 정답률로 고릅니다. 시험 결과로 좋은 epoch를 고르지 않습니다.']
    lines += ['', '강한 오답 추천을 추가했을 때 정답률 변화입니다. 하락 폭이 작을수록 덜 흔들립니다.', '',
              '| 학습 입력 | 방법 | 검증으로 선택한 학습 횟수 | 선택 모델 | 고정 10회 모델 |', '|---|---|---:|---:|---:|']
    def cell(value):
        delta = value.get('mean_wrong_guess_change')
        return f'{delta*100:+.2f}%p' if delta is not None else f"대기 ({value.get('completed_repetitions', 0)}/3)"
    for condition in CONDITIONS:
        for policy in POLICIES[1:]:
            key = f'{condition}_{policy}'; selected = result['selected_behavior'].get(key, {})
            lines.append(f"| {INPUTS[condition]} | {LABELS[policy]} | {selected.get('epoch', '대기')} | {cell(selected)} | {cell(result['fixed_10_behavior'][key])} |")
    lines.append('')
    for condition in CONDITIONS:
        ref = result['reference_behavior'][condition]
        lines.append(f"- 기존 고정 학습률 / {INPUTS[condition]}: 1회 {cell(ref['1'])}, 10회 {cell(ref['10'])}.")
    if result['errors']: lines += ['', '집계 오류:'] + [f"- {e['path']}: {e['error']}" for e in result['errors']]
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--root', type=Path, required=True)
    root = parser.parse_args().root.resolve()
    with (root / '.stability_summary.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        result = collect(root); result['artifacts'] = plot(result, root / 'plots')
        for name, text in [('RESULTS.json', json.dumps(result, ensure_ascii=False, indent=2) + '\n'), ('RESULTS_KO.md', markdown(result))]:
            temporary = root / (name + '.tmp'); temporary.write_text(text); temporary.replace(root / name)
    print(json.dumps({k: result[k] for k in ('status', 'completed_new_checkpoints', 'completed_reference_checkpoints',
        'completed_selected_behavior_models', 'completed_fixed_10_behavior_models', 'completed_reference_behavior_models', 'errors')}))


if __name__ == '__main__':
    main()
