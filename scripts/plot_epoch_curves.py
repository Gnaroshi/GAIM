#!/usr/bin/env python3
"""저장된 전체 시험 평가를 모아 epoch 1–10 정답률 곡선을 그린다.

Test 점수로 checkpoint를 선택하지 않는다. 세 seed가 모두 완료된 epoch에서만
굵은 평균선을 그리며, 누락된 epoch를 보간하거나 다른 학습 조건으로 채우지 않는다.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics

SEEDS = (20261023, 20261024, 20261025)
LEARNING_RATES = (1e-4, 3e-5)
CONDITIONS = ('clean', 'joint')
DATASETS = ('medqa_clean', 'medmcqa', 'mmlu_medical')
COUNTS = {'medqa_clean': 1273, 'medmcqa': 4183, 'mmlu_medical': 1089}
SUBJECTS = {'anatomy': 135, 'clinical_knowledge': 265, 'college_biology': 144,
            'college_medicine': 173, 'medical_genetics': 100, 'professional_medicine': 272}
LABELS = {'clean': 'Original questions ×2', 'joint': 'Option explanations + distractor'}
DATASET_LABELS = {'medqa_clean': 'MedQA test · 1,273 questions',
                  'medmcqa': 'MedMCQA validation · 4,183 questions',
                  'mmlu_medical': 'MMLU medical · 1,089 questions / 6 subjects'}


def read(path: Path):
    return json.loads(path.read_text())


def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_metric(metric: dict, expected: int):
    correct, total, accuracy = metric['correct'], metric['total'], metric['accuracy']
    if type(correct) is not int or type(total) is not int or total != expected or not 0 <= correct <= total:
        raise ValueError(f'Invalid count: {correct}/{total}, expected denominator {expected}')
    if not isinstance(accuracy, (int, float)) or not math.isfinite(accuracy):
        raise ValueError('Accuracy is not finite')
    if abs(accuracy - correct / total) > 1e-10:
        raise ValueError('Reported accuracy differs from correct/total')
    return {'correct': correct, 'total': total, 'accuracy': float(accuracy)}


def completed_result(folder: Path, dataset: str, *, epoch: int, job: str):
    path, marker = folder / 'summary.json', folder / 'EVAL_COMPLETE'
    if not path.exists() or not marker.exists():
        return None
    if int(marker.read_text().strip()) != COUNTS[dataset]:
        raise ValueError('Completion marker does not cover the entire evaluation dataset')
    saved = read(path)
    if saved.get('epoch', epoch) != epoch or saved.get('job', job) != job:
        raise ValueError('Checkpoint metadata differs from output path')
    metrics = saved['metrics']
    raw = checked_metric(metrics['accuracy'], COUNTS[dataset])
    score = raw['accuracy']
    by_subject = None
    if dataset == 'mmlu_medical':
        by_subject = metrics['by_subject']
        if set(by_subject) != set(SUBJECTS):
            raise ValueError('MMLU must contain exactly the six prespecified subjects')
        by_subject = {name: checked_metric(by_subject[name], count) for name, count in SUBJECTS.items()}
        if sum(value['correct'] for value in by_subject.values()) != raw['correct']:
            raise ValueError('MMLU subject correct counts differ from pooled correct count')
        score = statistics.fmean(value['accuracy'] for value in by_subject.values())
        if not math.isfinite(metrics['subject_macro_accuracy']) or abs(score - metrics['subject_macro_accuracy']) > 1e-10:
            raise ValueError('MMLU macro score differs from six-subject equal-weight mean')
    return {**raw, 'plot_accuracy': score, 'by_subject': by_subject,
            'summary_path': str(path), 'summary_sha256': sha(path)}


def collect(root: Path):
    root = root.resolve()
    jobs = [job for job in read(root / 'preparation.json')['jobs'] if job.get('primary')]
    lookup = {}
    for job in jobs:
        key = (float(job['lr']), job['condition'], int(job['seed']))
        if key in lookup:
            raise ValueError(f'Duplicate primary run: {key}')
        lookup[key] = job
    expected = {(lr, condition, seed) for lr in LEARNING_RATES for condition in CONDITIONS for seed in SEEDS}
    if set(lookup) != expected:
        raise ValueError('Expected 12 primary runs: two methods × two learning rates × three seeds')
    result = {'updated_at': datetime.now(timezone.utc).isoformat(), 'source_root': str(root),
              'seeds': list(SEEDS), 'epochs': list(range(1, 11)), 'datasets': list(DATASETS),
              'learning_rates': list(LEARNING_RATES), 'conditions': LABELS,
              'dataset_counts': COUNTS, 'completed_evaluations': 0,
              'expected_evaluations': 12 * 10 * 3, 'curves': {}, 'errors': [],
              'aggregation': 'Arithmetic mean over three training seeds, only when all three full '
                    'evaluations are complete at the same epoch. MMLU: equal-weight mean of six '
                    'subject accuracies within each seed before averaging seeds.',
              'missing_data': 'No interpolation or filling; faint seed lines show available evaluations.',
              'interpretation': 'Diagnostic test trajectories, not checkpoint selection. '
                    'No confidence intervals; thin lines show the three actual training seeds.',
              'figure_spec': {'role': 'experiment/result',
                    'claim': 'Observed full-dataset accuracy as training progresses, compared within each learning rate.',
                    'layout': 'Two learning-rate rows by three evaluation-dataset columns; common y scale per column.',
                    'size_inches': [14.2, 8.4], 'png_dpi': 300,
                    'font': 'DejaVu Sans', 'plot_language': 'English', 'caption_language': 'Korean',
                    'guidance': ['gnaroshi://guides/research-figures', 'gnaroshi://guides/technical-figure-code'],
                    'evidence_map': {
                        'epoch': 'Completed checkpoint epoch in the output path and optional summary metadata.',
                        'method_lr_seed': 'Primary job fields in preparation.json; exact 2×2×3 run roster required.',
                        'MedQA_MedMCQA_y': 'Full-dataset correct/total, validated against the declared denominator.',
                        'MMLU_y': 'Arithmetic mean of six subject accuracies, with all subject denominators checked.',
                        'bold_curve': 'Arithmetic mean of the same epoch across all three fixed training seeds.',
                        'thin_curves': 'Individual observed training seeds; not synthetic uncertainty bands.',
                        'gaps': 'Missing or invalid completed evaluations; never interpolated.'}},
              'provenance': {'preparation_sha256': sha(root / 'preparation.json'),
                    'plot_script_sha256': sha(Path(__file__)), 'model': 'Qwen/Qwen3-4B-Instruct-2507',
                    'training_questions': 10174, 'input_rows_per_epoch': 20348}}
    for lr in LEARNING_RATES:
        lr_key = f'{lr:.0e}'
        result['curves'][lr_key] = {}
        for dataset in DATASETS:
            result['curves'][lr_key][dataset] = {}
            for condition in CONDITIONS:
                points = []
                for epoch in range(1, 11):
                    values = {}
                    for seed in SEEDS:
                        job = lookup[(lr, condition, seed)]['name']
                        folder = root / 'epoch_curves/evaluations' / job / f'epoch_{epoch}' / dataset
                        try:
                            value = completed_result(folder, dataset, epoch=epoch, job=job)
                        except (ValueError, KeyError, TypeError, OSError) as error:
                            result['errors'].append({'job': job, 'epoch': epoch, 'dataset': dataset,
                                                     'error': str(error)})
                            value = None
                        if value is not None:
                            values[str(seed)] = value
                            result['completed_evaluations'] += 1
                    count = len(values)
                    points.append({'epoch': epoch, 'completed_seeds': count, 'expected_seeds': 3,
                        'status': 'complete' if count == 3 else 'partial' if count else 'pending',
                        'mean_accuracy': statistics.fmean(v['plot_accuracy'] for v in values.values()) if count == 3 else None,
                        'per_seed': values})
                result['curves'][lr_key][dataset][condition] = points
    result['status'] = ('complete' if result['completed_evaluations'] == result['expected_evaluations']
                        else 'partial' if result['completed_evaluations'] else 'pending')
    return result


def curve_values(points, seed=None):
    """NaN은 실제 선을 끊는다. 관측되지 않은 epoch를 이어 보이지 않는다."""
    values = []
    for point in points:
        value = (point['mean_accuracy'] if seed is None else
                 point['per_seed'].get(str(seed), {}).get('plot_accuracy'))
        values.append(100 * value if value is not None else float('nan'))
    return values


def render(result, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.titlesize': 11, 'axes.labelsize': 10,
                         'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.facecolor': 'white'})
    colors = {'clean': '#4C6D8A', 'joint': '#126954'}
    styles = {'clean': '--', 'joint': '-'}
    markers = {'clean': 'o', 'joint': 's'}
    fig, axes = plt.subplots(2, 3, figsize=(14.2, 8.4), sharex=True, sharey='col')
    fig.subplots_adjust(left=.068, right=.985, bottom=.22, top=.82, wspace=.18, hspace=.43)
    fig.suptitle('Medical QA accuracy across training epochs', x=.068, y=.97, ha='left',
                 fontsize=19, fontweight='semibold', color='#18201c')
    fig.text(.068, .925, 'Qwen3-4B-Instruct-2507 · 10,174 MedQA training questions · 3 training seeds',
             fontsize=11, color='#5f6b63')
    fig.text(.985, .928,
             f"{result['completed_evaluations']}/{result['expected_evaluations']} full-dataset evaluations complete",
             ha='right', fontsize=9.5, color='#5f6b63')
    for row, lr in enumerate(LEARNING_RATES):
        lr_key = f'{lr:.0e}'
        for col, dataset in enumerate(DATASETS):
            ax = axes[row, col]
            ax.set_title(f'{DATASET_LABELS[dataset]}\nLearning rate {lr_key}', loc='left', pad=12)
            for condition in CONDITIONS:
                points = result['curves'][lr_key][dataset][condition]
                for seed in SEEDS:
                    ax.plot(range(1, 11), curve_values(points, seed), color=colors[condition],
                            alpha=.24, linewidth=.85, linestyle=styles[condition], marker=markers[condition],
                            markersize=2.5, markeredgewidth=0, zorder=1)
                ax.plot(range(1, 11), curve_values(points), color=colors[condition], linewidth=2.3,
                        linestyle=styles[condition], marker=markers[condition], markersize=4.4,
                        markeredgewidth=.45, markeredgecolor='white', zorder=3)
                for point in points:
                    if 0 < point['completed_seeds'] < 3:
                        y = 100 * statistics.fmean(v['plot_accuracy'] for v in point['per_seed'].values())
                        ax.annotate(f"{point['completed_seeds']}/3", (point['epoch'], y),
                                    xytext=(0, -13 if condition == 'clean' else 7), textcoords='offset points',
                                    fontsize=7.5, color=colors[condition], ha='center')
            ax.set_xlim(.7, 10.3)
            ax.set_xticks(range(1, 11))
            ax.tick_params(axis='x', labelbottom=True)
            if row == 1:
                ax.set_xlabel('Training epoch')
            if col == 0:
                ax.set_ylabel('Accuracy (%)')
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=4))
            ax.grid(axis='y', color='#d5dbd4', linewidth=.65)
            ax.set_axisbelow(True)
            ax.spines[['top', 'right']].set_visible(False)
            ax.spines[['left', 'bottom']].set_color('#aab5ac')
            if not any(p['completed_seeds'] for condition in CONDITIONS for p in result['curves'][lr_key][dataset][condition]):
                ax.text(.5, .5, 'Evaluation pending', transform=ax.transAxes, ha='center', va='center',
                        fontsize=11, color='#5f6b63')
    # 같은 데이터셋의 두 학습률은 동일한 y축 범위로 비교한다.
    for col, dataset in enumerate(DATASETS):
        observed = [100 * value['plot_accuracy'] for lr in LEARNING_RATES for condition in CONDITIONS
                    for point in result['curves'][f'{lr:.0e}'][dataset][condition]
                    for value in point['per_seed'].values()]
        if observed:
            low, high = min(observed), max(observed)
            padding = max(1.0, (high - low) * .15)
            if high - low < 3:
                middle = (high + low) / 2
                low, high = middle - 1.5, middle + 1.5
            axes[0, col].set_ylim(max(0, low - padding), min(100, high + padding))
        else:
            axes[0, col].set_ylim(0, 100)
    legend = [Line2D([0], [0], color=colors[c], linestyle=styles[c], marker=markers[c],
                     linewidth=2.3, markersize=5, label=LABELS[c]) for c in CONDITIONS]
    fig.legend(handles=legend, loc='lower center', bbox_to_anchor=(.5, .09), ncol=2, frameon=False, fontsize=11)
    fig.text(.068, .062, 'Bold lines: mean of all 3 seeds. Thin lines: individual seeds. '
             'Gaps are not interpolated; n/3 marks partial seed coverage.', fontsize=9, color='#3f4943')
    fig.text(.068, .035, 'MMLU uses an equal-weight mean across 6 subjects. '
             'These test trajectories do not select the final checkpoint.', fontsize=9, color='#3f4943')
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    for extension in ('png', 'pdf'):
        path = output / f'epoch_accuracy.{extension}'
        fig.savefig(path, dpi=300, bbox_inches='tight', pad_inches=.15)
        paths.append(str(path))
    plt.close(fig)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = (args.output or args.root / 'epoch_curves/plots').resolve()
    output.mkdir(parents=True, exist_ok=True)
    result = collect(args.root)
    result['artifacts'] = render(result, output) if result['completed_evaluations'] else []
    (output / 'epoch_accuracy.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    caption = ('동일한 학습률에서 원문×2와 보기 설명+비임상 교란 학습을 비교했습니다. '
               '굵은 선은 해당 epoch의 세 학습 실행이 모두 평가됐을 때의 평균이며, 가는 선은 각 실행입니다. '
               '미완료 epoch를 보간하지 않았고 1/3·2/3 표시는 완료된 실행 수입니다. '
               'MMLU는 여섯 분야의 정답률을 동등하게 평균했습니다. 시험 점수 곡선은 진단용이며 최종 모델 선택에는 사용하지 않습니다.\n')
    (output / 'CAPTION_KO.txt').write_text(caption)
    print(json.dumps({'status': result['status'], 'completed_evaluations': result['completed_evaluations'],
                      'expected_evaluations': result['expected_evaluations'], 'artifacts': result['artifacts'],
                      'errors': result['errors']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
