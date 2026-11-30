"""명시적 가상 수치로 집계 규칙만 검증한다. 실제 실험 결과에 포함하지 않는다."""
import importlib.util
import json
import math
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / 'scripts/plot_epoch_curves.py'
spec = importlib.util.spec_from_file_location('epoch_plot', SCRIPT)
plot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plot)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def prepare(root):
    jobs = []
    for lr in plot.LEARNING_RATES:
        for condition in plot.CONDITIONS:
            for seed in plot.SEEDS:
                jobs.append({'name': f'{condition}_{lr}_{seed}', 'condition': condition,
                             'lr': lr, 'seed': seed, 'primary': True})
    write(root / 'preparation.json', {'jobs': jobs})
    return jobs


def result(root, job, epoch, dataset='medqa_clean', correct=800, marker=True):
    folder = root / 'epoch_curves/evaluations' / job['name'] / f'epoch_{epoch}' / dataset
    total = plot.COUNTS[dataset]
    value = {'metrics': {'accuracy': {'correct': correct, 'total': total, 'accuracy': correct / total}},
             'epoch': epoch, 'job': job['name']}
    write(folder / 'summary.json', value)
    if marker:
        (folder / 'EVAL_COMPLETE').write_text(str(total))
    return folder


def test_only_all_three_seeds_form_mean_and_missing_epoch_stays_gap(tmp_path):
    jobs = prepare(tmp_path)
    subset = [j for j in jobs if j['lr'] == 1e-4 and j['condition'] == 'clean']
    for job, correct in zip(subset, [790, 800, 810]):
        result(tmp_path, job, 1, correct=correct)
        result(tmp_path, job, 3, correct=correct + 1)
    result(tmp_path, subset[0], 2)
    result(tmp_path, subset[1], 2, marker=False)
    aggregated = plot.collect(tmp_path)
    points = aggregated['curves']['1e-04']['medqa_clean']['clean']
    assert points[0]['mean_accuracy'] == pytest.approx(800 / 1273)
    assert points[1]['completed_seeds'] == 1 and points[1]['mean_accuracy'] is None
    values = plot.curve_values(points)
    assert math.isnan(values[1]) and math.isfinite(values[0]) and math.isfinite(values[2])
    assert aggregated['completed_evaluations'] == 7


def test_mmlu_uses_six_subject_macro_not_pooled_micro(tmp_path):
    jobs = prepare(tmp_path)
    folder = result(tmp_path, jobs[0], 1, dataset='mmlu_medical', correct=135)
    summary = json.loads((folder / 'summary.json').read_text())
    subject = {name: {'correct': count if name == 'anatomy' else 0, 'total': count,
                      'accuracy': 1.0 if name == 'anatomy' else 0.0}
               for name, count in plot.SUBJECTS.items()}
    summary['metrics'].update(by_subject=subject, subject_macro_accuracy=1/6)
    write(folder / 'summary.json', summary)
    observed = plot.completed_result(folder, 'mmlu_medical', epoch=1, job=jobs[0]['name'])
    assert observed['plot_accuracy'] == pytest.approx(1/6)
    assert observed['accuracy'] == pytest.approx(135/1089)
    summary['metrics']['subject_macro_accuracy'] = 135/1089
    write(folder / 'summary.json', summary)
    with pytest.raises(ValueError, match='macro'):
        plot.completed_result(folder, 'mmlu_medical', epoch=1, job=jobs[0]['name'])


def test_partial_dataset_is_not_plotted_as_full_result(tmp_path):
    jobs = prepare(tmp_path)
    folder = result(tmp_path, jobs[0], 1)
    (folder / 'EVAL_COMPLETE').write_text('20')
    aggregated = plot.collect(tmp_path)
    assert aggregated['completed_evaluations'] == 0
    assert len(aggregated['errors']) == 1
