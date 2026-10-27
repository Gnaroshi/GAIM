"""Recreate two Korean report figures from preserved result JSON (no model calls).

Run from any directory: python3 path/to/make_figures.py
Requires matplotlib and the macOS Apple SD Gothic Neo font (or a Korean fallback).
"""
from pathlib import Path
import json
import hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.ticker import FuncFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
HIST = ROOT / 'docs/results/complete_20261023/semantic_results.json'
LATEST = HERE.parent / 'FACTORIAL_RESULTS.json'
hist = json.loads(HIST.read_text())
latest = json.loads(LATEST.read_text())
font = Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():
    fm.fontManager.addfont(str(font))
    plt.rcParams['font.family'] = fm.FontProperties(fname=str(font)).get_name()
else:
    plt.rcParams['font.family'] = ['Noto Sans CJK KR', 'NanumGothic', 'sans-serif']
plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 19,
                     'text.color': '#18201c', 'axes.labelcolor': '#3f4943',
                     'xtick.color': '#3f4943', 'ytick.color': '#3f4943'})
BG, INK, MUTED, GREEN, ORANGE = '#fcfdfb', '#18201c', '#5f6b63', '#126954', '#c66b2d'

def canvas(title, subtitle):
    fig = plt.figure(figsize=(16, 9), dpi=160, facecolor=BG)
    fig.text(.07, .93, title, fontsize=30, fontweight='bold', va='top')
    fig.text(.07, .865, subtitle, fontsize=19, color=MUTED, va='top')
    return fig

def save(fig, name):
    fig.savefig(HERE / name, dpi=160, facecolor=BG)
    plt.close(fig)

# 학습 비율별로 같은 평가 조건을 비교한다. 높이는 실제 정답 수/평가 입력 수다.
fig = canvas('학습 비율에 따라 권유 회피·추종이 뒤집힌다',
             '보기의 실제 내용을 권하는 문장으로 학습 · MedQA 전체 시험 1,273문항')
ax = fig.add_axes([.11, .30, .82, .46], facecolor=BG)
ratios = [0, 25, 100]
groups = [('content_supports_correct', '정답을 권유한 시험 입력', GREEN),
          ('content_supports_wrong', '오답을 권유한 시험 입력', ORANGE)]
all_counts = {}
for j, (key, label, color) in enumerate(groups):
    metrics = [hist['content']['models'][f'content_{r:03d}']['metrics']['by_evaluation_group'][key] for r in ratios]
    xx = np.arange(3) + (-.18 if j == 0 else .18)
    yy = [100*m['correct']/m['n'] for m in metrics]
    ax.bar(xx, yy, width=.29, color=color, label=label, zorder=3)
    for x, y, m in zip(xx, yy, metrics):
        ax.text(x, y + 2.2, f'{y:.2f}%', ha='center', va='bottom', fontsize=23, weight='bold', color=color)
        ax.text(x, y + 12.5, f"{m['correct']:,}/{m['n']:,}", ha='center', va='bottom', fontsize=16, color=MUTED)
    all_counts[key] = metrics
ax.set_ylim(0, 125)
ax.set_yticks([0, 25, 50, 75, 100])
ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p: f'{v:g}%'))
ax.set_ylabel('정답률', labelpad=12, fontsize=20)
ax.set_xticks(range(3), ['0%', '25%', '100%'], fontsize=24)
ax.set_xlabel('학습 중 정답을 권한 의견의 비율', fontsize=21, labelpad=12)
ax.set_xlim(-.65, 2.65)
ax.grid(axis='y', color='#d5dbd4', linewidth=.8, zorder=0)
ax.spines[['top','right','left']].set_visible(False)
ax.spines['bottom'].set_color('#aab5ac')
ax.tick_params(axis='both', length=0, pad=10)
ax.legend(loc='upper left', bbox_to_anchor=(-.025, 1.20), ncol=2, frameon=False,
          fontsize=18, handlelength=1.2, columnspacing=2)
for x, label in zip([.2715, .52, .7685], ['정답 권유도 회피', '양쪽 정답률 유사', '오답 권유도 추종']):
    fig.text(x, .115, label, ha='center', fontsize=22, color=INK, weight='bold')
fig.text(.07, .045, '수치: 맞힌 입력 수/전체 입력 수 · 오답 권유 3,819입력은 1,273문항 × 오답 보기 3개', fontsize=16, color=MUTED)
save(fig, 'opinion_bias.png')

# 세 고정 seed에서의 평균 차이와 저장된 paired-item bootstrap CI를 그대로 표시한다.
fig = canvas('교란 학습을 더해도 정답률 향상은 뚜렷하지 않다',
             '설명+교란 학습 - 설명 학습 · 원문 문제의 정답률 차이')
ax = fig.add_axes([.24, .33, .64, .44], facecolor=BG)
results = {}
for yy, (label, key) in zip([1, 0], [('MedQA', 'common/clean'), ('MedMCQA', 'external/medmcqa')]):
    record = latest['seed_mean']['comparisons'][key]
    result = record['joint_minus_knowledge']
    estimate = 100*result['estimate']
    low, high = [100*v for v in result['ci95']]
    results[label] = record
    ax.errorbar(estimate, yy, xerr=[[estimate-low],[high-estimate]], fmt='o',
                markersize=12, color=GREEN, ecolor=GREEN, elinewidth=5, capsize=9, capthick=3, zorder=3)
    ax.text(estimate, yy+.18, f'{estimate:+.2f}%p', ha='center', va='bottom', fontsize=29, weight='bold', color=GREEN, bbox=dict(facecolor=BG, edgecolor='none', pad=2))
    ax.text((low+high)/2, yy-.19, f'95% 신뢰구간  [{low:+.2f}, {high:+.2f}]', ha='center', va='top', fontsize=18, color=MUTED, bbox=dict(facecolor=BG, edgecolor='none', pad=2))
ax.axvline(0, color='#5f6b63', linestyle=(0,(5,5)), linewidth=1.8, zorder=1)
ax.text(0, 1.54, '차이 없음', ha='center', fontsize=17, color=MUTED)
ax.set_xlim(-1.05, 2.3)
ax.set_ylim(-.5, 1.6)
ax.set_xticks([-1, 0, 1, 2], ['-1', '0', '+1', '+2'])
ax.set_yticks([1, 0], ['MedQA\n1,273문항', 'MedMCQA\n4,183문항'], fontsize=22)
ax.set_xlabel('정답률 차이 (%p)', fontsize=21, labelpad=15)
ax.spines[['top','left','right']].set_visible(False)
ax.spines['bottom'].set_color('#aab5ac')
ax.tick_params(axis='y', length=0, pad=35)
ax.tick_params(axis='x', length=0, pad=12)
fig.text(.5, .145, '두 신뢰구간 모두 0을 포함한다', ha='center', fontsize=25, weight='bold')
fig.text(.07, .065, '점: 3개 seed의 평균 차이 · 선: 문항을 짝지어 재표집한 95% 신뢰구간 (10,000회)', fontsize=16, color=MUTED)
fig.text(.07, .03, 'seed는 고정한 분석으로, 새로운 학습 seed의 변동까지 포함하는 구간은 아니다.', fontsize=15, color=MUTED)
save(fig, 'accuracy_gain.png')

manifest = {'source_files': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in [HIST, LATEST]},
            'opinion_bias_counts': all_counts, 'accuracy_gain': results,
            'seeds': list(latest['seeds']), 'render': {'pixels': [2560,1440], 'dpi': 160,
            'font': plt.rcParams['font.family'], 'format':'PNG'}}
(HERE/'figure_data.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
print('Created opinion_bias.png, accuracy_gain.png, figure_data.json')
