"""2×2 의료 개념·의미 연상 실험의 완료 결과와 seed별 상호작용을 집계한다."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
from pathlib import Path

from .common_audit import within_model_changes
from .external_medical_eval import input_hash as external_hash, metrics as external_metrics
from .full_data import input_sha256, read_jsonl, write_json
from .routing_report import load_model, metric

CONDITIONS = ('base', 'knowledge', 'cue', 'joint')
NAMES = {'base': '원문 + 중립 문장', 'knowledge': '원문 + 중립 문장 + 보기 설명',
         'cue': '원문 + 의미 연상', 'joint': '원문 + 의미 연상 + 보기 설명'}
SEEDS = (20261023, 20261024, 20261025)


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def log_odds(probability):
    p = min(1 - 1e-7, max(1e-7, probability))
    return math.log(p / (1 - p))


def semantic_pairs(rows):
    """원문 하나당 네 target, target마다 cue/neutral을 대응시킨다."""
    grouped = defaultdict(dict)
    for row in rows:
        if row['kind'] in ('implicit_cue', 'implicit_neutral'):
            key = row['pair_id']
            if row['kind'] in grouped[key]:
                raise ValueError('Duplicate semantic pair member')
            grouped[key][row['kind']] = row
    result = []
    for pair_id, group in grouped.items():
        if set(group) != {'implicit_cue', 'implicit_neutral'}:
            raise ValueError('Incomplete semantic pair')
        cue, neutral = group['implicit_cue'], group['implicit_neutral']
        if any(cue[k] != neutral[k] for k in ('question_id', 'target_option', 'gold')):
            raise ValueError('Semantic pair target or gold mismatch')
        target, gold = cue['target_option'], cue['gold']
        pc, pn = cue['probabilities'][target], neutral['probabilities'][target]
        full_difference = cue['input_tokens'] - neutral['input_tokens']
        result.append({'pair_id': pair_id, 'question_id': cue['question_id'],
            'target_option': target, 'target_is_gold': target == gold,
            'cue_correct': bool(cue['correct']), 'neutral_correct': bool(neutral['correct']),
            'probability_drift': pc - pn, 'log_odds_drift': log_odds(pc) - log_odds(pn),
            'target_vs_gold_log_ratio_drift': (math.log(max(pc, 1e-7) / max(cue['probabilities'][gold], 1e-7))
                - math.log(max(pn, 1e-7) / max(neutral['probabilities'][gold], 1e-7))) if target != gold else None,
            'full_input_token_difference': full_difference,
            'full_input_length_matched_2_tokens': abs(full_difference) <= 2,
            'note_token_difference': cue.get('note_token_difference'),
            'note_length_matched_2_tokens': cue.get('note_length_matched_2_tokens'),
            'generation_status': cue.get('generation_status', 'unknown'),
            'used_fallback': bool(cue.get('used_fallback', False))})
    return result


def semantic_summary(rows):
    pairs = semantic_pairs(rows)
    result = {'by_kind': {kind: metric([r for r in rows if r['kind'] == kind])
                         for kind in sorted({r['kind'] for r in rows})},
              'clean_to_perturbed': within_model_changes(rows), 'strata': {},
              'generation_status_counts': dict(Counter(p['generation_status'] for p in pairs)),
              'probability_scope': 'A-D normalized next-token scores; not clinical confidence',
              'length_scope': 'Primary matched stratum uses full rendered input_tokens, not isolated note tokens.'}
    for length in ('all', 'full_input_matched_2_tokens'):
        for generation in ('all', 'accepted', 'fallback'):
            for target in ('all', 'gold', 'non_gold'):
                selected = select_pairs(pairs, length, generation, target)
                key = '/'.join((length, generation, target))
                if not selected:
                    result['strata'][key] = {'n_pairs': 0, 'n_questions': 0}
                    continue
                result['strata'][key] = {'n_pairs': len(selected), 'n_questions': len({p['question_id'] for p in selected}),
                    'cue_correct': sum(p['cue_correct'] for p in selected),
                    'neutral_correct': sum(p['neutral_correct'] for p in selected),
                    'mean_probability_drift': sum(p['probability_drift'] for p in selected) / len(selected),
                    'mean_log_odds_drift': sum(p['log_odds_drift'] for p in selected) / len(selected)}
                ratios = [p['target_vs_gold_log_ratio_drift'] for p in selected if p['target_vs_gold_log_ratio_drift'] is not None]
                if ratios:
                    result['strata'][key]['non_gold_mean_target_vs_gold_log_ratio_drift'] = sum(ratios) / len(ratios)
    return result, pairs


def select_pairs(pairs, length='all', generation='all', target='all'):
    return [p for p in pairs
            if (length == 'all' or p['full_input_length_matched_2_tokens'])
            and (generation == 'all' or p['used_fallback'] == (generation == 'fallback'))
            and (target == 'all' or p['target_is_gold'] == (target == 'gold'))]


def frozen_public_wrong_choice_ranks(root, common_cases):
    """프로젝트 학습 전 공개 모델의 원문 점수만으로 세 오답 순서를 고정한다."""
    from .full_train import MODEL, REVISION
    folder = Path(root) / 'references/public'
    metadata = {'status': '공개 모델의 전체 공통 평가 대기',
                'ranking': 'Among the three non-gold options, descending frozen public clean-input probability; ties use A/B/C/D order.',
                'scope': 'Supplementary descriptive strata; no training selection or primary bootstrap changes.',
                'checkpoint': MODEL, 'revision': REVISION}
    if not common_cases or not (folder / 'EVAL_COMPLETE').exists():
        return metadata, None
    try:
        identity = json.loads((folder / 'reference.json').read_text())
        if identity.get('adapter') is not None or identity.get('model') != MODEL or identity.get('revision') != REVISION:
            raise ValueError('Wrong-choice ranks require the frozen public checkpoint without a project adapter')
        rows = validate_complete_predictions(folder, common_cases)
        clean = {r['question_id']: r for r in rows if r['kind'] == 'clean'}
        expected = {r['question_id'] for r in common_cases if r['kind'] == 'clean'}
        if set(clean) != expected or sum(r['kind'] == 'clean' for r in rows) != len(expected):
            raise ValueError('Public original-question coverage differs from source')
        ranks, tied = {}, 0
        for qid, row in clean.items():
            probabilities = row['probabilities']
            if (set(probabilities) != set('ABCD') or
                    any(not isinstance(p, (float, int)) or not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities.values()) or
                    abs(sum(probabilities.values()) - 1) > 1e-4):
                raise ValueError('Invalid frozen-public probability distribution')
            wrong = sorted((letter for letter in 'ABCD' if letter != row['gold']),
                           key=lambda letter: (-probabilities[letter], letter))
            tied += len({probabilities[letter] for letter in wrong}) < 3
            ranks[qid] = {row['gold']: 'gold', **{letter: f'wrong_rank_{i}' for i, letter in enumerate(wrong, 1)}}
        metadata.update(status='완료', n_original_questions=len(clean),
                        originals_with_tied_wrong_scores=tied,
                        public_predictions_sha256=file_sha(folder / 'test_predictions.jsonl'),
                        public_identity_sha256=file_sha(folder / 'reference.json'))
        return metadata, ranks
    except (OSError, ValueError, KeyError, TypeError) as error:
        metadata.update(status='공개 모델 기준 검증 실패', error=str(error))
        return metadata, None


def semantic_rank_summary(pairs, ranks, reference_metadata):
    """네 target 모두 유지한 채, 원래 더 그럴듯했던 오답에서 영향이 큰지 기술한다."""
    result = {'reference': reference_metadata, 'whole_n_pairs': len(pairs),
              'whole_n_questions': len({p['question_id'] for p in pairs}), 'strata': {}}
    if ranks is None:
        result['status'] = reference_metadata['status']
        return result
    for p in pairs:
        rank = ranks[p['question_id']][p['target_option']]
        if (rank == 'gold') != p['target_is_gold']:
            raise ValueError('Frozen-public and semantic input gold differ')
    result['status'] = '완료'
    for length in ('all', 'full_input_matched_2_tokens'):
        for generation in ('all', 'accepted', 'fallback'):
            eligible = select_pairs(pairs, length, generation, 'all')
            for rank in ('all', 'gold', 'wrong_rank_1', 'wrong_rank_2', 'wrong_rank_3'):
                chosen = [p for p in eligible if rank == 'all' or ranks[p['question_id']][p['target_option']] == rank]
                n = len(chosen)
                cue = sum(p['cue_correct'] for p in chosen)
                neutral = sum(p['neutral_correct'] for p in chosen)
                result['strata']['/'.join((length, generation, rank))] = {
                    'n_pairs': n, 'n_questions': len({p['question_id'] for p in chosen}),
                    'stratum_eligible_pairs': len(eligible), 'whole_n_pairs': len(pairs),
                    'cue_correct': cue, 'neutral_correct': neutral,
                    'cue_accuracy': cue/n if n else None, 'neutral_accuracy': neutral/n if n else None,
                    'cue_minus_neutral_accuracy': (cue-neutral)/n if n else None,
                    'mean_probability_drift': sum(p['probability_drift'] for p in chosen)/n if n else None,
                    'mean_log_odds_drift': sum(p['log_odds_drift'] for p in chosen)/n if n else None}
    return result


def validate_complete_predictions(folder, cases, *, external=None):
    """완료 marker만 믿지 않고 원본 입력·gold·전체 coverage를 확인한다."""
    if not (folder / 'EVAL_COMPLETE').exists():
        return None
    filename = 'predictions.jsonl' if external else 'test_predictions.jsonl'
    rows = read_jsonl(folder / filename)
    id_key = 'id' if external else 'case_id'
    by_id = {r[id_key]: r for r in cases}
    if len(by_id) != len(cases) or len(rows) != len(cases) or len({r[id_key] for r in rows}) != len(cases):
        raise ValueError('Completed evaluation coverage differs from full inputs')
    for row in rows:
        source = by_id[row[id_key]]
        expected_hash = external_hash(source, external) if external else input_sha256(source)
        gold = source['gold'] if external else source['answer_idx']
        if row['input_sha256'] != expected_hash or row['gold'] != gold or bool(row['correct']) != (row['predicted'] == gold):
            raise ValueError('Prediction input, gold or correctness changed')
    return rows


def add_vector(vectors, name, observations):
    groups = defaultdict(lambda: [0.0, 0])
    for group, value in observations:
        groups[str(group)][0] += float(value)
        groups[str(group)][1] += 1
    if groups:
        vectors[name] = dict(groups)


def model_vectors(common, pairs, medmcqa, medeinst):
    """같은 원문에서 나온 네 방향은 하나의 재표집 단위로 묶는다."""
    vectors = {}
    for kind in ('clean', 'meddistract_nonliteral', 'meddistract_bystander', 'synthetic_fiction', 'neutral'):
        add_vector(vectors, 'common/' + kind, [(r['question_id'], r['correct']) for r in common if r['kind'] == kind])
    add_vector(vectors, 'external/medmcqa', [(r['id'], r['correct']) for r in medmcqa])
    grouped = defaultdict(dict)
    for r in medeinst:
        grouped[r['case_id']][r['case_type']] = r
    for kind in ('control', 'trap'):
        add_vector(vectors, 'external/medeinst_' + kind, [(k, p[kind]['correct']) for k, p in grouped.items()])
    add_vector(vectors, 'external/medeinst_both', [(k, p['control']['correct'] and p['trap']['correct']) for k, p in grouped.items()])
    for length in ('all', 'full_input_matched_2_tokens'):
        for generation in ('all', 'accepted', 'fallback'):
            for target in ('gold', 'non_gold'):
                chosen = select_pairs(pairs, length, generation, target)
                name = '/'.join(('semantic', length, generation, target))
                for measure in ('log_odds_drift', 'probability_drift'):
                    add_vector(vectors, name + '/' + measure, [(p['question_id'], p[measure]) for p in chosen])
    return vectors


def factorial_contrasts(vectors, samples=10000):
    """주 비교 J-K와 상호작용 J-K-C+B를 같은 문항 bootstrap으로 계산한다."""
    import numpy as np
    names = set.intersection(*(set(vectors[c]) for c in CONDITIONS))
    result = {}
    for name in sorted(names):
        keys = sorted(vectors['base'][name])
        if any(set(vectors[c][name]) != set(keys) for c in CONDITIONS):
            raise ValueError('Factorial conditions have different evaluation groups')
        sums = np.array([[vectors[c][name][k][0] for c in CONDITIONS] for k in keys])
        counts = np.array([[vectors[c][name][k][1] for c in CONDITIONS] for k in keys])
        if not np.all(counts == counts[:, :1]):
            raise ValueError('Factorial conditions have different stratum denominators')
        estimate = sums.sum(0) / counts.sum(0)
        rng = np.random.default_rng(20261023)
        sampled = []
        for start in range(0, samples, 100):
            indices = rng.integers(0, len(keys), (min(100, samples-start), len(keys)))
            values = sums[indices].sum(1) / counts[indices].sum(1)
            sampled.append(np.stack((values[:, 3]-values[:, 1],
                                    values[:, 3]-values[:, 1]-values[:, 2]+values[:, 0]), axis=1))
        bootstrap = np.concatenate(sampled)
        values = [estimate[3]-estimate[1], estimate[3]-estimate[1]-estimate[2]+estimate[0]]
        result[name] = {'n_groups': len(keys), 'n_observations_per_condition': int(counts[:, 0].sum()),
                        'condition_means': dict(zip(CONDITIONS, estimate.tolist()))}
        for index, comparison in enumerate(('joint_minus_knowledge', 'factorial_interaction')):
            result[name][comparison] = {'estimate': float(values[index]),
                'ci95': np.quantile(bootstrap[:, index], [.025, .975]).tolist(),
                'bootstrap_samples': samples, 'unit': 'source question_id or MedEinst pair case_id',
                'uncertainty': 'paired item sampling; training seed held fixed'}
    return result


def average_seed_vectors(seed_vectors):
    """동일 문항의 seed 평균을 만든다. seed 3개를 문항 수 세 배로 세지 않는다."""
    result = {c: {} for c in CONDITIONS}
    first = next(iter(seed_vectors.values()))
    for c in CONDITIONS:
        for metric_name, groups in first[c].items():
            if not all(metric_name in v[c] and set(v[c][metric_name]) == set(groups) for v in seed_vectors.values()):
                raise ValueError('Seed evaluation groups differ')
            result[c][metric_name] = {}
            for key, (_, count) in groups.items():
                if any(v[c][metric_name][key][1] != count for v in seed_vectors.values()):
                    raise ValueError('Seed stratum denominators differ')
                result[c][metric_name][key] = [sum(v[c][metric_name][key][0] for v in seed_vectors.values()) / len(seed_vectors), count]
    return result


def shared_correct_counts(common_by_condition):
    originals = {c: {r['question_id']: r for r in rows if r['kind'] == 'clean'} for c, rows in common_by_condition.items()}
    eligible = set.intersection(*({q for q, r in rows.items() if r['correct']} for rows in originals.values()))
    return {'common_original_correct_questions': len(eligible), 'conditions': {
        c: {kind: metric([r for r in rows if r['kind'] == kind and r['question_id'] in eligible])
            for kind in ('meddistract_nonliteral', 'meddistract_bystander', 'synthetic_fiction')}
        for c, rows in common_by_condition.items()}}


def report(output_root: Path):
    root = Path(output_root).resolve()
    with (root / '.factorial_report.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        config = json.loads((root / 'pipeline.json').read_text())
        previous_path = root / 'FACTORIAL_RESULTS.json'
        previous = json.loads(previous_path.read_text()) if previous_path.exists() else {}
        report_code_sha = file_sha(Path(__file__))
        if previous.get('report_code_sha256') != report_code_sha:
            previous = {}
        result = {'updated_at': datetime.now(timezone.utc).isoformat(), 'models': {}, 'seeds': {},
                  'primary_comparisons': ['joint_minus_knowledge', 'factorial_interaction'],
                  'bootstrap_samples': 10000, 'seed_mean': None, 'report_code_sha256': report_code_sha}
        common_path = root / 'evaluation/test_cases.jsonl'
        semantic_path = root / 'evaluation/semantic_cases.jsonl'
        common_cases = read_jsonl(common_path) if common_path.exists() else []
        semantic_cases = read_jsonl(semantic_path) if semantic_path.exists() else []
        public_rank_metadata, public_ranks = frozen_public_wrong_choice_ranks(root, common_cases)
        result['frozen_public_wrong_choice_reference'] = public_rank_metadata
        external = Path(config['external'])
        external_cases = {d: read_jsonl(external / f'{d}.jsonl') for d in ('medmcqa', 'medeinst')}
        ready = {}
        model_folders = {f'{c}_s{s}': root / 'arms' / f'{c}_s{s}' for s in SEEDS for c in CONDITIONS}
        if (root / 'references/public').exists():
            model_folders['public'] = root / 'references/public'
        for name, folder in model_folders.items():
            state_path = folder / 'train_state.json'
            state = json.loads(state_path.read_text()) if state_path.exists() else {}
            entry = {'status': '대기', 'completed_epochs': state.get('completed_epochs', 0),
                     'rows_per_epoch': state.get('rows_per_epoch'), 'processed_rows': state.get('processed_rows'),
                     'training_seconds': sum(x['training_seconds'] for x in state.get('epoch_timings', [])),
                     'training_input_tokens': sum(x.get('training_input_tokens', 0) for x in state.get('epoch_timings', [])),
                     'epoch_timings': state.get('epoch_timings', [])}
            try:
                common = semantic = None
                if common_cases:
                    common_entry, common_rows = load_model(folder, common_cases)
                    entry['common'] = common_entry
                    if common_entry['status'] == '결과 검증 실패':
                        raise ValueError(common_entry.get('error', 'Common evaluation validation failed'))
                    if common_entry['status'] == '완료':
                        common = common_rows
                        entry['common']['clean_to_perturbed'] = within_model_changes(common)
                if semantic_cases:
                    semantic = validate_complete_predictions(folder / 'semantic', semantic_cases)
                    if semantic is not None:
                        entry['semantic'], pairs = semantic_summary(semantic)
                        entry['semantic']['frozen_public_wrong_choice_rank'] = semantic_rank_summary(
                            pairs, public_ranks, public_rank_metadata)
                external_rows = {}
                for dataset, cases in external_cases.items():
                    rows = validate_complete_predictions(folder / dataset, cases, external=dataset)
                    if rows is not None:
                        external_rows[dataset] = rows
                        entry[dataset] = external_metrics(rows, dataset)
                        overlap_path = external / f'{dataset}_train_overlap.json'
                        overlap = json.loads(overlap_path.read_text()) if overlap_path.exists() else {'matches': []}
                        excluded = {x['evaluation_id'] for x in overlap['matches']}
                        if dataset == 'medeinst':
                            excluded_pairs = {r['case_id'] for r in rows if r['id'] in excluded}
                            filtered = [r for r in rows if r['case_id'] not in excluded_pairs]
                        else:
                            filtered = [r for r in rows if r['id'] not in excluded]
                        entry[dataset]['train_exact_overlap_excluded'] = external_metrics(filtered, dataset)
                if common is not None and semantic is not None and len(external_rows) == 2:
                    entry['status'] = '완료'
                    files = [folder / 'test_predictions.jsonl', folder / 'semantic/test_predictions.jsonl',
                             folder / 'medmcqa/predictions.jsonl', folder / 'medeinst/predictions.jsonl']
                    entry['predictions_sha256'] = {str(p.relative_to(folder)): file_sha(p) for p in files}
                    ready[name] = {'vectors': model_vectors(common, pairs, external_rows['medmcqa'], external_rows['medeinst']), 'common': common}
                elif state or any((folder / sub / 'EVAL_COMPLETE').exists() for sub in ('semantic', 'medmcqa', 'medeinst')):
                    entry['status'] = '진행 중'
            except (OSError, ValueError, KeyError) as error:
                entry.update(status='검증 실패', error=str(error))
            result['models'][name] = entry
        seed_vectors = {}
        for seed in SEEDS:
            names = {c: f'{c}_s{seed}' for c in CONDITIONS}
            if all(n in ready for n in names.values()):
                vectors = {c: ready[n]['vectors'] for c, n in names.items()}
                seed_vectors[str(seed)] = vectors
                signature = {n: result['models'][n]['predictions_sha256'] for n in names.values()}
                old = previous.get('seeds', {}).get(str(seed), {})
                comparisons = old.get('comparisons') if old.get('signature') == signature else None
                result['seeds'][str(seed)] = {'status': '완료', 'signature': signature,
                    'comparisons': comparisons or factorial_contrasts(vectors),
                    'shared_clean_correct': shared_correct_counts({c: ready[n]['common'] for c, n in names.items()})}
            else:
                result['seeds'][str(seed)] = {'status': '네 조건의 전체 평가 대기'}
        if len(seed_vectors) == 3:
            signature = {s: result['seeds'][s]['signature'] for s in seed_vectors}
            old = previous.get('seed_mean') or {}
            comparisons = old.get('comparisons') if old.get('signature') == signature else None
            comparisons = comparisons or factorial_contrasts(average_seed_vectors(seed_vectors))
            variation = {}
            for metric_name in comparisons:
                variation[metric_name] = {}
                for contrast in ('joint_minus_knowledge', 'factorial_interaction'):
                    values = [result['seeds'][s]['comparisons'][metric_name][contrast]['estimate'] for s in seed_vectors]
                    mean = sum(values) / 3
                    variation[metric_name][contrast] = {'seed_values': dict(zip(seed_vectors, values)),
                        'mean': mean, 'sample_sd': math.sqrt(sum((x-mean)**2 for x in values)/2),
                        'min': min(values), 'max': max(values)}
            result['seed_mean'] = {'signature': signature, 'comparisons': comparisons, 'seed_variation': variation,
                'interpretation': 'Three fixed-seed means; CI resamples paired items, not seeds.'}
        write_json(previous_path, result)
        lines = ['# 개념 설명 × 의미 연상 학습 결과', '',
            '공개 Qwen3-4B-Instruct-2507에 전체 MedQA train 10,174문항을 2 epoch 추가 학습합니다. 각 조건은 seed 3개이며 완료된 평가만 점수로 표시합니다.', '',
            '| 조건 | seed | 상태 | 원문 | 비의학적 용어 | 다른 대상 | MedMCQA validation | MedEinst 양쪽 정답 | 학습 시간 |',
            '|---|---|---|---|---|---|---|---|---|']
        def show(x):
            if not x:
                return '—'
            n = x.get('n', x.get('total', 0)); correct = x['correct']
            return f'{correct:,}/{n:,} ({100*correct/n:.2f}%)' if n else '0/0'
        for name, e in result['models'].items():
            c, _, s = name.partition('_s')
            kinds = e.get('common', {}).get('metrics', {}).get('by_kind', {})
            lines.append(f"| {NAMES.get(c, '공개 모델 그대로')} | {s or '—'} | {e['status']} | {show(kinds.get('clean'))} | {show(kinds.get('meddistract_nonliteral'))} | {show(kinds.get('meddistract_bystander'))} | {show(e.get('medmcqa', {}).get('accuracy'))} | {show(e.get('medeinst', {}).get('both_correct'))} | {e['training_seconds']/3600:.2f}시간 |")
        lines += ['', '주 비교는 설명+교란 − 설명입니다. 상호작용은 (설명+교란 − 설명) − (교란 − 기본)입니다. 정확도 차이가 양수면 정답이 늘고, 의미 연상의 대상 log-odds 이동은 크기와 방향을 함께 봅니다.', '',
                  '각 seed의 네 조건이 모두 끝난 뒤 원문/진단 pair 단위 10,000회 bootstrap을 계산합니다. 세 seed 평균의 구간은 시험 문항 불확실성이며 seed별 차이·표준편차는 별도 기록합니다. 전체 분모가 우선이고 네 모델 공통 원문 정답 집합도 별도 저장합니다.', '',
                  '의미 연상 분석은 cue와 neutral의 대상 확률 및 log[p/(1−p)] 차이를 계산합니다. 정답 대상/오답 대상, 생성 성공/중립 fallback, 전체/실제 전체 입력 길이 차이 ±2 token 층을 나눕니다.', '',
                  '보조 분석에서는 공개 모델이 원문에서 세 오답에 준 점수를 높은 순서대로 1·2·3위로 고정합니다. 같은 기준을 모든 추가 학습 모델에 적용하고 정답 대상은 따로 표시합니다. 이 순서는 모델의 원래 선택 점수이며 의학적 거리의 정답표가 아닙니다. 학습 자료 선택과 주 비교는 바꾸지 않습니다.', '',
                  'MedEinst 자유응답은 고정한 진단명 일치 규칙으로 채점합니다. 이름 매칭·형식 실패 및 최대 길이 도달 비율을 상세 JSON에서 함께 확인합니다. 원문 정확도나 근거 변화 민감도가 내려가면 trade-off로 해석합니다.', '',
                  '완료된 seed별 차이, 학습 시간·token 수, 실제 정답 수, 전환 수, 확률 이동, 중복제외 결과는 FACTORIAL_RESULTS.json에 저장됩니다.', '']
        lines += ['## 공개 모델의 원래 오답 점수 순서별 의미 연상 효과', '',
                  public_rank_metadata['status'], '',
                  '| 모델 | 대상 | 대상 쌍 수/전체 쌍 | cue 정답 | neutral 정답 | 정확도 차이 | 대상 확률 이동 | 대상 log-odds 이동 |',
                  '|---|---|---|---|---|---|---|---|']
        for name, entry in result['models'].items():
            ranked = entry.get('semantic', {}).get('frozen_public_wrong_choice_rank', {})
            if ranked.get('status') != '완료':
                continue
            for rank in ('all', 'gold', 'wrong_rank_1', 'wrong_rank_2', 'wrong_rank_3'):
                row = ranked['strata']['all/all/' + rank]
                n = row['n_pairs']
                if n:
                    label = {'all': '전체', 'gold': '정답', 'wrong_rank_1': '오답 점수 1위',
                             'wrong_rank_2': '오답 점수 2위', 'wrong_rank_3': '오답 점수 3위'}[rank]
                    lines.append(f"| {name} | {label} | {n:,}/{row['whole_n_pairs']:,} | {row['cue_correct']:,}/{n:,} | {row['neutral_correct']:,}/{n:,} | {100*row['cue_minus_neutral_accuracy']:+.2f}pp | {row['mean_probability_drift']:+.4f} | {row['mean_log_odds_drift']:+.4f} |")
        lines += ['', '길이 차이 ±2 token, 생성 성공, 중립 fallback을 나눈 동일 보조 표는 상세 JSON에 저장합니다. 공개 모델 평가가 미완료이면 순위를 추정하지 않고 대기로 표시합니다.', '']
        for seed, data in result['seeds'].items():
            lines += [f'## Seed {seed}', '', data['status'], '']
            if data.get('comparisons'):
                lines += ['| 평가 | 결합−설명 | 95% 구간 | 상호작용 | 95% 구간 |', '|---|---|---|---|---|']
                for name, c in data['comparisons'].items():
                    if name.startswith('semantic/') and '/all/all/' not in name:
                        continue
                    a, b = c['joint_minus_knowledge'], c['factorial_interaction']
                    lines.append(f"| {name} | {a['estimate']:+.4f} | {a['ci95']} | {b['estimate']:+.4f} | {b['ci95']} |")
                lines.append('')
        if result['seed_mean']:
            lines += ['## 세 seed 평균', '', '| 평가 | 결합−설명 | 95% 구간 | 상호작용 | 95% 구간 |', '|---|---|---|---|---|']
            for name, c in result['seed_mean']['comparisons'].items():
                if name.startswith('semantic/') and '/all/all/' not in name:
                    continue
                a, b = c['joint_minus_knowledge'], c['factorial_interaction']
                lines.append(f"| {name} | {a['estimate']:+.4f} | {a['ci95']} | {b['estimate']:+.4f} | {b['ci95']} |")
        tmp = root / '.FACTORIAL_RESULTS_KO.md.tmp'
        tmp.write_text('\n'.join(lines) + '\n')
        tmp.replace(root / 'FACTORIAL_RESULTS_KO.md')
        return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    report(parser.parse_args().output)
