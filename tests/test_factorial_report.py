import math

import pytest

from gaim.factorial_report import (average_seed_vectors, factorial_contrasts, log_odds,
                                   semantic_summary, validate_complete_predictions)


def row(kind, target='A', **extra):
    return {'case_id': kind, 'question_id': 'q', 'pair_id': 'q:' + target, 'kind': kind,
            'predicted': 'A', 'gold': 'A', 'correct': True, 'target_option': target,
            'probabilities': {'A': .5, 'B': .2, 'C': .2, 'D': .1}, 'input_tokens': 100,
            'generation_status': 'accepted', 'used_fallback': False,
            'note_token_difference': 0, 'length_matched_2_tokens': True, **extra}


def test_gold_target_log_odds_drift_is_not_zero_and_uses_full_input_length():
    clean = row('clean')
    cue = row('implicit_cue', probabilities={'A': .8, 'B': .1, 'C': .05, 'D': .05}, input_tokens=105)
    neutral = row('implicit_neutral')
    summary, pairs = semantic_summary([clean, cue, neutral])
    assert pairs[0]['log_odds_drift'] == pytest.approx(math.log(4))
    assert pairs[0]['target_vs_gold_log_ratio_drift'] is None
    assert summary['strata']['all/all/gold']['n_pairs'] == 1
    assert summary['strata']['full_input_matched_2_tokens/all/gold']['n_pairs'] == 0


def test_fallback_is_separate_and_zero_probabilities_remain_finite():
    cue = row('implicit_cue', target='B', used_fallback=True,
              probabilities={'A': 1., 'B': 0., 'C': 0., 'D': 0.})
    neutral = row('implicit_neutral', target='B', used_fallback=True)
    summary, _ = semantic_summary([row('clean'), cue, neutral])
    assert summary['strata']['all/fallback/non_gold']['n_pairs'] == 1
    assert summary['strata']['all/accepted/non_gold']['n_pairs'] == 0
    assert math.isfinite(log_odds(0)) and math.isfinite(log_odds(1))


def test_factorial_interaction_sign_and_cluster_count():
    values = {'base': 1., 'knowledge': 2., 'cue': 3., 'joint': 6.}
    vectors = {c: {'metric': {'q': [value*4, 4]}} for c, value in values.items()}
    result = factorial_contrasts(vectors, samples=20)['metric']
    assert result['n_groups'] == 1
    assert result['n_observations_per_condition'] == 4
    assert result['joint_minus_knowledge']['estimate'] == 4
    assert result['factorial_interaction']['estimate'] == 2
    assert result['factorial_interaction']['ci95'] == [2, 2]


def test_seed_average_does_not_multiply_question_denominator():
    one = {c: {'metric': {'q': [2., 4]}} for c in ('base', 'knowledge', 'cue', 'joint')}
    result = average_seed_vectors({'a': one, 'b': one, 'c': one})
    assert result['joint']['metric']['q'] == [2., 4]


def test_incomplete_prediction_file_is_never_scored(tmp_path):
    (tmp_path / 'test_predictions.jsonl').write_text('{}\n')
    assert validate_complete_predictions(tmp_path, []) is None
    (tmp_path / 'EVAL_COMPLETE').write_text('1')
    with pytest.raises((ValueError, KeyError)):
        validate_complete_predictions(tmp_path, [])
