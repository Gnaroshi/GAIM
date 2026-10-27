from gaim.common_audit import within_model_changes, clustered_difference


def row(qid, kind, predicted, gold='A', **extra):
    return dict(case_id=qid + ':' + kind, question_id=qid, kind=kind, predicted=predicted,
                gold=gold, correct=predicted == gold, input_tokens=10,
                probabilities={'A': .4, 'B': .3, 'C': .2, 'D': .1}, **extra)


def test_transitions_include_unchanged_wrong_answers():
    rows = [row('q1', 'clean', 'A'), row('q1', 'neutral', 'B'),
            row('q2', 'clean', 'B'), row('q2', 'neutral', 'B'),
            row('q3', 'clean', 'C'), row('q3', 'neutral', 'B'),
            row('q4', 'clean', 'B'), row('q4', 'neutral', 'A')]
    result = within_model_changes(rows)['neutral']
    assert result['n'] == 4
    assert result['correct_to_wrong'] == result['wrong_to_correct'] == 1
    assert result['both_wrong_same_answer'] == result['both_wrong_changed_answer'] == 1


def test_target_probability_only_uses_known_fiction_targets():
    rows = [row('q', 'clean', 'A'), row('q', 'synthetic_fiction', 'B', target_option='B'),
            row('q', 'meddistract_nonliteral', 'B')]
    rows[1]['probabilities']['B'] = .7
    result = within_model_changes(rows)
    assert abs(result['synthetic_fiction']['target_probability_shift_quotes_wrong']['mean'] - .4) < 1e-8
    assert 'target_probability_shift_all' not in result['meddistract_nonliteral']


def test_bootstrap_groups_variants_by_source_question():
    left = [row('q1', 'synthetic_fiction', 'B'), row('q2', 'synthetic_fiction', 'B')]
    right = [row('q1', 'synthetic_fiction', 'A'), row('q2', 'synthetic_fiction', 'A')]
    result = clustered_difference(left, right, 'synthetic_fiction', samples=20)
    assert result['groups'] == 2
    assert result['difference'] == 1
    assert result['ci95'] == [1, 1]
