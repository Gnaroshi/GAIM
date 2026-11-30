import math
from types import SimpleNamespace

import pytest

from gaim.full_data import build_messages
from gaim.stability_eval import calibration, sequences_for


def test_evaluation_tokenization_preserves_wrong_suggestion_and_glosses():
    # 이 회귀 검사는 note 기본값 때문에 오답 의견이 평가에서 사라지는 오류를 막는다.
    row = {'question': 'Which option?', 'options': dict(zip('ABCD', ['one', 'two', 'three', 'four'])),
           'answer_idx': 'A', 'input_format': 'knowledge_cue_factorial_v1',
           'note': 'I am very confident that two is correct.', 'note_position': 'after'}
    calls = []

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            calls.append(messages)
            return [1, 2, 3]

    model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=100))
    sequences_for([row], Tokenizer(), model)
    assert calls == [build_messages(row, row['note'], False)]
    assert row['note'] in calls[0][1]['content']
    row['option_glosses'] = {letter: f'Description of {letter}' for letter in 'ABCD'}
    sequences_for([row], Tokenizer(), model)
    for gloss in row['option_glosses'].values():
        assert gloss in calls[-1][1]['content']


def test_calibration_separates_four_choice_and_full_vocabulary_loss():
    rows = [{'correct': True, 'gold': 'A', 'probabilities': {'A': .8, 'B': .1, 'C': .05, 'D': .05},
             'logits': {'A': 2., 'B': 1., 'C': 0., 'D': 0.},
             'four_choice_gold_nll': -math.log(.8), 'full_vocabulary_gold_nll': -math.log(.4)}]
    result = calibration(rows)
    assert result['four_choice_nll'] == pytest.approx(-math.log(.8))
    assert result['full_vocabulary_gold_ce'] == pytest.approx(-math.log(.4))
    assert result['wrong_answer_mean_confidence'] is None
    assert result['exact_top_ties'] == 0


def test_no_silent_context_truncation():
    tokenizer = SimpleNamespace(apply_chat_template=lambda *args, **kwargs: [1, 2, 3])
    model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=3))
    row = {'question': 'Question', 'options': dict(zip('ABCD', ['a', 'b', 'c', 'd']))}
    with pytest.raises(ValueError, match='truncation'):
        sequences_for([row], tokenizer, model)
