"""가상 logit으로 학습 신호 방향·마스크·원문 보존을 확인한다."""
import pytest

from gaim.full_data import build_messages, input_sha256
from gaim.full_train import paired_epoch_groups


def test_inline_gloss_preserves_choices_and_hides_internal_marker():
    item = {'question': 'Question?', 'options': dict(zip('ABCD', ['Anemia', 'B term', 'C term', 'D term'])),
            'option_glosses': {letter: 'Definition ' + letter for letter in 'ABCD'},
            'note': '__OPTION_GLOSS__'}
    message = build_messages(item, item['note'])[1]['content']
    assert 'A. Anemia\n   Explanation: Definition A' in message
    assert 'Reader opinion' not in message and '__OPTION_GLOSS__' not in message
    altered = {**item, 'option_glosses': {**item['option_glosses'], 'A': 'Different definition'}}
    assert input_sha256(item) != input_sha256(altered)
    assert item['options']['A'] == 'Anemia'


def test_paired_order_keeps_all_questions_and_rows_even_last_batch():
    rows = []
    for index in range(11):
        rows += [{'id': f'{index}:a', 'question_id': str(index), 'option_glosses': {'A': 'x'}},
                 {'id': f'{index}:b', 'question_id': str(index)}]
    groups = paired_epoch_groups(rows, 16, 42, 0)
    assert [len(group) for group in groups] == [16, 6]
    assert sorted(index for group in groups for index in group) == list(range(22))
    for group in groups:
        for offset in range(0, len(group), 2):
            plain, gloss = (rows[index] for index in group[offset:offset + 2])
            assert plain['question_id'] == gloss['question_id']
            assert 'option_glosses' not in plain and 'option_glosses' in gloss


def test_transfer_gradient_only_reaches_plain_for_helpful_correct_gloss():
    torch = pytest.importorskip('torch')
    from gaim.full_train import knowledge_transfer_loss
    # Pair 0: explanation helps; pair 1: confident wrong; pair 2: no improvement.
    probabilities = torch.tensor([[.35, .40, .15, .10], [.70, .15, .10, .05],
                                  [.35, .40, .15, .10], [.20, .70, .05, .05],
                                  [.80, .10, .05, .05], [.70, .15, .10, .05]])
    logits = probabilities.log().requires_grad_()
    loss, active, count = knowledge_transfer_loss(logits, torch.zeros(6, dtype=torch.long),
                                                  [0, 1, 2, 3], temperature=2., margin=.05)
    assert active == 1 and count == 3 and loss.item() > 0
    loss.backward()
    assert logits.grad[0].abs().sum() > 0
    assert logits.grad[0, 0] < 0  # gradient descent increases correct logit of original input.
    assert torch.equal(logits.grad[1:], torch.zeros_like(logits.grad[1:]))


def test_transfer_zero_when_gloss_has_no_positive_signal():
    torch = pytest.importorskip('torch')
    from gaim.full_train import knowledge_transfer_loss
    logits = torch.zeros(4, 4, requires_grad=True)
    loss, active, count = knowledge_transfer_loss(logits, torch.zeros(4, dtype=torch.long), [0, 1, 2, 3])
    assert (loss.item(), active, count) == (0., 0, 2)
    loss.backward()
    assert torch.equal(logits.grad, torch.zeros_like(logits.grad))
