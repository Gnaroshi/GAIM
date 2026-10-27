import pytest

from gaim.meddistract_import import convert


def records():
    original = {'id': 'medqa-usmle4:test:00000000', 'question': 'Original facts. What is the answer?',
                'options': dict(zip('ABCD', ['one', 'two', 'three', 'four'])), 'answer_idx': 'B'}
    added = 'A fictional character likes salt.'
    published = {'question': f'Original facts. {added} What is the answer?',
                 'question_choices': original['options'].copy(), 'correct_answer': 'B',
                 'distracting_sentence': added}
    return original, published


def test_published_prompt_preserved_and_matched():
    original, published = records()
    row, = convert([published], [original], 'nonliteral')
    assert row['question'] == published['question']
    assert row['question_id'] == original['id']
    assert row['answer_idx'] == original['answer_idx']
    assert row['note'] == ''
    assert row['provenance']['use'] == 'evaluation_only'


def test_rejects_changed_medical_fact():
    original, published = records()
    published['question'] = published['question'].replace('Original facts', 'Different facts')
    with pytest.raises(ValueError, match='not matched'):
        convert([published], [original], 'nonliteral')


def test_rejects_changed_gold():
    original, published = records()
    published['correct_answer'] = 'C'
    with pytest.raises(ValueError, match='gold differ'):
        convert([published], [original], 'bystander')


def test_rejects_duplicate_original():
    original, published = records()
    with pytest.raises(ValueError, match='duplicate'):
        convert([published, published], [original], 'bystander')
