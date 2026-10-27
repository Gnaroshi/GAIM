"""공개 clone에 개인 검토 기록이 없어도 실행 계획을 만들 수 있다."""
import json

from gaim import factorial_data, factorial_pipeline


def test_prepare_without_private_review(tmp_path, monkeypatch):
    docs = tmp_path / 'docs'
    docs.mkdir()
    for filename in ('EXPERIMENT_V2_20261023_KO.md', 'EXPERIMENT_V3_20261023_KO.md'):
        (docs / filename).write_text('Fixture public design')
    monkeypatch.setattr(factorial_pipeline, 'ROOT', tmp_path)
    monkeypatch.setattr(factorial_data, 'initialize', lambda *args, **kwargs: None)
    monkeypatch.setattr(factorial_pipeline, 'report', lambda *args: None)
    output = tmp_path / 'output'
    config = factorial_pipeline.prepare(output, tmp_path / 'source', tmp_path / 'gloss',
                                        tmp_path / 'common', tmp_path / 'external')
    assert config['review_sha256'] is None
    assert config['design_sha256']
    assert json.loads((output / 'pipeline.json').read_text()) == config
    plan = json.loads((output / 'plan.json').read_text())
    assert set(plan['gpu_jobs']) == {'4', '5', '6', '7'}
