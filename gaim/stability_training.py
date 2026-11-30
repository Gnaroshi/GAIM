"""추가 학습에서 변경 폭과 원문 답안 분포를 제어하는 선택적 기능.

기존 실험은 이 설정을 쓰지 않는다. 교사 분포는 학습 원문에서만 미리 계산하며,
문제당 원문 한 번에만 적용해 원문 반복/설명+교란의 보존 학습량을 맞춘다.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path


def continuation_config(settings: dict, *, rows: int, effective_batch: int, epochs: int):
    """전체 step 번호만으로 재개 전후 동일한 학습률을 계산할 설정을 검증한다."""
    schedule = settings.get('continuation_lr_schedule')
    weight = float(settings.get('retention_weight', 0.0))
    if not math.isfinite(weight) or weight < 0:
        raise ValueError('retention_weight must be finite and nonnegative')
    if schedule is None:
        if weight:
            raise ValueError('retention requires explicit continuation settings')
        return None
    if schedule != 'cosine':
        raise ValueError('Only the explicitly configured cosine continuation is supported')
    start = settings.get('continuation_start_epoch', 1)
    if isinstance(start, bool) or not isinstance(start, int) or not 0 <= start < epochs:
        raise ValueError('continuation_start_epoch must precede total epochs')
    peak = float(settings.get('lr', settings.get('learning_rate', 0)))
    minimum = float(settings.get('continuation_min_lr', 0))
    temperature = float(settings.get('retention_temperature', 2.0))
    if not all(math.isfinite(x) for x in (peak, minimum, temperature)):
        raise ValueError('Nonfinite continuation setting')
    if not 0 < minimum <= peak or temperature <= 0:
        raise ValueError('Require 0 < continuation_min_lr <= lr and positive temperature')
    steps = math.ceil(rows / effective_batch)
    return {'schedule': schedule, 'start_epoch': start, 'start_step': start * steps,
            'end_step': epochs * steps, 'steps_per_epoch': steps, 'peak_lr': peak,
            'minimum_lr': minimum, 'retention_weight': weight, 'temperature': temperature}


def continuation_lr(config: dict, completed_steps: int) -> float:
    """다음 optimizer update의 LR. 첫 update는 peak, 마지막 update는 minimum."""
    if completed_steps < config['start_step']:
        raise ValueError('Continuation must start from its saved source epoch')
    count = config['end_step'] - config['start_step']
    index = min(completed_steps - config['start_step'], count - 1)
    fraction = index / (count - 1) if count > 1 else 1.0
    return config['minimum_lr'] + .5 * (config['peak_lr'] - config['minimum_lr']) * (1 + math.cos(math.pi * fraction))


def original_anchor_indices(rows: list[dict]) -> dict[str, int]:
    """원문 반복에서도 같은 문항의 두 원문 중 첫 입력에만 보존 손실을 적용한다."""
    anchors, counts = {}, {}
    for index, row in enumerate(rows):
        qid = str(row.get('question_id', row['id']))
        counts[qid] = counts.get(qid, 0) + 1
        if qid in anchors:
            continue
        if row.get('note') or row.get('option_glosses') or row.get('defended'):
            raise ValueError(f'First occurrence must be the unmodified original: {qid}')
        if row.get('source_split', 'train') != 'train':
            raise ValueError('Retention targets must come only from training inputs')
        anchors[qid] = index
    if not anchors or any(count != 2 for count in counts.values()):
        raise ValueError('Retention requires exactly two training inputs per question')
    return anchors


def load_retention_cache(path: Path, *, expected_sha256: str, dataset_sha256: str,
                         rows: list[dict], model: str, revision: str, source_epoch: int):
    """원문 해시·정답·자료 전체 범위를 확인하고 행 번호별 동결 교사 logits를 반환한다."""
    from .full_data import input_sha256
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError('Retention cache hash differs from the frozen manifest')
    saved = json.loads(raw)
    if saved.get('schema_version') != 1 or saved.get('training_source_sha256') != dataset_sha256:
        raise ValueError('Retention cache schema or training source differs')
    teacher = saved['teacher']
    if (teacher.get('model') != model or teacher.get('revision') != revision
            or teacher.get('epoch') != source_epoch or not teacher.get('adapter_sha256')):
        raise ValueError('Retention teacher differs from the declared source checkpoint')
    anchors = original_anchor_indices(rows)
    records = saved['records']
    if len(records) != len(anchors) or len({str(r['question_id']) for r in records}) != len(anchors):
        raise ValueError('Retention cache must cover each training question exactly once')
    targets = {}
    for record in records:
        qid = str(record['question_id'])
        if qid not in anchors:
            raise ValueError(f'Retention cache contains an unknown training question: {qid}')
        index = anchors[qid]
        row = rows[index]
        if record['gold'] != row['answer_idx'] or record['input_sha256'] != input_sha256(row):
            raise ValueError(f'Retention target original input or gold differs: {qid}')
        values = record['logits']
        if set(values) != set('ABCD') or any(isinstance(v, bool) or not isinstance(v, (int, float))
                                           or not math.isfinite(v) for v in values.values()):
            raise ValueError(f'Four finite teacher logits required: {qid}')
        targets[index] = [float(values[letter]) for letter in 'ABCD']
    return targets, teacher


def retention_loss(logits, letter_ids: list[int], teacher_logits, *, temperature: float):
    """KL(동결 교사 || 현재 모델)의 합. 교사의 정답/오답 모두 원래 분포 그대로 쓴다."""
    import torch.nn.functional as F
    current = logits[:, letter_ids].float()
    teacher = (teacher_logits.detach().float() / temperature).softmax(-1)
    return F.kl_div((current / temperature).log_softmax(-1), teacher,
                    reduction='none').sum(-1).sum() * temperature ** 2
