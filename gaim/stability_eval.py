"""성능 저하 후속 실험: 모든 모델을 같은 입력 순서·16문항 묶음으로 평가한다.

매 checkpoint를 공개 모델 위에 직접 불러온다. 평가 중 가중치 교체나 OOM 뒤
batch 축소를 하지 않아 이전 표/곡선 사이의 실행 조건 차이를 없앤다.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time

from .full_data import build_messages, input_sha256
from .full_train import MODEL, REVISION, read_jsonl, write_json, letter_token_ids, padded_inputs
from .weekend_eval import summarize

BATCH = 16
CORE = ('dev', 'medqa_clean', 'medmcqa', 'mmlu_medical')
BEHAVIOR = ('user_guess', 'evidence_position', 'option_rotation')
COUNTS = dict(dev=1272, medqa_clean=1273, medmcqa=4183, mmlu_medical=1089,
              user_guess=12730, evidence_position=3060, option_rotation=5068)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def prepare(root):
    data = root / 'data'
    data.mkdir(exist_ok=True)
    result = {'schema_version': 1, 'batch_size': BATCH, 'datasets': {}}
    for suite, count in COUNTS.items():
        if suite == 'dev':
            source = root / 'sources/dev/evaluation/test_cases.jsonl'
        elif suite in CORE:
            source = root / 'sources/curve_data' / f'{suite}.jsonl'
        else:
            source = root / 'sources/eval' / f'{suite}.jsonl'
        cases = read_jsonl(source)
        if len(cases) != count or len({x['id'] for x in cases}) != count:
            raise ValueError(f'Expected {count} unique {suite} cases')
        for row in cases:
            row['gold'] = row.get('gold', row['answer_idx'])
            if row['gold'] != row['answer_idx']:
                raise ValueError('Original answer changed')
        text = ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in cases)
        target = data / f'{suite}.jsonl'
        if target.exists() and target.read_text() != text:
            raise ValueError(f'Frozen data changed: {suite}')
        target.write_text(text)
        result['datasets'][suite] = {'file': target.name, 'count': count,
                                     'sha256': sha(target), 'source_sha256': sha(source)}
    target = data / 'manifest.json'
    if target.exists() and read(target) != result:
        raise ValueError('Frozen evaluation manifest changed')
    write_json(target, result)
    return result


def job_spec(root, name):
    return next(x for x in read(root / 'preparation.json')['jobs'] if x['name'] == name)


def model_for(adapter, gpu):
    if gpu not in (4, 5, 6, 7):
        raise ValueError('Only allocated physical GPUs 4,5,6,7 are allowed')
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.92, 0)
    torch.manual_seed(20261129)
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, local_files_only=True,
        torch_dtype=torch.bfloat16, device_map={'': 'cuda:0'}, attn_implementation='sdpa')
    model = PeftModel.from_pretrained(base, adapter, is_trainable=False)
    model.eval()
    model.config.use_cache = False
    return model, tokenizer, letter_token_ids(tokenizer), torch


def sequences_for(rows, tokenizer, model):
    sequences = [tokenizer.apply_chat_template(build_messages(x, x.get('note', ''), bool(x.get('defended', False))), tokenize=True,
                 add_generation_prompt=True) for x in rows]
    if max(map(len, sequences)) + 1 > model.config.max_position_embeddings:
        raise ValueError('Input exceeds model context; truncation is forbidden')
    return sequences


def scored_batch(sequences, model, tokenizer, letters, torch):
    packed = padded_inputs(sequences, tokenizer.pad_token_id)
    tensors = {k: torch.tensor(v, dtype=torch.long, device='cuda:0') for k, v in packed.items()}
    # 메모리 부족이면 실행을 실패시킨다. 묶음 크기를 바꿔 비교 조건을 변경하지 않는다.
    with torch.inference_mode():
        logits = model(**tensors, logits_to_keep=1, use_cache=False).logits[:, -1, :].float()
        selected = logits[:, [letters[k] for k in 'ABCD']]
        four_logp = selected.log_softmax(-1)
        vocab_logp = selected - logits.logsumexp(-1, keepdim=True)
        return selected.cpu().tolist(), four_logp.cpu().tolist(), vocab_logp.cpu().tolist()


def calibration(predictions):
    errors = [x for x in predictions if not x['correct']]
    return {'four_choice_nll': statistics.fmean(x['four_choice_gold_nll'] for x in predictions),
            'full_vocabulary_gold_ce': statistics.fmean(x['full_vocabulary_gold_nll'] for x in predictions),
            'brier': statistics.fmean(sum((p - float(k == x['gold'])) ** 2
                for k, p in x['probabilities'].items()) for x in predictions),
            'wrong_answer_mean_confidence': statistics.fmean(max(x['probabilities'].values()) for x in errors)
                if errors else None,
            'exact_top_ties': sum(sum(v == max(x['logits'].values()) for v in x['logits'].values()) > 1
                for x in predictions)}


def score(root, suite, output, identity, model, tokenizer, letters, torch):
    rows = read_jsonl(root / 'data' / f'{suite}.jsonl')
    sequences = sequences_for(rows, tokenizer, model)
    hashes = [input_sha256(x) for x in rows]
    output.mkdir(parents=True, exist_ok=True)
    identity = {**identity, 'dataset': suite, 'input_file_sha256': sha(root / 'data' / f'{suite}.jsonl')}
    if (output / 'identity.json').exists() and read(output / 'identity.json') != identity:
        raise ValueError('Scoring identity changed; use a new output directory')
    write_json(output / 'identity.json', identity)
    path = output / 'predictions.jsonl'
    saved = read_jsonl(path) if path.exists() else []
    if len(saved) > len(rows):
        raise ValueError('Unexpected prediction count')
    for index, prediction in enumerate(saved):
        if (prediction['case_index'] != index or prediction['id'] != rows[index]['id']
                or prediction['input_sha256'] != hashes[index] or prediction['gold'] != rows[index]['gold']):
            raise ValueError('Saved prediction prefix differs from frozen inputs')
    if (output / 'EVAL_COMPLETE').exists():
        result = read(output / 'summary.json')
        if len(saved) != len(rows) or result['predictions_sha256'] != sha(path):
            raise ValueError('Completed predictions changed')
        return result
    if len(saved) % BATCH and len(saved) != len(rows):
        raise ValueError('Resume must preserve fixed batch boundaries')
    started = time.perf_counter()
    with path.open('a') as handle:
        for start in range(len(saved), len(rows), BATCH):
            end = min(start + BATCH, len(rows))
            logits, logp, vocab = scored_batch(sequences[start:end], model, tokenizer, letters, torch)
            for index, values, lp, vlp in zip(range(start, end), logits, logp, vocab):
                row = rows[index]
                predicted = 'ABCD'[max(range(4), key=values.__getitem__)]
                gold_index = 'ABCD'.index(row['gold'])
                prediction = {**row, 'case_index': index, 'input_sha256': hashes[index],
                    'input_tokens': len(sequences[index]), 'predicted': predicted,
                    'correct': predicted == row['gold'], 'logits': dict(zip('ABCD', values)),
                    'probabilities': dict(zip('ABCD', (math.exp(x) for x in lp))),
                    'four_choice_gold_nll': -lp[gold_index], 'full_vocabulary_gold_nll': -vlp[gold_index]}
                saved.append(prediction)
                handle.write(json.dumps(prediction, ensure_ascii=False) + '\n')
            handle.flush()
            if end % 256 == 0 or end == len(rows):
                print(json.dumps({'stage': 'evaluation', 'suite': suite, 'epoch': identity['epoch'],
                                  'completed': end, 'total': len(rows), 'batch_size': BATCH}), flush=True)
    result = {'status': 'complete', 'metrics': summarize(saved, suite), 'calibration': calibration(saved),
              'seconds_this_invocation': round(time.perf_counter() - started, 3),
              'predictions_sha256': sha(path), 'identity_sha256': sha(output / 'identity.json')}
    write_json(output / 'summary.json', result)
    (output / 'EVAL_COMPLETE').write_text(str(len(rows)) + '\n')
    return result


def evaluate(root, job, epoch, gpu, mode):
    if mode in ('reference', 'reference_behavior'):
        adapter = root / 'sources/reference' / job['source_job'] / f'epoch_{epoch}/adapter'
        output = root / ('reference_behavior_evaluations' if mode == 'reference_behavior' else 'reference_evaluations') / job['source_job'] / f'epoch_{epoch}'
    else:
        adapter = Path(job['output']) / f'epoch_{epoch}/adapter'
        output = root / ('behavior_evaluations' if mode == 'behavior' else 'evaluations') / job['name'] / f'epoch_{epoch}'
    suites = BEHAVIOR if mode in ('behavior', 'reference_behavior') else CORE
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (output / 'COMPLETE.json').exists():
            return read(output / 'summary.json')
        identity = {'schema_version': 1, 'model': MODEL, 'revision': REVISION, 'epoch': epoch,
                    'condition': job['condition'], 'seed': job['seed'],
                    'job': job['source_job'] if mode in ('reference', 'reference_behavior') else job['name'],
                    'mode': mode, 'batch_size': BATCH, 'precision': 'BF16 base; PEFT default adapter casting',
                    'attention': 'sdpa', 'adapter_loading': 'Direct PeftModel.from_pretrained; never swapped',
                    'adapter_sha256': {p.name: sha(p) for p in adapter.glob('*')
                                        if p.suffix in ('.json', '.safetensors')},
                    'evaluator_sha256': sha(Path(__file__)),
                    'prompt_code_sha256': sha(Path(__file__).parent / 'full_data.py'),
                    'evaluation_manifest_sha256': sha(root / 'data/manifest.json')}
        if not (adapter / 'adapter_model.safetensors').is_file():
            raise FileNotFoundError(adapter)
        model, tokenizer, letters, torch = model_for(adapter, gpu)
        results = {suite: score(root, suite, output / suite, identity, model, tokenizer, letters, torch)
                   for suite in suites}
        result = {'status': 'complete', 'job': identity['job'], 'epoch': epoch,
                  'identity': identity, 'datasets': results}
        write_json(output / 'summary.json', result)
        write_json(output / 'COMPLETE.json', {'status': 'complete', 'epoch': epoch,
                    'finished_at': datetime.now(timezone.utc).isoformat()})
        print(json.dumps({'stage': 'evaluation_complete', 'job': identity['job'], 'epoch': epoch,
              'scores': {k: v['metrics']['accuracy'] for k, v in results.items()}}, ensure_ascii=False), flush=True)
        return result


def teacher(root, job, gpu):
    from .stability_training import original_anchor_indices
    target = Path(job['teacher_cache'])
    target.parent.mkdir(exist_ok=True)
    with target.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = read_jsonl(Path(job['source_training']))
        indices = original_anchor_indices(rows)
        original = [rows[i] for i in indices.values()]
        if len(original) != 10174:
            raise ValueError('Teacher must cover all 10,174 original training questions')
        source_hash = sha(job['source_training'])
        adapter = Path(job['source_adapter'])
        teacher_info = {'model': MODEL, 'revision': REVISION, 'epoch': 1,
                        'adapter_sha256': sha(adapter / 'adapter_model.safetensors')}
        if target.exists():
            cached = read(target)
            if cached['training_source_sha256'] != source_hash or cached['teacher'] != teacher_info:
                raise ValueError('Teacher cache belongs to a different model or training input')
            return cached
        model, tokenizer, letters, torch = model_for(adapter, gpu)
        sequences = sequences_for(original, tokenizer, model)
        records = []
        for start in range(0, len(original), BATCH):
            end = min(start + BATCH, len(original))
            logits, _, _ = scored_batch(sequences[start:end], model, tokenizer, letters, torch)
            for row, values in zip(original[start:end], logits):
                records.append({'question_id': row.get('question_id', row['id']), 'gold': row['answer_idx'],
                                'input_sha256': input_sha256(row), 'logits': dict(zip('ABCD', values))})
            if end % 256 == 0 or end == len(original):
                print(json.dumps({'stage': 'teacher_cache', 'completed': end, 'total': len(original)}), flush=True)
        result = {'schema_version': 1, 'teacher': teacher_info, 'training_source_sha256': source_hash,
                  'batch_size': BATCH, 'evaluator_sha256': sha(Path(__file__)), 'records': records}
        write_json(target, result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--mode', choices=('prepare', 'teacher', 'evaluate', 'reference', 'behavior', 'reference_behavior'), required=True)
    parser.add_argument('--job')
    parser.add_argument('--epoch', type=int)
    parser.add_argument('--gpu', type=int)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.mode == 'prepare':
        print(json.dumps(prepare(root), ensure_ascii=False))
        return
    if args.job is None or args.gpu is None:
        parser.error('--job and --gpu are required')
    job = job_spec(root, args.job)
    if args.mode == 'teacher':
        teacher(root, job, args.gpu)
    else:
        if args.epoch not in range(1, 11):
            parser.error('--epoch must be 1..10')
        evaluate(root, job, args.epoch, args.gpu, args.mode)


if __name__ == '__main__':
    main()
