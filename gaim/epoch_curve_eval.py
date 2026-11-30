"""Evaluate saved epochs with one frozen base-model load and explicit adapter swaps.

The full frozen test sets are diagnostic curves. Their scores never enter the
weekend study's development-only model-selection rule.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

from .full_data import read_jsonl, write_json, write_jsonl
from .external_medical_eval import MODEL, MODEL_REVISION, messages as external_messages
from .weekend_eval import messages, input_hash, summarize

DATASETS = ('medqa_clean', 'medmcqa', 'mmlu_medical')
COUNTS = {'medqa_clean': 1273, 'medmcqa': 4183, 'mmlu_medical': 1089}
PROTOCOL = 'full_epoch_curves_v1'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True).encode()


def convert_medmcqa(source):
    """문제·선지·정답과 실제 렌더링을 그대로 두고 공통 평가 필드만 더한다."""
    converted = []
    for row in source:
        gold = row.get('answer_idx', row.get('gold'))
        if not isinstance(gold, str) or gold not in 'ABCD' or set(row['options']) != set('ABCD'):
            raise ValueError('Invalid original MedMCQA answer/options')
        item = {**row, 'question_id': row['id'], 'gold': gold, 'answer_idx': gold,
                'kind': 'clean', 'view': 'clean', 'note': '', 'defended': False}
        if encoded(messages(item)) != encoded(external_messages(row, 'medmcqa')):
            raise ValueError('MedMCQA prompt changed during curve conversion')
        converted.append(item)
    return converted


def prepare(root: Path) -> dict:
    """기존 시험 파일을 복사한다. 다운로드·추가 생성·표본 추출은 하지 않는다."""
    destination = root / 'epoch_curves/data'
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / '.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        frozen = read(root / 'eval/manifest.json')
        external = read(root / 'sources/external/manifest.json')
        source_hashes = {'weekend_manifest': sha(root / 'eval/manifest.json'),
                         'external_manifest': sha(root / 'sources/external/manifest.json')}
        manifest_path = destination / 'manifest.json'
        if manifest_path.exists():
            previous = read(manifest_path)
            if previous['source_manifests_sha256'] != source_hashes:
                raise ValueError('Original frozen evaluation sources changed')
            for info in previous['datasets'].values():
                if sha(destination / info['file']) != info['sha256']:
                    raise ValueError('Curve evaluation data changed')
            return previous
        datasets = {}
        for name in DATASETS:
            if name == 'medmcqa':
                info = external['datasets'][name]
                source = root / 'sources/external' / info['cases_file']
                if sha(source) != info['cases_sha256']:
                    raise ValueError('Frozen MedMCQA hash mismatch')
                original = read_jsonl(source)
                cases = convert_medmcqa(original)
                write_jsonl(destination / f'{name}.jsonl', cases)
            else:
                info = frozen['suites'][name]
                source = root / 'eval' / info['file']
                if sha(source) != info['sha256']:
                    raise ValueError(f'Frozen {name} hash mismatch')
                cases = read_jsonl(source)
                shutil.copyfile(source, destination / f'{name}.jsonl')
            if len(cases) != COUNTS[name] or len({x['id'] for x in cases}) != COUNTS[name]:
                raise ValueError(f'Expected all {COUNTS[name]} unique {name} questions')
            datasets[name] = {'file': f'{name}.jsonl', 'sha256': sha(destination / f'{name}.jsonl'),
                              'count': len(cases), 'source_file': str(source), 'source_sha256': sha(source)}
        manifest = {'protocol': PROTOCOL, 'model': MODEL, 'revision': MODEL_REVISION,
                    'source_manifests_sha256': source_hashes, 'datasets': datasets,
                    'purpose': 'Diagnostic full test curves for every requested epoch; no model selection.',
                    'preparation_code_sha256': sha(Path(__file__))}
        write_json(manifest_path, manifest)
        return manifest


def job_spec(root: Path, name: str) -> dict:
    found = [x for x in read(root / 'preparation.json')['jobs'] if x['name'] == name]
    if len(found) != 1:
        raise ValueError(f'Unknown or duplicate training job: {name}')
    return found[0]


def checkpoint(root: Path, job: dict, epoch: int) -> Path:
    if epoch < 1 or epoch > job['epochs']:
        raise ValueError('Requested epoch is outside this training run')
    output = Path(job['output'])
    state = read(output / 'train_state.json')
    if state.get('completed_epochs', 0) < epoch:
        raise ValueError(f'{job["name"]} epoch {epoch} is not yet fully saved')
    adapter = output / f'epoch_{epoch}' / 'adapter'
    for filename in ('adapter_config.json', 'adapter_model.safetensors'):
        if not (adapter / filename).is_file():
            raise ValueError(f'Missing checkpoint file: {adapter / filename}')
    return adapter


def replace_adapter(model, path: Path, expected_config: dict, expected_keys: set[str] | None = None,
                    *, loader=None, setter=None) -> set[str]:
    """base weights를 유지하고 default LoRA의 전체 tensor만 덮어쓴다. merge는 하지 않는다."""
    if read(path / 'adapter_config.json') != expected_config:
        raise ValueError('Adapter architecture changed between epochs')
    if loader is None:
        from safetensors.torch import load_file
        loader = load_file
    if setter is None:
        from peft.utils.save_and_load import set_peft_model_state_dict
        setter = set_peft_model_state_dict
    state = loader(str(path / 'adapter_model.safetensors'), device='cpu')
    keys = set(state)
    if not keys or not all('lora_' in k for k in keys):
        raise ValueError('Expected a complete LoRA-only checkpoint')
    if expected_keys is not None and keys != expected_keys:
        raise ValueError('LoRA checkpoint tensor keys differ across epochs')
    result = setter(model, state, adapter_name='default')
    missing = [key for key in result.missing_keys if 'lora_' in key]
    if missing or result.unexpected_keys:
        raise ValueError(f'Incomplete adapter swap: missing={missing}, unexpected={result.unexpected_keys}')
    model.set_adapter('default')
    model.eval()
    return keys


def validate_saved(saved: list[dict], rows: list[dict], hashes: list[str]) -> None:
    if len(saved) > len(rows):
        raise ValueError('Too many prediction rows')
    for index, record in enumerate(saved):
        row = rows[index]
        if (record['case_index'] != index or record['id'] != row['id']
                or record['gold'] != row['gold'] or record['input_sha256'] != hashes[index]):
            raise ValueError('Prediction prefix differs from frozen inputs')


def score(name: str, output: Path, prepared: dict, model, tokenizer, letters, torch, *,
          batch_size: int, identity: dict) -> dict:
    from .full_train import padded_inputs
    rows, sequences, hashes = prepared['rows'], prepared['sequences'], prepared['input_hashes']
    output.mkdir(parents=True, exist_ok=True)
    identity_path = output / 'identity.json'
    if identity_path.exists() and read(identity_path) != identity:
        raise ValueError('Model/checkpoint/data/scoring identity changed')
    write_json(identity_path, identity)
    prediction_path = output / 'predictions.jsonl'
    saved = read_jsonl(prediction_path) if prediction_path.exists() else []
    validate_saved(saved, rows, hashes)
    complete = output / 'EVAL_COMPLETE'
    if complete.exists():
        summary = read(output / 'summary.json')
        if (len(saved) != len(rows) or int(complete.read_text()) != len(rows)
                or summary['predictions_sha256'] != sha(prediction_path)):
            raise ValueError('Completed evaluation is incomplete or changed')
        return summary
    start, initial, step, current_batch = time.perf_counter(), len(saved), len(saved), batch_size
    write_json(output / 'input_lengths.json', {'count': len(rows), 'min': min(map(len, sequences)),
               'max': max(map(len, sequences)), 'sum': sum(map(len, sequences)), 'truncation': False})
    with prediction_path.open('a') as handle:
        while step < len(rows):
            indices = list(range(step, min(step + current_batch, len(rows))))
            packed = padded_inputs([sequences[i] for i in indices], tokenizer.pad_token_id)
            tensors = {k: torch.tensor(v, device='cuda:0') for k, v in packed.items()}
            logits = None
            try:
                with torch.inference_mode():
                    logits = model(**tensors, logits_to_keep=1, use_cache=False).logits[:, -1, :]
                    probabilities = logits[:, [letters[x] for x in 'ABCD']].float().softmax(-1).cpu().tolist()
            except torch.OutOfMemoryError:
                del tensors, logits
                torch.cuda.empty_cache()
                if current_batch == 1:
                    raise
                current_batch = max(1, current_batch // 2)
                continue
            del tensors, logits
            for index, values in zip(indices, probabilities):
                row = rows[index]
                answer = 'ABCD'[max(range(4), key=values.__getitem__)]
                record = {'case_index': index, 'id': row['id'], 'question_id': row.get('question_id', row['id']),
                          'gold': row['gold'], 'predicted': answer, 'correct': answer == row['gold'],
                          'probabilities': dict(zip('ABCD', values)), 'input_sha256': hashes[index],
                          'input_tokens': len(sequences[index])}
                for key in ('subject', 'category', 'choice_type'):
                    if key in row:
                        record[key] = row[key]
                saved.append(record)
                handle.write(json.dumps(record, ensure_ascii=False) + '\n')
            handle.flush()
            step += len(indices)
            if step % 256 < len(indices) or step == len(rows):
                print(json.dumps({'dataset': name, 'epoch': identity['epoch'], 'completed': step,
                                  'total': len(rows), 'batch_size': current_batch}), flush=True)
    result = {'dataset': name, 'suite': name, 'job': identity['job'], 'epoch': identity['epoch'],
              'condition': identity['condition'], 'lr': identity['lr'], 'seed': identity['seed'],
              'metrics': summarize(saved, name), 'predictions_sha256': sha(prediction_path),
              'evaluated_this_invocation': len(saved) - initial,
              'seconds_this_invocation': round(time.perf_counter() - start, 3),
              'identity_sha256': sha(identity_path)}
    write_json(output / 'summary.json', result)
    complete.write_text(str(len(rows)) + '\n')
    return result


def evaluate(root: Path, name: str, epochs: list[int], gpu: int, *, batch_size: int = 16) -> None:
    if batch_size < 1 or gpu not in (4, 5, 6, 7):
        raise ValueError('Positive batch size and allocated physical GPU 4..7 required')
    if not epochs or len(set(epochs)) != len(epochs):
        raise ValueError('Unique nonempty requested epochs required')
    manifest = prepare(root)
    job = job_spec(root, name)
    adapters = {epoch: checkpoint(root, job, epoch) for epoch in epochs}
    directory = root / 'epoch_curves/evaluations' / name
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.evaluation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        from .full_train import configure_one_gpu, letter_token_ids
        os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        configure_one_gpu({'physical_gpus': {'epoch_curve': gpu}}, 'epoch_curve', str(gpu))
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.set_num_threads(2)
        torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction(.92, 0)
        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION, local_files_only=True)
        tokenizer.padding_side = 'left'
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        base = AutoModelForCausalLM.from_pretrained(MODEL, revision=MODEL_REVISION,
            local_files_only=True, torch_dtype=torch.bfloat16, device_map={'': 'cuda:0'}, attn_implementation='sdpa')
        model = PeftModel.from_pretrained(base, adapters[epochs[0]], is_trainable=False)
        model.eval()
        letters = letter_token_ids(tokenizer)
        data = root / 'epoch_curves/data'
        datasets = {}
        # 모든 epoch에서 같은 입력의 같은 토큰 배열을 재사용한다.
        for dataset, info in manifest['datasets'].items():
            rows = read_jsonl(data / info['file'])
            sequences = [tokenizer.apply_chat_template(messages(r), tokenize=True, add_generation_prompt=True) for r in rows]
            if max(map(len, sequences)) + 1 > model.config.max_position_embeddings:
                raise ValueError('Input exceeds context; original text will not be truncated')
            datasets[dataset] = {'rows': rows, 'sequences': sequences, 'input_hashes': [input_hash(r) for r in rows]}
        expected_config = read(adapters[epochs[0]] / 'adapter_config.json')
        expected_keys = None
        for epoch in epochs:
            adapter = adapters[epoch]
            expected_keys = replace_adapter(model, adapter, expected_config, expected_keys)
            identity = {'protocol': PROTOCOL, 'job': name, 'epoch': epoch, 'condition': job['condition'],
                'lr': job['lr'], 'seed': job['seed'], 'model': MODEL, 'revision': MODEL_REVISION,
                'adapter': str(adapter), 'adapter_sha256': {p.name: sha(p) for p in adapter.glob('*')
                    if p.is_file() and p.suffix in ('.json', '.safetensors')},
                'evaluator_sha256': sha(Path(__file__)), 'data_manifest_sha256': sha(data / 'manifest.json'),
                'prompt_code_sha256': sha(Path(__file__).parent / 'full_data.py'),
                'scoring': 'Original clean inputs, no demonstrations; A/B/C/D next-token normalized logits argmax',
                'adapter_loading': 'Frozen base loaded once; complete default LoRA state replaced, never merged'}
            output = directory / f'epoch_{epoch}'
            results = {}
            for dataset in DATASETS:
                results[dataset] = score(dataset, output / dataset, datasets[dataset], model, tokenizer,
                    letters, torch, batch_size=batch_size, identity={**identity, 'dataset': dataset,
                        'cases_sha256': manifest['datasets'][dataset]['sha256']})
            write_json(output / 'summary.json', {'identity': identity, 'datasets': results})
            write_json(output / 'COMPLETE.json', {'status': 'complete', 'job': name, 'epoch': epoch,
                'datasets': list(DATASETS), 'finished_at': datetime.now(timezone.utc).isoformat()})
            print(json.dumps({'stage': 'epoch_complete', 'job': name, 'epoch': epoch,
                              'accuracies': {k: v['metrics']['accuracy'] for k, v in results.items()}}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--job')
    parser.add_argument('--epochs', nargs='+', type=int, default=list(range(1, 11)))
    parser.add_argument('--gpu', type=int)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    if args.prepare_only:
        print(json.dumps(prepare(root), ensure_ascii=False))
    elif args.job is None or args.gpu is None:
        parser.error('--job and --gpu required for evaluation')
    else:
        evaluate(root, args.job, args.epochs, args.gpu, batch_size=args.batch_size)


if __name__ == '__main__':
    main()
