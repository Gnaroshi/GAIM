"""GPU 0의 보기 내용 권유와 GPU 1의 설명 생성·학습을 독립 실행하고 결과를 저장한다."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

from .full_data import write_json


def now():
    return datetime.now(timezone.utc).isoformat()


def prepare(root: Path, source: Path, ratios: Path) -> dict:
    from .content_opinion import prepare as prepare_content
    from .option_gloss import initialize_generation
    from .full_train import ROOT, file_sha
    root, source, ratios = (path.resolve() for path in (root, source, ratios))
    if root.exists() and any(root.iterdir()):
        raise ValueError('Use a new output directory')
    manifest = prepare_content(source, ratios, root / 'content', gpus=(0, 1))
    # GPU 1에서는 설명 생성을 먼저 수행한다. 권유 조건은 GPU 0에서 순차 실행한다.
    manifest['physical_gpus'] = {arm: 0 for arm in manifest['arms']}
    write_json(root / 'content/experiment.json', manifest)
    initialize_generation(source, root / 'gloss', max_new_tokens=96)
    config = {'created_at': now(), 'source': str(source), 'ratios': str(ratios),
              'content_order': ['content_025', 'content_000', 'content_100', 'content_050', 'content_075'],
              'gloss_order': ['clean', 'gloss_isolated', 'gloss_contrast', 'gloss_transfer'],
              'physical_gpus': {'content': 0, 'gloss': 1}, 'epochs': 2,
              'generation': {'batch_size': 32, 'max_new_tokens': 96},
              'code_sha256': {str(path.relative_to(ROOT)): file_sha(path)
                             for path in sorted((ROOT / 'gaim').glob('*.py'))}}
    write_json(root / 'pipeline.json', config)
    return config


def reference_evaluation(experiment: Path, output: Path, gpu: int, adapter: Path | None):
    """기존 학습 가중치를 그대로 새 공통 시험 입력에 적용한다. 가중치를 갱신하지 않는다."""
    from .full_train import (configure_one_gpu, evaluate, letter_token_ids,
                             padded_inputs, file_sha)
    manifest = json.loads((experiment / 'experiment.json').read_text())
    configure_one_gpu({'physical_gpus': {'reference': gpu}}, 'reference', str(gpu))
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.92, 0)
    output.mkdir(parents=True, exist_ok=True)
    identity = {'model': manifest['model'], 'revision': manifest['revision'],
                'adapter': str(adapter) if adapter else None,
                'cases_sha256': file_sha(experiment / 'evaluation/test_cases.jsonl')}
    if adapter:
        identity['adapter_sha256'] = {path.name: file_sha(path) for path in sorted(adapter.glob('*'))
                                      if path.is_file() and path.suffix in ('.json', '.safetensors')}
    metadata = output / 'reference.json'
    if metadata.exists() and json.loads(metadata.read_text()) != identity:
        raise ValueError('Reference model or inputs changed; use a new output path')
    write_json(metadata, identity)
    if (output / 'EVAL_COMPLETE').exists():
        return
    tokenizer = AutoTokenizer.from_pretrained(manifest['model'], revision=manifest['revision'], local_files_only=True)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(manifest['model'], revision=manifest['revision'],
        local_files_only=True, torch_dtype=torch.bfloat16, device_map={'': 'cuda:0'}, attn_implementation='sdpa')
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.eval()
    def tensors(indices, sequences):
        packed = padded_inputs([sequences[index] for index in indices], tokenizer.pad_token_id)
        return {key: torch.tensor(value, dtype=torch.long, device='cuda:0') for key, value in packed.items()}
    evaluate(model, tokenizer, letter_token_ids(tokenizer), experiment / 'evaluation/test_cases.jsonl',
             output, int(model.config.max_position_embeddings), 16, tensors, torch)


def report(root):
    from .semantic_report import report as render_report
    render_report(root)


def run(root: Path, gpu: int):
    from .full_pipeline import wait_for_gpu
    root = root.resolve()
    config = json.loads((root / 'pipeline.json').read_text())
    if gpu not in (0, 1):
        raise ValueError('This experiment is allocated physical GPU 0 or 1')
    logs = root / 'logs'
    logs.mkdir(exist_ok=True)
    jobs = root / 'jobs'
    jobs.mkdir(exist_ok=True)
    source, ratios = Path(config['source']), Path(config['ratios'])
    python = sys.executable

    def job(name, arguments, complete):
        if complete.exists():
            print(f'[GPU {gpu}] {name}: already complete', flush=True)
            return True
        wait_for_gpu(gpu)
        state = {'status': 'running', 'gpu': gpu, 'started_at': now(), 'command': arguments}
        write_json(jobs / f'{name}.json', state)
        print(f'[GPU {gpu}] {name}: started; log={logs / (name + ".log")}', flush=True)
        start = time.perf_counter()
        with (logs / f'{name}.log').open('a') as handle:
            child = subprocess.Popen(arguments, stdout=handle, stderr=subprocess.STDOUT)
            try:
                code = child.wait()
            except BaseException:
                child.terminate()
                child.wait()
                state.update(status='interrupted', finished_at=now())
                write_json(jobs / f'{name}.json', state)
                raise
        success = code == 0 and complete.exists()
        state.update(status='complete' if success else 'failed', exit_code=code,
                     finished_at=now(), execution_seconds=round(time.perf_counter() - start, 3))
        write_json(jobs / f'{name}.json', state)
        report(root)
        print(f'[GPU {gpu}] {name}: {state["status"]}', flush=True)
        return success

    def training(experiment, arm):
        return job(f'{experiment.name}_{arm}', [python, '-u', '-m', 'gaim.full_train',
                   '--experiment', str(experiment), '--arm', arm, '--gpu', str(gpu)],
                   experiment / 'arms' / arm / 'EVAL_COMPLETE')

    def reference(experiment, name, adapter=None):
        output = experiment / 'references' / name
        command = [python, '-u', '-m', 'gaim.semantic_pipeline', 'evaluate', '--experiment', str(experiment),
                   '--output', str(output), '--gpu', str(gpu)]
        if adapter:
            command += ['--adapter', str(adapter)]
        return job(f'{experiment.name}_ref_{name}', command, output / 'EVAL_COMPLETE')

    # 같은 실험의 GPU 작업을 중복 실행하지 않도록 worker별 잠금을 둔다.
    with (root / f'.gpu{gpu}.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        results = []
        if gpu == 0:
            experiment = root / 'content'
            for arm in config['content_order']:
                results.append(training(experiment, arm))
            results.append(reference(experiment, 'public'))
            results.append(reference(experiment, 'clean_2ep', source / 'arms/clean/adapter'))
            for percent in (0, 25, 50, 75, 100):
                results.append(reference(experiment, f'letter_{percent:03d}',
                                         ratios / f'arms/ratio_{percent:03d}/adapter'))
        else:
            experiment = root / 'gloss'
            generated = job('gloss_generate', [python, '-u', '-m', 'gaim.option_gloss', 'all',
                '--source-dir', str(source), '--output', str(experiment), '--gpu', '1',
                '--batch-size', str(config['generation']['batch_size']),
                '--max-new-tokens', str(config['generation']['max_new_tokens'])], experiment / 'experiment.json')
            if not generated:
                raise RuntimeError('Definition generation failed; see logs/gloss_generate.log')
            for arm in config['gloss_order']:
                results.append(training(experiment, arm))
            results.append(reference(experiment, 'public'))
            results.append(reference(experiment, 'old_clean_2ep', source / 'arms/clean/adapter'))
        report(root)
        if not all(results):
            raise RuntimeError('Some jobs failed; completed results were preserved; inspect jobs/*.json')
        print(f'[GPU {gpu}] all assigned experiments complete: {root / "RESULTS_KO.md"}', flush=True)


def main():
    def stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--run-root', type=Path, required=True)
    prep.add_argument('--source-dir', type=Path, required=True)
    prep.add_argument('--ratio-dir', type=Path, required=True)
    worker = sub.add_parser('run')
    worker.add_argument('--run-root', type=Path, required=True)
    worker.add_argument('--gpu', type=int, required=True)
    evaluator = sub.add_parser('evaluate')
    evaluator.add_argument('--experiment', type=Path, required=True)
    evaluator.add_argument('--output', type=Path, required=True)
    evaluator.add_argument('--gpu', type=int, required=True)
    evaluator.add_argument('--adapter', type=Path)
    args = parser.parse_args()
    if args.command == 'prepare':
        print(json.dumps(prepare(args.run_root, args.source_dir, args.ratio_dir), ensure_ascii=False, indent=2))
    elif args.command == 'run':
        run(args.run_root, args.gpu)
    else:
        reference_evaluation(args.experiment, args.output, args.gpu, args.adapter)


if __name__ == '__main__':
    main()
