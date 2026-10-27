"""sd1에서 복사한 기록을 보존하고 sd2 두 GPU의 독립 실행 계획을 만든다."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(repo: Path, suffix: str):
    repo = repo.resolve()
    old_semantic = repo / 'runs/option_semantics_20261019_ep2'
    old_routing = repo / 'runs/source_routing_20261020_ep2'
    semantic = old_semantic.with_name(old_semantic.name + '_' + suffix)
    routing = old_routing.with_name(old_routing.name + '_' + suffix)
    queue = repo / ('runs/resume_' + suffix)
    for path in (semantic, routing, queue):
        if path.exists():
            raise FileExistsError(f'새 실행 경로가 필요합니다: {path}')
    for src, dst in ((old_semantic, semantic), (old_routing, routing)):
        subprocess.run(['cp', '-a', '--reflink=auto', str(src), str(dst)], check=True)
    queue.mkdir(parents=True)
    timestamp = datetime.now(timezone.utc).isoformat()
    runtime = {name: importlib.metadata.version(name)
               for name in ('torch', 'transformers', 'peft', 'accelerate')}
    migrations = []
    assignments = [(semantic / 'content', {'content_075': 0}),
                   (semantic / 'gloss', {'gloss_transfer': 6}),
                   (routing, {'clean': 0, 'medical_augmentation': 6})]
    for experiment, arms in assignments:
        manifest_path = experiment / 'experiment.json'
        manifest = read(manifest_path)
        original_hash = sha(manifest_path)
        write(experiment / 'migration/sd1_experiment.json', manifest)
        for arm, gpu in arms.items():
            manifest['physical_gpus'][arm] = gpu
        # 데이터와 학습 방법은 보존하고 실행 위치 변경만 별도로 기록한다.
        manifest['execution_migration'] = {
            'timestamp': timestamp, 'source_host': 'sd1', 'destination_host': 'sd2',
            'source_experiment_sha256': original_hash,
            'pending_arm_gpus': arms, 'effective_batch_unchanged': 16,
            'destination_runtime': runtime,
            'note': 'Completed artifacts were copied unchanged. Pending arms resume at the last saved epoch; microbatch is re-probed on the new GPU.'}
        write(manifest_path, manifest)
        new_hash = sha(manifest_path)
        for arm, gpu in arms.items():
            folder = experiment / 'arms' / arm
            if (folder / 'EVAL_COMPLETE').exists():
                continue
            state_path = folder / 'train_state.json'
            state = read(state_path)
            if state['signature']['experiment_sha256'] != original_hash:
                raise ValueError(f'원래 manifest와 저장 상태가 다릅니다: {arm}')
            if state['signature']['dataset_sha256'] != sha(experiment / 'training' / (arm + '.jsonl')):
                raise ValueError(f'학습 입력이 저장 상태와 다릅니다: {arm}')
            write(folder / 'migration/sd1_train_state.json', state)
            completed = state.get('completed_epochs', 0)
            if completed:
                checkpoint = folder / f'epoch_{completed}'
                if not (checkpoint / 'optimizer.pt').exists() or not (checkpoint / 'adapter/adapter_model.safetensors').exists():
                    raise ValueError(f'이어 학습할 체크포인트가 없습니다: {arm}')
            old_signature = deepcopy(state['signature'])
            state['signature'].update(experiment_sha256=new_hash, physical_gpu=str(gpu))
            state.update(microbatch=0, status='prepared_for_resume', batch_probes=[])
            state['execution_migration'] = {
                'timestamp': timestamp, 'source_host': 'sd1', 'destination_host': 'sd2',
                'source_signature': old_signature, 'resume_from_completed_epoch': completed}
            write(state_path, state)
            # 중단된 epoch의 진행 로그와 새 시도의 시간을 섞지 않는다.
            progress = folder / 'progress.jsonl'
            if progress.exists():
                progress.rename(folder / 'migration/sd1_progress.jsonl')
            migrations.append({'experiment': str(experiment.relative_to(repo)),
                               'arm': arm, 'gpu': gpu, 'resume_completed_epochs': completed})

    python = str(repo / '.venv/bin/python')
    jobs = {'0': [], '6': []}

    def add(gpu, experiment, arm=None, reference=None, adapter=None):
        is_routing = experiment == routing
        report_root = routing if is_routing else semantic
        report_module = 'gaim.routing_report' if is_routing else 'gaim.semantic_report'
        if arm:
            output = experiment / 'arms' / arm
            command = [python, '-u', '-m', 'gaim.full_train', '--experiment', str(experiment),
                       '--arm', arm, '--gpu', str(gpu)]
            job_name = arm if is_routing else experiment.name + '_' + arm
        else:
            output = experiment / 'references' / reference
            command = [python, '-u', '-m', 'gaim.semantic_pipeline', 'evaluate',
                       '--experiment', str(experiment), '--output', str(output), '--gpu', str(gpu)]
            if adapter:
                command += ['--adapter', str(adapter)]
            job_name = ('ref_' if is_routing else experiment.name + '_ref_') + reference
        state_path = report_root / 'jobs' / (job_name + '.json')
        if state_path.exists() and not (output / 'EVAL_COMPLETE').exists():
            write(report_root / 'migration/sd1_jobs' / state_path.name, read(state_path))
            write(state_path, {'status': 'queued', 'gpu': gpu, 'host': 'sd2'})
        jobs[str(gpu)].append({
            'name': ('routing_' if is_routing else 'semantics_') + job_name,
            'command': command, 'complete': str(output / 'EVAL_COMPLETE'),
            'state_path': str(state_path),
            'log_path': str(report_root / 'logs' / (job_name + '_sd2.log')),
            'report_command': [python, '-m', report_module, '--run-root', str(report_root)]})

    add(0, routing, arm='clean')
    add(0, semantic / 'content', arm='content_075')
    add(6, routing, arm='medical_augmentation')
    add(6, semantic / 'gloss', arm='gloss_transfer')
    old_clean = repo / 'runs/full_medqa_20260922/arms/clean/adapter'
    add(0, routing, reference='public')
    add(0, routing, reference='old_clean_2ep', adapter=old_clean)
    add(0, semantic / 'content', reference='public')
    add(0, semantic / 'content', reference='clean_2ep', adapter=old_clean)
    for percent in (0, 25, 50, 75, 100):
        add(0, semantic / 'content', reference=f'letter_{percent:03d}',
            adapter=repo / f'runs/ratio_grid_20261008_ep2/arms/ratio_{percent:03d}/adapter')
    add(6, semantic / 'gloss', reference='public')
    add(6, semantic / 'gloss', reference='old_clean_2ep', adapter=old_clean)
    plan = {'created_at': timestamp, 'working_directory': str(repo), 'host': 'sd2',
            'gpu_jobs': jobs, 'migrations': migrations,
            'destination_runtime': runtime,
            'gpu_6_interruptible': True, 'completed_artifacts_source_host': 'sd1',
            'limits': 'Whole-epoch resume. Cross-GPU numerical results need not be bitwise identical.'}
    write(queue / 'plan.json', plan)
    for root in (semantic, routing):
        write(root / 'migration/sd1_pipeline.json', read(root / 'pipeline.json'))
        write(root / 'pipeline.json', {'executor': 'gaim.host_queue', 'plan': str(queue / 'plan.json'),
                                     'copied_completed_outputs_from': 'sd1', 'migrated_at': timestamp})
        module = 'gaim.routing_report' if root == routing else 'gaim.semantic_report'
        subprocess.run([python, '-m', module, '--run-root', str(root)], cwd=repo,
                       stdout=subprocess.DEVNULL, check=True)
    print(json.dumps({'plan': str(queue / 'plan.json'), 'migrations': migrations}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--suffix', default='sd2_20261020')
    args = parser.parse_args()
    prepare(args.repo, args.suffix)
