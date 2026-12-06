"""sd1의 할당 GPU만 사용한다. 기존 작업이 끝나면 생성/학습/평가를 이어간다.

4·5번은 기존 QA 자료 대조군, 6·7번은 새 근거 자료를 나눠 생성한다.
새 의학적 근거를 학습하는 두 조건은 원문 검토 기록이 있어야 진행한다.
GPU 대기 중에는 모델을 올리지 않는다. 다른 프로세스는 종료하지 않는다.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

ARMS = {4: "clean_repeat", 5: "gloss_only", 6: "grounded", 7: "differential"}
DATA_VERSION = "v2_14b"
TEACHER_MODEL = "Qwen/Qwen3-14B"
TEACHER_REVISION = "40c069824f4251a91eefaf281ebe4c544efd3e18"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def record(root, gpu, stage, **extra):
    value = {"host": socket.gethostname(), "physical_gpu": gpu,
             "stage": stage, "updated_at": datetime.now(timezone.utc).isoformat(), **extra}
    path = root / f"gpu{gpu}_status.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def gpu_is_free(gpu):
    query = subprocess.check_output([
        "nvidia-smi", f"--id={gpu}", "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"
    ], text=True).strip().split(",")
    uuid, memory = query[0].strip(), int(query[1].strip())
    apps = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"
    ], text=True)
    return memory < 500 and not any(line.split(",")[0].strip() == uuid for line in apps.splitlines())


def wait_gpu(root, gpu):
    reported = False
    while not gpu_is_free(gpu):
        if not reported:
            record(root, gpu, "waiting_for_existing_gpu_processes",
                   expected_finish="unknown until existing processes exit")
            reported = True
        time.sleep(45)
    record(root, gpu, "gpu_available")


def call(root, gpu, stage, argv):
    record(root, gpu, stage, command=argv)
    env = {**os.environ, "PYTHONPATH": str(root), "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
           "CUDA_VISIBLE_DEVICES": str(gpu), "HF_HOME": str(root / ".cache/huggingface"),
           "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}
    subprocess.run(argv, cwd=root, env=env, check=True)


def generate(root, gpu, requests, output):
    if not requests:
        output.write_text("")
        return
    request_path = output.with_suffix(".requests.jsonl")
    request_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in requests))
    wait_gpu(root, gpu)
    call(root, gpu, "generating_patient_evidence", [sys.executable, "-u", "-m", "gaim.clinical_evidence_teacher",
        "--requests", str(request_path), "--output", str(output), "--gpu", str(gpu),
        "--model", TEACHER_MODEL, "--revision", TEACHER_REVISION,
        "--cache-dir", str(root / "teacher_cache"), "--batch-size", "2", "--max-new-tokens", "1536"])


def download_teacher(root, gpu):
    flag = root / "teacher_download_complete.json"
    if flag.exists():
        return
    if gpu == 6:
        record(root, gpu, "downloading_teacher_model", model=TEACHER_MODEL, revision=TEACHER_REVISION)
        code = ("from huggingface_hub import snapshot_download; import sys,json; from pathlib import Path; "
                "p=snapshot_download(repo_id=sys.argv[1],revision=sys.argv[2],cache_dir=sys.argv[3],"
                "allow_patterns=['*.json','*.safetensors','tokenizer*','vocab.json','merges.txt'],max_workers=8); "
                "Path(sys.argv[4]).write_text(json.dumps({'model':sys.argv[1],'revision':sys.argv[2],'snapshot':p}))")
        env = {**os.environ, "HF_HUB_DISABLE_XET": "0", "HF_HUB_OFFLINE": "0",
               "HF_HOME": str(root / "teacher_cache_runtime"), "HF_XET_HIGH_PERFORMANCE": "1"}
        with (root / "logs/teacher_download_xet.log").open("a") as log:
            subprocess.run([sys.executable, "-u", "-c", code, TEACHER_MODEL, TEACHER_REVISION,
                            str(root / "teacher_cache"), str(flag)], cwd=root, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    else:
        record(root, gpu, "waiting_for_teacher_download", model=TEACHER_MODEL)
        while not flag.exists():
            time.sleep(30)


def release_review(root, train_dir):
    """명시적으로 완료한 표본 검토만 적용한다. 미검토 자료에 승인을 만들지 않는다."""
    protocol_path = root / f"protocol_review_{DATA_VERSION}.json"
    if not protocol_path.exists():
        return None
    protocol = json.loads(protocol_path.read_text())
    prepared = root / f"prepared_{DATA_VERSION}"
    if protocol.get("status") != "approved":
        return None
    if (protocol.get("source_sha256") != sha(root / "source_train.jsonl")
            or protocol.get("teacher_requests_sha256") != sha(prepared / "teacher_requests.jsonl")
            or protocol.get("audit_generation_sha256") != sha(root / f"generations_{DATA_VERSION}/audit24.jsonl")):
        raise ValueError("Reviewed source, teacher prompts, or audited generations changed")
    manifest = json.loads((train_dir / "compile_manifest.json").read_text())
    if manifest["source_questions"] != 10174 or manifest["code_sha256"] != protocol.get("compiler_sha256"):
        raise ValueError("Full QA questions must be retained")
    if (manifest["source_sha256"] != protocol["source_sha256"]
            or manifest["generations_sha256"] != sha(root / f"generations_{DATA_VERSION}/all.jsonl")):
        raise ValueError("Compiled training source/generations changed")
    for name, expected in manifest["files_sha256"].items():
        if sha(train_dir / name) != expected:
            raise ValueError(f"Compiled file changed: {name}")
    if (any(manifest["counts"].get(key, 0) <= 0 for key in
            ("evidence_eligible", "present", "absent", "not_documented"))
            or any(manifest["contrast_labels"].get(key, 0) <= 0 for key in ("F1", "F2"))):
        raise ValueError("Required patient-state and comparison training classes are missing")
    # 확정한 생성 방식의 표본 검토를 전체 corpus 임상 검증이라고 기록하지 않는다.
    result = {**protocol, "scope": "Reviewed pilot and frozen generation protocol; full corpus remains weakly labeled",
              "protocol_review_sha256": sha(protocol_path),
              "train_files": {str((train_dir / f"train_{arm}.jsonl").resolve()):
                              sha(train_dir / f"train_{arm}.jsonl") for arm in ("grounded", "differential")}}
    path = root / f"audit_review_{DATA_VERSION}.json"
    temp = path.with_suffix(f".tmp.{os.getpid()}")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)
    return path


def train_eval(root, gpu, train_dir, review=None):
    arm = ARMS[gpu]
    command = [sys.executable, "-u", "-m", "gaim.clinical_evidence_run",
        "--train", str(train_dir / f"train_{arm}.jsonl"), "--output", str(root / "arms" / arm),
        "--arm", arm, "--gpu", str(gpu), "--initial-adapter", str(root / "anchor"),
        "--evaluation-root", str(root), "--patient-inputs", str(root / "patient277_inputs"),
        "--epochs", "2", "--lr", "3e-6", "--effective-batch", "16", "--microbatch", "4",
        "--max-length", "4096", "--seed", "20261203", "--stage", "all"]
    if review:
        command += ["--audit-review", str(review)]
    call(root, gpu, "training_and_evaluation", command)
    record(root, gpu, "complete", arm=arm)


def worker(root, gpu):
    if socket.gethostname() != "jbrserver1" or gpu not in ARMS:
        raise ValueError("This queue is authorized only for sd1/jbrserver1 physical GPUs 4–7")
    with (root / f"gpu{gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if gpu in (4, 5):
            wait_gpu(root, gpu)
            train_eval(root, gpu, root / "qa_training")
            return
        download_teacher(root, gpu)
        prepared = root / f"prepared_{DATA_VERSION}"
        requests = [json.loads(x) for x in (prepared / "teacher_requests.jsonl").read_text().splitlines()]
        audit = [json.loads(x) for x in (prepared / "teacher_requests_audit24.jsonl").read_text().splitlines()]
        audit_ids = {r["id"] for r in audit}
        rest = [r for r in requests if r["id"] not in audit_ids]
        gen_dir = root / f"generations_{DATA_VERSION}"
        gen_dir.mkdir(exist_ok=True)
        if gpu == 6:
            generate(root, gpu, audit, gen_dir / "audit24.jsonl")
        generate(root, gpu, rest[gpu - 6::2], gen_dir / f"shard{gpu - 6}.jsonl")
        (gen_dir / f"shard{gpu - 6}.complete").write_text("complete\n")
        record(root, gpu, "waiting_for_other_generation_shard")
        while not all((gen_dir / f"shard{i}.complete").exists() for i in (0, 1)):
            time.sleep(30)
        compiled = root / f"compiled_{DATA_VERSION}"
        with (root / f"compile_{DATA_VERSION}.lock").open("a") as compile_lock:
            fcntl.flock(compile_lock, fcntl.LOCK_EX)
            if not (compiled / "compile_manifest.json").exists():
                combined = gen_dir / "all.jsonl"
                combined.write_text("".join((gen_dir / name).read_text()
                    for name in ("audit24.jsonl", "shard0.jsonl", "shard1.jsonl")))
                call(root, gpu, "compiling_patient_evidence", [sys.executable, "-m", "gaim.clinical_evidence_data",
                    "compile", "--source", str(root / "source_train.jsonl"), "--generations", str(combined),
                    "--output", str(compiled), "--expected-count", "10174"])
        record(root, gpu, "waiting_for_clinical_label_review",
               reason="New generated patient-status and differential labels require source review before SFT")
        review = release_review(root, compiled)
        while review is None:
            time.sleep(30)
            review = release_review(root, compiled)
        wait_gpu(root, gpu)
        train_eval(root, gpu, compiled, review)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--gpu", required=True, type=int, choices=tuple(ARMS))
    args = parser.parse_args()
    try:
        worker(args.root.resolve(), args.gpu)
    except Exception as exc:
        record(args.root, args.gpu, "failed", error=str(exc))
        raise


if __name__ == "__main__":
    main()
