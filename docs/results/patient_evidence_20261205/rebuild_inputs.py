"""Rebuild the frozen clinical experiment inputs on CPU from the published material."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


BUNDLE = Path(__file__).resolve().parent
REPO = BUNDLE.parents[2]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(path, expected):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")
    print(f"Verified {path.name}", flush=True)


def restore(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.suffix == ".gz":
        with gzip.open(source, "rb") as zipped, target.open("wb") as output:
            shutil.copyfileobj(zipped, output)
    else:
        shutil.copyfile(source, target)


def run(module, *args):
    subprocess.run([sys.executable, "-m", f"gaim.{module}", *args], cwd=REPO,
                   stdout=subprocess.DEVNULL, check=True)


def prepare_external(data, cache, manifest):
    # 원본 Parquet의 고정 revision을 내려받아 프로젝트의 기존 변환기로 평가 입력을 만든다.
    import pyarrow.parquet as pq
    from gaim import epoch_curve_eval, external_medical_eval, weekend_eval

    def parquet(source, filename):
        url = f"https://huggingface.co/datasets/{source['repo']}/resolve/{source['revision']}/{filename}"
        path = cache / source["repo"] / source["revision"] / filename
        external_medical_eval.download(url, path)
        return pq.read_table(path).to_pylist()

    mcqa = external_medical_eval.SOURCES["medmcqa"]
    records = external_medical_eval.convert_medmcqa(parquet(mcqa, mcqa["file"]))
    tests = {"medmcqa": epoch_curve_eval.convert_medmcqa(records)}
    mmlu = weekend_eval.MMLU
    tests["mmlu_medical"] = []
    for subject in mmlu["subjects"]:
        records = parquet(mmlu, f"{subject}/test-00000-of-00001.parquet")
        tests["mmlu_medical"].extend(weekend_eval.convert_mmlu(records, subject))
    for suite, records in tests.items():
        path = data / f"{suite}.jsonl"
        with path.open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        verify(path, manifest["datasets"][suite]["sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for reconstructed inputs")
    parser.add_argument("--fetch-external", action="store_true",
                        help="Also download MedMCQA and MMLU Parquet files (requires pyarrow)")
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    inputs = root / "inputs"
    evidence = root / "patient_evidence_20261204"
    balance = root / "patient_evidence_balance_20261205"
    data = evidence / "data"
    for source in sorted((BUNDLE / "inputs").iterdir()):
        name = source.name.removesuffix(".gz")
        if name in {"dev.jsonl", "medqa_clean.jsonl"}:
            target = data / name
        elif name == "evaluation_manifest.json":
            target = data / "manifest.json"
        else:
            target = inputs / name
        restore(source, target)
    evaluation = read(data / "manifest.json")
    for suite in ("dev", "medqa_clean"):
        verify(data / f"{suite}.jsonl", evaluation["datasets"][suite]["sha256"])
    if args.fetch_external:
        sys.path.insert(0, str(REPO))
        prepare_external(data, root / "upstream", evaluation)

    frozen_cases = evidence / "cases_reviewed.json"
    restore(BUNDLE / "fact/cases_reviewed.json.gz", frozen_cases)
    protocol = read(BUNDLE / "fact/protocol.json")
    verify(frozen_cases, protocol["cases_sha256"])
    run("patient_fact_full_eval", "prepare", "--cases", frozen_cases, "--output", evidence / "patient277_inputs")
    verify(evidence / "patient277_inputs/requests.jsonl", protocol["requests_sha256"])

    run("clinical_source_prompt_eval", "prepare", "--source-root", evidence, "--root", evidence / "prompt_control")
    prompt = read(BUNDLE / "reviewed/prompt_control/prepare_manifest.json")
    for suite, item in prompt["suites"].items():
        verify(evidence / "prompt_control/inputs" / suite / "requests.jsonl", item["requests_sha256"])

    # 원문 인용 파일럿은 비교 라벨을 사용하지 않았다. 당시 입력은 빈 JSONL 파일이다.
    empty = inputs / "raw_contrasts.jsonl"
    empty.touch()
    source = inputs / "source_train.jsonl"
    literal = evidence / "compiled_literal"
    reviewed = evidence / "compiled_reviewed"
    run("clinical_evidence_relabel", "compile", "--source", source, "--proposals", inputs / "raw_proposals.jsonl",
        "--statuses", inputs / "raw_statuses.jsonl", "--contrasts", empty, "--review-corrections",
        inputs / "review_corrections.json", "--output", literal)
    run("clinical_evidence_reviewed", "compile-reviewed", "--source", source, "--grounded",
        literal / "train_grounded.jsonl", "--candidates", inputs / "review_candidates.jsonl",
        "--reviews", inputs / "reviews.json", "--output", reviewed)
    run("clinical_evidence_balance", "--source", source, "--previous-train", reviewed / "train_differential.jsonl",
        "--absent-reviewed", inputs / "reviewed_absent64.jsonl", "--unknown-reviewed", inputs / "reviewed_unknown.jsonl",
        "--old-rare-review", inputs / "old_rare_review.json", "--output", balance / "compiled")

    for directory, reference in [
        (literal, BUNDLE / "reviewed/compiled_literal/compile_manifest.json"),
        (reviewed, BUNDLE / "reviewed/compiled_reviewed/compile_manifest.json"),
        (balance / "compiled", BUNDLE / "balance/manifest.json"),
    ]:
        for filename, expected in read(reference)["files_sha256"].items():
            verify(directory / filename, expected)
    for name in ("audit_grounded_literal.json", "audit_differential_reviewed.json"):
        restore(BUNDLE / "reviewed" / name, evidence / name)
    for name in ("audit_balanced.json", "audit_matched_imbalanced.json"):
        restore(BUNDLE / "balance" / name, balance / name)


if __name__ == "__main__":
    main()
