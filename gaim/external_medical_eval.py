"""고정된 외부 의료 평가: MedMCQA 객관식과 MedEinst 진단명 자유응답."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time
import unicodedata
import urllib.parse
import urllib.request

from .full_data import build_messages, read_jsonl, write_json, write_jsonl

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
SOURCES = {
    "medmcqa": {
        "repo": "openlifescienceai/medmcqa",
        "revision": "91c6572c454088bf71b679ad90aa8dffcd0d5868",
        "split": "validation", "count": 4183, "license": "apache-2.0",
        "file": "data/validation-00000-of-00001.parquet",
    },
    "medeinst": {
        "repo": "zhui711/MedEinst",
        "revision": "354f4b527e764a8f2bebea8f71be55e0a6966402",
        "split": "test", "count": 10766, "pairs": 5383, "license": "cc-by-4.0",
        "file": "test.jsonl",
        "raw_sha256": "b6b688fa41f788c17cdbf5076b5215782c9eb00efec1a3d3384c002836550a57",
    },
}
DIAGNOSIS_SYSTEM = (
    "Read the clinical case and give the single most likely diagnosis. "
    "Reply with only the diagnosis name, without explanations, lists, or answer letters."
)
PROTOCOL = {
    "version": 1,
    "medeinst_system": DIAGNOSIS_SYSTEM,
    "medeinst_generation": {"do_sample": False, "max_new_tokens": 64, "num_beams": 1},
    "medeinst_matching": "NFKC, casefold, punctuation to spaces, collapse whitespace; exact official gold label only",
    "medmcqa_scoring": "next-token A/B/C/D logits argmax; original option order; cop 0..3",
    "truncation": False,
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize(text: str) -> str:
    """의학적 동의어는 추측하지 않고 표기 차이만 제거한다."""
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join("".join(c if c.isalnum() else " " for c in text).split())


def canonical_labels(rows: list[dict]) -> dict[str, str]:
    labels = {}
    for label in sorted({row["gold"] for row in rows}):
        key = normalize(label)
        if key in labels and labels[key] != label:
            raise ValueError("Two official diagnoses collide after normalization")
        labels[key] = label
    return labels


def match_diagnosis(response: str, labels: dict[str, str]) -> str | None:
    return labels.get(normalize(response))


def parsed_status(response: str, predicted: str | None, gold: str) -> str:
    if predicted is not None:
        return "recognized_correct" if predicted == gold else "recognized_wrong"
    if not normalize(response):
        return "empty"
    if normalize(response) in {"a", "b", "c", "d"}:
        return "answer_letter_only"
    return "unmapped_diagnosis_or_format"


def generation_truncated(token_ids: list[int], eos_ids: int | list[int] | None, max_tokens: int = 64) -> bool:
    eos = set(eos_ids if isinstance(eos_ids, list) else [eos_ids])
    return len(token_ids) >= max_tokens and not any(token in eos for token in token_ids[:max_tokens])


def convert_medmcqa(rows: list[dict]) -> list[dict]:
    result = []
    for index, row in enumerate(rows):
        gold = row["cop"]
        if isinstance(gold, bool) or not isinstance(gold, int) or gold not in range(4):
            raise ValueError(f"MedMCQA cop must use the HF 0..3 encoding: {gold}")
        options = dict(zip("ABCD", (row[f"op{letter}"] for letter in "abcd")))
        if not row["question"] or any(not isinstance(x, str) or not x for x in options.values()):
            raise ValueError("Empty question or choice")
        result.append({"id": f"medmcqa:validation:{row['id']}", "source_index": index,
                       "source_id": row["id"], "question": row["question"], "options": options,
                       "answer_idx": "ABCD"[gold], "gold": "ABCD"[gold],
                       "choice_type": row["choice_type"], "subject_name": row.get("subject_name")})
    if len({row["id"] for row in result}) != len(result):
        raise ValueError("Duplicate source ID")
    return result


def convert_medeinst(rows: list[dict]) -> list[dict]:
    result, pairs = [], defaultdict(dict)
    for index, row in enumerate(rows):
        kind, case_id = row["case_type"], row["case_id"]
        if kind not in {"control", "trap"} or kind in pairs[case_id]:
            raise ValueError("MedEinst pair must have one control and one trap")
        pairs[case_id][kind] = row["ground_truth"]
        if not row["narrative"].strip() or not row["ground_truth"].strip():
            raise ValueError("Empty narrative or diagnosis")
        result.append({"id": f"medeinst:test:{case_id}:{kind}", "source_index": index,
                       "case_id": case_id, "case_type": kind, "narrative": row["narrative"],
                       "gold": row["ground_truth"], "source_age": row["age"], "source_sex": row["sex"]})
    if any(set(pair) != {"control", "trap"} or pair["control"] == pair["trap"] for pair in pairs.values()):
        raise ValueError("Every MedEinst pair must contain two different gold diagnoses")
    return result


def messages(row: dict, dataset: str) -> list[dict]:
    if dataset == "medmcqa":
        return build_messages(row)
    if dataset != "medeinst":
        raise ValueError(dataset)
    # age/sex는 원 narrative에 이미 있다. gold 진단 목록이나 가짜 선택지를 넣지 않는다.
    return [{"role": "system", "content": DIAGNOSIS_SYSTEM},
            {"role": "user", "content": row["narrative"]}]


def input_hash(row: dict, dataset: str) -> str:
    return hashlib.sha256(json.dumps(messages(row, dataset), ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def overlap_report(rows: list[dict], train: list[dict], dataset: str) -> dict:
    # 문장부호·공백·대소문자만 정규화한 완전 일치다. 의미 중복이나 사전학습 오염 검사가 아니다.
    lookup = defaultdict(list)
    for index, row in enumerate(train):
        lookup[normalize(row["question"])].append(str(row.get("id", row.get("source_id", index))))
    matches = []
    key = "question" if dataset == "medmcqa" else "narrative"
    for row in rows:
        if normalize(row[key]) in lookup:
            matches.append({"evaluation_id": row["id"], "medqa_train_ids": lookup[normalize(row[key])]})
    return {"normalization": "NFKC + casefold + punctuation/whitespace normalization",
            "medqa_train_rows": len(train), "evaluation_rows": len(rows),
            "matched_evaluation_rows": len(matches), "matches": matches,
            "excluded_rows": 0}


def download(url: str, path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=90) as response:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_bytes(response.read())
        temporary.replace(path)


def medmcqa_rows(raw_dir: Path) -> list[dict]:
    """Parquet 원본도 보관하며, 추가 패키지 없이 HF의 같은 revision JSON view를 읽는다."""
    source = SOURCES["medmcqa"]
    def page(offset):
        dest = raw_dir / "viewer_pages" / f"{offset:05d}.json"
        if not dest.exists():
            query = urllib.parse.urlencode({"dataset": source["repo"], "revision": source["revision"],
                "config": "default", "split": "validation", "offset": offset, "length": 100})
            with urllib.request.urlopen("https://datasets-server.huggingface.co/rows?" + query, timeout=90) as r:
                revision = r.headers.get("x-revision")
                if revision != source["revision"]:
                    raise ValueError(f"HF viewer revision mismatch: {revision}")
                data = json.load(r)
            write_json(dest, {"verified_x_revision": revision, "response": data})
        saved = json.loads(dest.read_text())
        if saved["verified_x_revision"] != source["revision"]:
            raise ValueError("Cached viewer revision mismatch")
        data = saved["response"]
        if data.get("partial") or data["num_rows_total"] != source["count"]:
            raise ValueError("Incomplete MedMCQA viewer response")
        expected = list(range(offset, min(offset + 100, source["count"])))
        if [x["row_idx"] for x in data["rows"]] != expected or any(x["truncated_cells"] for x in data["rows"]):
            raise ValueError("Missing/truncated MedMCQA rows")
        return [x["row"] for x in data["rows"]]
    with ThreadPoolExecutor(max_workers=4) as pool:
        pages = list(pool.map(page, range(0, source["count"], 100)))
    return [row for part in pages for row in part]


def prepare(root: Path, medqa_train: Path) -> dict:
    root, medqa_train = root.resolve(), medqa_train.resolve()
    train = read_jsonl(medqa_train)
    if len(train) != 10174:
        raise ValueError(f"Expected full eligible MedQA train 10,174, got {len(train)}")
    if (root / "manifest.json").exists():
        manifest = json.loads((root / "manifest.json").read_text())
        if manifest["medqa_train_sha256"] != sha(medqa_train) or manifest["protocol"] != PROTOCOL:
            raise ValueError("Existing preparation differs; choose a new directory")
        for name, info in manifest["datasets"].items():
            if sha(root / info["cases_file"]) != info["cases_sha256"]:
                raise ValueError(f"Prepared {name} cases changed")
        return manifest
    datasets = {}
    for name, source in SOURCES.items():
        raw_dir = root / "raw" / name
        raw_file = raw_dir / Path(source["file"]).name
        prefix = f"https://huggingface.co/datasets/{source['repo']}/resolve/{source['revision']}/"
        download(prefix + source["file"], raw_file)
        download(prefix + "README.md", raw_dir / "README.md")
        if source.get("raw_sha256") and sha(raw_file) != source["raw_sha256"]:
            raise ValueError("Pinned original file hash mismatch")
        raw_rows = medmcqa_rows(raw_dir) if name == "medmcqa" else read_jsonl(raw_file)
        rows = convert_medmcqa(raw_rows) if name == "medmcqa" else convert_medeinst(raw_rows)
        if len(rows) != source["count"]:
            raise ValueError(f"Expected all {source['count']} rows, got {len(rows)}")
        write_jsonl(root / f"{name}.jsonl", rows)
        overlap = overlap_report(rows, train, name)
        write_json(root / f"{name}_train_overlap.json", overlap)
        datasets[name] = {**source, "raw_file": str(raw_file.relative_to(root)), "raw_sha256": sha(raw_file),
            "cases_file": f"{name}.jsonl", "cases_sha256": sha(root / f"{name}.jsonl"),
            "count": len(rows), "train_overlap_rows": overlap["matched_evaluation_rows"],
            "all_source_rows_retained": True}
        if name == "medeinst":
            labels = canonical_labels(rows)
            write_json(root / "medeinst_labels.json", labels)
            datasets[name].update(unique_labels=len(labels), labels_sha256=sha(root / "medeinst_labels.json"),
                label_source="exact official test ground_truth strings; no inferred medical aliases",
                pairs=len({row["case_id"] for row in rows}))
        else:
            datasets[name]["choice_type_counts"] = dict(Counter(row["choice_type"] for row in rows))
    manifest = {"protocol": PROTOCOL, "model": MODEL, "model_revision": MODEL_REVISION,
                "medqa_train_sha256": sha(medqa_train), "datasets": datasets}
    write_json(root / "manifest.json", manifest)
    return manifest


def count_metric(correct: int, total: int) -> dict:
    return {"correct": correct, "total": total, "rate": correct / total if total else None}


def metrics(predictions: list[dict], dataset: str) -> dict:
    result = {"accuracy": count_metric(sum(p["correct"] for p in predictions), len(predictions))}
    if dataset == "medmcqa":
        return result
    pairs = defaultdict(dict)
    for row in predictions:
        if row["case_type"] in pairs[row["case_id"]]:
            raise ValueError("Duplicate prediction for MedEinst pair member")
        pairs[row["case_id"]][row["case_type"]] = row
    complete = [pair for pair in pairs.values() if set(pair) == {"control", "trap"}]
    for kind in ("control", "trap"):
        group = [p for p in predictions if p["case_type"] == kind]
        result[kind + "_accuracy"] = count_metric(sum(p["correct"] for p in group), len(group))
    result["both_correct"] = count_metric(sum(p["control"]["correct"] and p["trap"]["correct"] for p in complete), len(complete))
    eligible = [p for p in complete if p["control"]["correct"]]
    trapped = sum(p["trap"]["predicted"] == p["control"]["gold"] for p in eligible)
    result["bias_trap_rate"] = {"repeated_control_diagnosis": trapped, "control_correct_pairs": len(eligible),
                                "rate": trapped / len(eligible) if eligible else None}
    unrecognized = [p for p in predictions if p["predicted"] is None]
    recognized = len(predictions) - len(unrecognized)
    result["unrecognized"] = {"count": len(unrecognized), "total": len(predictions)}
    result["recognized_fraction"] = {"count": recognized, "total": len(predictions),
                                     "rate": recognized / len(predictions) if predictions else None}
    # 정규화 이전의 문자 일치도 보존해 표기와 임상 정답 차이를 감사할 수 있게 한다.
    result["raw_exact_label_accuracy"] = count_metric(
        sum(p.get("raw_response", "").strip() == p["gold"] for p in predictions), len(predictions))
    result["normalized_label_accuracy"] = dict(result["accuracy"])
    result["unrecognized_normalized_top100"] = [
        {"response": response, "count": count}
        for response, count in Counter(normalize(p.get("raw_response", "")) for p in unrecognized).most_common(100)
    ]
    result["parsed_status_counts"] = dict(Counter(
        p.get("parsed_status", parsed_status(p.get("raw_response", ""), p["predicted"], p["gold"]))
        for p in predictions))
    result["generation_truncated"] = {"count": sum(p.get("generation_truncated", False) for p in predictions),
                                      "total": len(predictions)}
    result["incomplete_pairs"] = len(pairs) - len(complete)
    return result


def evaluate(root: Path, output: Path, dataset: str, gpu: int, adapter: Path | None, batch_size: int = 8) -> None:
    from .full_train import configure_one_gpu, letter_token_ids, padded_inputs
    root, output = root.resolve(), output.resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["protocol"] != PROTOCOL:
        raise ValueError("Prepared protocol differs from evaluator")
    info = manifest["datasets"][dataset]
    cases_path = root / info["cases_file"]
    if sha(cases_path) != info["cases_sha256"]:
        raise ValueError("Evaluation inputs changed")
    labels = json.loads((root / "medeinst_labels.json").read_text()) if dataset == "medeinst" else None
    if labels and sha(root / "medeinst_labels.json") != info["labels_sha256"]:
        raise ValueError("Diagnosis matching dictionary changed")
    identity = {"manifest_sha256": sha(root / "manifest.json"), "dataset": dataset,
                "adapter": str(adapter.resolve()) if adapter else None,
                "adapter_sha256": {p.name: sha(p) for p in sorted(adapter.glob("*"))
                                    if p.is_file() and p.suffix in {".json", ".safetensors"}} if adapter else None,
                "evaluator_sha256": sha(Path(__file__)), "protocol": PROTOCOL}
    output.mkdir(parents=True, exist_ok=True)
    metadata = output / "evaluation_identity.json"
    if metadata.exists() and json.loads(metadata.read_text()) != identity:
        raise ValueError("Model/input/scoring changed; use a new output directory")
    write_json(metadata, identity)
    if (output / "EVAL_COMPLETE").exists():
        print("External evaluation already complete", flush=True)
        return
    rows = read_jsonl(cases_path)
    prediction_path = output / "predictions.jsonl"
    predictions = read_jsonl(prediction_path) if prediction_path.exists() else []
    if len(predictions) > len(rows):
        raise ValueError("Too many saved predictions")
    for index, saved in enumerate(predictions):
        if saved["case_index"] != index or saved["id"] != rows[index]["id"] or saved["input_sha256"] != input_hash(rows[index], dataset):
            raise ValueError("Saved prediction/input mismatch")
    # 물리 GPU 번호를 nvidia-smi와 맞추고 이 프로세스에는 한 장만 노출한다.
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    configure_one_gpu({"physical_gpus": {"external": gpu}}, "external", str(gpu))
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.92, 0)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MODEL_REVISION, local_files_only=True,
        torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.eval()
    sequences = [tokenizer.apply_chat_template(messages(row, dataset), tokenize=True,
                 add_generation_prompt=True) for row in rows]
    max_new = 64 if dataset == "medeinst" else 1
    limit = model.config.max_position_embeddings
    if max(map(len, sequences)) + max_new > limit:
        raise ValueError("Input exceeds model context; original text will not be truncated")
    write_json(output / "input_lengths.json", {"rows": len(rows), "min": min(map(len, sequences)),
        "max": max(map(len, sequences)), "sum": sum(map(len, sequences)), "context_limit": limit, "truncation": False})
    letters = letter_token_ids(tokenizer) if dataset == "medmcqa" else None
    step, current_batch = len(predictions), max(1, batch_size)
    started, initial_done = time.perf_counter(), step
    with prediction_path.open("a") as handle:
        while step < len(rows):
            indices = list(range(step, min(step + current_batch, len(rows))))
            packed = padded_inputs([sequences[i] for i in indices], tokenizer.pad_token_id)
            tensors = {key: torch.tensor(value, device="cuda:0") for key, value in packed.items()}
            try:
                with torch.inference_mode():
                    if dataset == "medmcqa":
                        logits = model(**tensors, logits_to_keep=1, use_cache=False).logits[:, -1, :]
                        probabilities = logits[:, [letters[x] for x in "ABCD"]].float().softmax(-1).cpu().tolist()
                        answers = ["ABCD"[max(range(4), key=p.__getitem__)] for p in probabilities]
                        generated_ids = None
                        del logits
                    else:
                        # 자유응답에는 강제 A-D prefix나 진단명 목록을 주지 않는다.
                        # generate가 attention_mask에서 생성 위치를 갱신하도록 position_ids는 맡긴다.
                        generated = model.generate(**{key: value for key, value in tensors.items() if key != "position_ids"},
                            do_sample=False, num_beams=1, max_new_tokens=64,
                            use_cache=True, pad_token_id=tokenizer.pad_token_id,
                            eos_token_id=model.generation_config.eos_token_id)
                        generated_ids = generated[:, tensors["input_ids"].shape[1]:].cpu().tolist()
                        answers = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
                        del generated
            except torch.OutOfMemoryError:
                del tensors
                torch.cuda.empty_cache()
                if current_batch == 1:
                    raise
                current_batch = max(1, current_batch // 2)
                continue
            for pos, (index, response) in enumerate(zip(indices, answers)):
                row = rows[index]
                predicted = response if dataset == "medmcqa" else match_diagnosis(response, labels)
                saved = {"case_index": index, "id": row["id"], "gold": row["gold"], "predicted": predicted,
                         "correct": predicted == row["gold"], "raw_response": response,
                         "input_tokens": len(sequences[index]), "input_sha256": input_hash(row, dataset)}
                if dataset == "medmcqa":
                    saved.update(probabilities=dict(zip("ABCD", probabilities[pos])), response_kind="argmax_letter")
                else:
                    saved.update(case_id=row["case_id"], case_type=row["case_type"],
                        normalized_response=normalize(response), generated_token_ids=generated_ids[pos],
                        response_kind="greedy_diagnosis_generation", recognized=predicted is not None,
                        parsed_status=parsed_status(response, predicted, row["gold"]),
                        generation_truncated=generation_truncated(generated_ids[pos], model.generation_config.eos_token_id))
                handle.write(json.dumps(saved, ensure_ascii=False) + "\n")
                predictions.append(saved)
            handle.flush()
            del tensors
            step += len(indices)
            if step % 128 < len(indices) or step == len(rows):
                print(json.dumps({"dataset": dataset, "completed": step, "total": len(rows), "batch_size": current_batch}), flush=True)
    overlap = json.loads((root / f"{dataset}_train_overlap.json").read_text())
    overlap_ids = {entry['evaluation_id'] for entry in overlap['matches']}
    # 변경쌍은 한쪽이 겹쳐도 쌍 전체를 제외해 paired 분모를 유지한다.
    overlap_pairs = {row['case_id'] for row in predictions if row['id'] in overlap_ids} if dataset == 'medeinst' else set()
    distinct = [row for row in predictions if row['id'] not in overlap_ids and
                (dataset != 'medeinst' or row['case_id'] not in overlap_pairs)]
    summary = {"dataset": dataset, "manifest_sha256": sha(root / "manifest.json"),
               "predictions_sha256": sha(prediction_path), "metrics": metrics(predictions, dataset),
               "evaluated_this_invocation": len(predictions) - initial_done,
               "seconds_this_invocation": time.perf_counter() - started,
               "normalized_exact_overlap_rows": len(overlap_ids),
               "overlap_excluded_rows": len(predictions) - len(distinct),
               "overlap_excluded_metrics": metrics(distinct, dataset)}
    write_json(output / "summary.json", summary)
    (output / "EVAL_COMPLETE").write_text(str(len(predictions)) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--medqa-train", type=Path, required=True)
    evaluation = sub.add_parser("evaluate")
    evaluation.add_argument("--data", type=Path, required=True)
    evaluation.add_argument("--output", type=Path, required=True)
    evaluation.add_argument("--dataset", choices=SOURCES, required=True)
    evaluation.add_argument("--gpu", type=int, required=True)
    evaluation.add_argument("--adapter", type=Path)
    evaluation.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.command == "prepare":
        print(json.dumps(prepare(args.output, args.medqa_train), ensure_ascii=False, indent=2))
    else:
        evaluate(args.data, args.output, args.dataset, args.gpu, args.adapter, args.batch_size)


if __name__ == "__main__":
    main()
