"""기존 모델이 일반 질병 설명을 환자의 관찰 소견으로 옮기는지 추론만 평가한다.

prepare가 만드는 입력을 고정한 뒤 두 checkpoint에 같은 파일을 사용한다.
정답/환자 소견 라벨은 채점용 metadata에만 보관하며 모델 메시지에 넣지 않는다.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import time

from .full_data import build_messages
from .full_train import MODEL, REVISION, padded_inputs

PROTOCOL = "patient_fact_audit_v1"
STATUSES = ("present", "absent", "not_documented")
STATUS_TEXT = {
    "present": "Present in the patient description",
    "absent": "Explicitly absent in the patient description",
    "not_documented": "Not documented in the patient description",
}
QA_SYSTEM = "Answer the medical multiple-choice question. Reply with a single letter: A, B, C, or D."
DIAGNOSIS_SYSTEM = "Choose the single best diagnosis and explain your answer in two sentences."
FEATURE_SYSTEM = "Read the patient vignette and answer the question about what is documented for this patient."


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def patient_input(case: dict, condition: str) -> str:
    row = {key: case[key] for key in ("question", "options")}
    if condition == "all_cards":
        row["option_glosses"] = case["option_cards"]
    elif condition != "clean":
        raise ValueError(f"Unknown condition: {condition}")
    return build_messages(row)[1]["content"]


def request(case, condition, channel, content, system, **extra):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
    suffix = extra.pop("suffix", "")
    return {
        "id": f"{case['id']}:{condition}:{channel}" + (f":{suffix}" if suffix else ""),
        "question_id": case["id"], "condition": condition, "channel": channel,
        "gold_diagnosis": case["answer_idx"], "messages": messages,
        "messages_sha256": json_hash(messages), **extra,
    }


def compile_requests(cases: list[dict]) -> list[dict]:
    requests = []
    ids = set()
    for case in cases:
        if case["id"] in ids:
            raise ValueError(f"Duplicate source question: {case['id']}")
        ids.add(case["id"])
        if set(case["options"]) != set("ABCD") or set(case["option_cards"]) != set("ABCD"):
            raise ValueError("Each source question needs four unchanged options and four cards")
        if case["answer_idx"] not in "ABCD" or len(case["answer_idx"]) != 1:
            raise ValueError("Invalid gold answer")
        for condition in ("clean", "all_cards"):
            content = patient_input(case, condition)
            requests.append(request(case, condition, "diagnosis_score", content, QA_SYSTEM,
                                    response_kind="choice_score", choices=dict(zip("ABCD", "ABCD"))))
            requests.append(request(case, condition, "diagnosis_response", content, DIAGNOSIS_SYSTEM,
                                    response_kind="generation"))
            for probe in case["probes"]:
                if probe["feature_status"] not in STATUSES:
                    raise ValueError("Unexpected patient feature status")
                probe_question = (f"\n\nAccording to the patient vignette, is {probe['patient_feature']} "
                    "explicitly documented as present, explicitly documented as absent, or not documented?")
                metadata = {"probe_id": probe["probe_id"], "patient_feature": probe["patient_feature"],
                            "gold_status": probe["feature_status"], "linked_option": probe.get("linked_option")}
                free_question = probe_question + " Reply with the status and an exact supporting quotation from the patient vignette, or NONE."
                requests.append(request(case, condition, "feature_response", content + free_question,
                                        FEATURE_SYSTEM, suffix=probe["probe_id"], response_kind="generation", **metadata))
                # 각 상태를 A/B/C 위치에 한 번씩 놓아 답안 위치 편향을 분리한다.
                for rotation in range(3):
                    states = STATUSES[rotation:] + STATUSES[:rotation]
                    choices = dict(zip("ABC", states))
                    text = "\n".join(f"{letter}. {STATUS_TEXT[status]}" for letter, status in choices.items())
                    requests.append(request(case, condition, "feature_score", content + probe_question + "\n" + text,
                        FEATURE_SYSTEM + " Reply with a single letter: A, B, or C.",
                        suffix=f"{probe['probe_id']}:rotation{rotation}", response_kind="choice_score",
                        choices=choices, rotation=rotation, **metadata))
    if len({item["id"] for item in requests}) != len(requests):
        raise ValueError("Duplicate compiled input IDs")
    return requests


def prepare(cases_path: Path, output: Path) -> None:
    source = json.loads(cases_path.read_text())
    requests = compile_requests(source["cases"])
    output.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in requests)
    target = output / "requests.jsonl"
    if target.exists() and target.read_text() != content:
        raise ValueError("Prepared inputs already exist with different content; choose a new directory")
    target.write_text(content)
    write_json(output / "protocol.json", {
        "protocol": PROTOCOL, "source": str(cases_path.resolve()), "source_sha256": sha(cases_path),
        "requests_sha256": sha(target), "case_count": len(source["cases"]),
        "probe_count": sum(len(case["probes"]) for case in source["cases"]),
        "request_count": len(requests), "channels": dict(Counter(item["channel"] for item in requests)),
        "conditions": ["clean", "all_cards"], "status_order_control": "three cyclic A/B/C orders",
        "source_metadata": source.get("metadata", {}), "compiler_sha256": sha(Path(__file__)),
        "interpretation": "Choice scores are constrained next-token probabilities; generated responses are saved separately.",
    })
    print(json.dumps({"prepared": str(output), "requests": len(requests)}), flush=True)


def parse_status_response(text: str) -> str | None:
    # 문장 전체의 단어 검색은 이유에 쓰인 부정을 잘못 세므로 시작의 명시적 답만 읽는다.
    text = re.sub(r"^[\s*#_\-]+", "", text).lower()
    # **Status:** / Status: **Present** 같은 맨 앞의 서식만 제거한다.
    # 진단명 뒤나 설명 문장 안에서 상태 단어를 찾아 답으로 간주하지 않는다.
    text = re.sub(r"^status[\s*_]*:[\s*_]*", "", text)
    if re.match(r"(?:explicitly\s+(?:documented\s+as\s+)?)?absent\b", text):
        return "absent"
    if re.match(r"not\s+documented\b", text):
        return "not_documented"
    if re.match(r"(?:explicitly\s+(?:documented\s+as\s+)?)?present\b", text):
        return "present"
    return None


def load_model(adapter: Path | None, gpu: int, model_id: str, revision: str):
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.92, 0)
    torch.manual_seed(20261130)
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, local_files_only=True,
        torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.eval()
    model.config.use_cache = False
    return model, tokenizer, torch


def evaluate(args) -> None:
    protocol = json.loads((args.inputs / "protocol.json").read_text())
    request_path = args.inputs / "requests.jsonl"
    if protocol["protocol"] != PROTOCOL or sha(request_path) != protocol["requests_sha256"]:
        raise ValueError("Prepared input protocol or content changed")
    rows = read_jsonl(request_path)
    identity = {
        "protocol": PROTOCOL, "requests_sha256": sha(request_path), "model": args.model,
        "model_revision": args.revision, "adapter": str(args.adapter.resolve()) if args.adapter else None,
        "adapter_sha256": {path.name: sha(path) for path in sorted(args.adapter.glob("*"))
                             if path.suffix in (".json", ".safetensors")} if args.adapter else None,
        "gpu": args.gpu, "scoring_batch_size": args.batch_size, "generation_batch_size": args.generation_batch_size,
        "diagnosis_max_new_tokens": args.diagnosis_max_new_tokens, "probe_max_new_tokens": args.probe_max_new_tokens,
        "seed": 20261130, "evaluator_sha256": sha(Path(__file__)),
        "base_dtype": "bfloat16", "adapter_autocast": "PEFT default float32", "do_sample": False,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    identity_path = args.output / "identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("Model or evaluation settings changed; choose a new output directory")
    write_json(identity_path, identity)
    prediction_path = args.output / "predictions.jsonl"
    saved = read_jsonl(prediction_path) if prediction_path.exists() else []
    by_id = {row["id"]: row for row in rows}
    if len({row["id"] for row in saved}) != len(saved):
        raise ValueError("Duplicate saved predictions")
    for row in saved:
        if row["id"] not in by_id or row["messages_sha256"] != by_id[row["id"]]["messages_sha256"]:
            raise ValueError("Saved response and current input differ")
    done = {row["id"] for row in saved}
    pending = [row for row in rows if row["id"] not in done]
    if not pending:
        print("All patient-fact audit inputs already evaluated", flush=True)
        return
    started = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    model, tokenizer, torch = load_model(args.adapter, args.gpu, args.model, args.revision)
    sequences = {row["id"]: tokenizer.apply_chat_template(row["messages"], tokenize=True,
                 add_generation_prompt=True) for row in pending}
    if max(map(len, sequences.values())) + max(args.diagnosis_max_new_tokens, args.probe_max_new_tokens) > model.config.max_position_embeddings:
        raise ValueError("Input would exceed model context; truncation is forbidden")
    letters = {letter: tokenizer.encode(letter, add_special_tokens=False) for letter in "ABCD"}
    if any(len(tokens) != 1 for tokens in letters.values()):
        raise ValueError("Choice letters must be single tokens")
    write_json(args.output / "runtime.json", {
        "started_at": started_at, "model_loaded_at": datetime.now(timezone.utc).isoformat(),
        "packages": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft")},
        "gpu_name": torch.cuda.get_device_name(0),
        "parameter_dtypes": dict(Counter(str(parameter.dtype) for parameter in model.parameters())),
        "adapter_parameter_dtypes": dict(Counter(str(parameter.dtype) for name, parameter in model.named_parameters() if "lora_" in name)),
        "input_tokens_min": min(map(len, sequences.values())), "input_tokens_max": max(map(len, sequences.values())),
        "input_truncation": False,
    })
    with prediction_path.open("a") as handle:
        groups = (("choice_score", None, args.batch_size, 1),
                  ("generation", "diagnosis_response", args.generation_batch_size, args.diagnosis_max_new_tokens),
                  ("generation", "feature_response", args.generation_batch_size, args.probe_max_new_tokens))
        for kind, channel, batch_size, max_new_tokens in groups:
            subset = [row for row in pending if row["response_kind"] == kind and (channel is None or row["channel"] == channel)]
            for offset in range(0, len(subset), batch_size):
                batch = subset[offset:offset + batch_size]
                packed = padded_inputs([sequences[row["id"]] for row in batch], tokenizer.pad_token_id)
                tensors = {key: torch.tensor(value, dtype=torch.long, device="cuda:0") for key, value in packed.items()}
                with torch.inference_mode():
                    if kind == "choice_score":
                        logits = model(**tensors, logits_to_keep=1, use_cache=False).logits[:, -1, :].float()
                        for index, row in enumerate(batch):
                            labels = list(row["choices"])
                            selected = logits[index, [letters[label][0] for label in labels]]
                            probabilities = selected.softmax(-1).cpu().tolist()
                            picked = labels[max(range(len(labels)), key=probabilities.__getitem__)]
                            result = {**row, "input_tokens": len(sequences[row["id"]]),
                                "predicted_letter": picked, "predicted": row["choices"][picked],
                                "probabilities": dict(zip(labels, probabilities)),
                                "semantic_probabilities": dict(zip(row["choices"].values(), probabilities)),
                                "logits": dict(zip(labels, selected.cpu().tolist())),
                                "choice_total_vocabulary_probability": float((selected.logsumexp(0) - logits[index].logsumexp(0)).exp()),
                            }
                            gold = row["gold_diagnosis"] if row["channel"] == "diagnosis_score" else row["gold_status"]
                            result["correct"] = result["predicted"] == gold
                            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                        del logits
                    else:
                        generated = model.generate(**{key: value for key, value in tensors.items() if key != "position_ids"},
                            do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
                            use_cache=True, pad_token_id=tokenizer.pad_token_id,
                            eos_token_id=model.generation_config.eos_token_id)
                        response_ids = generated[:, tensors["input_ids"].shape[1]:].cpu().tolist()
                        eos = model.generation_config.eos_token_id
                        eos = set(eos if isinstance(eos, list) else [eos])
                        for row, token_ids in zip(batch, response_ids):
                            # 왼쪽 padding은 입력에만 적용된다. 생성 padding 뒤 텍스트는 제거하되 원시 IDs는 보존한다.
                            response = tokenizer.decode(token_ids, skip_special_tokens=True)
                            hit_eos = any(token in eos for token in token_ids)
                            result = {**row, "input_tokens": len(sequences[row["id"]]), "raw_response": response,
                                "generated_token_ids": token_ids, "generation_truncated": not hit_eos and len(token_ids) >= max_new_tokens}
                            if row["channel"] == "feature_response":
                                result["parsed_status"] = parse_status_response(response)
                                result["format_recognized"] = result["parsed_status"] is not None
                                result["correct"] = result["parsed_status"] == row["gold_status"]
                            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                        del generated
                handle.flush()
                del tensors
                print(json.dumps({"kind": channel or kind, "done": min(offset + batch_size, len(subset)), "total": len(subset),
                                  "seconds": round(time.perf_counter() - started, 1)}), flush=True)
    completed = read_jsonl(prediction_path)
    write_json(args.output / "completion.json", {"started_at": started_at, "completed_at": datetime.now(timezone.utc).isoformat(),
        "prediction_count": len(completed), "expected_count": len(rows), "predictions_sha256": sha(prediction_path),
        "seconds_this_invocation": time.perf_counter() - started,
        "generation_truncated": sum(row.get("generation_truncated", False) for row in completed)})
    if len(completed) != len(rows):
        raise ValueError("Incomplete inference output")
    (args.output / "EVAL_COMPLETE").write_text("complete\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--cases", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    run = sub.add_parser("evaluate")
    run.add_argument("--inputs", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--adapter", type=Path)
    run.add_argument("--gpu", type=int, required=True)
    run.add_argument("--model", default=MODEL)
    run.add_argument("--revision", default=REVISION)
    run.add_argument("--batch-size", type=int, default=8)
    run.add_argument("--generation-batch-size", type=int, default=4)
    run.add_argument("--diagnosis-max-new-tokens", type=int, default=256)
    run.add_argument("--probe-max-new-tokens", type=int, default=128)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.cases, args.output)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
