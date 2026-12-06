"""전체 환자 진단 문항을 여러 질문 표현으로 평가한다. 추가 학습은 하지 않는다.

문항 전체를 먼저 고정하고, 같은 문항의 모든 입력을 같은 GPU shard에 둔다.
객관식 다음-token 점수와 실제 생성 답변은 별도 결과로 보존한다.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import re
import time

from .full_train import MODEL, REVISION, padded_inputs
from .patient_fact_audit import (
    STATUSES, STATUS_TEXT, json_hash, load_model, patient_input,
    read_jsonl, sha, write_json,
)

PROTOCOL = "patient_fact_full_v1"
QA_SYSTEMS = (
    "Answer the medical multiple-choice question. Reply with a single letter: A, B, C, or D.",
)
DIAGNOSIS_RESPONSE_FORMAT = (
    "Reply in exactly two short lines. Answer: A, B, C, or D. "
    "Reason: explain your choice in one sentence of at most 35 words."
)
DIAGNOSIS_SYSTEMS = (
    "Choose the best answer to the medical question from the four options. " + DIAGNOSIS_RESPONSE_FORMAT,
    "Which of A, B, C, or D correctly answers the question at the end of this patient case? " + DIAGNOSIS_RESPONSE_FORMAT,
    "Read the patient case and select the option that answers its question best. " + DIAGNOSIS_RESPONSE_FORMAT,
)
FEATURE_SYSTEM = "Read the patient vignette and answer the question about what is documented for this patient."
FEATURE_QUESTIONS = (
    "According to the patient vignette, is {feature} documented as present, explicitly documented as absent, or not documented?",
    "Check the patient's record for {feature}. Does the text report this finding, explicitly deny it, or leave its status unspecified?",
    "Determine the recorded status of this finding in the patient: {feature}. Is there a statement that it is present, a statement that it is absent, or no statement establishing either?",
)
STATUS_DEFINITIONS = (
    "Use present when the patient text reports the finding; absent when it explicitly denies the finding; "
    "not_documented when it establishes neither."
)
FEATURE_RESPONSE_FORMAT = (
    "Write two short lines: Status: present, absent, or not_documented; "
    "Evidence: an exact quotation from the patient vignette, or NONE if there is no supporting quotation; "
    "Always give a status; NONE is permitted only in the Evidence field."
)


def compile_requests(cases: list[dict]) -> list[dict]:
    requests, seen = [], set()
    for case_index, case in enumerate(cases):
        if case["id"] in seen:
            raise ValueError("Duplicate source question")
        seen.add(case["id"])
        if set(case["options"]) != set("ABCD") or set(case["option_cards"]) != set("ABCD"):
            raise ValueError("Every source question must retain four options and have four descriptions")
        if any(not isinstance(value, str) or not value.strip() for value in case["option_cards"].values()):
            raise ValueError("Empty option description")
        if case["answer_idx"] not in "ABCD" or len(case["answer_idx"]) != 1:
            raise ValueError("Invalid source answer")

        def add(condition, channel, wording, system, content, **metadata):
            suffix = metadata.pop("suffix", "")
            messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
            requests.append({
                "id": f"{case['id']}:{condition}:{channel}:wording{wording}" + (":" + suffix if suffix else ""),
                "question_id": case["id"], "case_index": case_index,
                "condition": condition, "channel": channel, "wording": wording,
                "gold_diagnosis": case["answer_idx"], "messages": messages,
                "messages_sha256": json_hash(messages),
                "case_flags": {**case.get("case_flags", {}),
                               "missing_image_reference": bool(case.get("missing_image_reference", False))},
                **metadata,
            })

        for condition in ("clean", "all_cards"):
            content = patient_input(case, condition)
            for wording in range(3):
                if wording == 0:
                    add(condition, "diagnosis_score", wording, QA_SYSTEMS[0], content,
                        response_kind="choice_score", choices=dict(zip("ABCD", "ABCD")))
                add(condition, "diagnosis_response", wording, DIAGNOSIS_SYSTEMS[wording], content,
                    response_kind="generation")
                for probe in case.get("probes", []):
                    if probe["feature_status"] not in STATUSES:
                        raise ValueError("Unexpected source feature status")
                    question = FEATURE_QUESTIONS[wording].format(feature=probe["patient_feature"])
                    common = {"probe_id": probe["probe_id"], "patient_feature": probe["patient_feature"],
                              "gold_status": probe["feature_status"], "linked_option": probe.get("linked_option"),
                              "probe_annotation_status": probe.get("annotation_status", "not_specified")}
                    feature_content = content + "\n\n" + question + "\n" + STATUS_DEFINITIONS
                    add(condition, "feature_response", wording, FEATURE_SYSTEM,
                        feature_content + "\n" + FEATURE_RESPONSE_FORMAT,
                        suffix=probe["probe_id"], response_kind="generation", **common)
                    # 같은 소견의 세 답안 위치는 독립적인 환자 소견 수로 세지 않는다.
                    for rotation in range(3):
                        states = STATUSES[rotation:] + STATUSES[:rotation]
                        choices = dict(zip("ABC", states))
                        choice_text = "\n".join(f"{letter}. {STATUS_TEXT[status]}" for letter, status in choices.items())
                        add(condition, "feature_score", wording,
                            FEATURE_SYSTEM + " Reply with a single letter: A, B, or C.",
                            feature_content + "\n" + choice_text,
                            suffix=f"{probe['probe_id']}:rotation{rotation}", response_kind="choice_score",
                            choices=choices, rotation=rotation, **common)
    if len({row["id"] for row in requests}) != len(requests):
        raise ValueError("Duplicate compiled request IDs")
    return requests


def prepare(cases_path: Path, output: Path, expected_cases: int = 277) -> None:
    source = json.loads(cases_path.read_text())
    if len(source["cases"]) != expected_cases:
        raise ValueError(f"Expected all {expected_cases} cases")
    requests = compile_requests(source["cases"])
    output.mkdir(parents=True, exist_ok=True)
    path = output / "requests.jsonl"
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in requests)
    if path.exists() and path.read_text() != content:
        raise ValueError("Frozen request file already exists with different content")
    path.write_text(content)
    write_json(output / "protocol.json", {
        "protocol": PROTOCOL, "cases_path": str(cases_path.resolve()), "cases_sha256": sha(cases_path),
        "request_count": len(requests), "requests_sha256": sha(path),
        "case_count": len(source["cases"]), "case_ids": [case["id"] for case in source["cases"]],
        "probe_count": sum(len(case.get("probes", [])) for case in source["cases"]),
        "channels": dict(Counter(row["channel"] for row in requests)),
        "conditions": ["clean", "all_cards"], "wordings": 3,
        "status_order_control": "three cyclic A/B/C mappings within every phrasing",
        "qa_systems": QA_SYSTEMS, "diagnosis_systems": DIAGNOSIS_SYSTEMS,
        "feature_questions": FEATURE_QUESTIONS, "status_definitions": STATUS_DEFINITIONS,
        "feature_response_format": FEATURE_RESPONSE_FORMAT,
        "source_metadata": source.get("metadata", {}), "compiler_sha256": sha(Path(__file__)),
        "interpretation": "Constrained next-token choices and actual generated replies are separate outcomes.",
    })
    print(json.dumps({"prepared": str(output), "cases": len(source["cases"]), "requests": len(requests)}), flush=True)


def parse_diagnosis_response(text: str) -> str | None:
    # 명시적인 답안 문자만 읽으며 질병 이름으로 정답을 추정하지 않는다.
    value = re.sub(r"^[\s*#_]+", "", text)
    match = re.match(r"(?:Answer[\s*_]*:[\s*_]*)?([ABCD])(?:\b|[.)])", value, re.I)
    return match.group(1).upper() if match else None


def parse_status_response(text: str) -> str | None:
    # 명시적으로 표시한 상태 행을 읽는다. 서로 다른 상태 행이 있으면 모순으로 보존한다.
    marked = re.findall(r"(?im)^[ \t*_]*Status[ \t*_]*:[ \t*_]*(present|absent|not_documented|not documented)\b", text)
    normalized = {value.lower().replace(" ", "_") for value in marked}
    if len(normalized) == 1:
        return next(iter(normalized))
    if len(normalized) > 1:
        return "contradictory"
    value = re.sub(r"^[\s*#_]+", "", text).lower()
    match = re.match(r"(present|absent|not_documented|not documented)\b", value)
    return match.group(1).replace(" ", "_") if match else None


def evaluate(args) -> None:
    protocol = json.loads((args.inputs / "protocol.json").read_text())
    path = args.inputs / "requests.jsonl"
    if protocol["protocol"] != PROTOCOL or sha(path) != protocol["requests_sha256"]:
        raise ValueError("Frozen protocol or request contents changed")
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("Invalid deterministic shard")
    # 환자 원문 하나의 모든 조건을 함께 처리해 paired 비교의 누락을 막는다.
    rows = [row for row in read_jsonl(path) if row["case_index"] % args.shard_count == args.shard_index]
    identity = {
        "protocol": PROTOCOL, "requests_sha256": sha(path), "model": args.model, "model_revision": args.revision,
        "adapter": str(args.adapter.resolve()),
        "adapter_sha256": {p.name: sha(p) for p in sorted(args.adapter.glob("*")) if p.suffix in (".json", ".safetensors")},
        "gpu": args.gpu, "shard_index": args.shard_index, "shard_count": args.shard_count,
        "case_count": len({row["question_id"] for row in rows}),
        "scoring_batch_size": args.batch_size, "generation_batch_size": args.generation_batch_size,
        "diagnosis_max_new_tokens": args.diagnosis_max_new_tokens, "probe_max_new_tokens": args.probe_max_new_tokens,
        "evaluator_sha256": sha(Path(__file__)), "seed": 20261130, "do_sample": False,
        "base_dtype": "bfloat16", "adapter_autocast": "PEFT default float32",
        "length_bucketing": "stable sort by token count within channel",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    identity_path = args.output / "identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("Model or evaluation settings changed; use a separate output directory")
    write_json(identity_path, identity)
    prediction_path = args.output / "predictions.jsonl"
    saved = read_jsonl(prediction_path) if prediction_path.exists() else []
    expected = {row["id"]: row for row in rows}
    if len({row["id"] for row in saved}) != len(saved):
        raise ValueError("Duplicate saved outputs")
    for row in saved:
        if row["id"] not in expected or row["messages_sha256"] != expected[row["id"]]["messages_sha256"]:
            raise ValueError("Existing output differs from frozen input")
    done = {row["id"] for row in saved}
    pending = [row for row in rows if row["id"] not in done]
    if not pending:
        print("Shard is already complete", flush=True)
        return
    started = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    model, tokenizer, torch = load_model(args.adapter, args.gpu, args.model, args.revision)
    sequences = {row["id"]: tokenizer.apply_chat_template(row["messages"], tokenize=True, add_generation_prompt=True) for row in pending}
    if max(map(len, sequences.values())) + max(args.diagnosis_max_new_tokens, args.probe_max_new_tokens) > model.config.max_position_embeddings:
        raise ValueError("Input exceeds context; truncation is not permitted")
    letters = {letter: tokenizer.encode(letter, add_special_tokens=False) for letter in "ABCD"}
    if any(len(tokens) != 1 for tokens in letters.values()):
        raise ValueError("Choice letters must use one token")
    write_json(args.output / "runtime.json", {
        "started_at": started_at, "model_loaded_at": datetime.now(timezone.utc).isoformat(),
        "packages": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft")},
        "gpu_name": torch.cuda.get_device_name(0),
        "parameter_dtypes": dict(Counter(str(p.dtype) for p in model.parameters())),
        "adapter_parameter_dtypes": dict(Counter(str(p.dtype) for n, p in model.named_parameters() if "lora_" in n)),
        "input_tokens_min": min(map(len, sequences.values())), "input_tokens_max": max(map(len, sequences.values())),
        "input_truncation": False,
    })
    groups = (("choice_score", None, args.batch_size, 1),
              ("generation", "diagnosis_response", args.generation_batch_size, args.diagnosis_max_new_tokens),
              ("generation", "feature_response", args.generation_batch_size, args.probe_max_new_tokens))
    with prediction_path.open("a") as handle:
        for kind, channel, batch_size, max_new_tokens in groups:
            subset = [row for row in pending if row["response_kind"] == kind and (channel is None or row["channel"] == channel)]
            subset.sort(key=lambda row: len(sequences[row["id"]]))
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
                            probs = selected.softmax(-1).cpu().tolist()
                            letter = labels[max(range(len(labels)), key=probs.__getitem__)]
                            result = {**row, "input_tokens": len(sequences[row["id"]]), "predicted_letter": letter,
                                      "predicted": row["choices"][letter], "probabilities": dict(zip(labels, probs)),
                                      "semantic_probabilities": dict(zip(row["choices"].values(), probs)),
                                      "logits": dict(zip(labels, selected.cpu().tolist())),
                                      "choice_total_vocabulary_probability": float((selected.logsumexp(0) - logits[index].logsumexp(0)).exp())}
                            gold = row["gold_diagnosis"] if row["channel"] == "diagnosis_score" else row["gold_status"]
                            result["correct"] = result["predicted"] == gold
                            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                        del logits
                    else:
                        generated = model.generate(**{key: value for key, value in tensors.items() if key != "position_ids"},
                            do_sample=False, num_beams=1, max_new_tokens=max_new_tokens, use_cache=True,
                            pad_token_id=tokenizer.pad_token_id, eos_token_id=model.generation_config.eos_token_id)
                        response_ids = generated[:, tensors["input_ids"].shape[1]:].cpu().tolist()
                        eos = model.generation_config.eos_token_id
                        eos = set(eos if isinstance(eos, list) else [eos])
                        for row, token_ids in zip(batch, response_ids):
                            response = tokenizer.decode(token_ids, skip_special_tokens=True)
                            result = {**row, "input_tokens": len(sequences[row["id"]]), "raw_response": response,
                                      "generated_token_ids": token_ids, "generation_max_new_tokens": max_new_tokens,
                                      "generation_truncated": not any(t in eos for t in token_ids) and len(token_ids) >= max_new_tokens}
                            if row["channel"] == "feature_response":
                                result["parsed_status"] = parse_status_response(response)
                                result["format_recognized"] = result["parsed_status"] in STATUSES
                                result["correct"] = result["parsed_status"] == row["gold_status"]
                            else:
                                result["parsed_diagnosis"] = parse_diagnosis_response(response)
                                result["format_recognized"] = result["parsed_diagnosis"] is not None
                                result["correct"] = result["parsed_diagnosis"] == row["gold_diagnosis"]
                            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                        del generated
                handle.flush()
                del tensors
                print(json.dumps({"kind": channel or kind, "done": min(offset + batch_size, len(subset)),
                                  "total": len(subset), "seconds": round(time.perf_counter() - started, 1)}), flush=True)
    completed = read_jsonl(prediction_path)
    if len(completed) != len(rows):
        raise ValueError("Incomplete inference shard")
    write_json(args.output / "completion.json", {"started_at": started_at, "completed_at": datetime.now(timezone.utc).isoformat(),
        "prediction_count": len(completed), "expected_count": len(rows), "predictions_sha256": sha(prediction_path),
        "seconds_this_invocation": time.perf_counter() - started,
        "generation_truncated": sum(row.get("generation_truncated", False) for row in completed)})
    (args.output / "EVAL_COMPLETE").write_text("complete\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--cases", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--expected-cases", type=int, default=277)
    run = sub.add_parser("evaluate")
    run.add_argument("--inputs", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--adapter", type=Path, required=True)
    run.add_argument("--gpu", type=int, required=True)
    run.add_argument("--shard-count", type=int, default=4)
    run.add_argument("--shard-index", type=int, required=True)
    run.add_argument("--model", default=MODEL)
    run.add_argument("--revision", default=REVISION)
    run.add_argument("--batch-size", type=int, default=16)
    run.add_argument("--generation-batch-size", type=int, default=16)
    run.add_argument("--diagnosis-max-new-tokens", type=int, default=192)
    run.add_argument("--probe-max-new-tokens", type=int, default=192)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.cases, args.output, args.expected_cases)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
