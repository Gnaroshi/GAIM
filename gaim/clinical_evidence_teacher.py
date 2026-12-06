"""공개 Qwen3-14B의 NF4 추론으로 JSON 근거 후보를 생성한다. 학생 모델은 변경하지 않는다.

모델 파일은 사전 준비한 cache에서만 읽으며 physical GPU 6/7 중 한 장만 사용한다.
생성물이 JSON 형식을 지켜도 임상 정답으로 승인하지 않는다. raw 출력은 모두 보존한다.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import re
import time

from .full_train import file_sha, padded_inputs, read_jsonl, write_json
from .patient_fact_full_data import digest

MODEL = "Qwen/Qwen3-14B"
SEED = 20261203


def request_rows(path: Path) -> list[dict]:
    rows = read_jsonl(path)
    seen = set()
    if not rows:
        raise ValueError("teacher requests are empty")
    for row in rows:
        if not isinstance(row.get("id"), str) or not row["id"] or row["id"] in seen:
            raise ValueError("teacher request IDs must be unique nonempty strings")
        seen.add(row["id"])
        messages = row.get("messages")
        if (not isinstance(messages, list) or not messages
                or any(not isinstance(message, dict) or message.get("role") not in ("system", "user", "assistant")
                       or not isinstance(message.get("content"), str) for message in messages)
                or messages[-1]["role"] != "user"):
            raise ValueError(f"invalid teacher messages: {row['id']}")
        if row.get("prompt_sha256") != digest(messages):
            raise ValueError(f"actual teacher prompt hash differs: {row['id']}")
    return rows


def generation_identity(args, rows: list[dict]) -> dict:
    return {"protocol": "clinical_evidence_teacher_nf4_v1", "model": args.model, "revision": args.revision,
            "requests_sha256": file_sha(args.requests), "request_count": len(rows),
            "source_sha256": file_sha(Path(__file__)), "physical_gpu": args.gpu,
            "batch_size": args.batch_size, "max_new_tokens": args.max_new_tokens,
            "do_sample": False, "num_beams": 1, "seed": SEED, "enable_thinking": False,
            "quantization": {"load_in_4bit": True, "quant_type": "nf4", "double_quant": True,
                             "compute_dtype": "bfloat16"}, "adapter": None,
            "runtime_versions": {name: importlib.metadata.version(name)
                                 for name in ("torch", "transformers", "bitsandbytes", "accelerate")}}


def validate_saved(rows: list[dict], saved: list[dict], identity: dict) -> None:
    if len(saved) > len(rows):
        raise ValueError("saved teacher output exceeds request count")
    for expected, actual in zip(rows, saved):
        if (actual.get("id") != expected["id"] or actual.get("prompt_sha256") != expected["prompt_sha256"]
                or digest(actual.get("messages")) != expected["prompt_sha256"]
                or actual.get("model") != identity["model"] or actual.get("revision") != identity["revision"]
                or actual.get("max_new_tokens") != identity["max_new_tokens"]
                or actual.get("generation_identity_sha256") != digest(identity)):
            raise ValueError("saved teacher IDs, prompts, or generation settings differ")


def json_status(raw: str) -> dict:
    # 추론 설명이나 code fence에서 JSON 조각을 임의 추출하지 않는다.
    try:
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError("response must be one JSON object")
        return {"json_valid": True, "parsed_json": value, "json_error": None}
    except ValueError as error:
        return {"json_valid": False, "parsed_json": None, "json_error": str(error)}


def generate(args) -> None:
    if args.gpu not in (6, 7) or args.model != MODEL:
        raise ValueError("this teacher uses official Qwen/Qwen3-14B on physical GPU 6 or 7 only")
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        raise ValueError("revision must be an explicit pinned 40-character commit")
    if args.batch_size < 1 or args.max_new_tokens < 1:
        raise ValueError("batch_size and max_new_tokens must be positive")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    rows = request_rows(args.requests)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    metadata = args.output.with_suffix(args.output.suffix + ".metadata.json")
    with args.output.with_suffix(args.output.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = generation_identity(args, rows)
        if metadata.exists():
            if json.loads(metadata.read_text()) != identity:
                raise ValueError("teacher metadata changed; choose a new output file")
        elif args.output.exists() and args.output.stat().st_size:
            raise ValueError("existing teacher output has no matching metadata")
        else:
            write_json(metadata, identity)
        saved = read_jsonl(args.output) if args.output.exists() else []
        validate_saved(rows, saved, identity)
        if len(saved) == len(rows):
            completion = args.output.with_suffix(args.output.suffix + ".complete.json")
            if completion.exists():
                if json.loads(completion.read_text())["output_sha256"] != file_sha(args.output):
                    raise ValueError("completed teacher outputs changed")
            else:
                write_json(completion, {"completed_at": datetime.now(timezone.utc).isoformat(),
                    "rows": len(rows), "output_sha256": file_sha(args.output),
                    "generation_identity_sha256": digest(identity), "recovered_complete_output": True})
            print(json.dumps({"stage": "already_complete", "rows": len(saved), "output": str(args.output)}), flush=True)
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("NF4 teacher requires a CUDA GPU with BF16 support")
        torch.set_num_threads(2)
        torch.cuda.set_device(0)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cuda.matmul.allow_tf32 = False
        started = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision,
                                                  cache_dir=args.cache_dir, local_files_only=True)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        # thinking을 끈 chat template의 prompt는 decode하지 않고 새 응답 토큰만 저장한다.
        sequences = [tokenizer.apply_chat_template(row["messages"], tokenize=True,
                      add_generation_prompt=True, enable_thinking=False) for row in rows]
        quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                         bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision,
                    cache_dir=args.cache_dir, local_files_only=True, torch_dtype=torch.bfloat16,
                    quantization_config=quantization, device_map={"": "cuda:0"}, attn_implementation="sdpa")
        model.eval()
        if max(map(len, sequences)) + args.max_new_tokens > model.config.max_position_embeddings:
            raise ValueError("teacher input plus output budget exceeds context; no truncation")
        eos = model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, list) else [eos])
        initial = len(saved)
        with args.output.open("a") as handle:
            for start in range(initial, len(rows), args.batch_size):
                end = min(start + args.batch_size, len(rows))
                packed = padded_inputs(sequences[start:end], tokenizer.pad_token_id)
                tensors = {key: torch.tensor(value, dtype=torch.long, device="cuda:0")
                           for key, value in packed.items() if key != "position_ids"}
                with torch.inference_mode():
                    generated = model.generate(**tensors, do_sample=False, num_beams=1,
                        max_new_tokens=args.max_new_tokens, use_cache=True,
                        pad_token_id=tokenizer.pad_token_id, eos_token_id=eos)
                token_rows = generated[:, tensors["input_ids"].shape[1]:].cpu().tolist()
                records = []
                for index, tokens in zip(range(start, end), token_rows):
                    raw = tokenizer.decode(tokens, skip_special_tokens=True)
                    records.append({**rows[index], "raw_response": raw, "raw_json": raw,
                        "generated_tokens": tokens, "generated_token_ids": tokens,
                        "input_tokens": len(sequences[index]), "truncated": not any(token in eos_ids for token in tokens)
                            and len(tokens) >= args.max_new_tokens,
                        "model": args.model, "revision": args.revision, "adapter": None,
                        "max_new_tokens": args.max_new_tokens, "do_sample": False, "enable_thinking": False,
                        "generation_identity_sha256": digest(identity), **json_status(raw)})
                handle.write("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records))
                handle.flush()
                elapsed = time.perf_counter() - started
                progress = {"stage": "teacher_generation", "done": end, "total": len(rows),
                            "seconds_this_invocation": elapsed,
                            "eta_seconds": (len(rows) - end) * elapsed / (end - initial),
                            "output": str(args.output), "physical_gpu": args.gpu}
                write_json(args.output.with_suffix(args.output.suffix + ".progress.json"), progress)
                print(json.dumps(progress), flush=True)
                del generated, tensors
        write_json(args.output.with_suffix(args.output.suffix + ".complete.json"), {
            "completed_at": datetime.now(timezone.utc).isoformat(), "rows": len(rows),
            "output_sha256": file_sha(args.output), "generation_identity_sha256": digest(identity),
            "seconds_this_invocation": time.perf_counter() - started})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True, choices=(6, 7))
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    generate(parser.parse_args())


if __name__ == "__main__":
    main()
