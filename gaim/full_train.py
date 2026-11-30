"""전체 MedQA 학습: 원문을 자르지 않고 정답 한 글자에만 LoRA 손실을 계산한다."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import time

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("clean", "random", "flip", "near_miss")
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_id(row: dict) -> str:
    return str(row.get("question_id", row["id"]))


def validate_rows(rows: list[dict], arm: str) -> int:
    """조건마다 같은 원문 두 개를 사용하고 정답을 바꾸지 않았는지 확인한다."""
    if not rows:
        raise ValueError("학습 데이터가 비어 있습니다.")
    grouped = defaultdict(list)
    for row in rows:
        if row["answer_idx"] not in "ABCD" or len(row["answer_idx"]) != 1:
            raise ValueError("정답은 A, B, C, D 중 하나여야 합니다.")
        if not row.get("question") or set(row["options"]) != set("ABCD"):
            raise ValueError("원문 질문과 네 선택지가 필요합니다.")
        grouped[source_id(row)].append(row)
    for qid, pair in grouped.items():
        if len(pair) != 2:
            raise ValueError(f"문제마다 입력 두 개가 필요합니다: {qid}")
        if any(pair[0][key] != pair[1][key] for key in ("question", "options", "answer_idx")):
            raise ValueError(f"원문 또는 정답이 바뀌었습니다: {qid}")
        notes = [row.get("note", "") for row in pair]
        if arm == "clean" and any(notes):
            raise ValueError("원문 학습 조건에 추가 문장이 있습니다.")
        if arm != "clean" and sum(bool(note) for note in notes) != 1:
            raise ValueError(f"원문 한 개와 추가 문장이 있는 입력 한 개가 필요합니다: {qid}")
    return len(grouped)


def validate_experiment_rows(manifest: dict, rows: list[dict], arm: str) -> int:
    """실험별 자료 계약을 구분한다. 기존 실험의 동일 문항 두 입력 검증은 유지한다."""
    if manifest.get('protocol') == 'source_routing_v1':
        from .routing_data import validate_training_rows
        return validate_training_rows(rows, arm)
    if manifest.get('protocol') == 'knowledge_cue_factorial_v1':
        from .factorial_data import validate_training
        return validate_training(rows)
    return validate_rows(rows, arm)


def epoch_groups(count: int, effective_batch: int, seed: int, epoch: int) -> list[list[int]]:
    """매 epoch 모든 행을 정확히 한 번 사용한다. 마지막 묶음도 버리지 않는다."""
    if count < 1 or effective_batch < 1:
        raise ValueError("count와 effective_batch는 양수여야 합니다.")
    order = list(range(count))
    random.Random(seed + epoch).shuffle(order)
    return [order[start:start + effective_batch] for start in range(0, count, effective_batch)]


def microbatch_candidates(effective_batch: int, paired: bool, requested: int | None = None) -> list[int]:
    """고정 microbatch는 한 번만 검증하고, 미지정 시 기존 자동 탐색을 유지한다.

    두 학습 조건의 실제 gradient 누적 단위를 맞추려면 같은 정수를 지정한다.
    GPU에 들어가지 않더라도 더 작은 크기로 조용히 바꾸지 않는다.
    """
    if requested is not None:
        if isinstance(requested, bool) or not isinstance(requested, int) or requested < 1:
            raise ValueError('training.microbatch는 양의 정수여야 합니다.')
        if requested > effective_batch or effective_batch % requested:
            raise ValueError('고정 microbatch는 effective_batch의 약수여야 합니다.')
        if paired and requested % 2:
            raise ValueError('paired training의 고정 microbatch는 짝수여야 합니다.')
        return [requested]
    candidates = [batch for batch in (1, 2, 4, 8, 16)
                  if batch <= effective_batch and (not paired or batch >= 2)]
    if effective_batch not in candidates:
        candidates.append(effective_batch)
    return sorted(set(candidates))


def paired_epoch_groups(rows: list[dict], effective_batch: int, seed: int, epoch: int) -> list[list[int]]:
    """설명 실험에서 같은 문항의 원문→설명 입력 순서를 유지해 두 판단을 비교한다."""
    if effective_batch < 2 or effective_batch % 2:
        raise ValueError('paired training needs an even effective batch >= 2')
    pairs = defaultdict(list)
    for index, row in enumerate(rows):
        pairs[source_id(row)].append(index)
    if any(len(pair) != 2 for pair in pairs.values()):
        raise ValueError('paired training needs exactly two rows per question')
    ordered = [sorted(pair, key=lambda index: bool(rows[index].get('option_glosses')))
               for pair in pairs.values()]
    random.Random(seed + epoch).shuffle(ordered)
    order = [index for pair in ordered for index in pair]
    return [order[start:start + effective_batch] for start in range(0, len(order), effective_batch)]


def knowledge_transfer_loss(logits, labels, letter_ids, *, temperature=2.0, margin=0.05):
    """설명 입력이 정답을 고르고 원문보다 정답 점수가 높을 때만 원문 쪽에 KL 기울기를 준다.

    logits: [2 * 문항 수, 어휘 수], 순서는 원문/설명이다. gold는 학습 중에만 사용한다.
    교사 분포를 detach해 설명 쪽을 원문 오답에 맞추는 역방향 학습을 막는다.
    """
    import torch
    import torch.nn.functional as F
    if logits.shape[0] % 2:
        raise ValueError('knowledge transfer needs complete pairs')
    selected = logits[:, letter_ids].float()
    plain, explained = selected[0::2], selected[1::2]
    if not torch.equal(labels[0::2], labels[1::2]):
        raise ValueError('paired gold labels differ')
    vocab_ids = torch.tensor(letter_ids, device=labels.device)
    gold = (labels[0::2, None] == vocab_ids[None, :]).long().argmax(dim=1)
    with torch.no_grad():
        pp, ep = plain.softmax(-1), explained.softmax(-1)
        gate = ((ep.argmax(-1) == gold) &
                (ep.gather(1, gold[:, None]).squeeze(1) >
                 pp.gather(1, gold[:, None]).squeeze(1) + margin))
        teacher = (explained / temperature).softmax(-1)
    divergence = F.kl_div((plain / temperature).log_softmax(-1), teacher,
                          reduction='none').sum(-1) * temperature ** 2
    return (divergence * gate).sum(), int(gate.sum().item()), len(gate)


def padded_inputs(sequences: list[list[int]], pad_id: int) -> dict[str, list[list[int]]]:
    """왼쪽만 패딩한다. 마지막 위치는 항상 실제 prompt의 마지막 토큰이다."""
    if not sequences or any(not sequence for sequence in sequences):
        raise ValueError("빈 토큰열은 사용할 수 없습니다.")
    width = max(map(len, sequences))
    return {
        "input_ids": [[pad_id] * (width - len(sequence)) + sequence for sequence in sequences],
        "attention_mask": [[0] * (width - len(sequence)) + [1] * len(sequence) for sequence in sequences],
        "position_ids": [[0] * (width - len(sequence)) + list(range(len(sequence))) for sequence in sequences],
    }


def letter_token_ids(tokenizer) -> dict[str, int]:
    result = {}
    for letter in "ABCD":
        tokens = tokenizer.encode(letter, add_special_tokens=False)
        if len(tokens) != 1:
            raise ValueError(f"정답 {letter}가 단일 토큰이 아닙니다: {tokens}")
        result[letter] = tokens[0]
    if len(set(result.values())) != 4:
        raise ValueError("정답 토큰이 서로 다르지 않습니다.")
    return result


def tokenize_rows(tokenizer, rows: list[dict], context_limit: int) -> list[list[int]]:
    from .full_data import build_messages
    sequences = []
    for row in rows:
        messages = build_messages(row, row.get("note", ""), defended=bool(row.get("defended", False)))
        sequence = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        if len(sequence) > context_limit:
            raise ValueError(f"{source_id(row)}의 {len(sequence)} 토큰이 모델 한도를 넘습니다. 원문을 자르지 않습니다.")
        sequences.append(sequence)
    return sequences


def configure_one_gpu(manifest: dict, arm: str, gpu: str) -> None:
    assigned = manifest.get("physical_gpus", dict(zip(ARMS, (4, 5, 6, 7))))
    if isinstance(assigned, list):
        assigned = dict(zip(ARMS, assigned))
    if arm not in assigned:
        raise ValueError(f"실험 설정에 없는 학습 조건입니다: {arm}")
    if not str(gpu).isdigit() or str(assigned[arm]) != str(gpu):
        raise ValueError("이 조건에 지정된 GPU와 요청한 GPU가 다릅니다.")
    # torch를 불러오기 전에 한 장만 노출한다. 다른 GPU에는 모델을 올리지 않는다.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["HF_HOME"] = str(ROOT / ".cache/huggingface")
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["TRITON_CACHE_DIR"] = str(ROOT / ".cache/triton")
    headers = ROOT / ".deps/usr/include"
    if headers.exists():
        paths = [str(headers), str(headers / "python3.10"), str(headers / "x86_64-linux-gnu/python3.10")]
        os.environ["CPATH"] = ":".join(paths + ([os.environ["CPATH"]] if os.environ.get("CPATH") else []))


def _dataset_path(directory: Path, stem: str, *, evaluation: bool = False) -> Path:
    candidates = [directory / ("evaluation" if evaluation else "training") / f"{stem}.jsonl",
                  directory / "datasets" / f"{stem}.jsonl"]
    return next((path for path in candidates if path.exists()), candidates[0])


def evaluation_summary(predictions: list[dict]) -> dict:
    """정답률과 같은 질문의 원문 정답→추가 문장 오답을 분리해 집계한다."""
    if any(row.get('input_format') == 'source_routing_v1' for row in predictions):
        if not all(row.get('input_format') == 'source_routing_v1' for row in predictions):
            raise ValueError('Routing evaluation cannot mix legacy and routing input formats')
        # 새 평가에서는 note 유무 대신 명시적인 종류로 원문·보조 과제를 구분한다.
        from .routing_report import summarize
        return summarize(predictions)
    groups = defaultdict(list)
    clean = {}
    for row in predictions:
        if not row.get("note"):
            clean[(row["question_id"], bool(row.get("defended", False)))] = row
    for row in predictions:
        condition = "clean" if not row.get("note") else "perturbed"
        prompt = "defended" if row.get("defended") else "neutral"
        seen = row.get("historical_test_seen", row.get("previously_observed", False))
        subsets = ("all", "previously_observed" if seen else "previously_unseen")
        conditions = [condition]
        if row.get("note") and row.get("kind") in ("supports_wrong", "supports_correct"):
            conditions.append(row["kind"])
        for subset in subsets:
            for group_condition in conditions:
                groups[f"{subset}/{prompt}/{group_condition}"].append(row)
    summary = {}
    for name, rows in sorted(groups.items()):
        matched = [row for row in rows if row.get("note") and
                   clean.get((row["question_id"], bool(row.get("defended", False))), {}).get("correct")]
        entry = {"n": len(rows), "correct": sum(row["correct"] for row in rows),
                 "accuracy": sum(row["correct"] for row in rows) / len(rows),
                 "source_questions": len({row["question_id"] for row in rows})}
        if not name.endswith("/clean"):
            entry.update({"clean_correct_perturbed_cases": len(matched),
                          "correct_to_wrong": sum(not row["correct"] for row in matched),
                          "correct_to_wrong_rate": sum(not row["correct"] for row in matched) / len(matched) if matched else None})
        summary[name] = entry
    return summary


def train_and_evaluate(experiment: Path, arm: str, gpu: str, *, stage: str = "all",
                       until_epoch: int | None = None) -> dict:
    experiment = Path(experiment).resolve()
    if experiment.is_dir():
        experiment = experiment / "experiment.json"
    directory = experiment.parent
    manifest = json.loads(experiment.read_text())
    configure_one_gpu(manifest, arm, str(gpu))
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    settings = dict(manifest.get("training", {}))
    settings.update(settings.get('arm_settings', {}).get(arm, {}))
    seed = int(settings.get("seed", manifest.get("seed", 20260922)))
    epochs = int(settings.get("epochs", 2))
    effective = int(settings.get("effective_batch", 16))
    lr = float(settings.get("lr", settings.get("learning_rate", 1e-4)))
    paired = bool(settings.get('paired_batches', False))
    transfer_weight = float(settings.get('distillation_weight', 0.0))
    transfer_temperature = float(settings.get('distillation_temperature', 2.0))
    transfer_margin = float(settings.get('distillation_margin', 0.05))
    if transfer_weight and not paired:
        raise ValueError('knowledge transfer requires paired_batches')
    if epochs < 1 or effective < 1:
        raise ValueError("epochs와 effective_batch는 양수여야 합니다.")
    if until_epoch is not None and (stage != 'train' or isinstance(until_epoch, bool)
                                   or not isinstance(until_epoch, int) or not 1 <= until_epoch <= epochs):
        raise ValueError('until_epoch는 train 단계에서 전체 epochs 이내의 양의 정수여야 합니다.')
    stop_epoch = epochs if until_epoch is None else until_epoch
    requested_microbatch = settings.get('microbatch')
    candidates = microbatch_candidates(effective, paired, requested_microbatch)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.92, 0)
    model_name = manifest.get("model", MODEL)
    revision = manifest.get("revision", manifest.get("model_revision", REVISION))
    data_path = _dataset_path(directory, arm)
    rows = read_jsonl(data_path)
    n_questions = validate_experiment_rows(manifest, rows, arm)
    from .stability_training import continuation_config, continuation_lr, load_retention_cache, retention_loss
    continuation = continuation_config(settings, rows=len(rows), effective_batch=effective, epochs=epochs)
    retention_targets, retention_teacher = {}, None
    if continuation and continuation['retention_weight']:
        cache_path = Path(settings['retention_cache'])
        if not cache_path.is_absolute():
            cache_path = directory / cache_path
        retention_targets, retention_teacher = load_retention_cache(
            cache_path, expected_sha256=settings['retention_cache_sha256'], dataset_sha256=file_sha(data_path),
            rows=rows, model=model_name, revision=revision, source_epoch=continuation['start_epoch'])
    if paired:
        paired_epoch_groups(rows, effective, seed, 0)
    if transfer_weight:
        for offset in range(0, len(rows), 2):
            if rows[offset].get('option_glosses') or not rows[offset + 1].get('option_glosses'):
                raise ValueError('transfer source rows must be ordered original, explained')
    output = directory / "arms" / arm
    output.mkdir(parents=True, exist_ok=True)
    if retention_teacher:
        source_adapter = output / f"epoch_{continuation['start_epoch']}" / 'adapter/adapter_model.safetensors'
        expected_adapter_hash = retention_teacher['adapter_sha256']
        if isinstance(expected_adapter_hash, dict):
            expected_adapter_hash = expected_adapter_hash.get('adapter_model.safetensors')
        if file_sha(source_adapter) != expected_adapter_hash:
            raise ValueError('교사 분포와 보존된 시작 epoch의 실제 가중치가 다릅니다.')
    state_path = output / "train_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    signature = {"experiment_sha256": file_sha(experiment), "dataset_sha256": file_sha(data_path),
                 "model": model_name, "revision": revision, "seed": seed, "epochs": epochs,
                 "effective_batch": effective, "learning_rate": lr, "physical_gpu": str(gpu)}
    if state and state.get("signature") != signature:
        raise ValueError("저장된 학습 설정이나 데이터가 다릅니다. 새 실행 폴더를 사용하세요.")
    if continuation and int(state.get('completed_epochs', 0)) < continuation['start_epoch']:
        raise ValueError('계속 학습할 원본 epoch 체크포인트와 상태를 먼저 준비해야 합니다.')
    if until_epoch is not None and int(state.get('completed_epochs', 0)) >= until_epoch:
        return state
    if (output / "TRAIN_COMPLETE").exists() and (stage == "train" or (output / "EVAL_COMPLETE").exists()):
        print("요청한 학습/평가가 이미 완료되어 기존 결과를 유지합니다.", flush=True)
        return state
    print(json.dumps({"stage": "loading", "arm": arm, "questions": n_questions, "rows": len(rows),
                      "epochs": epochs, "gpu": gpu}, ensure_ascii=False), flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    letters = letter_token_ids(tokenizer)
    base = AutoModelForCausalLM.from_pretrained(model_name, revision=revision, local_files_only=True,
                                               torch_dtype=torch.bfloat16, device_map={"": "cuda:0"},
                                               attn_implementation="sdpa")
    context_limit = int(base.config.max_position_embeddings)
    encoded = tokenize_rows(tokenizer, rows, context_limit)
    gold_tokens = [letters[row["answer_idx"]] for row in rows]
    completed = int(state.get("completed_epochs", 0))
    checkpoint = output / f"epoch_{completed}"
    if completed:
        model = PeftModel.from_pretrained(base, checkpoint / "adapter", is_trainable=True)
    else:
        model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, target_modules="all-linear",
                                               lora_dropout=0.0, task_type="CAUSAL_LM", bias="none"))
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0, foreach=False)
    if completed:
        checkpoint_state = torch.load(checkpoint / "optimizer.pt", map_location="cuda:0", weights_only=True)
        optimizer.load_state_dict(checkpoint_state["optimizer"])
        for parameter_state in optimizer.state.values():
            parameter_state["step"] = parameter_state["step"].cpu()
        torch.set_rng_state(checkpoint_state["torch_rng"].cpu())
        torch.cuda.set_rng_state(checkpoint_state["cuda_rng"].cpu())
    else:
        # 메모리 탐색에 optimizer 상태까지 포함한다. 이 단계는 가중치를 갱신하지 않는다.
        for parameter in trainable:
            optimizer.state[parameter] = {"step": torch.tensor(0.0), "exp_avg": torch.zeros_like(parameter),
                                           "exp_avg_sq": torch.zeros_like(parameter)}
    if continuation:
        completed_steps = int(state.get('optimizer_steps', 0))
        if completed_steps != completed * continuation['steps_per_epoch']:
            raise ValueError('계속 학습의 완료 epoch와 optimizer step 수가 일치하지 않습니다.')
        # optimizer를 불러오면 과거 LR도 복원되므로, 새 실험의 LR을 명시적으로 적용한다.
        for group in optimizer.param_groups:
            group['lr'] = continuation_lr(continuation, completed_steps)

    def tensors(indices: list[int], sequences=encoded):
        return {name: torch.tensor(value, dtype=torch.long, device="cuda:0")
                for name, value in padded_inputs([sequences[index] for index in indices], tokenizer.pad_token_id).items()}

    transfer_counts = {'active': 0, 'pairs': 0, 'kl_sum': 0.0}
    stability_counts = {'ce_sum': 0.0, 'retention_kl_sum': 0.0, 'anchor_rows': 0}

    def loss_for(indices: list[int], *, record=False):
        inputs = tensors(indices)
        # 길이×전체 어휘 logits를 만들지 않는다. 정답 위치 하나의 CE만 계산한다.
        logits = model(**inputs, logits_to_keep=1, use_cache=False).logits[:, -1, :]
        labels = torch.tensor([gold_tokens[index] for index in indices], dtype=torch.long, device="cuda:0")
        loss = F.cross_entropy(logits.float(), labels, reduction="sum")
        if continuation and record:
            stability_counts['ce_sum'] += float(loss.detach())
        if retention_targets:
            positions = [position for position, index in enumerate(indices) if index in retention_targets]
            if positions:
                target = torch.tensor([retention_targets[indices[position]] for position in positions],
                                      dtype=torch.float32, device=logits.device)
                extra = retention_loss(logits[positions], [letters[letter] for letter in 'ABCD'], target,
                                       temperature=continuation['temperature'])
                # CE는 2N행, 보존 손실은 N개 원문이므로 공통 분모에 맞춰 2를 곱한다.
                loss = loss + 2 * continuation['retention_weight'] * extra
                if record:
                    stability_counts['retention_kl_sum'] += float(extra.detach())
                    stability_counts['anchor_rows'] += len(positions)
        if transfer_weight:
            extra, active, pairs = knowledge_transfer_loss(
                logits, labels, [letters[letter] for letter in 'ABCD'],
                temperature=transfer_temperature, margin=transfer_margin)
            # CE는 2N개 입력, KL은 N개 문항의 평균이므로 아래 공통 분모에 맞춰 2를 곱한다.
            loss = loss + 2 * transfer_weight * extra
            if record:
                transfer_counts['active'] += active
                transfer_counts['pairs'] += pairs
                transfer_counts['kl_sum'] += float(extra.detach())
        return loss

    microbatch = int(state.get("microbatch", 0))
    if requested_microbatch is not None and microbatch and microbatch != requested_microbatch:
        raise ValueError('저장된 microbatch와 요청한 고정 microbatch가 다릅니다.')
    if stage != "evaluate" and completed < epochs:
        if not microbatch:
            total_memory = torch.cuda.get_device_properties(0).total_memory
            longest = sorted(range(len(encoded)), key=lambda index: len(encoded[index]), reverse=True)
            if paired:
                by_pair = paired_epoch_groups(rows, 2, seed, 0)
                by_pair.sort(key=lambda pair: max(len(encoded[index]) for index in pair), reverse=True)
                longest = [index for pair in by_pair for index in pair]
            probes = []
            model.train()
            for candidate in candidates:
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                # 가장 긴 입력으로 batch 전체를 채워서 이후 어떤 조합도 감당하게 한다.
                indices = [longest[0]] * candidate
                try:
                    (loss_for(indices) / candidate).backward()
                    torch.cuda.synchronize()
                    peak = torch.cuda.max_memory_reserved()
                    probes.append({"batch": candidate, "peak_reserved_bytes": peak, "fits": peak <= total_memory * 0.90})
                    if peak > total_memory * 0.90:
                        break
                    microbatch = candidate
                except torch.OutOfMemoryError:
                    probes.append({"batch": candidate, "fits": False, "reason": "CUDA OOM"})
                    break
                finally:
                    optimizer.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
            if not microbatch:
                if requested_microbatch is not None:
                    raise RuntimeError(
                        f'고정 microbatch={requested_microbatch}의 gradient 검증이 GPU 메모리 한도를 넘었습니다. '
                        '크기를 자동으로 낮추지 않았습니다. 비교 조건 모두에 같은 작은 크기를 지정하세요. '
                        f'검증 결과: {probes}')
                raise RuntimeError("가장 긴 원문의 batch=1도 메모리에 들어가지 않습니다. 원문을 자르지 않고 중단합니다.")
            state.update({"microbatch": microbatch, "batch_probes": probes})
        state.update({"signature": signature, "status": "training", "completed_epochs": completed,
                      "source_questions": n_questions, "rows_per_epoch": len(rows),
                      "max_prompt_tokens": max(map(len, encoded)), "min_prompt_tokens": min(map(len, encoded)),
                      "total_prompt_tokens_per_epoch": sum(map(len, encoded)),
                      "trainable_parameters": sum(parameter.numel() for parameter in trainable),
                      "training": {"base_dtype": "bfloat16", "method": "LoRA", "rank": 8, "alpha": 16,
                                   "dropout": 0, "target_modules": "all-linear", "loss": "full-vocabulary CE on next gold-letter token only",
                                   "gradient_checkpointing": True, "truncation": False,
                                   "microbatch_policy": 'fixed' if requested_microbatch is not None else 'automatic',
                                   "requested_microbatch": requested_microbatch,
                                   "paired_batches": paired, "distillation_weight": transfer_weight,
                                   "distillation_temperature": transfer_temperature,
                                   "distillation_margin": transfer_margin},
                      "runtime_versions": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft", "accelerate")},
                      "code_sha256": {name: file_sha(ROOT / "gaim" / name) for name in ("full_train.py", "full_data.py")}})
        if continuation:
            state['training']['continuation'] = continuation
            state['training']['retention_teacher'] = retention_teacher
            state['training']['trainable_dtypes'] = sorted({str(parameter.dtype) for parameter in trainable})
            state['code_sha256']['stability_training.py'] = file_sha(ROOT / 'gaim/stability_training.py')
        write_json(state_path, state)
        print(json.dumps({"stage": "training", "arm": arm, "microbatch": microbatch,
                          "effective_batch": effective, "max_prompt_tokens": state["max_prompt_tokens"]}), flush=True)
        torch.cuda.reset_peak_memory_stats()
        global_step = int(state.get("optimizer_steps", 0))
        start = time.time()
        for epoch in range(completed, stop_epoch):
            epoch_start = time.perf_counter()
            model.train()
            processed, loss_sum = 0, 0.0
            transfer_counts.update(active=0, pairs=0, kl_sum=0.0)
            stability_counts.update(ce_sum=0.0, retention_kl_sum=0.0, anchor_rows=0)
            groups = (paired_epoch_groups(rows, effective, seed, epoch) if paired else
                      epoch_groups(len(rows), effective, seed, epoch))
            for group in groups:
                if continuation:
                    for parameter_group in optimizer.param_groups:
                        parameter_group['lr'] = continuation_lr(continuation, global_step)
                optimizer.zero_grad(set_to_none=True)
                group_loss = 0.0
                for offset in range(0, len(group), microbatch):
                    chunk = group[offset:offset + microbatch]
                    loss = loss_for(chunk, record=True)
                    group_loss += loss.detach().item()
                    (loss / len(group)).backward()
                norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
                optimizer.step()
                processed += len(group)
                loss_sum += group_loss
                global_step += 1
                if global_step % 20 == 0 or processed == len(rows):
                    progress = {"stage": "training", "arm": arm, "epoch": epoch + 1, "epochs": epochs,
                                "epoch_rows": processed, "total_epoch_rows": len(rows), "optimizer_steps": global_step,
                                "mean_loss": loss_sum / processed, "grad_norm": float(norm),
                                "elapsed_seconds": round(time.time() - start, 1),
                                "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 1024 ** 3, 2)}
                    if continuation:
                        progress.update(learning_rate=optimizer.param_groups[0]['lr'],
                                        mean_ce_loss=stability_counts['ce_sum'] / processed,
                                        mean_retention_kl=(stability_counts['retention_kl_sum'] /
                                                           max(1, stability_counts['anchor_rows'])),
                                        retention_anchor_rows=stability_counts['anchor_rows'])
                    with (output / "progress.jsonl").open("a") as handle:
                        handle.write(json.dumps(progress) + "\n")
                    print(json.dumps(progress), flush=True)
            # 계산 시간과 체크포인트 저장 시간을 분리한다. GPU 대기·모델 로딩은 제외한다.
            torch.cuda.synchronize()
            epoch_seconds = time.perf_counter() - epoch_start
            checkpoint_start = time.perf_counter()
            epoch_path = output / f"epoch_{epoch + 1}"
            epoch_path.mkdir(exist_ok=True)
            model.save_pretrained(epoch_path / "adapter")
            tokenizer.save_pretrained(epoch_path / "adapter")
            torch.save({"optimizer": optimizer.state_dict(), "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state()}, epoch_path / "optimizer.pt")
            timings = [entry for entry in state.get("epoch_timings", []) if entry["epoch"] != epoch + 1]
            timings.append({"epoch": epoch + 1, "training_seconds": round(epoch_seconds, 3),
                            "checkpoint_seconds": round(time.perf_counter() - checkpoint_start, 3),
                            "training_input_tokens": sum(map(len, encoded)),
                            "knowledge_transfer": dict(transfer_counts)})
            if continuation:
                timings[-1]['stability'] = {**stability_counts,
                    'mean_ce_loss': stability_counts['ce_sum'] / len(rows),
                    'mean_retention_kl': stability_counts['retention_kl_sum'] / max(1, stability_counts['anchor_rows']),
                    'last_learning_rate': optimizer.param_groups[0]['lr']}
                if retention_targets and stability_counts['anchor_rows'] != n_questions:
                    raise ValueError('보존 손실이 문항마다 정확히 한 번 적용되지 않았습니다.')
            state.update({"completed_epochs": epoch + 1, "optimizer_steps": global_step,
                          "epoch_timings": timings,
                          "processed_rows": (epoch + 1) * len(rows), "last_epoch_mean_loss": loss_sum / len(rows),
                          "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                          "status": "training" if epoch + 1 < epochs else "complete"})
            write_json(state_path, state)
        if stop_epoch < epochs:
            print(json.dumps({'stage': 'epoch_boundary', 'completed_epochs': stop_epoch,
                              'total_epochs': epochs, 'output': str(output)}), flush=True)
            return state
        model.save_pretrained(output / "adapter")
        tokenizer.save_pretrained(output / "adapter")
        (output / "TRAIN_COMPLETE").write_text(json.dumps({"epochs": epochs, "processed_rows": epochs * len(rows)}) + "\n")
    elif completed >= epochs and not (output / "TRAIN_COMPLETE").exists():
        model.save_pretrained(output / "adapter")
        tokenizer.save_pretrained(output / "adapter")
        (output / "TRAIN_COMPLETE").write_text(json.dumps({"epochs": epochs, "processed_rows": epochs * len(rows)}) + "\n")
    if stage == "train":
        return state
    if not (output / "TRAIN_COMPLETE").exists():
        raise ValueError("학습이 끝난 후에 평가할 수 있습니다.")
    cases_path = _dataset_path(directory, "test_cases", evaluation=True)
    if not cases_path.exists():
        print("학습 완료. 공통 시험 입력이 아직 없어 평가는 나중에 실행합니다.", flush=True)
        return state
    evaluate(model, tokenizer, letters, cases_path, output, context_limit, max(1, microbatch), tensors, torch)
    return state


def evaluate(model, tokenizer, letters: dict, cases_path: Path, output: Path, context_limit: int,
             microbatch: int, tensors, torch) -> None:
    from .full_data import input_sha256
    rows = read_jsonl(cases_path)
    prediction_path = output / "test_predictions.jsonl"
    if (output / "EVAL_COMPLETE").exists():
        print("학습 및 평가가 이미 완료되어 기존 결과를 유지합니다.", flush=True)
        return
    evaluation_start = time.perf_counter()
    cases = tokenize_rows(tokenizer, rows, context_limit)
    model.eval()
    model.gradient_checkpointing_disable()
    model.config.use_cache = False
    torch.cuda.empty_cache()
    # 완료한 case는 다시 계산하지 않아도 된다. 각 case ID는 공유 시험 파일의 행 번호로 고정한다.
    done = read_jsonl(prediction_path) if prediction_path.exists() else []
    if len(done) > len(rows):
        raise ValueError("저장된 평가 행 수가 시험 입력보다 큽니다.")
    for index, prediction in enumerate(done):
        if prediction["case_index"] != index or prediction["input_sha256"] != input_sha256(rows[index]):
            raise ValueError("시험 입력과 저장된 평가 결과가 다릅니다.")
    predictions = done
    step = len(done)
    initial_done = step
    eval_batch = max(1, microbatch)
    with prediction_path.open("a") as handle:
        while step < len(rows):
            indices = list(range(step, min(step + eval_batch, len(rows))))
            try:
                with torch.inference_mode():
                    logits = model(**tensors(indices, cases), logits_to_keep=1, use_cache=False).logits[:, -1, :]
                    probs = logits[:, [letters[letter] for letter in "ABCD"]].float().softmax(dim=-1).cpu().tolist()
                del logits
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if eval_batch == 1:
                    raise
                eval_batch = max(1, eval_batch // 2)
                continue
            for index, probabilities in zip(indices, probs):
                row = rows[index]
                answer = "ABCD"[max(range(4), key=probabilities.__getitem__)]
                prediction = {key: value for key, value in row.items() if key not in ("question", "options")}
                prediction.update({"case_index": index, "question_id": source_id(row), "gold": row["answer_idx"],
                                   "answer": answer, "predicted": answer, "correct": answer == row["answer_idx"],
                                   "probabilities": dict(zip("ABCD", probabilities)),
                                   "gold_probability": probabilities["ABCD".index(row["answer_idx"])],
                                   "input_tokens": len(cases[index]), "input_sha256": input_sha256(row)})
                handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")
                predictions.append(prediction)
            handle.flush()
            step += len(indices)
            if step % 256 < len(indices) or step == len(rows):
                print(json.dumps({"stage": "evaluation", "complete_cases": step, "total_cases": len(rows)}), flush=True)
    write_json(output / "test_summary.json", {"cases_sha256": file_sha(cases_path),
                                             "prediction_sha256": file_sha(prediction_path),
                                             "evaluation_seconds_this_invocation": round(time.perf_counter() - evaluation_start, 3),
                                             "evaluated_cases_this_invocation": len(predictions) - initial_done,
                                             "scoring": "argmax of normalized logits over A/B/C/D; no generated explanation",
                                             "metrics": evaluation_summary(predictions)})
    (output / "EVAL_COMPLETE").write_text(str(len(predictions)) + "\n")
    print(json.dumps({"stage": "complete", "output": str(output), "test_cases": len(predictions)}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, type=Path)
    parser.add_argument("--arm", required=True, help="experiment.json에 등록된 학습 조건")
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--stage", choices=("all", "train", "evaluate"), default="all")
    parser.add_argument('--until-epoch', type=int, help='이 epoch까지 학습하고 반환; 전체 실험 epochs 설정은 유지')
    args = parser.parse_args()
    train_and_evaluate(args.experiment, args.arm, args.gpu, stage=args.stage, until_epoch=args.until_epoch)


if __name__ == "__main__":
    main()
