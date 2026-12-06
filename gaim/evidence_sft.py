"""환자 근거·QA 목표 전체를 학습하는 prompt-masked LoRA SFT.

입력 JSONL: id, question_id, messages, target, task(qa/evidence/contrast), loss_weight(선택).
자료의 임상 타당성·split 검증은 자료 생성기가 담당한다. 여기서는 입력 형식,
토큰 경계와 재개할 실행의 동일성을 검증한다. 모델/토크나이저는 로컬 캐시만 읽는다.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import fcntl
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import shutil
import socket
import time

from .full_train import MODEL, REVISION, ROOT, epoch_groups, file_sha, read_jsonl, write_json

IGNORE_INDEX = -100


@dataclass(frozen=True)
class TrainConfig:
    train: Path
    output: Path
    gpu: str
    initial_adapter: Path | None = None
    epochs: int = 2
    lr: float = 3e-6
    effective_batch: int = 16
    microbatch: int = 2
    max_length: int = 4096
    seed: int = 20261203
    padding_side: str = "right"
    group_by_question: bool = False

    def validate(self) -> None:
        for name in ("epochs", "effective_batch", "microbatch", "max_length"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not self.group_by_question and self.microbatch > self.effective_batch:
            raise ValueError("microbatch must not exceed effective_batch")
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("lr must be positive and finite")
        if not str(self.gpu).isdigit():
            raise ValueError("gpu must be one physical GPU number")
        if self.padding_side not in ("left", "right"):
            raise ValueError("padding_side must be left or right")


@dataclass(frozen=True)
class EncodedRow:
    id: str
    input_ids: list[int]
    labels: list[int]
    prompt_tokens: int
    question_id: str = ""
    loss_weight: float = 1.0

    @property
    def target_tokens(self) -> int:
        return len(self.input_ids) - self.prompt_tokens


def encode_rows(tokenizer, rows: list[dict], max_length: int) -> list[EncodedRow]:
    """완성된 chat을 토큰화하고 마지막 assistant 응답만 감독한다. 절대 자르지 않는다."""
    if not rows:
        raise ValueError("training data is empty")
    seen, encoded = set(), []
    for row in rows:
        for name in ("id", "question_id", "target"):
            if not isinstance(row.get(name), str) or not row[name].strip():
                raise ValueError(f"row needs a nonempty string {name}")
        if row["id"] in seen:
            raise ValueError(f"duplicate training row id: {row['id']}")
        seen.add(row["id"])
        if row.get("task") not in ("qa", "evidence", "contrast"):
            raise ValueError(f"invalid task: {row['id']}")
        weight = row.get("loss_weight", 1.0)
        if (isinstance(weight, bool) or not isinstance(weight, (int, float))
                or not math.isfinite(weight) or weight < 0):
            raise ValueError(f"loss_weight must be finite and nonnegative: {row['id']}")
        messages = row.get("messages")
        if (not isinstance(messages, list) or not messages
                or any(not isinstance(message, dict)
                       or message.get("role") not in ("system", "user", "assistant")
                       or not isinstance(message.get("content"), str) for message in messages)
                or messages[-1]["role"] != "user"):
            raise ValueError(f"messages must end in a user prompt: {row['id']}")
        prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        complete = tokenizer.apply_chat_template(
            messages + [{"role": "assistant", "content": row["target"]}],
            tokenize=True, add_generation_prompt=False)
        if not prompt or complete[:len(prompt)] != prompt or len(complete) <= len(prompt):
            raise ValueError(f"chat template changed the assistant token boundary: {row['id']}")
        if len(complete) > max_length:
            raise ValueError(f"{row['id']}: {len(complete)} tokens exceed max_length={max_length}; no truncation")
        # 마지막 응답 내용과 template의 종료 토큰을 포함하고, 앞선 모든 대화는 가린다.
        encoded.append(EncodedRow(row["id"], list(complete),
                                  [IGNORE_INDEX] * len(prompt) + list(complete[len(prompt):]), len(prompt),
                                  row["question_id"], float(weight)))
    weights = Counter()
    for row in encoded:
        weights[row.question_id] += row.loss_weight
    if any(weight <= 0 for weight in weights.values()):
        raise ValueError("each question needs positive total loss_weight")
    return encoded


def collate_rows(rows: list[EncodedRow], pad_id: int, padding_side: str = "right") -> dict:
    if not rows or padding_side not in ("left", "right"):
        raise ValueError("nonempty rows and a valid padding_side are required")
    width = max(len(row.input_ids) for row in rows)
    batch = {key: [] for key in ("input_ids", "labels", "attention_mask", "position_ids")}
    for row in rows:
        count = len(row.input_ids)
        padding = width - count
        real = {"input_ids": row.input_ids, "labels": row.labels,
                "attention_mask": [1] * count, "position_ids": list(range(count))}
        pad = {"input_ids": [pad_id] * padding, "labels": [IGNORE_INDEX] * padding,
               "attention_mask": [0] * padding, "position_ids": [0] * padding}
        for key in batch:
            batch[key].append(pad[key] + real[key] if padding_side == "left" else real[key] + pad[key])
    batch["loss_weights"] = [row.loss_weight for row in rows]
    return batch


def assistant_loss_sum(model, batch):
    """행별 응답 토큰 CE 평균에 loss_weight를 곱해 더한다. 실제 묶음 분모는 호출부가 나눈다."""
    import torch
    import torch.nn.functional as F
    labels = batch["labels"]
    # 위치 t의 logits는 t+1의 토큰을 예측한다. 전체 prompt 어휘 logits는 만들지 않는다.
    positions = torch.nonzero((labels[:, 1:] != IGNORE_INDEX).any(dim=0), as_tuple=False).flatten()
    if not len(positions):
        raise ValueError("batch has no supervised assistant tokens")
    selected_labels = labels[:, positions + 1]
    logits = model(**{key: value for key, value in batch.items() if key not in ("labels", "loss_weights")},
                   logits_to_keep=positions, use_cache=False).logits
    token_loss = F.cross_entropy(logits.float().transpose(1, 2), selected_labels,
                                 ignore_index=IGNORE_INDEX, reduction="none")
    counts = (selected_labels != IGNORE_INDEX).sum(dim=1)
    if bool((counts == 0).any()):
        raise ValueError("each row needs supervised assistant tokens")
    return ((token_loss.sum(dim=1) / counts) * batch["loss_weights"]).sum()


def training_groups(encoded: list[EncodedRow], config: TrainConfig, epoch: int) -> list[tuple[list[int], int]]:
    """question 모드의 묶음은 전체 질문들을 포함하며 분모는 행 수가 아닌 질문 수다."""
    if not config.group_by_question:
        return [(group, len(group)) for group in epoch_groups(
            len(encoded), config.effective_batch, config.seed, epoch)]
    by_question = {}
    for index, row in enumerate(encoded):
        by_question.setdefault(row.question_id, []).append(index)
    questions = sorted(by_question)
    return [([index for question in group for index in by_question[questions[question]]], len(group))
            for group in epoch_groups(len(questions), config.effective_batch, config.seed, epoch)]


def adapter_hashes(path: Path) -> dict[str, str]:
    if not (path / "adapter_config.json").is_file():
        raise ValueError(f"adapter_config.json missing: {path}")
    weights = sorted(path.glob("adapter_model*.safetensors")) + sorted(path.glob("adapter_model*.bin"))
    if not weights:
        raise ValueError(f"adapter weights missing: {path}")
    return {item.name: file_sha(item) for item in [path / "adapter_config.json", *weights]}


def run_signature(config: TrainConfig) -> dict:
    return {"protocol": "assistant_token_sft_v1", "model": MODEL, "revision": REVISION,
            "train_sha256": file_sha(config.train),
            "initial_adapter_sha256": adapter_hashes(config.initial_adapter) if config.initial_adapter else None,
            "epochs": config.epochs, "learning_rate": config.lr, "effective_batch": config.effective_batch,
            "microbatch": config.microbatch, "max_length": config.max_length, "seed": config.seed,
            "physical_gpu": str(config.gpu), "padding_side": config.padding_side,
            "group_by_question": config.group_by_question,
            "loss": "weighted mean assistant-token CE per row; divide by actual questions" if config.group_by_question
                    else "weighted mean assistant-token CE per row; divide by actual rows",
            "source_sha256": {name: file_sha(ROOT / "gaim" / name)
                              for name in ("evidence_sft.py", "full_train.py")},
            "runtime_versions": {name: importlib.metadata.version(name)
                                 for name in ("torch", "transformers", "peft", "accelerate")}}


def load_run_state(output: Path, signature: dict) -> dict:
    """원자적으로 완성된 epoch만 재개한다. 저장 중단 후 최상위 state가 뒤처져도 복구한다."""
    paths = ([output / "train_state.json"] if (output / "train_state.json").exists() else [])
    paths += [path / "train_state.json" for path in output.glob("epoch_*")
              if path.is_dir() and path.name.removeprefix("epoch_").isdigit()]
    states = []
    for path in paths:
        state = json.loads(path.read_text())
        if state.get("signature") != signature:
            raise ValueError("saved data/configuration/source identity differs; use a new output directory")
        states.append(state)
    if not states:
        if output.exists() and any(path.name != ".train.lock" for path in output.iterdir()):
            raise ValueError("output has files but no resumable training state")
        return {"signature": signature, "completed_epochs": 0, "optimizer_steps": 0,
                "processed_rows": 0, "processed_input_tokens": 0, "processed_target_tokens": 0,
                "training_seconds": 0.0, "epoch_timings": []}
    state = max(states, key=lambda value: value["completed_epochs"])
    if state["completed_epochs"]:
        checkpoint = output / f"epoch_{state['completed_epochs']}"
        hashes = json.loads((checkpoint / "checkpoint_sha256.json").read_text())
        for name, expected in hashes.items():
            if file_sha(checkpoint / name) != expected:
                raise ValueError(f"checkpoint integrity differs: {name}")
        checkpoint_state = json.loads((checkpoint / "train_state.json").read_text())
        if checkpoint_state != state:
            raise ValueError("top-level state differs from the committed epoch checkpoint")
    return state


def save_checkpoint(model, tokenizer, optimizer, output: Path, state: dict, device) -> None:
    import torch
    epoch = state["completed_epochs"]
    destination = output / f"epoch_{epoch}"
    if destination.exists():
        raise ValueError(f"refusing to replace an existing epoch: {destination}")
    temporary = output / f".epoch_{epoch}.incomplete.{os.getpid()}"
    temporary.mkdir()
    model.save_pretrained(temporary / "adapter")
    tokenizer.save_pretrained(temporary / "adapter")
    # optimizer 직후의 RNG를 저장하여 재개 로딩 중 소비한 난수와 분리한다.
    torch.save({"optimizer": optimizer.state_dict(), "torch_rng": torch.get_rng_state(),
                "python_rng": random.getstate(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None},
               temporary / "optimizer.pt")
    write_json(temporary / "train_state.json", state)
    write_json(temporary / "checkpoint_sha256.json",
               {str(path.relative_to(temporary)): file_sha(path)
                for path in sorted(temporary.rglob("*")) if path.is_file()})
    temporary.rename(destination)
    write_json(output / "train_state.json", state)


def restore_optimizer_rng(optimizer, checkpoint: Path, device) -> None:
    import torch
    saved = torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=True)
    optimizer.load_state_dict(saved["optimizer"])
    # Adam의 step은 host에 두고, moment는 load_state_dict가 parameter 장치로 옮긴다.
    for value in optimizer.state.values():
        value["step"] = value["step"].cpu()
    random.setstate(saved["python_rng"])
    torch.set_rng_state(saved["torch_rng"])
    if device.type == "cuda":
        if saved["cuda_rng"] is None:
            raise ValueError("CUDA RNG is missing from the checkpoint")
        torch.cuda.set_rng_state(saved["cuda_rng"], device)


def train_epochs(model, tokenizer, optimizer, encoded: list[EncodedRow], config: TrainConfig,
                 state: dict, *, until_epoch: int | None = None) -> dict:
    """추론/probe 없이 매 epoch 모든 행을 한 번씩 학습하고 epoch 경계에 저장한다."""
    import torch
    stop = config.epochs if until_epoch is None else until_epoch
    if isinstance(stop, bool) or not isinstance(stop, int) or not 1 <= stop <= config.epochs:
        raise ValueError("until_epoch must be within configured epochs")
    device = next(model.parameters()).device
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    total_input = sum(len(row.input_ids) for row in encoded)
    total_target = sum(row.target_tokens for row in encoded)
    units_per_epoch = len({row.question_id for row in encoded}) if config.group_by_question else len(encoded)
    steps_per_epoch = math.ceil(units_per_epoch / config.effective_batch)
    completed = state["completed_epochs"]
    expected = {"processed_rows": completed * len(encoded), "optimizer_steps": completed * steps_per_epoch,
                "processed_input_tokens": completed * total_input,
                "processed_target_tokens": completed * total_target}
    if any(state.get(key) != value for key, value in expected.items()):
        raise ValueError("checkpoint epoch/row/token/optimizer counters disagree")
    for epoch in range(completed, stop):
        model.train()
        start = time.perf_counter()
        processed = input_tokens = target_tokens = units = 0
        loss_sum = 0.0
        for group_number, (group, denominator) in enumerate(training_groups(encoded, config, epoch), 1):
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(group), config.microbatch):
                rows = [encoded[index] for index in group[offset:offset + config.microbatch]]
                batch = {key: torch.tensor(value, dtype=torch.float32 if key == "loss_weights" else torch.long,
                                          device=device)
                         for key, value in collate_rows(rows, tokenizer.pad_token_id, config.padding_side).items()}
                loss = assistant_loss_sum(model, batch)
                loss_sum += float(loss.detach())
                # 마지막 불완전 묶음도 실제 질문 수(기본 모드: 행 수)로 나눈다.
                (loss / denominator).backward()
                del batch, loss
            norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            optimizer.step()
            processed += len(group)
            units += denominator
            input_tokens += sum(len(encoded[index].input_ids) for index in group)
            target_tokens += sum(encoded[index].target_tokens for index in group)
            global_step = state["optimizer_steps"] + group_number
            if global_step % 20 == 0 or processed == len(encoded):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed = state["training_seconds"] + time.perf_counter() - start
                all_input = state["processed_input_tokens"] + input_tokens
                remaining = config.epochs * total_input - all_input
                progress = {"stage": "training", "epoch": epoch + 1, "epochs": config.epochs,
                            "epoch_rows": processed, "total_epoch_rows": len(encoded),
                            "processed_rows": state["processed_rows"] + processed,
                            "processed_input_tokens": all_input,
                            "processed_target_tokens": state["processed_target_tokens"] + target_tokens,
                            "optimizer_steps": global_step, "mean_weighted_loss_per_unit": loss_sum / units,
                            "normalization_unit": "question" if config.group_by_question else "row",
                            "epoch_normalization_units": units,
                            "grad_norm": float(norm), "elapsed_training_seconds": elapsed,
                            "eta_training_seconds": remaining * elapsed / all_input,
                            "eta_basis": "observed input-token throughput; excludes loading/checkpoint time"}
                write_json(config.output / "progress.json", progress)
                with (config.output / "progress.jsonl").open("a") as handle:
                    handle.write(json.dumps(progress) + "\n")
                print(json.dumps(progress), flush=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        training_seconds = time.perf_counter() - start
        state = {**state, "completed_epochs": epoch + 1, "optimizer_steps": (epoch + 1) * steps_per_epoch,
                 "processed_rows": (epoch + 1) * len(encoded),
                 "processed_input_tokens": (epoch + 1) * total_input,
                 "processed_target_tokens": (epoch + 1) * total_target,
                 "training_seconds": state["training_seconds"] + training_seconds,
                 "last_epoch_mean_weighted_loss_per_unit": loss_sum / units_per_epoch,
                 "status": "complete" if epoch + 1 == config.epochs else "epoch_boundary",
                 "epoch_timings": state["epoch_timings"] + [{"epoch": epoch + 1,
                    "training_seconds": training_seconds, "training_rows": processed,
                    "input_tokens": input_tokens, "supervised_target_tokens": target_tokens}]}
        if device.type == "cuda":
            state.update(peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                         peak_allocated_bytes=torch.cuda.max_memory_allocated(device))
        save_checkpoint(model, tokenizer, optimizer, config.output, state, device)
    if state["completed_epochs"] == config.epochs and not (config.output / "TRAIN_COMPLETE").exists():
        # 최종 adapter는 저장된 마지막 epoch의 동일 파일이며, 별도 학습은 하지 않는다.
        source = config.output / f"epoch_{config.epochs}" / "adapter"
        destination = config.output / "adapter"
        if destination.exists():
            for path in source.iterdir():
                if path.is_file() and (not (destination / path.name).is_file()
                                       or file_sha(path) != file_sha(destination / path.name)):
                    raise ValueError("existing final adapter differs from the last epoch")
        else:
            temporary = config.output / f".adapter.incomplete.{os.getpid()}"
            shutil.copytree(source, temporary)
            temporary.rename(destination)
        write_json(config.output / "TRAIN_COMPLETE", {"epochs": config.epochs,
                   "processed_rows": state["processed_rows"], "train_sha256": state["signature"]["train_sha256"]})
    return state


def train(config: TrainConfig, *, until_epoch: int | None = None) -> dict:
    config.validate()
    if until_epoch is not None and (isinstance(until_epoch, bool) or not isinstance(until_epoch, int)
                                   or not 1 <= until_epoch <= config.epochs):
        raise ValueError("until_epoch must be within configured epochs")
    # torch를 import하기 전에 물리 GPU 하나만 노출하고 프로젝트 cache를 사용한다.
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(config.gpu)
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    from peft import LoraConfig, PeftConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    config.output.mkdir(parents=True, exist_ok=True)
    with (config.output / ".train.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        signature = run_signature(config)
        state = load_run_state(config.output, signature)
        if (config.output / "TRAIN_COMPLETE").exists() and state["completed_epochs"] == config.epochs:
            return state
        if until_epoch is not None and state["completed_epochs"] >= until_epoch:
            return state
        rows = read_jsonl(config.train)
        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
        tokenizer.padding_side = config.padding_side
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        encoded = encode_rows(tokenizer, rows, config.max_length)
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("training requires a CUDA GPU with BF16 support")
        torch.set_num_threads(2)
        torch.cuda.set_device(0)
        random.seed(config.seed)
        torch.manual_seed(config.seed)
        torch.cuda.manual_seed_all(config.seed)
        base = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, local_files_only=True,
                    torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa")
        if max(len(row.input_ids) for row in encoded) > base.config.max_position_embeddings:
            raise ValueError("training tokens exceed model context limit; no truncation")
        completed = state["completed_epochs"]
        checkpoint = config.output / f"epoch_{completed}"
        adapter = checkpoint / "adapter" if completed else config.initial_adapter
        if adapter:
            peft_config = PeftConfig.from_pretrained(adapter, local_files_only=True)
            if (peft_config.base_model_name_or_path != MODEL or peft_config.r != 8
                    or peft_config.lora_alpha != 16 or peft_config.lora_dropout != 0):
                raise ValueError("initial/resumed adapter must match Qwen, LoRA rank 8/alpha 16/dropout 0")
            model = PeftModel.from_pretrained(base, adapter, is_trainable=True, local_files_only=True)
        else:
            model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, target_modules="all-linear",
                         lora_dropout=0.0, task_type="CAUSAL_LM", bias="none"))
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=config.lr, weight_decay=0.0, foreach=False)
        if completed:
            restore_optimizer_rng(optimizer, checkpoint, torch.device("cuda:0"))
        else:
            state.update({"source_questions": len({row["question_id"] for row in rows}),
                          "rows_per_epoch": len(rows), "task_counts": dict(Counter(row["task"] for row in rows)),
                          "input_tokens_per_epoch": sum(len(row.input_ids) for row in encoded),
                          "target_tokens_per_epoch": sum(row.target_tokens for row in encoded),
                          "max_input_tokens": max(len(row.input_ids) for row in encoded),
                          "trainable_parameters": sum(parameter.numel() for parameter in trainable),
                          "initial_adapter": str(config.initial_adapter) if config.initial_adapter else None,
                          "hostname": socket.gethostname(), "gpu_name": torch.cuda.get_device_name(0),
                          "training": {"base_dtype": "bfloat16", "rank": 8, "alpha": 16,
                            "gradient_checkpointing": True, "truncation": False,
                            "row_weighting": "loss_weight (default 1.0)",
                            "normalization_unit": "question" if config.group_by_question else "row",
                            "prompt_loss": False, "assistant_template_terminator_loss": True}})
            write_json(config.output / "train_state.json", state)
        return train_epochs(model, tokenizer, optimizer, encoded, config, state, until_epoch=until_epoch)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--initial-adapter", type=Path)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-6)
    parser.add_argument("--effective-batch", type=int, default=16)
    parser.add_argument("--microbatch", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--padding-side", choices=("left", "right"), default="right")
    parser.add_argument("--group-by-question", action="store_true",
                        help="effective-batch counts questions; keep all their rows in each optimizer group")
    parser.add_argument("--until-epoch", type=int, help="save through this epoch, retaining the full run contract")
    args = vars(parser.parse_args())
    until_epoch = args.pop("until_epoch")
    train(TrainConfig(**args), until_epoch=until_epoch)


if __name__ == "__main__":
    main()
