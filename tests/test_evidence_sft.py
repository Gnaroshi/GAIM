"""CPU fixtures only: masks, actual-batch normalization and epoch resume; no research results."""
import copy
import json
from pathlib import Path
import random
from types import SimpleNamespace

import pytest

from gaim.evidence_sft import (IGNORE_INDEX, TrainConfig, assistant_loss_sum, collate_rows,
                               encode_rows, load_run_state, restore_optimizer_rng,
                               run_signature, train_epochs, training_groups)


class Tokenizer:
    pad_token_id = 0

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize
        result = []
        for message in messages:
            result += [1, {"system": 2, "user": 3, "assistant": 4}[message["role"]]]
            result += [5 + ord(char) % 17 for char in message["content"]]
            result += [22]
        return result + ([1, 4] if add_generation_prompt else [])

    def save_pretrained(self, path):
        path.mkdir(parents=True, exist_ok=True)
        (path / "tokenizer_config.json").write_text('{}')


def row(index=0, target="A", question_id=None, weight=1.0):
    return {"id": f"row:{index}", "question_id": question_id or f"train:{index}",
            "messages": [{"role": "system", "content": "task"},
                         {"role": "user", "content": "patient" + "." * index}],
            "target": target, "task": "qa", "loss_weight": weight}


def test_prompt_is_unchanged_and_only_final_assistant_is_supervised():
    tokenizer = Tokenizer()
    example = row(target="Evidence: patient\nAnswer: B")
    example["messages"].insert(1, {"role": "assistant", "content": "prior example"})
    encoded = encode_rows(tokenizer, [example], 4096)[0]
    prompt = tokenizer.apply_chat_template(example["messages"], tokenize=True, add_generation_prompt=True)
    assert encoded.input_ids[:encoded.prompt_tokens] == prompt
    assert encoded.labels[:encoded.prompt_tokens] == [IGNORE_INDEX] * len(prompt)
    assert encoded.labels[encoded.prompt_tokens:] == encoded.input_ids[encoded.prompt_tokens:]
    assert encoded.labels[-1] == 22  # assistant template terminator
    assert encoded.target_tokens > 1
    with pytest.raises(ValueError, match="no truncation"):
        encode_rows(tokenizer, [example], len(encoded.input_ids) - 1)


@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_padding_masks_real_positions_and_retains_first_target(padding_side):
    encoded = encode_rows(Tokenizer(), [row(), row(1, "Evidence: x\nAnswer: B")], 4096)
    batch = collate_rows(encoded, 0, padding_side)
    for index, item in enumerate(encoded):
        mask = batch["attention_mask"][index]
        real = [position for position, present in enumerate(mask) if present]
        assert [batch["input_ids"][index][position] for position in real] == item.input_ids
        assert [batch["position_ids"][index][position] for position in real] == list(range(len(item.input_ids)))
        assert [batch["labels"][index][position] for position in real] == item.labels
        assert all(label == IGNORE_INDEX for label, present in zip(batch["labels"][index], mask) if not present)
        first_target = real[item.prompt_tokens]
        assert mask[first_target - 1] == 1


@pytest.mark.parametrize("weight", [-1, float("inf"), float("nan"), True, "1"])
def test_invalid_row_weights_are_rejected(weight):
    with pytest.raises(ValueError, match="loss_weight"):
        encode_rows(Tokenizer(), [row(weight=weight)], 4096)


def test_zero_total_weight_and_duplicate_ids_are_rejected():
    with pytest.raises(ValueError, match="positive total"):
        encode_rows(Tokenizer(), [row(weight=0)], 4096)
    with pytest.raises(ValueError, match="duplicate"):
        encode_rows(Tokenizer(), [row(), row()], 4096)


def test_question_groups_preserve_whole_questions_and_last_partial(tmp_path):
    encoded = encode_rows(Tokenizer(), [row(index, question_id=f"q:{index // 3}", weight=0.5)
                                        for index in range(15)], 4096)
    config = TrainConfig(Path("unused"), tmp_path, "4", effective_batch=2, group_by_question=True)
    groups = training_groups(encoded, config, epoch=0)
    assert [denominator for _, denominator in groups] == [2, 2, 1]
    assert sorted(index for group, _ in groups for index in group) == list(range(15))
    for group, denominator in groups:
        assert len({encoded[index].question_id for index in group}) == denominator
        assert len(group) == 3 * denominator
    assert groups == training_groups(encoded, config, epoch=0)
    assert groups != training_groups(encoded, config, epoch=1)


@pytest.fixture
def torch():
    return pytest.importorskip("torch")


def toy_model(torch, dropout=0.0):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(23, 6)
            self.dropout = torch.nn.Dropout(dropout)
            self.projection = torch.nn.Linear(6, 23)

        def forward(self, input_ids, attention_mask, position_ids, logits_to_keep, use_cache):
            assert use_cache is False
            hidden = self.dropout(self.embedding(input_ids))
            return SimpleNamespace(logits=self.projection(hidden[:, logits_to_keep]))

        def save_pretrained(self, path):
            path.mkdir(parents=True, exist_ok=True)
            torch.save(self.state_dict(), path / "adapter_model.bin")
            (path / "adapter_config.json").write_text('{}')

    return Model()


def batch_tensors(torch, encoded, side="right"):
    return {key: torch.tensor(value, dtype=torch.float32 if key == "loss_weights" else torch.long)
            for key, value in collate_rows(encoded, 0, side).items()}


@pytest.mark.parametrize("side", ["left", "right"])
def test_selected_logits_match_explicit_shift_and_prompt_has_no_loss(torch, side):
    encoded = encode_rows(Tokenizer(), [row(), row(1, "long evidence target")], 4096)
    model = toy_model(torch)
    batch = batch_tensors(torch, encoded, side)
    actual = assistant_loss_sum(model, batch)
    logits = model(**{key: value for key, value in batch.items() if key not in ("labels", "loss_weights")},
                   logits_to_keep=slice(None), use_cache=False).logits
    expected = torch.tensor(0.0)
    for index in range(len(encoded)):
        mask = batch["labels"][index, 1:] != IGNORE_INDEX
        expected += torch.nn.functional.cross_entropy(logits[index, :-1][mask], batch["labels"][index, 1:][mask])
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("grouped", [False, True])
def test_microbatch_gradients_match_actual_group_normalization(torch, tmp_path, grouped):
    rows = [row(index, "x" * (index + 1), question_id=f"q:{index // 3}",
                weight=[0.5, 0.5, 0.25][index % 3]) for index in range(9)]
    encoded = encode_rows(Tokenizer(), rows, 4096)
    config = TrainConfig(Path("unused"), tmp_path, "4", effective_batch=2 if grouped else 4,
                         group_by_question=grouped)
    for indices, denominator in training_groups(encoded, config, 0):
        model = toy_model(torch)
        reference = copy.deepcopy(model)
        # 전체 묶음의 계산과, 길이가 다른 microbatch들의 누적 gradient를 비교한다.
        chosen = [encoded[index] for index in indices]
        (assistant_loss_sum(reference, batch_tensors(torch, chosen)) / denominator).backward()
        for start in range(0, len(chosen), 2):
            (assistant_loss_sum(model, batch_tensors(torch, chosen[start:start + 2])) / denominator).backward()
        for parameter, expected in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(parameter.grad, expected.grad, rtol=1e-5, atol=1e-7)


def test_question_normalization_does_not_dilute_qa_when_auxiliary_rows_are_added(torch, tmp_path):
    qa = [row(0, "A", question_id="q", weight=0.5), row(1, "B", question_id="q", weight=0.5)]
    augmented = qa + [row(2, "much longer auxiliary target", question_id="q", weight=0)]
    encoded = encode_rows(Tokenizer(), augmented, 4096)
    config = TrainConfig(Path("unused"), tmp_path, "4", group_by_question=True)
    group, denominator = training_groups(encoded, config, 0)[0]
    assert denominator == 1 and len(group) == 3
    model = toy_model(torch)
    original = copy.deepcopy(model)
    assistant_loss_sum(original, batch_tensors(torch, encoded[:2])).backward()
    (assistant_loss_sum(model, batch_tensors(torch, encoded)) / denominator).backward()
    for actual, expected in zip(model.parameters(), original.parameters()):
        torch.testing.assert_close(actual.grad, expected.grad, rtol=1e-5, atol=1e-7)


def test_signature_tracks_exact_data_adapter_and_group_contract(torch, tmp_path):
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    train = tmp_path / "train.jsonl"
    train.write_text(json.dumps(row()) + "\n")
    config = TrainConfig(train, tmp_path / "output", "4")
    signature = run_signature(config)
    train.write_text(json.dumps(row(target="B")) + "\n")
    assert run_signature(config)["train_sha256"] != signature["train_sha256"]
    adapter = tmp_path / "initial_adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text('{}')
    (adapter / "adapter_model.safetensors").write_bytes(b"fixture")
    config = TrainConfig(train, tmp_path / "output", "4", initial_adapter=adapter, group_by_question=True)
    signature = run_signature(config)
    assert signature["group_by_question"] is True
    assert signature["initial_adapter_sha256"] is not None
    (adapter / "adapter_model.safetensors").write_bytes(b"changed")
    assert run_signature(config)["initial_adapter_sha256"] != signature["initial_adapter_sha256"]


def test_epoch_checkpoint_resume_restores_parameters_optimizer_rng_and_all_rows(torch, tmp_path):
    torch.set_num_threads(1)
    encoded = encode_rows(Tokenizer(), [row(index, "x" * (index + 1), question_id=f"q:{index // 3}", weight=0.5)
                                        for index in range(9)], 4096)
    signature = {"train_sha256": "fixture", "code_sha256": "fixture"}

    def setup(output):
        output.mkdir()
        torch.manual_seed(17)
        random.seed(17)
        model = toy_model(torch, dropout=0.2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0, foreach=False)
        config = TrainConfig(Path("fixture"), output, "4", effective_batch=2, microbatch=2,
                             group_by_question=True, seed=71)
        return model, optimizer, config, load_run_state(output, signature)

    complete_model, complete_optimizer, config, state = setup(tmp_path / "whole")
    final = train_epochs(complete_model, Tokenizer(), complete_optimizer, encoded, config, state)
    whole_rng = torch.get_rng_state().clone()
    whole_python_rng = random.getstate()
    partial_model, partial_optimizer, config, state = setup(tmp_path / "split")
    partial = train_epochs(partial_model, Tokenizer(), partial_optimizer, encoded, config, state, until_epoch=1)
    assert partial["completed_epochs"] == 1
    assert not (config.output / "TRAIN_COMPLETE").exists()
    checkpoint = config.output / "epoch_1"
    # 최상위 state 저장 직전 중단도 원자적으로 완료한 epoch에서 복구한다.
    (config.output / "train_state.json").unlink()
    state = load_run_state(config.output, signature)
    resumed = toy_model(torch, dropout=0.2)
    resumed.load_state_dict(torch.load(checkpoint / "adapter/adapter_model.bin", weights_only=True))
    optimizer = torch.optim.AdamW(resumed.parameters(), lr=0.001, weight_decay=0, foreach=False)
    restore_optimizer_rng(optimizer, checkpoint, torch.device("cpu"))
    result = train_epochs(resumed, Tokenizer(), optimizer, encoded, config, state)
    for key, value in resumed.state_dict().items():
        torch.testing.assert_close(value, complete_model.state_dict()[key], rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), whole_rng)
    assert random.getstate() == whole_python_rng
    assert optimizer.state_dict()["param_groups"] == complete_optimizer.state_dict()["param_groups"]
    for key, value in optimizer.state_dict()["state"].items():
        for name, tensor in value.items():
            torch.testing.assert_close(tensor, complete_optimizer.state_dict()["state"][key][name], rtol=0, atol=0)
    for key in ("processed_rows", "processed_input_tokens", "processed_target_tokens", "optimizer_steps"):
        assert result[key] == final[key]
    assert result["processed_rows"] == 18
    assert result["optimizer_steps"] == 4
    assert (config.output / "TRAIN_COMPLETE").exists()
    assert json.loads((config.output / "progress.json").read_text())["eta_training_seconds"] == 0
    with pytest.raises(ValueError, match="identity differs"):
        load_run_state(config.output, {**signature, "train_sha256": "changed"})
    (config.output / "epoch_2/adapter/adapter_model.bin").write_bytes(b"changed")
    with pytest.raises(ValueError, match="integrity differs"):
        load_run_state(config.output, signature)


def test_tiny_qwen_peft_supports_selected_token_backward(torch):
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    config = transformers.Qwen3Config(vocab_size=23, hidden_size=16, intermediate_size=32,
                    num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                    head_dim=8, max_position_embeddings=256)
    model = peft.get_peft_model(transformers.Qwen3ForCausalLM(config), peft.LoraConfig(
        r=8, lora_alpha=16, target_modules="all-linear", task_type="CAUSAL_LM", lora_dropout=0.0))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    encoded = encode_rows(Tokenizer(), [row(), row(1, "evidence")], 4096)
    assistant_loss_sum(model, batch_tensors(torch, encoded)).backward()
    assert any(parameter.grad is not None and bool(parameter.grad.abs().sum() > 0)
               for parameter in model.parameters() if parameter.requires_grad)
