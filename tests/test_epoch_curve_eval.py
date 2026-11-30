"""Epoch curves must preserve full inputs and replace all LoRA weights on every swap."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from gaim.epoch_curve_eval import checkpoint, convert_medmcqa, replace_adapter, validate_saved
from gaim.external_medical_eval import messages as external_messages
from gaim.weekend_eval import messages


class EpochCurveTests(unittest.TestCase):
    def test_medmcqa_conversion_keeps_gold_and_exact_rendered_input(self):
        original = {'id': 'fixture:1', 'question': 'Fixture medical question?',
                    'options': dict(zip('ABCD', ['one', 'two', 'three', 'four'])),
                    'answer_idx': 'B', 'choice_type': 'single'}
        result = convert_medmcqa([original])[0]
        self.assertEqual(result['gold'], 'B')
        self.assertEqual(result['question'], original['question'])
        self.assertEqual(result['options'], original['options'])
        self.assertEqual(messages(result), external_messages(original, 'medmcqa'))

    def test_adapter_swap_replaces_entire_state_and_rejects_missing_lora(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            config = {'peft_type': 'LORA', 'r': 2}
            (path / 'adapter_config.json').write_text(json.dumps(config))
            class Model:
                def set_adapter(self, name): self.active = name
                def eval(self): self.is_eval = True
            model = Model()
            def setter(model, state, adapter_name):
                model.weights = dict(state)
                return SimpleNamespace(missing_keys=['base_model.weight'], unexpected_keys=[])
            first = {'layer.lora_A.weight': 1, 'layer.lora_B.weight': 2}
            second = {'layer.lora_A.weight': 3, 'layer.lora_B.weight': 4}
            keys = replace_adapter(model, path, config, loader=lambda *a, **k: first, setter=setter)
            replace_adapter(model, path, config, keys, loader=lambda *a, **k: second, setter=setter)
            self.assertEqual(model.weights, second)
            self.assertEqual(model.active, 'default')
            self.assertTrue(model.is_eval)
            with self.assertRaisesRegex(ValueError, 'tensor keys'):
                replace_adapter(model, path, config, keys,
                    loader=lambda *a, **k: {'layer.lora_A.weight': 3}, setter=setter)
            with self.assertRaisesRegex(ValueError, 'Incomplete adapter'):
                replace_adapter(model, path, config, keys, loader=lambda *a, **k: second,
                    setter=lambda *a, **k: SimpleNamespace(missing_keys=['layer.lora_A.default.weight'], unexpected_keys=[]))
            (path / 'adapter_config.json').write_text(json.dumps({'peft_type': 'LORA', 'r': 4}))
            with self.assertRaisesRegex(ValueError, 'architecture'):
                replace_adapter(model, path, config, loader=lambda *a, **k: second, setter=setter)

    def test_partly_written_epoch_is_not_ready_until_training_state_commits(self):
        with tempfile.TemporaryDirectory() as d:
            output = Path(d)
            adapter = output / 'epoch_2/adapter'
            adapter.mkdir(parents=True)
            (adapter / 'adapter_config.json').write_text('{}')
            (adapter / 'adapter_model.safetensors').write_bytes(b'explicit fixture')
            (output / 'train_state.json').write_text(json.dumps({'completed_epochs': 1}))
            job = {'name': 'fixture', 'epochs': 10, 'output': str(output)}
            with self.assertRaisesRegex(ValueError, 'not yet fully saved'):
                checkpoint(output, job, 2)
            (output / 'train_state.json').write_text(json.dumps({'completed_epochs': 2}))
            self.assertEqual(checkpoint(output, job, 2), adapter)

    def test_resume_requires_same_order_gold_and_input(self):
        data = [{'id': 'fixture:1', 'gold': 'B'}]
        saved = [{'case_index': 0, 'id': 'fixture:1', 'gold': 'B', 'input_sha256': 'fixed'}]
        validate_saved(saved, data, ['fixed'])
        for field, value in [('id', 'other'), ('gold', 'C'), ('input_sha256', 'changed'), ('case_index', 1)]:
            changed = [{**saved[0], field: value}]
            with self.assertRaisesRegex(ValueError, 'prefix'):
                validate_saved(changed, data, ['fixed'])


if __name__ == '__main__':
    unittest.main()
