"""Pure CPU metadata fixtures; no teacher weights or GPU are loaded."""
import json
from pathlib import Path
import tempfile
import unittest

from gaim.clinical_evidence_teacher import digest, json_status, request_rows, validate_saved


class TeacherTests(unittest.TestCase):
    def request(self):
        messages = [{"role": "system", "content": "Return only JSON."}, {"role": "user", "content": "fixture"}]
        return {"id": "fixture:1", "messages": messages, "prompt_sha256": digest(messages)}

    def test_exact_messages_and_unique_ids_are_required(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "requests.jsonl"
            row = self.request()
            path.write_text(json.dumps(row) + "\n")
            self.assertEqual(request_rows(path), [row])
            path.write_text((json.dumps(row) + "\n") * 2)
            with self.assertRaisesRegex(ValueError, "unique"):
                request_rows(path)
            row["messages"][-1]["content"] = "changed"
            path.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "prompt hash"):
                request_rows(path)

    def test_resume_requires_exact_model_prompt_and_generation_identity(self):
        row = self.request()
        identity = {"model": "Qwen/Qwen3-14B", "revision": "a" * 40, "max_new_tokens": 1536}
        saved = {**row, **identity, "generation_identity_sha256": digest(identity)}
        validate_saved([row], [saved], identity)
        for key, changed in (("revision", "b" * 40), ("max_new_tokens", 512), ("id", "another")):
            with self.assertRaisesRegex(ValueError, "settings differ"):
                validate_saved([row], [{**saved, key: changed}], identity)

    def test_json_check_does_not_extract_fragments_or_hidden_reasoning(self):
        self.assertTrue(json_status('{"findings": []}')["json_valid"])
        for raw in ('<think>reason</think>{"findings": []}', '```json\n{}\n```', '[]', 'prose {}'):
            self.assertFalse(json_status(raw)["json_valid"])


if __name__ == "__main__":
    unittest.main()
