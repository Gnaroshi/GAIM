"""가상 문항으로 설명 생성의 입력 경계·정답 보존·순열 대응만 검사한다."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from gaim.full_data import read_jsonl, write_json, write_jsonl
from gaim.full_train import validate_rows
from gaim.option_gloss import (ARMS, MODES, assemble, checked_cache, definition_request,
                              initialize_generation, parse_definition, permute_options,
                              prepare, read_cache, request_plan)


def fixture(split: str, index: int = 0) -> dict:
    return {"id": f"fixture:{split}:{index}", "source_split": split, "source_index": index,
            "question": f"Private patient question {split} {index}; do not send to generator.",
            "options": {"A": "Anemia", "B": "Hyperkalemia", "C": "Hypernatremia", "D": "Thrombocytopenia"},
            "answer_idx": "ABCD"[index % 4]}


def fake_caches(items: list[dict]) -> dict:
    return {mode: {row["key"]: {**row, "definition": "Fixture explanation for " + row["target_text"],
                              "status": "accepted_unverified", "used_fallback": False,
                              "raw_text": "Fixture output, not a model generation.", "generated_tokens": 7}
                   for row in requests}
            for mode, requests in request_plan(items).items()}


class OptionGlossTests(unittest.TestCase):
    def test_generator_blindness_and_order_invariant_cache(self):
        item = fixture("train")
        original = deepcopy(item)
        reordered = permute_options(item, 1)
        for mode in MODES:
            before = definition_request("Anemia", item["options"], mode)
            after = definition_request("Anemia", reordered["options"], mode)
            self.assertEqual(before, after)
            self.assertNotIn("question", before)
            self.assertNotIn("answer_idx", before)
            self.assertNotIn(item["question"], json.dumps(before))
            self.assertNotIn('"A":', json.dumps(before))
            self.assertNotIn("fixture:train", json.dumps(before))
        other = {**item["options"], "D": "Diabetes"}
        self.assertEqual(definition_request("Anemia", item["options"], "isolated"),
                         definition_request("Anemia", other, "isolated"))
        self.assertNotEqual(definition_request("Anemia", item["options"], "contrast")["key"],
                            definition_request("Anemia", other, "contrast")["key"])
        self.assertEqual(item, original)

    def test_shared_terms_reuse_without_merging_contrast_contexts(self):
        first, second = fixture("train"), fixture("test")
        plan = request_plan([first, second])
        self.assertEqual({mode: len(rows) for mode, rows in plan.items()}, {"isolated": 4, "contrast": 4})
        second["options"]["D"] = "Diabetes"
        plan = request_plan([first, second])
        self.assertEqual(len(plan["isolated"]), 5)
        self.assertEqual(len(plan["contrast"]), 8)

    def test_all_options_and_all_questions_are_preserved(self):
        train, test = [fixture("train", i) for i in range(4)], [fixture("test", i) for i in range(4)]
        original = deepcopy(train + test)
        rows, cases, coverage = assemble(train, test, fake_caches(train + test))
        self.assertEqual(set(rows), set(ARMS))
        for arm in ARMS:
            self.assertEqual(validate_rows(rows[arm], arm), 4)
            self.assertEqual(len(rows[arm]), 8)
            for pair, source in zip([rows[arm][i:i + 2] for i in range(0, 8, 2)], train):
                for row in pair:
                    for key in ("question", "options", "answer_idx"):
                        self.assertEqual(row[key], source[key])
                if arm != "clean":
                    self.assertEqual(set(pair[1]["option_glosses"]), set("ABCD"))
        self.assertEqual(rows["gloss_transfer"], rows["gloss_contrast"])
        self.assertEqual(len(cases), 24)
        self.assertEqual(len({row["case_id"] for row in cases}), 24)
        for row in cases:
            self.assertEqual(row["canonical_answer_map"][row["answer_idx"]], row["canonical_gold"])
            source = next(item for item in test if item["id"] == row["question_id"])
            for new, old in row["canonical_answer_map"].items():
                self.assertEqual(row["options"][new], source["options"][old])
                if row.get("option_glosses"):
                    self.assertEqual(row["option_glosses"][new], "Fixture explanation for " + source["options"][old])
        self.assertEqual(coverage["contrast"]["train"]["option_occurrences"], 16)
        self.assertEqual(train + test, original)

    def test_invalid_generation_retains_only_original_text(self):
        target = "Anemia"
        for raw, finished, status in (("", True, "empty"), ("Anemia refers", False, "truncated"),
                                      ("The correct answer is anemia.", True, "answer_recommendation"),
                                      ("I cannot provide medical advice.", True, "refusal")):
            actual = parse_definition(raw, target, finished=finished)
            self.assertEqual(actual["definition"], target)
            self.assertEqual(actual["status"], status)
            self.assertTrue(actual["used_fallback"])
        accepted = parse_definition("Anemia is a low concentration of hemoglobin.", target, finished=True)
        self.assertFalse(accepted["used_fallback"])
        self.assertEqual(accepted["status"], "accepted_unverified")

    def test_prepare_requires_complete_cache_and_keeps_gold_split(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / "source", Path(directory) / "output"
            train, test = [fixture("train")], [fixture("test")]
            write_json(source / "experiment.json", {"model": "fixture-model", "revision": "fixture-revision",
                "seed": 7, "counts": {"train": 1, "test": 1}})
            write_jsonl(source / "train.jsonl", train)
            write_jsonl(source / "test.jsonl", test)
            config, plan = initialize_generation(source, output)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                prepare(source, output)
            caches = fake_caches(train + test)
            for mode in MODES:
                write_jsonl(output / "generation" / f"{mode}.jsonl", list(caches[mode].values()))
            manifest = prepare(source, output)
            self.assertEqual(manifest["counts"]["evaluation_cases_per_arm"], 6)
            self.assertEqual(manifest["training"]["epochs"], 2)
            self.assertTrue(manifest["training"]["paired_batches"])
            self.assertEqual(manifest["physical_gpus"], dict.fromkeys(ARMS, 1))
            self.assertEqual(manifest, prepare(source, output))
            for split in ("train", "test"):
                self.assertEqual((source / f"{split}.jsonl").read_bytes(), (output / f"{split}.jsonl").read_bytes())
            self.assertEqual((output / "training/gloss_transfer.jsonl").read_bytes(),
                             (output / "training/gloss_contrast.jsonl").read_bytes())
            self.assertEqual(len(read_jsonl(output / "evaluation/test_cases.jsonl")), 6)
            with self.assertRaisesRegex(ValueError, "changed"):
                initialize_generation(source, output, max_new_tokens=80)

    def test_recover_only_partial_final_cache_line(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cache.jsonl"
            path.write_bytes(b'{"key":"one"}\n{"key":"tw')
            self.assertEqual(read_cache(path, recover_last_line=True), [{"key": "one"}])
            self.assertEqual(path.read_bytes(), b'{"key":"one"}\n')
            path.write_bytes(b'{"bad"}\n{"key":"one"}\n')
            with self.assertRaises(json.JSONDecodeError):
                read_cache(path, recover_last_line=True)


if __name__ == "__main__":
    unittest.main()
