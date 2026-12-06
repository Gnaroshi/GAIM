"""합성 자료로 상태 비중 비교와 원문·대조 행 보존을 검사한다. 실제 임상 결과가 아니다."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest

from gaim.clinical_evidence_balance import compile_data, compile_rows, question_sha, without_weights
from gaim.clinical_evidence_data import evidence_row, qa_row, training_row
from gaim.full_data import read_jsonl, write_json, write_jsonl


def fixture():
    sources = []
    for i, question in enumerate((
        "The patient has fever and cough. The patient denies rash. Which diagnosis is most likely?",
        "The patient has fatigue. The patient denies vomiting and headache. Which diagnosis is most likely?",
    )):
        sources.append({"question_id": f"fixture:train:{i}", "question": question,
            "options": {k: k for k in "ABCD"}, "answer_idx": "D",
            "option_glosses": {"A": "Alpha can cause wheezing.", "B": "Beta can cause palpitations.",
                                "C": "Gamma description.", "D": "Delta description."}})
    findings = [
        [{"finding": f, "status": "present", "patient_quotes": ["The patient has fever and cough."]} for f in ("fever", "cough")]
        + [{"finding": "wheezing", "status": "not_documented", "patient_quotes": [], "card_option": "A", "card_quote": "wheezing"}],
        [{"finding": "fatigue", "status": "present", "patient_quotes": ["The patient has fatigue."]},
         {"finding": "vomiting", "status": "absent", "patient_quotes": ["The patient denies vomiting and headache."]}],
    ]
    previous = []
    for i, source in enumerate(sources):
        previous.extend([qa_row(source, glosses=False, suffix="original"), qa_row(source, glosses=True, suffix="gloss"),
                         evidence_row(source, {"findings": findings[i]}, 0.25 if i == 0 else 0.5)])
        if i == 0:
            for order in ("forward", "reverse"):
                previous.append(training_row(source["question_id"], "contrast_" + order,
                    [{"role": "user", "content": "Explicit synthetic comparison fixture."}],
                    '{"choice":"TIE","reason":"Synthetic fixture."}', "contrast", 0.125))
    absent = [{"question_id": sources[0]["question_id"], "finding": "rash", "status": "absent",
               "patient_quotes": ["The patient denies rash."], "review_reason": "Explicit fixture denial.",
               "source_question_sha256": question_sha(sources[0])}]
    unknown = [{"question_id": sources[1]["question_id"], "finding": "palpitations", "status": "not_documented",
                "patient_quotes": [], "card_option": "B", "card_quote": "palpitations", "decision": "keep",
                "review_reason": "Synthetic full record omits this finding.", "source_question_sha256": question_sha(sources[1])}]
    rare = [{"question_id": sources[i]["question_id"], "finding": name, "status": status,
             "decision": "keep", "review_reason": "Explicit synthetic review."}
            for i, name, status in ((0, "wheezing", "not_documented"), (1, "vomiting", "absent"))]
    return sources, previous, absent, unknown, rare


class StateBalanceTest(unittest.TestCase):
    def test_same_inputs_three_classes_and_fixed_total_weight(self):
        args = fixture()
        snapshot = copy.deepcopy(args)
        arms, audit, manifest = compile_rows(*args)
        self.assertEqual(args, snapshot)
        self.assertEqual(without_weights(arms["balanced"]), without_weights(arms["matched_imbalanced"]))
        self.assertEqual({k: v["raw_count"] for k, v in manifest["states"].items()},
                         {"present": 3, "absent": 2, "not_documented": 2})
        for name, rows in arms.items():
            evidence = [r for r in rows if r["task"] == "evidence"]
            self.assertEqual(len(evidence), 7)
            self.assertEqual(len({r["id"] for r in rows}), len(rows))
            self.assertTrue(all(len(json.loads(r["target"])["findings"]) == 1 for r in evidence))
            self.assertAlmostEqual(math.fsum(r["loss_weight"] for r in evidence), 0.75)
            self.assertEqual([r for r in rows if r["task"] != "evidence"], [r for r in args[1] if r["task"] != "evidence"])
            self.assertEqual({r["question_id"] for r in rows}, {s["question_id"] for s in args[0]})
        self.assertTrue(all(math.isclose(w, 0.25) for w in manifest["arms"]["balanced"]["state_loss_weight"].values()))
        uniform = {r["loss_weight"] for r in arms["matched_imbalanced"] if r["task"] == "evidence"}
        self.assertEqual(len(uniform), 1)
        self.assertEqual(manifest["qa_rows"], 4)
        self.assertEqual(manifest["contrast_rows"], 2)

    def test_old_rare_drop_is_recorded_and_missing_decision_fails(self):
        sources, previous, absent, unknown, rare = fixture()
        rare[0]["decision"] = "drop"
        _, audit, manifest = compile_rows(sources, previous, absent, unknown, rare)
        self.assertEqual(manifest["states"]["not_documented"]["raw_count"], 1)
        self.assertEqual(manifest["states"]["present"]["raw_count"], 3)
        self.assertTrue(any(a["finding"] == "wheezing" and a["decision"] == "drop" for a in audit))
        with self.assertRaisesRegex(ValueError, "missing_old_rare"):
            compile_rows(sources, previous, absent, unknown, rare[:1])

    def test_duplicate_agreement_deduplicates_and_disagreement_fails(self):
        sources, previous, absent, unknown, rare = fixture()
        duplicate = dict(unknown[0], question_id=sources[0]["question_id"], finding="wheezing",
                         card_option="A", card_quote="wheezing", source_question_sha256=question_sha(sources[0]))
        _, audit, manifest = compile_rows(sources, previous, absent, unknown + [duplicate], rare)
        self.assertEqual(manifest["duplicate_probe_count"], 1)
        self.assertEqual(manifest["states"]["not_documented"]["raw_count"], 2)
        conflict = dict(absent[0], finding="fever", patient_quotes=["The patient has fever and cough."])
        with self.assertRaisesRegex(ValueError, "duplicate_finding_disagreement"):
            compile_rows(sources, previous, absent + [conflict], unknown, rare)
        rare[0]["decision"] = "drop"
        with self.assertRaisesRegex(ValueError, "duplicate_finding_disagreement"):
            compile_rows(sources, previous, absent, unknown + [duplicate], rare)

    def test_new_source_quote_and_review_provenance_are_required(self):
        for delta, error in [
            ({"source_question_sha256": "changed"}, "hash_mismatch"),
            ({"patient_quotes": ["The patient has rash."]}, "quote_not_exact_source"),
            ({"patient_quotes": []}, "missing_quote"),
            ({"review_reason": " "}, "review_reason_required"),
            ({"source_question": "Rewritten patient."}, "source_question_changed"),
        ]:
            sources, previous, absent, unknown, rare = fixture()
            absent[0].update(delta)
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                compile_rows(sources, previous, absent, unknown, rare)
        sources, previous, absent, unknown, rare = fixture()
        unknown[0]["card_quote"] = "Invented palpitations quote."
        with self.assertRaisesRegex(ValueError, "card_source_invalid"):
            compile_rows(sources, previous, absent, unknown, rare)

    def test_source_and_qa_changes_or_test_ids_fail(self):
        sources, previous, absent, unknown, rare = fixture()
        previous[0]["target"] = "A"
        with self.assertRaisesRegex(ValueError, "qa_differs"):
            compile_rows(sources, previous, absent, unknown, rare)
        sources[0]["question_id"] = "fixture:test:0"
        with self.assertRaisesRegex(ValueError, "non_train_source"):
            compile_rows(sources, previous, absent, unknown, rare)

    def test_manifest_files_hashes_examples_and_existing_output_preserved(self):
        sources, previous, absent, unknown, rare = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [root / name for name in ("source.jsonl", "previous.jsonl", "absent.jsonl", "unknown.jsonl", "rare.json")]
            for path, rows in zip(paths[:4], (sources, previous, absent, unknown)):
                write_jsonl(path, rows)
            write_json(paths[4], rare)
            output = root / "compiled"
            manifest = compile_data(*paths, output, expected_count=2, expected_evidence_weight=0.75)
            self.assertEqual(len(manifest["input_sha256"]), 5)
            self.assertEqual(len(read_jsonl(output / "train_balanced.jsonl")), 13)
            examples = json.loads((output / "selected_actual_examples.json").read_text())
            self.assertEqual({r["status"] for r in examples}, {"present", "absent", "not_documented"})
            with self.assertRaisesRegex(ValueError, "output_already_exists"):
                compile_data(*paths, output, expected_count=2, expected_evidence_weight=0.75)


if __name__ == "__main__":
    unittest.main()
