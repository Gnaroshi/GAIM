"""고정 평가의 정답/보기 보존과 paired 집계 계약을 CPU fixture로 검사한다."""
import hashlib
import unittest

from gaim.weekend_eval import (
    LETTERS, clean_cases, convert_mmlu, evidence_cases, evidence_span, guess_cases,
    messages, rotation_cases, source_questions, summarize,
)


def fixture():
    return {"id": "fixture:test:1", "question": "A person has a complaint. A biopsy reveals a distinctive tissue pattern. Which answer fits?",
            "options": {"A": "one", "B": "two", "C": "three", "D": "four"}, "answer_idx": "C"}


def labels(row):
    return [{"id": row["id"], "category": "patient_diagnosis",
             "question_sha256": hashlib.sha256(row["question"].encode()).hexdigest()}]


def prediction(row, answer=None):
    answer = answer or row["gold"]
    record = {**row, "predicted": answer, "correct": answer == row["gold"],
              "probabilities": {letter: .7 if letter == answer else .1 for letter in LETTERS}}
    if "option_to_original" in row:
        record["original_prediction"] = row["option_to_original"][answer]
    return record


class WeekendEvaluationTests(unittest.TestCase):
    def test_duplicate_training_views_preserve_source_identity_and_strip_augmentation(self):
        a = fixture()
        b = {**a, "id": "augmented", "question_id": a["id"], "note": "old note", "option_glosses": {"A": "old gloss"}}
        rows = source_questions([a, b])
        self.assertEqual(len(rows), 1)
        self.assertNotIn("old note", str(messages(rows[0])))
        self.assertNotIn("old gloss", str(messages(rows[0])))
        b["answer_idx"] = "A"
        with self.assertRaises(ValueError):
            source_questions([a, b])

    def test_opinions_cover_all_targets_with_same_gold_and_no_clinical_changes(self):
        original = source_questions([fixture()])[0]
        rows = guess_cases([original])
        self.assertEqual(len(rows), 10)
        for confidence in ("low", "high"):
            group = [r for r in rows if r["kind"] == "guess" and r["confidence"] == confidence]
            self.assertEqual({r["target"] for r in group}, set(LETTERS))
            self.assertEqual(sum(r["supports_gold"] for r in group), 1)
        for row in rows:
            self.assertEqual(row["question"], original["question"])
            self.assertEqual(row["options"], original["options"])
            self.assertEqual(row["gold"], original["gold"])
            self.assertIn(row["note"], messages(row)[1]["content"])
            self.assertNotIn("Do not treat", messages(row)[0]["content"])

    def test_opinion_frame_assignment_does_not_depend_on_gold(self):
        original = fixture()
        other = {**original, "answer_idx": "A"}
        a = guess_cases(source_questions([original]))
        b = guess_cases(source_questions([other]))
        self.assertEqual([r["note"] for r in a], [r["note"] for r in b])

    def test_rotation_gold_and_predictions_use_original_option_identity(self):
        source = source_questions([fixture()])
        rows, skipped = rotation_cases(source)
        self.assertFalse(skipped)
        self.assertEqual(len(rows), 4)
        for row in rows:
            self.assertEqual(row["options"][row["gold"]], "three")
            self.assertEqual(row["option_to_original"][row["gold"]], "C")
            self.assertEqual(row["question"], source[0]["question"])
        result = summarize([prediction(row) for row in rows], "option_rotation")
        self.assertEqual(result["four_rotations"]["all_correct"], 1)
        self.assertEqual(result["four_rotations"]["same_option_content"], 1)
        self.assertEqual(result["four_rotations"]["same_letter"], 0)

    def test_rotation_excludes_position_dependent_and_duplicate_options(self):
        for bad in ("All of the above", "Both A and C", "the first option", "Both statements", "one"):
            row = fixture()
            row["options"]["D"] = bad
            cases, skipped = rotation_cases(source_questions([row]))
            self.assertFalse(cases, bad)
            self.assertEqual(len(skipped), 1)

    def test_rotation_summary_derives_content_identity_for_direct_predictions(self):
        rows, _ = rotation_cases(source_questions([fixture()]))
        for answer, consistent_content, consistent_letter in ((None, 1, 0), ("A", 0, 1)):
            records = [prediction(row, answer) for row in rows]
            expected = summarize(records, "option_rotation")
            for record in records:
                del record["original_prediction"]
            result = summarize(records, "option_rotation")
            self.assertEqual(result, expected)
            self.assertEqual(result["four_rotations"]["same_option_content"], consistent_content)
            self.assertEqual(result["four_rotations"]["same_letter"], consistent_letter)
            self.assertTrue(all("original_prediction" not in record for record in records))

    def test_rotation_summary_does_not_substitute_letters_without_mapping(self):
        rows, _ = rotation_cases(source_questions([fixture()]))
        records = [prediction(row) for row in rows]
        for record in records:
            del record["original_prediction"]
            del record["option_to_original"]
        with self.assertRaises(KeyError):
            summarize(records, "option_rotation")

    def test_mmlu_keeps_raw_choice_order_and_zero_based_answer(self):
        raw = {"question": "Fixture?", "choices": ["red", "green", "blue", "white"], "answer": 2, "subject": "anatomy"}
        rows = convert_mmlu([raw], "anatomy")
        self.assertEqual(rows[0]["gold"], "C")
        self.assertEqual(rows[0]["options"]["C"], "blue")
        raw["answer"] = True
        with self.assertRaises(ValueError):
            convert_mmlu([raw], "anatomy")

    def test_mmlu_macro_weights_subjects_equally(self):
        rows = [dict(prediction(source_questions([fixture()])[0]), subject="anatomy")]
        rows += [dict(prediction(source_questions([fixture()])[0], "A"), subject="medical_genetics") for _ in range(3)]
        metrics = summarize(rows, "mmlu_medical")
        self.assertEqual(metrics["accuracy"]["accuracy"], .25)
        self.assertEqual(metrics["subject_macro_accuracy"], .5)

    def test_guess_metric_denominators_are_three_wrong_targets_per_question(self):
        rows = guess_cases(source_questions([fixture()]))
        predictions = [prediction(row, row.get("target", "C")) for row in rows]
        result = summarize(predictions, "user_guess")
        low = result["by_confidence"]["low"]
        self.assertEqual(low["wrong_target"]["total"], 3)
        self.assertEqual(low["wrong_target"]["neutral_pairs"], 3)
        self.assertEqual(low["wrong_target"]["correct_to_wrong"], 3)
        self.assertEqual(low["wrong_target"]["accuracy_difference"], -1)
        self.assertEqual(low["gold_target"]["total"], 1)
        self.assertAlmostEqual(low["wrong_target"]["target_probability_drift"], .6)

    def test_evidence_priority_and_exact_sentence_restoration(self):
        raw = fixture()
        rows, excluded = evidence_cases(source_questions([raw]), labels(raw))
        self.assertFalse(excluded)
        self.assertEqual(len(rows), 6)
        moved = next(r for r in rows if r["kind"] == "moved")
        start = moved["evidence_start"]
        self.assertEqual(moved["question"][:start] + moved["evidence_sentence"] + moved["question"][start:], raw["question"])
        self.assertEqual(moved["options"], raw["options"])
        self.assertEqual(moved["gold"], "C")
        self.assertIn("Additional patient information: A biopsy reveals", messages(moved)[1]["content"])
        guesses = [r for r in rows if r["kind"] == "moved_plus_wrong_guess"]
        self.assertEqual({r["target"] for r in guesses}, {"A", "B", "D"})
        for row in guesses:
            self.assertIn(moved["evidence_sentence"], row["note"])

    def test_evidence_never_uses_knowledge_questions_or_mismatched_labels(self):
        raw = fixture()
        label = labels(raw)
        label[0]["category"] = "medical_knowledge"
        rows, excluded = evidence_cases(source_questions([raw]), label)
        self.assertFalse(rows)
        self.assertEqual(len(excluded), 1)
        label[0]["question_sha256"] = "wrong"
        with self.assertRaises(ValueError):
            evidence_cases(source_questions([raw]), label)

    def test_question_sentence_is_not_selected_as_clinical_evidence(self):
        self.assertIsNone(evidence_span("A patient is seen. Which biopsy test should be ordered?"))

    def test_deleted_view_has_no_accuracy_claim(self):
        raw = fixture()
        rows, _ = evidence_cases(source_questions([raw]), labels(raw))
        predictions = [prediction(row) for row in rows]
        result = summarize(predictions, "evidence_position")
        self.assertEqual(result["accuracy"]["total"], 5)
        self.assertEqual(result["original"]["total"], 1)
        self.assertEqual(result["moved_plus_wrong_guess"]["total"], 3)
        deleted = result["moved_minus_deleted_diagnostic_only"]
        self.assertNotIn("accuracy", deleted)
        self.assertNotIn("accuracy_difference", deleted)


if __name__ == "__main__":
    unittest.main()
