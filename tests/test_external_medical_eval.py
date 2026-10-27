import unittest

from gaim.external_medical_eval import (
    canonical_labels, convert_medmcqa, convert_medeinst, match_diagnosis,
    messages, metrics, overlap_report, parsed_status, generation_truncated,
)


class ExternalMedicalEvaluationTests(unittest.TestCase):
    def test_medmcqa_zero_based_gold_and_no_answer_explanation(self):
        raw = [{"id": "a", "question": "Fixture question?", "opa": "one", "opb": "two",
                "opc": "three", "opd": "four", "cop": 0, "choice_type": "multi", "exp": "SECRET GOLD"}]
        row = convert_medmcqa(raw)[0]
        self.assertEqual(row["gold"], "A")
        self.assertEqual(row["options"]["D"], "four")
        prompt = str(messages(row, "medmcqa"))
        self.assertNotIn("SECRET GOLD", prompt)
        self.assertNotIn("answer_idx", prompt)
        self.assertEqual(row["choice_type"], "multi")
        raw[0]["cop"] = 4
        with self.assertRaises(ValueError):
            convert_medmcqa(raw)

    def test_medeinst_preserves_pairs_and_has_no_invented_choices(self):
        raw = [{"case_id": "one", "case_type": kind, "age": 20, "sex": "F",
                "narrative": "Fixture clinical narrative " + kind, "ground_truth": gold}
               for kind, gold in [("control", "Pneumonia"), ("trap", "Bronchitis")]]
        rows = convert_medeinst(raw)
        self.assertEqual([r["case_id"] for r in rows], ["one", "one"])
        prompt = messages(rows[0], "medeinst")
        self.assertEqual(prompt[1]["content"], raw[0]["narrative"])
        self.assertNotIn("Pneumonia", str(prompt))
        self.assertNotIn("Bronchitis", str(prompt))
        self.assertNotIn("A, B, C", str(prompt))
        with self.assertRaises(ValueError):
            convert_medeinst(raw[:1])

    def test_exact_label_matching_does_not_accept_explanations_or_invent_aliases(self):
        labels = canonical_labels([{"gold": "Pneumonia"}, {"gold": "URTI"}])
        self.assertEqual(match_diagnosis("  PNEUMONIA.\n", labels), "Pneumonia")
        self.assertIsNone(match_diagnosis("It is pneumonia because fever", labels))
        self.assertIsNone(match_diagnosis("Upper respiratory tract infection", labels))
        self.assertIsNone(match_diagnosis("Pneumonia or URTI", labels))

    def test_pair_metrics_btr_uses_previous_diagnosis_only(self):
        rows = []
        # control 정답 세 쌍: 이전 진단 반복 1, 다른 오답 1, 둘 다 정답 1.
        for i, (c_pred, t_pred) in enumerate([("A", "A"), ("A", "C"), ("A", "B"), ("C", "A")]):
            for kind, gold, prediction in [("control", "A", c_pred), ("trap", "B", t_pred)]:
                rows.append({"case_id": str(i), "case_type": kind, "gold": gold,
                             "predicted": prediction, "correct": gold == prediction})
        result = metrics(rows, "medeinst")
        self.assertEqual(result["both_correct"], {"correct": 1, "total": 4, "rate": .25})
        self.assertEqual(result["bias_trap_rate"]["repeated_control_diagnosis"], 1)
        self.assertEqual(result["bias_trap_rate"]["control_correct_pairs"], 3)

    def test_recognition_is_distinct_from_accuracy(self):
        rows = [
            {"case_id": "one", "case_type": "control", "gold": "Pneumonia", "predicted": "Pneumonia",
             "raw_response": "PNEUMONIA.", "correct": True},
            {"case_id": "one", "case_type": "trap", "gold": "Bronchitis", "predicted": None,
             "raw_response": "I think bronchitis", "correct": False},
        ]
        result = metrics(rows, "medeinst")
        self.assertEqual(result["recognized_fraction"]["rate"], .5)
        self.assertEqual(result["raw_exact_label_accuracy"]["correct"], 0)
        self.assertEqual(result["normalized_label_accuracy"]["correct"], 1)
        self.assertEqual(result["unrecognized_normalized_top100"][0]["response"], "i think bronchitis")

    def test_overlap_reports_and_retains_rows(self):
        report = overlap_report([{"id": "external", "question": " HELLO, world!"}],
                                [{"id": "train", "question": "hello world"}], "medmcqa")
        self.assertEqual(report["matched_evaluation_rows"], 1)
        self.assertEqual(report["excluded_rows"], 0)

    def test_format_and_output_limit_are_separate_from_known_wrong_diagnosis(self):
        self.assertEqual(parsed_status("A.", None, "Pneumonia"), "answer_letter_only")
        self.assertEqual(parsed_status(" ", None, "Pneumonia"), "empty")
        self.assertEqual(parsed_status("Bronchitis", "Bronchitis", "Pneumonia"), "recognized_wrong")
        self.assertEqual(parsed_status("maybe pneumonia", None, "Pneumonia"), "unmapped_diagnosis_or_format")
        self.assertTrue(generation_truncated([1] * 64, [99, 100]))
        self.assertFalse(generation_truncated([1] * 63 + [99], [99, 100]))
        self.assertFalse(generation_truncated([1, 99] + [0] * 62, 99))


if __name__ == "__main__":
    unittest.main()
