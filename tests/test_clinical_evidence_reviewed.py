"""합성 fixture로 검토 연결·정답 보존·순서 교환·loss 비중을 검증한다."""
import copy
import json
import unittest

from gaim.clinical_evidence_data import digest, evidence_row, qa_row
from gaim.clinical_evidence_reviewed import compile_rows, record_from_verified, reviewed_rows, validate_review


def fixture():
    # 임상 실험 자료가 아닌 명시적인 코드 검증용 두 소견이다.
    source = {"question_id": "synthetic:test:1", "question": "The patient has fever. The patient has cough. Which diagnosis is most likely?",
        "options": {"A": "Alpha", "B": "Beta", "C": "Gamma", "D": "Delta"}, "answer_idx": "D",
        "option_glosses": {"A": "Alpha description.", "B": "Beta description.", "C": "Gamma description.", "D": "Delta description."}}
    findings = [{"finding_id": "F1", "finding": "fever", "status": "present", "patient_quotes": ["The patient has fever."]},
                {"finding_id": "F2", "finding": "cough", "status": "present", "patient_quotes": ["The patient has cough."]}]
    selected = {"pair": ["A", "B"], "findings": findings, "selection": "synthetic_fixture"}
    verified = {"target": "F1", "verifier_answers": [{"choice": "F1", "reason": "Synthetic first reason."},
        {"choice": "F2", "reason": "Synthetic reversed reason."}], "review_flags": []}
    candidate = record_from_verified(source, selected, verified)
    review = {"id": source["question_id"], "candidate_sha256": candidate["candidate_sha256"], "decision": "keep", "choice": "F1",
        "corrected_reason": "For this explicit code fixture, fever separates Alpha and Beta while cough is shared.",
        "source_urls": ["https://example.org/synthetic-fixture-not-clinical-evidence"], "reviewer": "unit_test", "review_note": "Synthetic fixture only."}
    grounded = [qa_row(source, glosses=False, suffix="original"), qa_row(source, glosses=True, suffix="gloss"),
                evidence_row(source, {"findings": findings}, 0.5)]
    return source, candidate, review, grounded


class ReviewedComparisonTest(unittest.TestCase):
    def test_two_orders_swap_target_and_keep_reason_and_full_qa(self):
        source, candidate, review, grounded = fixture()
        result, control, manifest = compile_rows([source], grounded, [candidate], [review])
        self.assertEqual([r for r in result if r["task"] == "qa"], grounded[:2])
        self.assertEqual([r["target"] for r in control], ["D", "D"])
        self.assertEqual(control[0]["messages"], control[1]["messages"])
        contrasts = [r for r in result if r["task"] == "contrast"]
        self.assertEqual([json.loads(r["target"])["choice"] for r in contrasts], ["F1", "F2"])
        self.assertEqual(json.loads(contrasts[0]["target"])["reason"], json.loads(contrasts[1]["target"])["reason"])
        first, second = (json.loads(r["messages"][1]["content"])["observed_findings"] for r in contrasts)
        self.assertEqual(first[0]["finding"], second[1]["finding"])
        self.assertEqual([r["loss_weight"] for r in result if r["task"] != "qa"], [0.25, 0.125, 0.125])
        self.assertEqual(manifest["comparison_rows"], 2)
        self.assertEqual(grounded[2]["loss_weight"], 0.5)

    def test_corrected_choice_replaces_teacher_and_tie_stays_tie(self):
        source, candidate, review, grounded = fixture()
        for choice, expected in [("F2", ["F2", "F1"]), ("TIE", ["TIE", "TIE"])]:
            review.update(decision="correct", choice=choice)
            result, _, _ = compile_rows([source], grounded, [candidate], [review])
            self.assertEqual([json.loads(r["target"])["choice"] for r in result if r["task"] == "contrast"], expected)

    def test_drop_keeps_ledger_budget_and_no_comparison(self):
        source, candidate, review, grounded = fixture()
        review = {k: v for k, v in review.items() if k in ("id", "candidate_sha256", "reviewer", "review_note")}
        review["decision"] = "drop"
        result, _, manifest = compile_rows([source], grounded, [candidate], [review])
        self.assertEqual(result, grounded)
        self.assertEqual(manifest["comparison_questions"], 0)

    def test_missing_review_never_silently_keeps_generation(self):
        source, candidate, _, grounded = fixture()
        with self.assertRaisesRegex(ValueError, "every_candidate"):
            compile_rows([source], grounded, [candidate], [])

    def test_changed_candidate_and_wrong_review_hash_rejected(self):
        source, candidate, review, grounded = fixture()
        changed = copy.deepcopy(candidate)
        changed["proposed_choice"] = "F2"
        with self.assertRaisesRegex(ValueError, "candidate_changed"):
            compile_rows([source], grounded, [changed], [review])
        review["candidate_sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "review_candidate_mismatch"):
            validate_review(candidate, review)

    def test_wrong_original_quote_rejected_even_after_review(self):
        source, candidate, review, _ = fixture()
        candidate["selected"]["findings"][0]["patient_quotes"] = ["The patient has cough."]
        candidate["candidate_sha256"] = digest({k: v for k, v in candidate.items() if k != "candidate_sha256"})
        review["candidate_sha256"] = candidate["candidate_sha256"]
        with self.assertRaisesRegex(ValueError, "original_quoted_support"):
            reviewed_rows(source, candidate, review)

    def test_qa_gold_or_input_changes_rejected(self):
        source, candidate, review, grounded = fixture()
        grounded[0]["target"] = "A"
        with self.assertRaisesRegex(ValueError, "qa_differs"):
            compile_rows([source], grounded, [candidate], [review])

    def test_no_uncertainty_or_position_named_reason_or_unsourced_acceptance(self):
        _, candidate, review, _ = fixture()
        invalid = [{"choice": "UNCERTAIN"}, {"corrected_reason": "F1 is better."}, {"source_urls": []},
                   {"choice": "F2", "decision": "keep"}]
        for delta in invalid:
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                validate_review(candidate, {**review, **delta})

    def test_export_review_record_omits_gold(self):
        source, candidate, _, _ = fixture()
        self.assertNotIn("answer_idx", candidate)
        self.assertNotIn("gold", candidate)
        changed = dict(source, answer_idx="A")
        selected = candidate["selected"]
        verified = {"target": candidate["proposed_choice"], "verifier_answers": candidate["proposed_answers"], "review_flags": []}
        self.assertEqual(candidate, record_from_verified(changed, selected, verified))


if __name__ == "__main__":
    unittest.main()
