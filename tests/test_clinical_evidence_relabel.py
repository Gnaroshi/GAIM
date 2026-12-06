"""Small code fixtures; no clinical validation or experiment claims."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from gaim.clinical_evidence_relabel import (
    apply_finding_review, candidate_proposal, comparison_request, compile_data, compile_rows, finding_cleanup_reason, has_selected_quote_support, patient_sentences,
    prepare_contrast, prepare_status, select_comparison, status_request, verify_comparison, verify_status,
)
from gaim.clinical_evidence_data import ARMS, digest, qa_row
from gaim.clinical_evidence_teacher import request_rows
from gaim.full_data import read_jsonl, write_jsonl


def source(qid="fixture-train-1"):
    return {"question_id": qid,
        "question": "The patient's temperature is 38.5 degrees (fever). The patient denies cough. Her mother has a rash. Laboratory studies show increased inhibin B. Which diagnosis is most likely?",
        "options": {"A": "Alpha", "B": "Beta", "C": "Gamma", "D": "Delta"}, "answer_idx": "D",
        "option_glosses": {"A": "Alpha can cause fever and wheezing.", "B": "Beta can cause cough.",
                            "C": "Gamma can cause rash.", "D": "Delta is another diagnosis."}}


def proposal_row(s=None):
    s = s or source()
    return {"id": s["question_id"], "raw_response": '```json\n' + json.dumps({"pair": ["A", "B"], "findings": [
        {"finding": "fever", "status": "absent", "relation": "shared"},
        {"finding": "cough", "status": "present", "relation": "favors_first"},
        {"finding": "wheezing", "status": "present", "relation": "shared", "card_option": "A", "card_quote": "wheezing"}
    ]}) + '\n```'}


def response(req, value):
    return {**req, "raw_response": json.dumps(value), "truncated": False}


def fixture():
    s = source()
    raw = proposal_row(s)
    p = candidate_proposal(s, raw)
    status = response(status_request(s, p), {"findings": [
        {"finding_id": "F1", "status": "present", "sentence_ids": [1]},
        {"finding_id": "F2", "status": "absent", "sentence_ids": [2]},
        {"finding_id": "F3", "status": "not_documented", "sentence_ids": []},
    ]})
    annotation = verify_status(s, p, status)
    chosen = select_comparison(s, p, annotation)
    contrasts = [response(comparison_request(s, chosen, reverse),
        {"choice": "F2" if reverse else "F1", "reason": "Alpha and Beta differ for fever; cough is shared in this synthetic fixture."})
        for reverse in (False, True)]
    return s, raw, p, status, annotation, chosen, contrasts


class RelabelTest(unittest.TestCase):
    def test_patient_only_full_sentences_and_no_gold_or_prior_labels(self):
        s, raw, p, *_ = fixture()
        req = status_request(s, p)
        payload = json.loads(req["messages"][1]["content"])
        self.assertEqual(set(payload), {"numbered_patient_sentences", "candidate_findings"})
        self.assertEqual(payload["numbered_patient_sentences"][-1]["text"], "Laboratory studies show increased inhibin B.")
        self.assertNotIn("Which diagnosis", req["messages"][1]["content"])
        self.assertNotIn("Alpha", req["messages"][1]["content"])
        changed = copy.deepcopy(s)
        changed.update(answer_idx="A", option_glosses={k: "CARD_SENTINEL" for k in "ABCD"})
        p2 = copy.deepcopy(p)
        for f in p2["candidates"]:
            f["original_proposal"].update(status="OLD_STATUS_SENTINEL", relation="OLD_RELATION_SENTINEL")
        self.assertEqual(req, status_request(changed, p2))
        for sent in patient_sentences(s):
            self.assertEqual(s["question"][sent["start"]:sent["end"]], sent["text"])

    def test_candidate_dedup_filters_negated_and_diagnosis_names(self):
        raw = {"id": "fixture-train-1", "raw_response": json.dumps({"pair": ["A", "B"], "findings": [
            {"finding": n} for n in ("fever", "Fever", "no pain", "non-pruritic rash", "Alpha", "student", "cough") ]})}
        p = candidate_proposal(source(), raw)
        self.assertEqual([c["finding"] for c in p["candidates"]], ["fever", "cough"])
        self.assertEqual(len(p["skipped_candidates"]), 5)

    def test_fresh_status_replaces_wrong_old_labels_and_assembles_quotes(self):
        s, raw, p, status, a, *_ = fixture()
        self.assertEqual([f["status"] for f in a["findings"]], ["present", "absent", "not_documented"])
        self.assertEqual(a["findings"][1]["patient_quotes"], ["The patient denies cough."])
        self.assertEqual(a["findings"][2]["patient_quotes"], [])
        self.assertEqual(a["findings"][2]["card_quote"], "wheezing")
        self.assertEqual(a["review_flags"], [])
        self.assertNotIn("relation", a["findings"][0])

    def test_invalid_or_incomplete_status_provenance_rejected(self):
        s, raw, p, status, *_ = fixture()
        for mutate, error in [
            (lambda v: v["findings"][0].update(sentence_ids=[True]), "invalid_sentence_ids"),
            (lambda v: v["findings"][0].update(sentence_ids=[5]), "invalid_sentence_ids"),
            (lambda v: v["findings"][2].update(sentence_ids=[1]), "unknown_or_unclear_has_evidence"),
            (lambda v: v["findings"].pop(), "missing_finding_ids"),
            (lambda v: v["findings"][1].update(finding_id="F1"), "duplicate_finding_id"),
        ]:
            value = json.loads(status["raw_response"])
            mutate(value)
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                verify_status(s, p, response(status_request(s,p), value))
        bad = copy.deepcopy(status)
        bad["messages"][1]["content"] += "stale data"
        with self.assertRaisesRegex(ValueError, "actual_messages_mismatch"):
            verify_status(s,p,bad)

    def test_unclear_findings_drop_and_one_safe_finding_can_train_C(self):
        s, raw, p, status, *_ = fixture()
        value = json.loads(status["raw_response"])
        for f in value["findings"][1:]:
            f.update(status="unclear", sentence_ids=[])
        a = verify_status(s,p,response(status_request(s,p),value))
        self.assertEqual(len(a["findings"]), 1)
        self.assertIsNone(select_comparison(s,p,a))

    def test_contrast_only_fresh_reversed_decisions_define_target(self):
        s, raw, p, status, a, chosen, contrasts = fixture()
        good = verify_comparison(s,chosen,{r["id"]:r for r in contrasts})
        self.assertEqual(good["target"], "F1")  # Old relations proposed F2; target comes only from new verifier.
        payload = json.loads(contrasts[0]["messages"][1]["content"])
        self.assertNotIn("option_glosses", payload)
        self.assertNotIn("relation", json.dumps(payload))
        self.assertEqual(payload["comparison_diagnoses"], ["Alpha", "Beta"])
        bad = copy.deepcopy(contrasts)
        bad[1]["raw_response"] = bad[0]["raw_response"]
        with self.assertRaisesRegex(ValueError, "order_inconsistent"):
            verify_comparison(s,chosen,{r["id"]:r for r in bad})
        bad[1]["raw_response"] = json.dumps({"choice": "TIE", "reason": "Equal."})
        with self.assertRaisesRegex(ValueError, "tie_or_uncertain"):
            verify_comparison(s,chosen,{r["id"]:r for r in bad})

    def test_contrast_rationale_style_is_flagged_without_rejection(self):
        s, raw, p, status, a, chosen, contrasts = fixture()
        long_reason = "Dx A and Dx B: " + "clinical explanation " * 35
        for row in contrasts:
            value = json.loads(row["raw_response"])
            value["reason"] = long_reason
            row["raw_response"] = json.dumps(value)
        verified = verify_comparison(s, chosen, {r["id"]: r for r in contrasts})
        self.assertEqual(verified["target"], "F1")
        self.assertEqual({f["flag"] for f in verified["review_flags"]}, {"names_not_exact", "long_reason"})
        self.assertEqual([r["reason"] for r in verified["verifier_answers"]], [long_reason, long_reason])
        self.assertEqual(verified["clinical_validation"], "reverse_consistency_is_not_clinical_validation")
        bad = copy.deepcopy(contrasts)
        value = json.loads(bad[0]["raw_response"])
        value["reason"] = "  "
        bad[0]["raw_response"] = json.dumps(value)
        with self.assertRaisesRegex(ValueError, "invalid_contrast_reason"):
            verify_comparison(s, chosen, {r["id"]: r for r in bad})

    def test_all_QA_remains_exact_and_auxiliary_weights_are_matched(self):
        s, raw, p, status, a, chosen, contrasts = fixture()
        sources = [s, source("fixture-train-unproposed")]
        arms, audit, manifest = compile_rows(sources,[raw],[status],contrasts)
        for arm in ARMS:
            actual = [r for r in arms[arm] if r["task"] == "qa"]
            expected = [r for src in sources for r in [qa_row(src,glosses=False,suffix="original"),
                qa_row(src,glosses=arm != "clean_repeat",suffix="repeat" if arm == "clean_repeat" else "gloss")]]
            self.assertEqual(actual, expected)
        self.assertEqual([r["loss_weight"] for r in arms["grounded"] if r["task"] != "qa"], [.5])
        self.assertEqual([r["loss_weight"] for r in arms["differential"] if r["task"] != "qa"], [.25,.25])
        arms2, _, _ = compile_rows(sources,[raw],[status],[])
        self.assertEqual([r["loss_weight"] for r in arms2["differential"] if r["task"] != "qa"], [.5])
        self.assertEqual(manifest["qa_rows_per_arm"], 4)

    def test_review_patch_preserves_raw_and_rebuilds_exact_context(self):
        s, raw, p, status, a, chosen, contrasts = fixture()
        raw_before = copy.deepcopy(status)
        annotations = {s["question_id"]: a}
        audit = [{"id": s["question_id"], "accepted": True, "proposal": p, "annotation": a}]
        patch = {s["question_id"]: {"drop_findings": ["F2"], "append_sentence_ids": {"F1": [2]}, "reason": "Fixture context review."}}
        apply_finding_review([s], annotations, audit, patch)
        self.assertEqual([f["finding_id"] for f in a["findings"]], ["F1", "F3"])
        self.assertEqual(a["findings"][0]["sentence_ids"], [1, 2])
        self.assertEqual(a["findings"][0]["patient_quotes"][1], "The patient denies cough.")
        self.assertEqual(status, raw_before)
        self.assertEqual({c["action"] for c in audit[0]["review_changes"]}, {"drop", "append_context"})
        bad = copy.deepcopy(patch)
        bad[s["question_id"]]["append_sentence_ids"]["F1"] = [99]
        with self.assertRaisesRegex(ValueError, "invalid_sentence_ids"):
            apply_finding_review([s], annotations, audit, bad)

    def test_documented_numeric_feature_requires_selected_quote_support(self):
        s, raw, p, status, a, chosen, contrasts = fixture()
        a["findings"][0].update(finding="Na122mEq/L", patient_quotes=["A 48-year-old female presents with mental status changes."])
        raw_before = copy.deepcopy(status)
        annotations = {s["question_id"]: a}
        audit = [{"id": s["question_id"], "accepted": True, "proposal": p, "annotation": a}]
        apply_finding_review([s], annotations, audit)
        self.assertNotIn("F1", [f["finding_id"] for f in a["findings"]])
        self.assertEqual(audit[0]["review_changes"][0]["reason"], "documented_finding_missing_normalized_phrase_in_selected_quotes")
        self.assertEqual(status, raw_before)
        self.assertTrue(has_selected_quote_support({"finding": "Na122mEq/L", "patient_quotes": ["Na 122 mEq/L."]}))
        self.assertFalse(has_selected_quote_support({"finding": "Na122mEq/L", "patient_quotes": ["Na 132 mEq/L."]}))
        self.assertFalse(has_selected_quote_support({"finding": "Na122mEq/L", "patient_quotes": ["Na <122 mEq/L."]}))
        self.assertFalse(has_selected_quote_support({"finding": "fever", "patient_quotes": ["Temperature is 38.5 degrees."]}))
        self.assertFalse(has_selected_quote_support({"finding": "cough", "patient_quotes": ["Coughing increased."]}))

    def test_narrow_fragment_cleanup_drops_without_relabelling(self):
        for name in ("image", "recent history", "potential rash", "neutrophils", "left knee", "severe cough"):
            with self.subTest(name=name):
                self.assertIsNotNone(finding_cleanup_reason(source(), {"finding": name, "status": "not_documented"}))
        for name in ("fever", "elevated neutrophils", "left knee pain", "severe wheezing"):
            with self.subTest(name=name):
                self.assertIsNone(finding_cleanup_reason(source(), {"finding": name, "status": "not_documented"}))
        self.assertIsNone(finding_cleanup_reason(source(), {"finding": "severe cough", "status": "present"}))

    def test_CLI_stage_files_and_teacher_contract(self):
        s, raw, p, status, a, chosen, contrasts = fixture()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_path, raw_path, status_path, contrast_path = [root / (n + '.jsonl') for n in ('source','proposals','statuses','contrasts')]
            for path, rows in [(source_path,[s]),(raw_path,[raw]),(status_path,[status]),(contrast_path,contrasts)]:
                write_jsonl(path,rows)
            prep = root / 'prep'
            prepare_status(source_path,raw_path,prep,1)
            self.assertEqual(len(request_rows(prep/'status_requests.jsonl')), 1)
            prepared = prepare_contrast(source_path,raw_path,status_path,root/'contrast',1)
            self.assertEqual(prepared['contrast_requests'], 2)
            self.assertEqual(len(request_rows(root/'contrast'/'contrast_requests.jsonl')), 2)
            corrections = root/'review.json'
            corrections.write_text('{}')
            result = compile_data(source_path,raw_path,status_path,contrast_path,root/'compiled',1,corrections)
            self.assertEqual((root/'compiled'/'review_corrections.json').read_text(), '{}')
            self.assertIsNotNone(result['review_corrections_sha256'])
            self.assertTrue(result['raw_source_all_preserved'])
            self.assertEqual(source_path.read_bytes(), (root/'compiled'/'source_train.jsonl').read_bytes())
            self.assertEqual(len(read_jsonl(root/'compiled'/'annotation_audit24.jsonl')),1)


if __name__ == '__main__':
    unittest.main()
