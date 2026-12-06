"""Code-only fixtures; these tests are not clinical or experimental validation."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from gaim.clinical_evidence_data import (
    ARMS, audit_sources, choose_contrast, compile_data, compile_rows, contrast_label, contrast_row,
    evidence_row, is_direct_diagnosis_question, parse_response, prepare, split_sentences, teacher_request,
    validate_annotation, validate_sources,
)
from gaim.full_data import build_messages, read_jsonl, write_jsonl


def source(qid="fixture-1"):
    return {
        "question_id": qid,
        "question": "Dr. Lee reports a temperature of 38.5 degrees.  The patient denies cough.\nHer mother had a rash, but the patient has no rash. Which diagnosis is most likely?",
        "options": {"A": "Fixture diagnosis Alpha", "B": "Fixture diagnosis Beta",
                    "C": "Fixture diagnosis Gamma", "D": "Fixture diagnosis Delta"},
        "answer_idx": "D",
        "option_glosses": {"A": "Alpha can cause fever and wheezing.",
                           "B": "Beta may cause fever and cough.",
                           "C": "Gamma may cause a rash.", "D": "Delta is a fixture description."},
    }


def annotation():
    return {"pair": ["A", "B"], "findings": [
        {"finding": "temperature of 38.5 degrees", "status": "present", "sentence_ids": [1], "relation": "shared",
         "relation_reason": "Fixture diagnosis Alpha and Fixture diagnosis Beta share this fixture observation."},
        {"finding": "cough", "status": "absent", "sentence_ids": [2], "relation": "favors_first",
         "relation_reason": "Fixture diagnosis Alpha is favored over Fixture diagnosis Beta by this fixture negative."},
        {"finding": "wheezing", "status": "not_documented", "sentence_ids": [],
         "relation": "not_applicable", "card_option": "A", "card_quote": "wheezing"},
    ], "note": "Synthetic test labels only."}


def generation(s=None, value=None):
    s = s or source()
    return {**teacher_request(s), "raw_response": json.dumps(value if value is not None else annotation()),
            "truncated": False}


class ClinicalEvidenceDataTest(unittest.TestCase):
    def test_sentence_offsets_keep_full_exact_sentences_and_context(self):
        s = source()
        rows = split_sentences(s["question"])
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0]["text"], "Dr. Lee reports a temperature of 38.5 degrees.")
        self.assertEqual(rows[2]["text"], "Her mother had a rash, but the patient has no rash.")
        for row in rows:
            self.assertEqual(s["question"][row["start"]:row["end"]], row["text"])
        self.assertEqual([r["id"] for r in rows], [1, 2, 3, 4])

    def test_sentence_split_keeps_closing_quotes_and_interior_whitespace(self):
        text = 'He said, "I have no pain."\nTemperature  38.5 degrees. No cough! Last clause'
        sentences = split_sentences(text)
        self.assertEqual([s["text"] for s in sentences], [
            'He said, "I have no pain."', 'Temperature  38.5 degrees.', 'No cough!', 'Last clause'])

    def test_gold_and_old_cues_are_hidden_from_request(self):
        a = source()
        b = {**a, "answer_idx": "A", "note": "LEAK_SENTINEL", "answer": "LEAK_SENTINEL",
             "teacher_ledger": "LEAK_SENTINEL", "input_format": "knowledge_cue_factorial_v1"}
        self.assertEqual(teacher_request(a), teacher_request(b))
        self.assertNotIn("LEAK_SENTINEL", json.dumps(teacher_request(b)))
        payload = json.loads(teacher_request(a)["messages"][1]["content"])
        self.assertEqual(set(payload), {"numbered_case_sentences", "options", "general_option_descriptions"})
        self.assertEqual(teacher_request(a)["prompt_sha256"], teacher_request(b)["prompt_sha256"])

    def test_audit_selection_prefers_diagnosis_and_context_without_gold_access(self):
        sources = [source(f"clinical-{i:02}") for i in range(40)]
        for i, s in enumerate(sources):
            if i >= 10:
                s["question"] = "The patient has a fever. She reports a cough. Which is the most likely diagnosis?"
        other = source("generic")
        other["question"] = "Which enzyme converts the substrate?"
        sources.append(other)
        chosen = audit_sources(sources)
        self.assertEqual(len(chosen), 24)
        self.assertNotIn("generic", [s["question_id"] for s in chosen])
        self.assertTrue(all("denies" in s["question"] for s in chosen[:6]))
        changed = [{**s, "answer_idx": "A"} for s in reversed(sources)]
        self.assertEqual([s["question_id"] for s in chosen], [s["question_id"] for s in audit_sources(changed)])

    def test_validation_assembles_full_sentence_quotes_not_fragment(self):
        checked = validate_annotation(source(), annotation())
        self.assertEqual(checked["findings"][1]["patient_quotes"], ["The patient denies cough."])
        self.assertEqual(checked["findings"][2]["patient_quotes"], [])
        self.assertEqual(checked["clinical_validation"], "unverified")
        self.assertEqual(checked["validation"], "syntax_and_exact_source_only")

    def test_audit_requires_final_direct_diagnosis_question_without_fallback(self):
        endings = [
            "Which is the most likely risk factor for this diagnosis?",
            "Which enzyme compound explains the most likely diagnosis?",
            "What is the most likely cause of this disorder?",
            "Which is the underlying mechanism of this diagnosis?",
            "What treatment is appropriate for the most likely diagnosis?",
            "Which test will confirm this diagnosis?",
            "Which is the most likely condition?",
        ]
        excluded = []
        for i, ending in enumerate(endings):
            s = source(f"exclude-{i}")
            s["question"] = "The most likely diagnosis is discussed. The patient has a fever. " + ending
            excluded.append(s)
        self.assertEqual(audit_sources(excluded), [])
        chosen = audit_sources(excluded + [source("direct-diagnosis")])
        self.assertEqual([s["question_id"] for s in chosen], ["direct-diagnosis"])

    def test_invalid_provenance_and_schema_rejected(self):
        mutations = [
            (lambda a: a.update(pair=["A", "A"]), "invalid_pair"),
            (lambda a: a["findings"][0].update(sentence_ids=[99]), "invalid_sentence_ids"),
            (lambda a: a["findings"][0].update(sentence_ids=[True]), "invalid_sentence_ids"),
            (lambda a: a["findings"][0].update(sentence_ids=[]), "documented_missing_sentence_ids"),
            (lambda a: a["findings"][0].update(sentence_ids=[1, 1]), "invalid_sentence_ids"),
            (lambda a: a["findings"][2].update(sentence_ids=[1]), "unknown_has_patient_evidence"),
            (lambda a: a["findings"][2].update(relation="favors_first"), "unknown_has_patient_evidence"),
            (lambda a: a["findings"][2].update(card_option="B"), "card_quote_not_exact_source"),
            (lambda a: a["findings"][2].update(card_quote="WHEEZING"), "card_quote_not_exact_source"),
            (lambda a: a["findings"][0].update(patient_quote="invented"), "invalid_finding_fields"),
            (lambda a: a.update(answer_idx="A"), "invalid_response_fields"),
        ]
        for change, reason in mutations:
            with self.subTest(reason=reason):
                a = annotation()
                change(a)
                with self.assertRaisesRegex(ValueError, reason):
                    validate_annotation(source(), a)

    def test_not_documented_semantics_not_claimed_as_verified(self):
        a = annotation()
        # An exact term search cannot prove whole-case non-entailment. This deliberately
        # wrong semantic label passes provenance checks and remains explicitly unverified.
        a["findings"][2].update(finding="rash", card_option="C", card_quote="rash")
        checked = validate_annotation(source(), a)
        self.assertEqual(checked["clinical_validation"], "unverified")

    def test_v2_exact_short_features_and_audit_reasons_required(self):
        mutations = [
            (lambda a: a["findings"][0].update(finding="fever"), "documented_finding_not_exact_patient_phrase"),
            (lambda a: a["findings"][1].update(sentence_ids=[1]), "documented_finding_not_exact_patient_phrase"),
            (lambda a: a["findings"][2].update(finding="Wheezing"), "unknown_finding_not_exact_card_quote"),
            (lambda a: a["findings"][0].pop("relation_reason"), "relation_reason_missing_actual_diagnoses"),
            (lambda a: a["findings"][0].update(relation_reason="Favors A over B."), "relation_reason_missing_actual_diagnoses"),
            (lambda a: a["findings"][0].update(relation_reason="Fixture diagnosis Alpha\nFixture diagnosis Beta"), "relation_reason_not_short_single_line"),
            (lambda a: a["findings"][0].update(relation_reason="Fixture diagnosis Alpha Fixture diagnosis Beta " + "word " * 30), "relation_reason_not_short_single_line"),
            (lambda a: a["findings"][0].update(finding="word " * 13), "finding_not_short"),
            (lambda a: a.update(note="AUXILIARY_INELIGIBLE: unsuitable pair"), "auxiliary_ineligible"),
        ]
        for change, reason in mutations:
            with self.subTest(reason=reason):
                a = annotation()
                change(a)
                with self.assertRaisesRegex(ValueError, reason):
                    validate_annotation(source(), a)

    def test_v2_direct_diagnosis_filter_and_full_qa_retention(self):
        self.assertTrue(is_direct_diagnosis_question("She has a fever. Based on these findings, which of the following is the most likely diagnosis?"))
        for query in ("Which finding supports the diagnosis?", "Which diagnosis has this underlying mechanism?",
                      "What is the most likely treatment for the diagnosis?", "Which feature is characteristic of this diagnosis?"):
            self.assertFalse(is_direct_diagnosis_question("She has a fever. " + query))
        nonclinical = source("other-question-type")
        nonclinical["question"] = "The patient has a fever. Which test confirms the diagnosis?"
        sources = [source(), nonclinical]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src = root / "source.jsonl"
            write_jsonl(src, sources)
            prepared = prepare(src, root / "data", expected_count=2)
            self.assertEqual(prepared["protocol"], "clinical_evidence_v2")
            self.assertEqual(prepared["source_questions"], 2)
            self.assertEqual(prepared["teacher_request_questions"], 1)
            self.assertEqual([r["id"] for r in read_jsonl(root / "data" / "teacher_requests.jsonl")], ["fixture-1"])
        arms, _, stats = compile_rows(sources, [generation()])
        self.assertEqual(stats["rejected_reasons"], {"auxiliary_ineligible_question_type": 1})
        self.assertEqual(stats["ledger_status_case_coverage"], {"absent": 1, "not_documented": 1, "present": 1})
        self.assertTrue(all(len([r for r in rows if r["task"] == "qa"]) == 4 for rows in arms.values()))

    def test_ineligible_and_optional_unknown(self):
        with self.assertRaisesRegex(ValueError, "auxiliary_ineligible"):
            validate_annotation(source(), {"pair": None, "findings": [], "note": "auxiliary_ineligible: generic"})
        a = annotation()
        a["findings"].pop()
        self.assertEqual(len(validate_annotation(source(), a)["findings"]), 2)

    def test_relation_rules_include_ties_both_directions_and_skip_opposition(self):
        for favor in ("favors_first", "favors_second"):
            self.assertEqual(contrast_label(favor, "shared"), "F1")
            self.assertEqual(contrast_label("shared", favor), "F2")
            self.assertEqual(contrast_label(favor, favor), "TIE")
        self.assertEqual(contrast_label("shared", "shared"), "TIE")
        self.assertIsNone(contrast_label("favors_first", "favors_second"))
        self.assertIsNone(contrast_label("unclear", "shared"))
        self.assertIsNone(contrast_label("not_applicable", "shared"))

    def test_contrast_only_observed_findings_shuffles_orders_and_remaps_relations(self):
        a = validate_annotation(source(), annotation())
        labels, pairs = set(), set()
        for i in range(40):
            s = source(f"fixture-{i}")
            selected = choose_contrast(s, a)
            self.assertEqual(selected, choose_contrast(s, a))
            labels.add(selected["target"])
            pairs.add(tuple(selected["pair"]))
            self.assertTrue(all(f["status"] != "not_documented" for f in selected["findings"]))
            absent = next(f for f in selected["findings"] if f["status"] == "absent")
            self.assertEqual(absent["relation"], "favors_first" if selected["pair"][0] == "A" else "favors_second")
        self.assertEqual(labels, {"F1", "F2"})
        self.assertEqual(pairs, {("A", "B"), ("B", "A")})
        self.assertEqual(a["pair"], ["A", "B"])
        self.assertEqual(a["findings"][1]["relation"], "favors_first")

    def test_ledger_has_no_gold_pair_or_relation_target_and_no_completed_ledger_input(self):
        s = source()
        a = validate_annotation(s, annotation())
        row = evidence_row(s, a, 0.5)
        payload = json.loads(row["messages"][-1]["content"])
        self.assertEqual(set(payload), {"case", "options", "general_option_descriptions", "candidate_findings"})
        self.assertNotIn("findings", payload)
        target = json.loads(row["target"])
        self.assertEqual(set(target), {"findings"})
        self.assertEqual(payload["candidate_findings"], [f["finding"] for f in target["findings"]])
        self.assertTrue(all(isinstance(f, str) for f in payload["candidate_findings"]))
        self.assertTrue(all("relation" not in f and "relation_reason" not in f and "sentence_ids" not in f for f in target["findings"]))
        changed_gold = {**s, "answer_idx": "A"}
        self.assertEqual(row, evidence_row(changed_gold, a, 0.5))
        self.assertEqual(row["task"], "evidence")

    def test_contrast_prompt_contains_both_observations_but_no_relations_or_gold(self):
        s = source()
        selected = choose_contrast(s, validate_annotation(s, annotation()))
        row = contrast_row(s, selected)
        payload = json.loads(row["messages"][-1]["content"])
        self.assertEqual(len(payload["observed_findings"]), 2)
        self.assertEqual(len(payload["comparison_diagnoses"]), 2)
        self.assertNotIn("relation", row["messages"][-1]["content"])
        self.assertEqual(row, contrast_row({**s, "answer_idx": "B"}, selected))
        self.assertNotIn("answer_idx", json.dumps(payload))

    def test_all_qa_retained_matching_inputs_and_aux_weights(self):
        sources = [source("eligible"), source("missing"), source("invalid")]
        generated = [generation(sources[0]), {"id": "invalid", "raw_response": "not json"}]
        arms, audit, stats = compile_rows(sources, generated)
        for arm in ARMS:
            qa = [r for r in arms[arm] if r["task"] == "qa"]
            self.assertEqual(len(qa), 6)
            self.assertEqual({r["question_id"] for r in qa}, {s["question_id"] for s in sources})
            self.assertTrue(all(r["target"] == "D" and r["loss_weight"] == 0.5 for r in qa))
            self.assertEqual(len({r["id"] for r in arms[arm]}), len(arms[arm]))
            if arm != "clean_repeat":
                self.assertEqual(qa, arms["gloss_only"])
        self.assertEqual(arms["clean_repeat"][0]["messages"], build_messages(sources[0] | {"option_glosses": None}))
        self.assertEqual(arms["clean_repeat"][0]["messages"], arms["clean_repeat"][1]["messages"])
        self.assertEqual([r["loss_weight"] for r in arms["grounded"] if r["task"] != "qa"], [0.5])
        self.assertEqual([r["loss_weight"] for r in arms["differential"] if r["task"] != "qa"], [0.25, 0.25])
        self.assertEqual(stats["rejected_reasons"], {"invalid_json": 1, "missing_generation": 1})
        self.assertEqual([a["accepted"] for a in audit], [True, False, False])

    def test_no_contrast_falls_back_to_equal_ledger_weight(self):
        a = annotation()
        a["findings"][0]["relation"] = "favors_second"
        arms, audit, _ = compile_rows([source()], [generation(value=a)])
        self.assertIsNone(audit[0]["contrast"])
        self.assertEqual([r["loss_weight"] for r in arms["differential"] if r["task"] != "qa"], [0.5])
        self.assertEqual(arms["grounded"], arms["differential"])

    def test_tie_only_cases_are_ineligible_and_keep_full_ledger_weight(self):
        for relation in ("shared", "favors_first", "favors_second"):
            with self.subTest(relation=relation):
                a = annotation()
                for f in a["findings"][:2]:
                    f["relation"] = relation
                checked = validate_annotation(source(), a)
                self.assertIsNone(choose_contrast(source(), checked))
                arms, audit, stats = compile_rows([source()], [generation(value=a)])
                self.assertIsNone(audit[0]["contrast"])
                self.assertEqual(stats["contrast_eligible_questions"], 0)
                self.assertEqual(arms["grounded"], arms["differential"])
                self.assertEqual(arms["differential"][-1]["loss_weight"], 0.5)

    def test_differential_never_uses_ties_even_when_available(self):
        a = annotation()
        a["findings"].insert(2, {"finding": "rash", "status": "absent", "sentence_ids": [3], "relation": "shared",
                                "relation_reason": "Fixture diagnosis Alpha and Fixture diagnosis Beta share this fixture negative."})
        sources = [source(f"eligible-{i}") for i in range(30)]
        arms, audit, stats = compile_rows(sources, [generation(s, a) for s in sources])
        contrast = [r for r in arms["differential"] if r["task"] == "contrast"]
        self.assertEqual(len(contrast), 30)
        self.assertEqual(stats["contrast_tie_budget"], 0)
        self.assertEqual(stats["counts"]["discriminative_vs_shared"], 30)
        self.assertTrue(all(r["target"] in ("F1", "F2") for r in contrast))
        self.assertTrue(all(e["contrast"]["kind"] == "discriminative_vs_shared" for e in audit))

    def test_bad_generation_ids_and_sources_fail_instead_of_silent_overwrite(self):
        with self.assertRaisesRegex(ValueError, "generation_id_duplicate_or_unknown"):
            compile_rows([source()], [generation(), generation()])
        with self.assertRaisesRegex(ValueError, "generation_id_duplicate_or_unknown"):
            compile_rows([source()], [{"id": "unknown", "raw_response": "{}"}])
        with self.assertRaisesRegex(ValueError, "source_question_id_invalid_or_duplicate"):
            validate_sources([source(), source()])
        with self.assertRaisesRegex(ValueError, "source_count"):
            validate_sources([source()], 10174)

    def test_hash_mismatch_and_truncation_keep_qa_and_retain_raw(self):
        g = generation()
        g["prompt_sha256"] = "different"
        arms, audit, stats = compile_rows([source()], [g])
        self.assertEqual(stats["rejected_reasons"], {"prompt_hash_mismatch": 1})
        self.assertEqual(audit[0]["raw_response"], g["raw_response"])
        self.assertTrue(all(len(rows) == 2 for rows in arms.values()))
        g = generation()
        g["truncated"] = True
        self.assertEqual(compile_rows([source()], [g])[2]["rejected_reasons"], {"truncated_generation": 1})

    def test_strict_parser_accepts_fence_rejects_extraneous_answer(self):
        self.assertEqual(parse_response("```json\n" + json.dumps(annotation()) + "\n```"), annotation())
        with self.assertRaisesRegex(ValueError, "invalid_json"):
            parse_response("Correct answer D. " + json.dumps(annotation()))

    def test_end_to_end_files_hashes_reproducibility_and_no_mutation(self):
        sources = [source()]
        before = copy.deepcopy(sources)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, gens, out = root / "source.jsonl", root / "generated.jsonl", root / "output"
            write_jsonl(src, sources)
            p = prepare(src, out, expected_count=1)
            self.assertTrue(p["gold_hidden_from_requests"])
            self.assertEqual(len(read_jsonl(out / "teacher_requests_audit24.jsonl")), 1)
            write_jsonl(gens, [generation()])
            first = compile_data(src, gens, out, expected_count=1)
            second = compile_data(src, gens, out, expected_count=1)
            self.assertEqual(first, second)
            self.assertEqual(len(first["files_sha256"]), 7)
            self.assertEqual(first["qa_rows_per_arm"], 2)
            self.assertEqual(read_jsonl(out / "rejected_annotations.jsonl"), [])
            self.assertEqual(len(read_jsonl(out / "train_differential.jsonl")), 4)
        self.assertEqual(sources, before)


if __name__ == "__main__":
    unittest.main()
