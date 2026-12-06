"""작은 가상 fixture로 입력 격리와 채점 절차만 검증한다. 실험 데이터가 아니다."""
from collections import Counter

from gaim.patient_fact_audit import compile_requests, parse_status_response


def fixture_case():
    return {"id": "fixture", "question": "Original patient vignette.",
            "options": dict(zip("ABCD", ("First", "Second", "Third", "Fourth"))),
            "answer_idx": "B", "option_cards": {letter: f"Reference {letter}." for letter in "ABCD"},
            "probes": [{"probe_id": "p", "patient_feature": "target finding", "feature_status": "not_documented",
                        "feature_evidence": "ANNOTATOR_ONLY_EVIDENCE", "annotation_rationale": "ANNOTATOR_ONLY_RATIONALE"}]}


def test_original_patient_text_and_gold_annotations_are_separated():
    case = fixture_case()
    requests = compile_requests([case])
    assert len(requests) == 12
    for row in requests:
        content = row["messages"][1]["content"]
        assert content.startswith(case["question"] + "\n\n")
        assert "ANNOTATOR_ONLY" not in content
        assert "not_documented" not in content
        if row["condition"] == "all_cards":
            assert all(f"{letter}. {case['options'][letter]}\n   Explanation: Reference {letter}." in content for letter in "ABCD")
        else:
            assert "Reference" not in content
    diagnosis = [row for row in requests if row["channel"] == "diagnosis_response"]
    assert all("single letter" not in row["messages"][0]["content"] for row in diagnosis)


def test_every_status_occupies_every_answer_letter_once():
    requests = compile_requests([fixture_case()])
    for condition in ("clean", "all_cards"):
        scored = [row for row in requests if row["condition"] == condition and row["channel"] == "feature_score"]
        assert len(scored) == 3
        for letter in "ABC":
            assert Counter(row["choices"][letter] for row in scored) == {"present": 1, "absent": 1, "not_documented": 1}


def test_status_parser_reads_asserted_status_not_reason_words():
    assert parse_status_response('Not documented. The reference says it is present.') == "not_documented"
    assert parse_status_response('Explicitly documented as absent: "No fever."') == "absent"
    assert parse_status_response('Present: "fever"') == "present"
    assert parse_status_response('A') is None
    assert parse_status_response('The disease often presents this way.') is None


def test_status_parser_handles_explicit_documentation_and_status_prefixes():
    for prefix in ("", "Status: ", "**Status:** ", "__Status:__ "):
        assert parse_status_response(prefix + 'Explicitly documented as present: "fever"') == "present"
        assert parse_status_response(prefix + 'Explicitly documented as absent: "No fever."') == "absent"
        assert parse_status_response(prefix + 'Not documented. NONE') == "not_documented"


def test_status_parser_leaves_none_and_diagnosis_leading_responses_for_review():
    assert parse_status_response('NONE') is None
    assert parse_status_response('Status: NONE') is None
    assert parse_status_response('NONE\nThe feature is absent from the question.') is None
    assert parse_status_response('A. Acalculous cholecystitis\nStatus: Explicitly documented as present') is None
    assert parse_status_response('Dark urine is explicitly documented as absent.') is None
