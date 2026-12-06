"""가상 fixture로 전체 평가의 입력·질문 표현·채점 분리를 확인한다."""
from collections import Counter

from gaim.patient_fact_full_eval import compile_requests, parse_diagnosis_response, parse_status_response


def fixture_case():
    return {"id": "fixture", "question": "The original patient vignette refers to an unavailable image.",
            "options": dict(zip("ABCD", ("First", "Second", "Third", "Fourth"))), "answer_idx": "B",
            "case_flags": {"missing_image": True}, "option_cards": {k: f"Reference {k}." for k in "ABCD"},
            "probes": [{"probe_id": "p", "patient_feature": "fever", "feature_status": "absent",
                        "feature_evidence": "ANNOTATOR_ONLY_EVIDENCE", "annotation_rationale": "ANNOTATOR_ONLY_RATIONALE"}]}


def test_all_three_phrasings_keep_patient_and_four_cards_unchanged():
    case = fixture_case()
    rows = compile_requests([case])
    assert len(rows) == 32
    assert Counter(r["channel"] for r in rows) == {"diagnosis_score": 2, "diagnosis_response": 6, "feature_response": 6, "feature_score": 18}
    for r in rows:
        content = r["messages"][1]["content"]
        assert content.startswith(case["question"] + "\n\n")
        assert "ANNOTATOR_ONLY" not in content
        assert r["case_flags"]["missing_image"] is True
        if r["condition"] == "all_cards":
            assert all(f"Explanation: Reference {k}." in content for k in "ABCD")
        else:
            assert "Explanation:" not in content
    for channel in ("diagnosis_response", "feature_response"):
        for condition in ("clean", "all_cards"):
            assert {r["wording"] for r in rows if r["channel"] == channel and r["condition"] == condition} == {0, 1, 2}


def test_each_semantic_status_appears_at_every_letter_for_every_wording():
    rows = compile_requests([fixture_case()])
    for condition in ("clean", "all_cards"):
        for wording in range(3):
            subset = [r for r in rows if r["channel"] == "feature_score" and r["condition"] == condition and r["wording"] == wording]
            assert len(subset) == 3
            for letter in "ABC":
                assert Counter(r["choices"][letter] for r in subset) == {"present": 1, "absent": 1, "not_documented": 1}


def test_parsers_do_not_use_reason_or_none_as_status():
    assert parse_status_response('Status: not_documented\nEvidence: NONE') == "not_documented"
    assert parse_status_response('**Status:** present\nEvidence: "Fever"') == "present"
    assert parse_status_response('Status: present\nStatus: absent') == "contradictory"
    assert parse_status_response('NONE') is None
    assert parse_status_response('The reference says the finding is present.') is None
    assert parse_diagnosis_response('Answer: B\nEvidence: "Some finding."') == "B"
    assert parse_diagnosis_response('**Answer:** C\nEvidence: "Some finding."') == "C"
    assert parse_diagnosis_response('The disease is a rare condition.') is None
