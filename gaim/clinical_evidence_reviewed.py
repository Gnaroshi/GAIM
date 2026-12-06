"""출처를 검토한 질환 비교 근거를 원래 전체 QA 학습에 더한다.

교사의 순서 일관성은 검토 후보를 고르는 조건이다. 학습 target은 별도로 기록한
검토 결정에서 가져오며, 검토 원문·자료 hash·제외 이유를 보존한다.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import re
from urllib.parse import urlparse

from .clinical_evidence_data import compact, digest, file_sha, qa_row, training_row, validate_sources
from .clinical_evidence_relabel import (
    apply_finding_review, comparison_request, has_selected_quote_support, indexed,
    load_review_corrections, patient_sentences, preserve, proposals_for,
    select_comparison, status_annotations, verify_comparison,
)
from .full_data import read_jsonl, write_json, write_jsonl

PROTOCOL = "clinical_evidence_reviewed_v1"
SYSTEM = (
    "Compare the diagnostic usefulness of the two documented patient findings for the two named diagnoses. "
    "Respect patient attribution, time and negation. Select F1 or F2 only when one finding better distinguishes "
    "these diagnoses; select TIE when neither finding is more discriminating. Do not select the patient's final diagnosis. "
    'Return compact JSON with choice (F1, F2 or TIE) and reason. Explain the comparison using finding names, not F1/F2 labels.'
)


def record_from_verified(source: dict, selected: dict, verified: dict) -> dict:
    record = {"id": source["question_id"], "patient_question": source["question"],
        "patient_sentences": patient_sentences(source), "options": source["options"],
        "comparison_diagnoses": [source["options"][key] for key in selected["pair"]],
        "selected": selected, "proposed_choice": verified["target"],
        "proposed_answers": verified["verifier_answers"], "review_flags": verified["review_flags"],
        "clinical_validation": "requires_source_review; order_consistency_does_not_establish_medical_truth"}
    record["candidate_sha256"] = digest(record)
    return record


def export_audit(args) -> dict:
    """이미 전체 원문·prompt 검사를 마친 compiler 감사 기록에서 같은 후보를 추출한다."""
    sources = validate_sources(read_jsonl(args.source), args.expected_count)
    by_id = {s["question_id"]: s for s in sources}
    audit = indexed(read_jsonl(args.audit), set(by_id))
    records = []
    for source in sources:
        item = audit.get(source["question_id"], {})
        verified = item.get("contrast")
        if not verified:
            continue
        if not item.get("accepted"):
            raise ValueError("contrast_on_rejected_source_annotation")
        selected = {k: verified[k] for k in ("pair", "findings", "selection")}
        records.append(record_from_verified(source, selected, verified))
    hashes = preserve(args.output, {"source_train.jsonl": args.source, "candidate_audit.jsonl": args.audit})
    write_jsonl(args.output / "review_candidates.jsonl", records)
    manifest = {"protocol": PROTOCOL, "source_questions": len(sources), "candidate_count": len(records),
        "preserved_input_sha256": hashes, "review_candidates_sha256": file_sha(args.output / "review_candidates.jsonl"),
        "code_sha256": file_sha(Path(__file__)), "training_authorized_by_export": False}
    write_json(args.output / "export_manifest.json", manifest)
    return manifest


def candidate_records(sources: list[dict], proposals: list[dict], statuses: list[dict], contrasts: list[dict], corrections: dict) -> tuple[list[dict], list[dict]]:
    """현재 원문 인용 검사를 통과하고 두 표시 순서에서 일치한 후보만 내보낸다."""
    sources = validate_sources(sources)
    proposed = proposals_for(sources, proposals)
    annotations, annotation_audit = status_annotations(sources, proposed, statuses)
    apply_finding_review(sources, annotations, annotation_audit, corrections)
    generated = indexed(contrasts)
    records, rejected = [], []
    for source in sources:
        qid = source["question_id"]
        if qid not in annotations:
            continue
        selected = select_comparison(source, proposed[qid], annotations[qid])
        if selected is None:
            rejected.append({"id": qid, "reason": "no_two_documented_findings_or_diagnosis_pair"})
            continue
        try:
            verified = verify_comparison(source, selected, generated)
        except ValueError as exc:
            rejected.append({"id": qid, "reason": str(exc)})
            continue
        records.append(record_from_verified(source, selected, verified))
    return records, rejected


def export_review(args) -> dict:
    sources = validate_sources(read_jsonl(args.source), args.expected_count)
    records, rejected = candidate_records(sources, read_jsonl(args.proposals), read_jsonl(args.statuses),
                                          read_jsonl(args.contrasts), load_review_corrections(args.review_corrections))
    hashes = preserve(args.output, {"source_train.jsonl": args.source, "raw_proposals.jsonl": args.proposals,
        "raw_statuses.jsonl": args.statuses, "raw_contrasts.jsonl": args.contrasts,
        "review_corrections.json": args.review_corrections})
    write_jsonl(args.output / "review_candidates.jsonl", records)
    write_jsonl(args.output / "candidate_rejections.jsonl", rejected)
    manifest = {"protocol": PROTOCOL, "source_questions": len(sources), "candidate_count": len(records),
        "rejected_count": len(rejected), "rejected_reasons": dict(Counter(r["reason"] for r in rejected)),
        "preserved_input_sha256": hashes, "review_candidates_sha256": file_sha(args.output / "review_candidates.jsonl"),
        "code_sha256": file_sha(Path(__file__)), "training_authorized_by_export": False}
    write_json(args.output / "export_manifest.json", manifest)
    return manifest


def validate_review(candidate: dict, review: dict) -> None:
    """검토 대상을 hash로 연결한다. URL 존재 확인은 의학적 진실성 보장이 아니다."""
    if review.get("id") != candidate["id"] or review.get("candidate_sha256") != candidate["candidate_sha256"]:
        raise ValueError("review_candidate_mismatch")
    if review.get("decision") not in ("keep", "correct", "drop"):
        raise ValueError("invalid_review_decision")
    for key in ("reviewer", "review_note"):
        if not isinstance(review.get(key), str) or not review[key].strip():
            raise ValueError("missing_review_" + key)
    if review["decision"] == "drop":
        return
    if review.get("choice") not in ("F1", "F2", "TIE"):
        raise ValueError("invalid_review_choice")
    if review["decision"] == "keep" and review["choice"] != candidate["proposed_choice"]:
        raise ValueError("keep_changes_proposed_choice_use_correct")
    reason = review.get("corrected_reason")
    if not isinstance(reason, str) or not reason.strip() or re.search(r"\bF[12]\b", reason, re.I):
        raise ValueError("reason_must_use_finding_names_not_position_labels")
    urls = review.get("source_urls")
    if not isinstance(urls, list) or not urls or any(not isinstance(url, str) or urlparse(url).scheme != "https" or not urlparse(url).netloc for url in urls):
        raise ValueError("accepted_review_requires_https_source_urls")


def reviewed_rows(source: dict, candidate: dict, review: dict) -> list[dict]:
    validate_review(candidate, review)
    if review["decision"] == "drop":
        return []
    selected = candidate["selected"]
    if candidate["patient_question"] != source["question"] or candidate["options"] != source["options"]:
        raise ValueError("candidate_original_patient_or_options_changed")
    original_sentences = {s["text"] for s in patient_sentences(source)}
    if len(selected["findings"]) != 2 or any(f["status"] not in ("present", "absent") or
            not has_selected_quote_support(f) or not set(f["patient_quotes"]) <= original_sentences for f in selected["findings"]):
        raise ValueError("comparison_missing_original_quoted_support")
    rows = []
    for reverse in (False, True):
        prompt = comparison_request(source, selected, reverse)
        choice = review["choice"]
        if reverse:
            choice = {"F1": "F2", "F2": "F1", "TIE": "TIE"}[choice]
        # 같은 환자 문항에 순서 두 가지를 주되 총 비교 loss 비중은 0.25로 유지한다.
        rows.append(training_row(source["question_id"], "reviewed_contrast_" + ("reverse" if reverse else "forward"),
            [{"role": "system", "content": SYSTEM}, prompt["messages"][1]],
            compact({"choice": choice, "reason": review["corrected_reason"].strip()}), "contrast", 0.125))
    return rows


def compile_rows(sources: list[dict], grounded: list[dict], candidates: list[dict], reviews: list[dict]) -> tuple[list[dict], list[dict], dict]:
    sources = validate_sources(sources)
    source_map = {s["question_id"]: s for s in sources}
    candidates_by_id, reviews_by_id = indexed(candidates, set(source_map)), indexed(reviews, set(source_map))
    if set(candidates_by_id) != set(reviews_by_id):
        raise ValueError("every_candidate_requires_exactly_one_review_decision")
    for candidate in candidates:
        value = {k: v for k, v in candidate.items() if k != "candidate_sha256"}
        if candidate["candidate_sha256"] != digest(value):
            raise ValueError("candidate_changed_after_export")
        validate_review(candidate, reviews_by_id[candidate["id"]])
    expected_qa = [row for s in sources for row in (qa_row(s, glosses=False, suffix="original"), qa_row(s, glosses=True, suffix="gloss"))]
    base_qa = [r for r in grounded if r["task"] == "qa"]
    if digest(base_qa) != digest(expected_qa):
        raise ValueError("base_grounded_qa_differs_from_full_source_qa")
    if any(r["task"] not in ("qa", "evidence") for r in grounded) or len({r["id"] for r in grounded}) != len(grounded):
        raise ValueError("invalid_base_grounded_rows")
    evidence = {r["question_id"]: r for r in grounded if r["task"] == "evidence"}
    if len(evidence) != sum(r["task"] == "evidence" for r in grounded) or any(r["loss_weight"] != 0.5 for r in evidence.values()):
        raise ValueError("base_must_have_one_half_weight_ledger_per_eligible_question")
    accepted = {qid: review for qid, review in reviews_by_id.items() if review["decision"] != "drop"}
    if set(accepted) - set(evidence):
        raise ValueError("accepted_comparison_has_no_grounded_ledger")
    output = copy.deepcopy(grounded)
    for row in output:
        if row["task"] == "evidence" and row["question_id"] in accepted:
            row["loss_weight"] = 0.25
    for source in sources:
        qid = source["question_id"]
        if qid in accepted:
            output.extend(reviewed_rows(source, candidates_by_id[qid], accepted[qid]))
    control = [row for s in sources for row in (qa_row(s, glosses=False, suffix="original"), qa_row(s, glosses=False, suffix="repeat"))]
    if digest([r for r in output if r["task"] == "qa"]) != digest(base_qa):
        raise AssertionError("QA changed during reviewed compilation")
    aux_weights = Counter()
    for row in output:
        if row["task"] != "qa":
            aux_weights[row["question_id"]] += row["loss_weight"]
    if set(aux_weights) != set(evidence) or any(weight != 0.5 for weight in aux_weights.values()):
        raise AssertionError("auxiliary_loss_budget_changed")
    manifest = {"protocol": PROTOCOL, "source_questions": len(sources), "qa_rows": len(base_qa),
        "grounded_questions": len(evidence), "reviewed_candidates": len(candidates), "comparison_questions": len(accepted),
        "comparison_rows": 2*len(accepted), "decisions": dict(Counter(r["decision"] for r in reviews)),
        "forward_choices": dict(Counter(r["choice"] for r in accepted.values())),
        "display_choices": dict(Counter(json.loads(r["target"])["choice"] for r in output if r["task"] == "contrast")),
        "qa_content_sha256": digest(base_qa), "qa_loss_per_question": 1.0,
        "aux_loss_per_eligible_question": 0.5, "rows_differential": len(output), "rows_clean_repeat": len(control),
        "clinical_validation": "source_reviewed_AI_labels_not_clinician_validated",
        "review_source_urls": sorted({url for r in accepted.values() for url in r["source_urls"]})}
    return output, control, manifest


def compile_reviewed(args) -> dict:
    sources = validate_sources(read_jsonl(args.source), args.expected_count)
    reviews = json.loads(args.reviews.read_text())
    if not isinstance(reviews, list):
        raise ValueError("reviews_must_be_json_list")
    output, control, manifest = compile_rows(sources, read_jsonl(args.grounded), read_jsonl(args.candidates), reviews)
    manifest["preserved_input_sha256"] = preserve(args.output, {"source_train.jsonl": args.source,
        "base_grounded.jsonl": args.grounded, "review_candidates.jsonl": args.candidates, "reviews.json": args.reviews})
    write_jsonl(args.output / "train_differential.jsonl", output)
    write_jsonl(args.output / "train_clean_repeat.jsonl", control)
    write_jsonl(args.output / "accepted_reviews.jsonl", [r for r in reviews if r["decision"] != "drop"])
    write_jsonl(args.output / "rejected_reviews.jsonl", [r for r in reviews if r["decision"] == "drop"])
    manifest.update(code_sha256=file_sha(Path(__file__)), files_sha256={p.name: file_sha(p) for p in args.output.glob("*.jsonl")})
    write_json(args.output / "compile_manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("export-review", "export-audit", "compile-reviewed"):
        p = sub.add_parser(name)
        p.add_argument("--source", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--expected-count", type=int, default=10174)
        if name == "export-review":
            for key in ("proposals", "statuses", "contrasts", "review-corrections"):
                p.add_argument("--" + key, type=Path, required=True)
        elif name == "export-audit":
            p.add_argument("--audit", type=Path, required=True)
        else:
            for key in ("grounded", "candidates", "reviews"):
                p.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    action = {"export-review": export_review, "export-audit": export_audit, "compile-reviewed": compile_reviewed}[args.command]
    print(json.dumps(action(args), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
