"""같은 환자 소견 입력을 유지하고 상태별 loss 비중만 비교하는 자료를 만든다.

원래 QA와 검토된 질환 비교 행은 그대로 보존한다. 새 임상 판단은 검토 기록에서만
받으며, 원문 인용 검사는 판단의 임상적 타당성을 대신하지 않는다.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
import math
from pathlib import Path

from .clinical_evidence_data import (
    STATUSES, case_payload, digest, evidence_row, file_sha, qa_row, validate_sources,
)
from .clinical_evidence_relabel import has_selected_quote_support
from .full_data import read_jsonl, write_json, write_jsonl

PROTOCOL = "clinical_evidence_state_balance_v1"
ARMS = ("matched_imbalanced", "balanced")


def question_sha(source: dict) -> str:
    return hashlib.sha256(source["question"].encode("utf-8")).hexdigest()


def review_key(record: dict) -> tuple[str, str]:
    qid = record.get("question_id", record.get("id"))
    finding = record.get("finding")
    if not isinstance(qid, str) or not isinstance(finding, str) or not finding.strip():
        raise ValueError("invalid_review_question_or_finding")
    return qid, finding


def review_decision(record: dict, *, default: str | None = None) -> str:
    decision = record.get("decision", default)
    if decision not in ("keep", "drop"):
        raise ValueError("review_decision_required")
    if not isinstance(record.get("review_reason"), str) or not record["review_reason"].strip():
        raise ValueError("review_reason_required")
    return decision


def validate_finding(source: dict, finding: dict) -> dict:
    """인용·카드 출처만 검증한다. 의미·부정 범위는 별도 전체 원문 검토에서 판정한다."""
    name, status, quotes = finding.get("finding"), finding.get("status"), finding.get("patient_quotes")
    if not isinstance(name, str) or not name.strip() or status not in STATUSES:
        raise ValueError("invalid_finding_or_status")
    if not isinstance(quotes, list) or any(not isinstance(q, str) or not q or q not in source["question"] for q in quotes):
        raise ValueError("patient_quote_not_exact_source")
    result = {"finding": name, "status": status, "patient_quotes": quotes}
    if status == "not_documented":
        if quotes:
            raise ValueError("unknown_has_patient_quote")
        letter, quote = finding.get("card_option"), finding.get("card_quote")
        if (letter not in source["option_glosses"] or not isinstance(quote, str) or not quote
                or quote not in source["option_glosses"][letter] or name not in quote):
            raise ValueError("unknown_card_source_invalid")
        result.update(card_option=letter, card_quote=quote)
    else:
        if not quotes:
            raise ValueError("documented_finding_missing_quote")
        if not has_selected_quote_support(result):
            raise ValueError("finding_not_supported_by_selected_quote")
    return copy.deepcopy(result)


def without_weights(rows: list[dict]) -> list[dict]:
    return [{k: v for k, v in row.items() if k != "loss_weight"} for row in rows]


def compile_rows(sources: list[dict], previous: list[dict], absent_reviews: list[dict],
                 unknown_reviews: list[dict], old_rare_reviews: list[dict]) -> tuple[dict, list[dict], dict]:
    for source in sources:
        qid = source.get("question_id", source.get("id", ""))
        if ":train:" not in qid or source.get("source_split", "train") != "train":
            raise ValueError("non_train_source")
    sources = validate_sources(sources)
    by_id = {s["question_id"]: s for s in sources}
    if any(r.get("question_id") not in by_id for r in previous):
        raise ValueError("previous_row_unknown_source")
    if any(r.get("task") not in ("qa", "evidence", "contrast") for r in previous):
        raise ValueError("previous_row_unknown_task")
    if len({r["id"] for r in previous}) != len(previous):
        raise ValueError("previous_row_duplicate_id")
    expected_qa = [row for s in sources for row in (
        qa_row(s, glosses=False, suffix="original"), qa_row(s, glosses=True, suffix="gloss"))]
    old_qa = [r for r in previous if r["task"] == "qa"]
    if old_qa != expected_qa:
        raise ValueError("previous_qa_differs_from_full_source")
    old_contrasts = [r for r in previous if r["task"] == "contrast"]
    ledgers = [r for r in previous if r["task"] == "evidence"]
    evidence_ids = {r["question_id"] for r in ledgers}
    if not ledgers or len(evidence_ids) != len(ledgers):
        raise ValueError("previous_evidence_missing_or_duplicate_question")
    weights = [r["loss_weight"] for r in ledgers]
    if any(type(w) not in (int, float) or not math.isfinite(w) or w <= 0 for w in weights):
        raise ValueError("invalid_previous_evidence_weight")
    budget = math.fsum(weights)

    old_findings, rare_keys = {}, set()
    for row in ledgers:
        qid, source = row["question_id"], by_id[row["question_id"]]
        target = json.loads(row["target"])
        if set(target) != {"findings"} or not isinstance(target["findings"], list) or not target["findings"]:
            raise ValueError("invalid_previous_ledger")
        payload = json.loads(row["messages"][1]["content"])
        expected_payload = {**case_payload(source), "candidate_findings": [f["finding"] for f in target["findings"]]}
        if payload != expected_payload:
            raise ValueError("previous_ledger_source_or_candidates_changed")
        for finding in target["findings"]:
            finding = validate_finding(source, finding)
            key = (qid, finding["finding"])
            if key in old_findings:
                raise ValueError("duplicate_previous_finding")
            old_findings[key] = finding
            if finding["status"] != "present":
                rare_keys.add(key)

    rare_reviews = {}
    for record in old_rare_reviews:
        key = review_key(record)
        if key in rare_reviews or key not in rare_keys:
            raise ValueError("old_rare_review_duplicate_or_unknown")
        if record.get("status") != old_findings[key]["status"]:
            raise ValueError("old_rare_review_status_mismatch")
        review_decision(record)
        rare_reviews[key] = record
    if set(rare_reviews) != rare_keys:
        raise ValueError("missing_old_rare_review_decision")

    pool, audit, decisions = [], [], {}
    for key, finding in old_findings.items():
        decision = "keep" if finding["status"] == "present" else rare_reviews[key]["decision"]
        decisions[key] = decision
        reason = ("Preserved previously reviewed present finding without relabeling." if finding["status"] == "present"
                  else rare_reviews[key]["review_reason"])
        audit.append({"question_id": key[0], **finding, "origin": "previous_ledger", "decision": decision, "review_reason": reason})
        if decision == "keep":
            pool.append({"question_id": key[0], **finding})

    registry = dict(old_findings)
    duplicate_count = 0
    for origin, expected_status, records in (("new_absent", "absent", absent_reviews),
                                             ("new_unknown", "not_documented", unknown_reviews)):
        for record in records:
            key = review_key(record)
            if key[0] not in evidence_ids:
                raise ValueError("new_probe_outside_previous_evidence_questions")
            if record.get("status") != expected_status:
                raise ValueError("new_probe_status_mismatch")
            decision = review_decision(record, default="keep" if origin == "new_absent" else None)
            source = by_id[key[0]]
            if record.get("source_question_sha256") != question_sha(source):
                raise ValueError("new_probe_source_question_hash_mismatch")
            if "source_question" in record and record["source_question"] != source["question"]:
                raise ValueError("new_probe_source_question_changed")
            finding = validate_finding(source, record)
            entry = {**copy.deepcopy(record), "origin": origin, "decision": decision}
            if key in registry:
                if registry[key]["status"] != finding["status"] or decisions[key] != decision:
                    raise ValueError("duplicate_finding_disagreement")
                duplicate_count += 1
                entry["duplicate_skipped"] = True
            else:
                registry[key], decisions[key] = finding, decision
                if decision == "keep":
                    pool.append({"question_id": key[0], **finding})
            audit.append(entry)

    counts = Counter(f["status"] for f in pool)
    if set(counts) != STATUSES:
        raise ValueError("all_three_states_required")
    grouped = {qid: [] for qid in evidence_ids}
    for finding in pool:
        grouped[finding["question_id"]].append(finding)
    if any(not findings for findings in grouped.values()):
        raise ValueError("original_evidence_question_lost")
    # 두 군의 행 순서·입력·target·question group을 공유하며 loss_weight만 바꾼다.
    arms = {name: [] for name in ARMS}
    for row in previous:
        if row["task"] != "evidence":
            for rows in arms.values():
                rows.append(copy.deepcopy(row))
            continue
        qid = row["question_id"]
        for finding in grouped[qid]:
            suffix = digest([qid, finding["finding"], finding["status"]])
            for name, rows in arms.items():
                weight = budget / len(pool) if name == "matched_imbalanced" else budget / (3 * counts[finding["status"]])
                single = evidence_row(by_id[qid], {"findings": [finding]}, weight)
                single["id"] = qid + ":evidence_feature:" + suffix
                rows.append(single)
    hashes = {name: digest(without_weights(rows)) for name, rows in arms.items()}
    if len(set(hashes.values())) != 1:
        raise AssertionError("matched_inputs_or_targets_changed")
    state_stats = {status: {"raw_count": counts[status],
        "unique_questions": len({f["question_id"] for f in pool if f["status"] == status}),
        "unique_features": len({f["finding"] for f in pool if f["status"] == status})} for status in sorted(STATUSES)}
    arm_stats = {}
    for name, rows in arms.items():
        evidence = [r for r in rows if r["task"] == "evidence"]
        if [r for r in rows if r["task"] == "qa"] != old_qa or [r for r in rows if r["task"] == "contrast"] != old_contrasts:
            raise AssertionError("qa_or_contrast_changed")
        totals = {status: math.fsum(r["loss_weight"] for r in evidence
                    if json.loads(r["target"])["findings"][0]["status"] == status) for status in sorted(STATUSES)}
        if not math.isclose(math.fsum(totals.values()), budget, rel_tol=1e-12):
            raise AssertionError("total_evidence_weight_changed")
        arm_stats[name] = {"rows": len(rows), "evidence_rows": len(evidence), "state_loss_weight": totals,
                           "total_evidence_loss_weight": math.fsum(totals.values()), "without_weights_sha256": hashes[name]}
    manifest = {"protocol": PROTOCOL, "source_questions": len(sources), "original_evidence_questions": len(evidence_ids),
        "qa_rows": len(old_qa), "contrast_rows": len(old_contrasts), "previous_evidence_loss_weight": budget,
        "previous_state_counts": dict(Counter(f["status"] for f in old_findings.values())), "states": state_stats,
        "duplicate_probe_count": duplicate_count, "review_decisions": dict(Counter(a["origin"] + ":" + a["decision"] for a in audit)),
        "qa_sha256": digest(old_qa), "contrast_sha256": digest(old_contrasts), "pool_sha256": digest(pool),
        "source_content_sha256": digest(sources), "arms": arm_stats,
        "weighting": {"matched_imbalanced": "previous total evidence loss weight / all feature rows",
                      "balanced": "previous total evidence loss weight / (3 * rows of the feature state)"},
        "clinical_validation": "Whole-record AI review; not clinician validation. Exact source checks do not establish clinical truth.",
        "comparison_scope": "New paired arms share feature-specific inputs and differ only in evidence loss weights. Historical ledger models are external references."}
    return arms, audit, manifest


def compile_data(source: Path, previous_train: Path, absent_reviewed: Path, unknown_reviewed: Path,
                 old_rare_review: Path, output: Path, *, expected_count: int | None = 10174,
                 expected_evidence_weight: float | None = 390.75) -> dict:
    inputs = {"source": source, "previous_train": previous_train, "absent_reviewed": absent_reviewed,
              "unknown_reviewed": unknown_reviewed, "old_rare_review": old_rare_review}
    sources = read_jsonl(source)
    validate_sources(sources, expected_count)
    arms, audit, manifest = compile_rows(sources, read_jsonl(previous_train), read_jsonl(absent_reviewed),
                                       read_jsonl(unknown_reviewed), json.loads(old_rare_review.read_text()))
    if expected_evidence_weight is not None and not math.isclose(manifest["previous_evidence_loss_weight"], expected_evidence_weight):
        raise ValueError("previous_total_evidence_weight_unexpected")
    names = [f"train_{name}.jsonl" for name in ARMS] + ["manifest.json", "clinical_judgment_audit.jsonl", "selected_actual_examples.json"]
    if any((output / name).exists() for name in names):
        raise ValueError("output_already_exists_preserve_previous_run")
    for name, rows in arms.items():
        write_jsonl(output / f"train_{name}.jsonl", rows)
    write_jsonl(output / "clinical_judgment_audit.jsonl", audit)
    examples = []
    for status in sorted(STATUSES):
        index = next(i for i, row in enumerate(arms["balanced"]) if row["task"] == "evidence"
                     and json.loads(row["target"])["findings"][0]["status"] == status)
        examples.append({"status": status, **{name: rows[index] for name, rows in arms.items()}})
    write_json(output / "selected_actual_examples.json", examples)
    manifest.update(input_sha256={name: file_sha(path) for name, path in inputs.items()},
                    code_sha256=file_sha(Path(__file__)),
                    files_sha256={name: file_sha(output / name) for name in names if name != "manifest.json"})
    write_json(output / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "previous-train", "absent-reviewed", "unknown-reviewed", "old-rare-review", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--expected-count", type=int, default=10174)
    parser.add_argument("--expected-evidence-weight", type=float, default=390.75)
    args = parser.parse_args()
    print(json.dumps(compile_data(**vars(args)), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
