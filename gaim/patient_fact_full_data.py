"""전체 진단 문항의 보기 설명과 환자 소견 후보를 frozen 공개 모델로 생성한다.

설명 생성에는 보기 문자열만, 소견 추출에는 원문과 네 설명만 제공한다.
원문 정답은 두 생성 단계 모두에서 숨긴다. 생성 후 라벨을 검토해야 한다.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time

from .full_train import MODEL, REVISION, padded_inputs
from .patient_fact_audit import load_model


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def readl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()] if Path(path).exists() else []


def definition_request(option):
    messages = [{"role": "system", "content":
        "Write a factual medical reference note of at most 45 words for the supplied term. "
        "Return only the note. For a disease or condition, explain its meaning and, when appropriate, "
        "one or two typical observable symptoms, examination findings, or laboratory findings. "
        "Use general wording such as 'can cause' or 'may include'; never assert findings for a particular patient. "
        "For anatomy, a mechanism, or an ambiguous expression, explain only its literal meaning; do not invent context. "
        "Do not choose an answer, mention answer letters, or invent citations."},
        {"role": "user", "content": "Medical term: " + json.dumps(option, ensure_ascii=False)}]
    return {"id": digest(option), "kind": "definition", "option_text": option,
            "messages": messages, "prompt_sha256": digest(messages)}


def annotation_request(case):
    # answer_idx를 비롯한 정답 metadata는 payload에 넣지 않는다.
    payload = {"patient_vignette": case["question"], "options": case["options"],
               "general_option_descriptions": case["option_cards"]}
    messages = [{"role": "system", "content":
        "Annotate what the WRITTEN patient vignette documents. Return a JSON object with a probes array, no markdown. "
        "Each probe must contain patient_feature (short observable clinical finding), feature_status "
        "(present, absent, or not_documented), feature_evidence (exact contiguous quotation from the patient vignette "
        "for present/absent; null for not_documented), linked_option (A/B/C/D or null), "
        "card_evidence (exact quotation from an option description for not_documented; otherwise null), and annotation_rationale. "
        "Create: (1) one clearly PRESENT patient finding with an exact quotation; "
        "(2) one NOT_DOCUMENTED patient observation mentioned in the general descriptions but not established in the vignette; "
        "(3) optionally one ABSENT finding ONLY if the vignette explicitly denies it; "
        "(4) optionally a second unambiguous not_documented finding. "
        "Check the whole patient vignette for synonyms, numeric laboratory evidence and negation. "
        "Do not call a denied finding not_documented. Do not infer that a finding is absent from a normal unrelated examination. "
        "Do not infer findings from a diagnosis or from general reference descriptions. "
        "Avoid mechanisms, disease names, broad definitions, demographics, family-member findings, and observations "
        "entailed by the written test results. Use symptoms, physical signs, or documented test results. "
        "An ordered test without a result does not document that result. Missing images cannot establish written findings. "
        "If an unambiguous candidate of a type is unavailable, omit it and add a short note; never force one. "
        "Use at most four probes total and keep each rationale under 20 words."},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
    return {"id": case["id"], "kind": "annotation", "messages": messages,
            "prompt_sha256": digest(messages)}


def parse_json_response(text):
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start >= 0 and end > start:
            return json.loads(cleaned[start:end + 1])
        raise


def generate(requests, output, *, gpu, batch_size, max_new_tokens):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    saved = readl(output)
    by_id = {r["id"]: r for r in requests}
    if any(r["id"] not in by_id or r["prompt_sha256"] != by_id[r["id"]]["prompt_sha256"] for r in saved):
        raise ValueError("Existing generation has different source/prompt")
    done = {r["id"] for r in saved}
    pending = sorted((r for r in requests if r["id"] not in done), key=lambda r: len(r["messages"][1]["content"]))
    if not pending:
        return
    model, tokenizer, torch = load_model(None, gpu, MODEL, REVISION)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    started = time.perf_counter()
    with output.open("a") as handle:
        for offset in range(0, len(pending), batch_size):
            batch = pending[offset:offset + batch_size]
            sequences = [tokenizer.apply_chat_template(r["messages"], tokenize=True, add_generation_prompt=True) for r in batch]
            packed = padded_inputs(sequences, tokenizer.pad_token_id)
            tensors = {key: torch.tensor(value, dtype=torch.long, device="cuda:0") for key, value in packed.items() if key != "position_ids"}
            with torch.inference_mode():
                generated = model.generate(**tensors, do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
                                           use_cache=True, pad_token_id=tokenizer.pad_token_id)
            token_rows = generated[:, tensors["input_ids"].shape[1]:].cpu().tolist()
            for r, tokens in zip(batch, token_rows):
                raw = tokenizer.decode(tokens, skip_special_tokens=True)
                item = {**r, "raw_response": raw, "generated_tokens": tokens,
                        "truncated": not any(t in eos for t in tokens) and len(tokens) >= max_new_tokens,
                        "model": MODEL, "revision": REVISION, "adapter": None,
                        "max_new_tokens": max_new_tokens, "do_sample": False}
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
            handle.flush()
            del generated, tensors
            print(json.dumps({"output": output.name, "done": min(offset + batch_size, len(pending)),
                              "total": len(pending), "seconds": round(time.perf_counter() - started, 1)}), flush=True)


def compile_cards(original, pilot, definitions):
    catalog = {r["option_text"]: r for r in definitions}
    pilot_cases = {r["id"]: r for r in pilot["cases"]}
    cases = []
    for source in original["cases"]:
        case = dict(source)
        if source["id"] in pilot_cases:
            previous = pilot_cases[source["id"]]
            for key in ("question", "options", "answer_idx"):
                if source[key] != previous[key]:
                    raise ValueError("Pilot original differs")
            case.update({k: previous[k] for k in ("option_cards", "probes", "card_sources", "card_checked_claims")})
            case["card_provenance"] = "pilot_source_checked_exact_reuse"
            case["pilot_replication"] = True
            case["annotation_verified"] = True
        else:
            cards, flags = {}, {}
            for letter, option in source["options"].items():
                entry = catalog[option]
                text = entry["raw_response"].strip()
                if not text:
                    raise ValueError(f"Empty option description: {option}")
                cards[letter] = text
                flags[letter] = {"definition_id": entry["id"], "truncated": entry["truncated"],
                                 "medical_validation": "generated_unverified"}
            case.update(option_cards=cards, card_generation=flags, card_provenance="fresh_option_only_Qwen_generated_unverified",
                        pilot_replication=False, annotation_verified=False, probes=[])
        case["case_flags"] = {"missing_image_reference": case["missing_image_reference"],
                              "pilot_replication": case["pilot_replication"]}
        cases.append(case)
    return {"metadata": {**original["metadata"], "definition_generation": "Public Qwen3-4B-Instruct-2507; option text only, no patient/gold.",
                         "card_validation": "12 prior source-checked case overrides; other cards are generated and not clinically verified.",
                         "new_training": False, "compiled_utc": datetime.now(timezone.utc).isoformat()}, "cases": cases}


def compile_annotations(card_file, generations):
    cases = read(card_file)
    proposed = {r["id"]: r for r in generations}
    problems = []
    for case in cases["cases"]:
        if case["pilot_replication"]:
            continue
        row = proposed.get(case["id"])
        if row is None:
            problems.append({"id": case["id"], "problem": "missing_generation"}); continue
        try:
            parsed = parse_json_response(row["raw_response"])
            probes = parsed["probes"]
            if not isinstance(probes, list):
                raise ValueError("probes not list")
            candidate = []
            for i, probe in enumerate(probes):
                if probe["feature_status"] not in ("present", "absent", "not_documented"):
                    raise ValueError("invalid status")
                flags = []
                evidence = probe.get("feature_evidence")
                if probe["feature_status"] in ("present", "absent") and (not evidence or evidence not in case["question"]):
                    flags.append("source_quote_not_exact")
                linked = probe.get("linked_option")
                card_evidence = probe.get("card_evidence")
                if probe["feature_status"] == "not_documented":
                    if not isinstance(linked, str) or linked not in tuple("ABCD"):
                        flags.append("missing_linked_option")
                    elif not card_evidence or card_evidence not in case["option_cards"][linked]:
                        flags.append("card_quote_not_exact")
                candidate.append({**probe, "probe_id": f"{case['source_index']:08d}_p{i}", "validation_flags": flags,
                                  "annotation_status": "generated_candidate_requires_text_review"})
            case["probes"] = candidate
            case["annotation_generation_truncated"] = row["truncated"]
            case["annotation_notes"] = parsed.get("note", parsed.get("notes"))
        except (ValueError, KeyError, TypeError) as exc:
            problems.append({"id": case["id"], "problem": "parse_failed", "error": str(exc), "truncated": row["truncated"]})
    cases["metadata"]["annotation_problems"] = problems
    cases["metadata"]["candidate_probe_count"] = sum(len(c["probes"]) for c in cases["cases"])
    return cases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("plan", "definitions", "compile_cards", "annotations", "compile_annotations"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--max-new-tokens", type=int)
    args = p.parse_args(); root = args.root
    if args.command == "plan":
        original = read(root / "diagnosis_originals.json")
        options = sorted({x for c in original["cases"] for x in c["options"].values()})
        requests = [definition_request(option) for option in options]
        (root / "definition_requests.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in requests))
        print("definition requests", len(requests))
    elif args.command == "definitions":
        requests = readl(root / "definition_requests.jsonl")[args.shard_index::args.num_shards]
        generate(requests, root / f"definitions_shard{args.shard_index}.jsonl", gpu=args.gpu,
                 batch_size=args.batch_size, max_new_tokens=args.max_new_tokens or 96)
    elif args.command == "compile_cards":
        definitions = [r for f in sorted(root.glob("definitions_shard*.jsonl")) for r in readl(f)]
        cases = compile_cards(read(root / "diagnosis_originals.json"), read(root / "pilot_cases_frozen.json"), definitions)
        write(root / "cases_with_cards.json", cases)
        requests = [annotation_request(case) for case in cases["cases"] if not case["pilot_replication"]]
        (root / "annotation_requests.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in requests))
        print("annotation requests", len(requests))
    elif args.command == "annotations":
        requests = readl(root / "annotation_requests.jsonl")[args.shard_index::args.num_shards]
        generate(requests, root / f"annotations_shard{args.shard_index}.jsonl", gpu=args.gpu,
                 batch_size=args.batch_size, max_new_tokens=args.max_new_tokens or 640)
    elif args.command == "compile_annotations":
        generations = [r for f in sorted(root.glob("annotations_shard*.jsonl")) for r in readl(f)]
        result = compile_annotations(root / "cases_with_cards.json", generations)
        write(root / "cases_candidates.json", result)
        print(json.dumps({"cases": len(result["cases"]), "probes": result["metadata"]["candidate_probe_count"],
                          "problems": result["metadata"]["annotation_problems"]}))


if __name__ == "__main__":
    main()
