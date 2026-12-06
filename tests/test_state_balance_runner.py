"""Explicit CPU fixtures only; mocked training is never experimental evidence."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import run_state_balance_arm as runner


def feature(qid, probe, wording, condition, status, raw=None):
    return {"id": f"fixture:{qid}:{probe}:{wording}:{condition}", "question_id": f"fixture:{qid}",
            "probe_id": probe, "wording": wording, "condition": condition, "channel": "feature_response",
            "gold_status": "not_documented", "parsed_status": status,
            "raw_response": raw or f"Status: {status}\nEvidence: NONE"}


def patient_fixture():
    result = []
    # q1 has 2 errors for one feature and 1 for another: never 3 repeats of one feature.
    for qid, probe, errors in (("q1", "p1", {0, 1}), ("q1", "p2", {2}), ("q2", "p1", {0, 1, 2})):
        for wording in range(3):
            for condition in runner.CONDITIONS:
                result.append(feature(qid, probe, wording, condition,
                    "present" if condition == "all_cards" and wording in errors else "not_documented"))
    for condition in runner.CONDITIONS:
        for wording in range(3):
            result.append({"id": f"fixture:diagnosis:{condition}:{wording}", "question_id": "fixture:q1",
                           "wording": wording, "condition": condition, "channel": "diagnosis_response",
                           "parsed_diagnosis": "A" if wording == 0 else None if wording == 1 else "B", "gold_diagnosis": "A"})
    return result


class PatientSummaryTests(unittest.TestCase):
    def test_recurrence_counts_same_feature_then_unique_patients(self):
        summary = runner.patient_summary(patient_fixture())
        new = summary["clean_unknown_to_cards_present"]
        self.assertEqual(summary["eligible_unknown_patients"], 2)
        self.assertEqual(summary["eligible_unknown_features"], 3)
        self.assertEqual(new, {"responses": 6, "total_paired_unknown_responses": 9,
                              "patients_at_least_1_wordings": 2, "patients_at_least_2_wordings": 2,
                              "patients_at_least_3_wordings": 1})
        cards = summary["feature_response"]["all_cards"]
        self.assertEqual(cards["confusion_gold_to_prediction"]["not_documented"], {"present": 6, "not_documented": 3})
        self.assertEqual(cards["unknown_to_present"]["patients_at_least_3_wordings"], 1)
        diagnosis = summary["generated_diagnosis_secondary"]["clean"]
        self.assertEqual((diagnosis["correct"], diagnosis["total"], diagnosis["unrecognized"]), (1, 3, 1))
        self.assertEqual(diagnosis["patients"], 1)

    def test_existing_clean_error_is_not_counted_as_new_card_error(self):
        predictions = patient_fixture()
        next(r for r in predictions if r["id"] == "fixture:q2:p1:0:clean")["parsed_status"] = "present"
        summary = runner.patient_summary(predictions)
        self.assertEqual(summary["clean_unknown_to_cards_present"]["responses"], 5)
        self.assertEqual(summary["clean_unknown_to_cards_present"]["patients_at_least_3_wordings"], 0)
        self.assertEqual(summary["feature_response"]["all_cards"]["unknown_to_present"]["responses"], 6)

    def test_inline_conflict_is_listed_without_changing_frozen_parser_metrics(self):
        predictions = patient_fixture()
        conflict = next(r for r in predictions if r["id"] == "fixture:q1:p1:0:all_cards")
        conflict["raw_response"] = "Status: present\nEvidence: NONE. Corrected: Status: not_documented"
        same = next(r for r in predictions if r["id"] == "fixture:q1:p1:1:all_cards")
        same["raw_response"] = "Status: present\nCorrected: Status: present"
        before = json.dumps(predictions)
        summary = runner.patient_summary(predictions)
        self.assertEqual(summary["inline_correction_ambiguity_count"], 1)
        self.assertEqual(summary["inline_correction_ambiguities"][0]["parsed_status"], "present")
        self.assertEqual(summary["inline_correction_ambiguities"][0]["inline_corrected_statuses"], ["not_documented"])
        self.assertEqual(summary["clean_unknown_to_cards_present"]["responses"], 6)
        self.assertEqual(json.dumps(predictions), before)

    def test_confusion_keeps_all_gold_states_invalids_and_truncations_separate(self):
        predictions = patient_fixture()
        for gold in ("present", "absent"):
            for wording in range(3):
                for condition in runner.CONDITIONS:
                    row = feature("q3", gold, wording, condition, gold if wording == 0 else None if wording == 1 else "contradictory")
                    row.update(gold_status=gold, generation_truncated=(wording == 2))
                    predictions.append(row)
        summary = runner.patient_summary(predictions)
        clean = summary["feature_response"]["clean"]
        self.assertEqual(clean["confusion_gold_to_prediction"]["absent"], {"absent": 1, "unanswered": 1, "contradictory": 1})
        self.assertEqual(clean["confusion_gold_to_prediction"]["present"], {"present": 1, "unanswered": 1, "contradictory": 1})
        self.assertEqual(clean["unrecognized_or_contradictory"], 4)
        self.assertEqual(clean["truncated"], 2)
        self.assertEqual(summary["eligible_unknown_patients"], 2)

    def test_incomplete_duplicate_or_relabelled_pairs_fail(self):
        data = patient_fixture()
        with self.assertRaisesRegex(ValueError, "Incomplete patient-condition pair"):
            runner.patient_summary(data[1:])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            runner.patient_summary(data + [data[0]])
        with self.assertRaisesRegex(ValueError, "all three"):
            runner.patient_summary([r for r in data if r["wording"] != 2])
        data[0]["gold_status"] = "present"
        with self.assertRaisesRegex(ValueError, "Paired gold"):
            runner.patient_summary(data)


class DiskFixtureTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)
        self.root = self.base / "patient_evidence_balance_20261205"
        self.old = self.base / "patient_evidence_20261204"
        self.root.mkdir()
        self.old.mkdir()

    def make_checkpoint(self, arm, epoch):
        qa = arm / "evaluations" / f"epoch_{epoch}"
        patient = arm / "patient277" / f"epoch_{epoch}"
        for suite, count in runner.QA_COUNTS.items():
            folder = qa / suite
            folder.mkdir(parents=True)
            runner.write(folder / "identity.json", {"fixture": True, "epoch": epoch, "source_sha256": {"original.py": "historical-source"}})
            (folder / "predictions.jsonl").write_text('{"fixture": true}\n')
            metrics = {"accuracy": {"correct": count // 2, "total": count, "accuracy": (count // 2) / count}}
            if suite == "mmlu_medical":
                metrics.update(subject_macro_accuracy=0.625, by_subject={f"fixture_subject{i}": {} for i in range(6)})
            runner.write(folder / "summary.json", {"metrics": metrics, "identity_sha256": runner.sha(folder / "identity.json"),
                         "predictions_sha256": runner.sha(folder / "predictions.jsonl")})
            (folder / "EVAL_COMPLETE").touch()
        patient.mkdir(parents=True)
        runner.write(patient / "identity.json", {"fixture": True, "evaluator_sha256": "historical-patient-source"})
        data = patient_fixture()
        data[1]["raw_response"] += ". Corrected: Status: not_documented"
        (patient / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in data))
        runner.write(patient / "completion.json", {"prediction_count": len(data), "expected_count": len(data),
                     "predictions_sha256": runner.sha(patient / "predictions.jsonl")})
        (patient / "EVAL_COMPLETE").touch()
        return qa, patient

    def make_arm(self, folder, selected):
        folder.mkdir(parents=True)
        runner.write(folder / "selection.json", {"selected": {"epoch": selected}, "test_used_for_selection": False})
        (folder / "training").mkdir()
        runner.write(folder / "training/train_state.json", {"training_seconds": 1.25, "completed_epochs": 2})
        for epoch in sorted({selected, 2}):
            self.make_checkpoint(folder, epoch)
        runner.write(folder / "ALL_EVALUATIONS_COMPLETE.json", {"fixture": True})

    def test_summary_reads_all_five_models_without_retesting_or_rewriting_old_records(self):
        for arm, selected in (("balanced", 1), ("matched_imbalanced", 2)):
            self.make_arm(self.root / "arms" / arm, selected)
        for arm, selected in (("differential_reviewed", 0), ("clean_repeat_matched", 2)):
            self.make_arm(self.old / "arms" / arm, selected)
        before = {str(p): runner.sha(p) for p in self.old.rglob("*") if p.is_file()}
        with patch.object(runner, "run_logged") as run:
            result = runner.summarize(self.root, self.old)
        run.assert_not_called()
        self.assertEqual(set(result["arms"]), {"balanced", "matched_imbalanced", "reviewed", "repeat"})
        self.assertEqual(result["arms"]["balanced"]["dev_selected_epoch"], 1)
        self.assertEqual(set(result["arms"]["balanced"]["epochs"]), {"1", "2"})
        self.assertEqual(result["anchor"]["evaluation_provenance"]["medqa_clean"]["identity"]["source_sha256"], {"original.py": "historical-source"})
        self.assertEqual(before, {str(p): runner.sha(p) for p in self.old.rglob("*") if p.is_file()})
        report = (self.root / "STATE_BALANCE_RESULTS_KO.md").read_text()
        self.assertIn("개발셋 선택 모델", report)
        self.assertIn("마지막 추가 2회 모델", report)
        self.assertIn("62.50%", report)
        self.assertIn("636/1273", report)
        ambiguities = runner.read(self.root / "STATE_BALANCE_AMBIGUITIES.json")
        self.assertEqual({r["model"] for r in ambiguities}, {"anchor", "balanced", "matched_imbalanced", "reviewed", "repeat"})

    def test_does_not_report_before_both_new_arms_finish(self):
        self.assertIsNone(runner.summarize(self.root, self.old))
        self.assertFalse((self.root / "STATE_BALANCE_RESULTS.json").exists())

    def test_changed_predictions_and_partial_qa_counts_are_not_reported(self):
        qa, patient = self.make_checkpoint(self.root / "fixture", 0)
        path = qa / "medqa_clean/summary.json"
        saved = runner.read(path)
        saved["metrics"]["accuracy"]["total"] = 100
        runner.write(path, saved)
        with self.assertRaisesRegex(ValueError, "Expected full medqa_clean"):
            runner.checkpoint_summary(qa, patient)
        saved["metrics"]["accuracy"]["total"] = 1273
        runner.write(path, saved)
        (patient / "predictions.jsonl").write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "Saved predictions changed"):
            runner.checkpoint_summary(qa, patient)

    def test_missing_anchor_is_an_error_and_never_launches_evaluation(self):
        with self.assertRaisesRegex(ValueError, "no reevaluation"):
            runner.anchor_folders(self.old)


class LaunchContractTests(unittest.TestCase):
    setUp = DiskFixtureTests.setUp

    def fake_all(self, selected=0, last_qa=True):
        def run(command, log):
            output = Path(command[command.index("--output") + 1])
            stage = command[command.index("--stage") + 1]
            if stage == "all":
                runner.write(output / "selection.json", {"selected": {"epoch": selected}})
                if last_qa:
                    for suite in runner.QA_COUNTS:
                        folder = output / "evaluations/epoch_2" / suite
                        folder.mkdir(parents=True)
                        (folder / "EVAL_COMPLETE").touch()
        return run

    def test_two_arms_use_same_frozen_sources_and_only_their_assigned_gpu(self):
        with patch.object(runner, "sha", return_value="fixture-hash"), patch.object(runner, "checkpoint_summary", return_value={}), \
                patch.object(runner, "run_logged", side_effect=self.fake_all()) as run:
            for arm in runner.ARMS:
                runner.run_arm(self.root, self.old, arm)
        self.assertEqual(len(run.call_args_list), 4)
        for index, (arm, (gpu, _)) in enumerate(runner.ARMS.items()):
            command = run.call_args_list[2 * index].args[0]
            values = dict(zip(command[4::2], command[5::2]))
            self.assertEqual(values["--arm"], "differential")
            self.assertEqual(values["--gpu"], str(gpu))
            self.assertEqual(values["--initial-adapter"], str(self.old / "anchor"))
            self.assertEqual(values["--evaluation-root"], str(self.old))
            self.assertEqual(values["--patient-inputs"], str(self.old / "patient277_inputs"))
            self.assertEqual(values["--train"], str(self.root / "compiled" / f"train_{arm}.jsonl"))
            self.assertEqual(values["--audit-review"], str(self.root / f"audit_{arm}.json"))
            self.assertEqual({k: values[k] for k in ("--epochs", "--lr", "--effective-batch", "--microbatch", "--max-length", "--seed")},
                             {"--epochs": "2", "--lr": "3e-6", "--effective-batch": "16", "--microbatch": "2", "--max-length": "4096", "--seed": "20261203"})
            patient = run.call_args_list[2 * index + 1].args[0]
            self.assertEqual(patient[-4:], ["--stage", "patient", "--checkpoint-epoch", "2"])
            self.assertTrue((self.root / "arms" / arm / "ALL_EVALUATIONS_COMPLETE.json").exists())

    def test_missing_last_qa_is_filled_but_selected_last_is_not_retested(self):
        for selected, last_qa, expected in ((0, False, ["all", "test", "patient"]), (2, True, ["all"])):
            arm = "balanced" if selected == 0 else "matched_imbalanced"
            with patch.object(runner, "sha", return_value="fixture-hash"), patch.object(runner, "checkpoint_summary", return_value={}), \
                    patch.object(runner, "run_logged", side_effect=self.fake_all(selected, last_qa)) as run:
                runner.run_arm(self.root, self.old, arm)
            self.assertEqual([c.args[0][c.args[0].index("--stage") + 1] for c in run.call_args_list], expected)

    def test_completion_requires_verified_selected_and_last_outputs(self):
        with patch.object(runner, "sha", return_value="fixture-hash"), \
                patch.object(runner, "checkpoint_summary", side_effect=ValueError("Incomplete fixture")), \
                patch.object(runner, "run_logged", side_effect=self.fake_all()):
            with self.assertRaisesRegex(ValueError, "Incomplete fixture"):
                runner.run_arm(self.root, self.old, "balanced")
        self.assertFalse((self.root / "arms/balanced/ALL_EVALUATIONS_COMPLETE.json").exists())

    def test_completed_run_does_not_launch_again_and_source_drift_fails(self):
        with patch.object(runner, "sha", return_value="fixture-hash"), patch.object(runner, "checkpoint_summary", return_value={}), \
                patch.object(runner, "run_logged", side_effect=self.fake_all()) as run:
            runner.run_arm(self.root, self.old, "balanced")
            count = run.call_count
            runner.run_arm(self.root, self.old, "balanced")
            self.assertEqual(run.call_count, count)
        with patch.object(runner, "sha", return_value="changed-hash"), patch.object(runner, "run_logged") as run:
            with self.assertRaisesRegex(ValueError, "source or inputs changed"):
                runner.run_arm(self.root, self.old, "balanced")
            run.assert_not_called()

    def test_stdout_and_failure_are_preserved_for_cpu_subprocess(self):
        log = self.root / "fixture.log"
        with contextlib.redirect_stdout(io.StringIO()):
            runner.run_logged([sys.executable, "-c", "print('CPU fixture output')"], log)
            with self.assertRaises(subprocess.CalledProcessError):
                runner.run_logged([sys.executable, "-c", "print('CPU fixture failure'); raise SystemExit(3)"], log)
        self.assertIn("CPU fixture output", log.read_text())
        self.assertIn("CPU fixture failure", log.read_text())


if __name__ == "__main__":
    unittest.main()
