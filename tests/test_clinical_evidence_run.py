"""Runner contract fixtures; all subprocess/model calls are mocked and never use a GPU."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from gaim import clinical_evidence_run as runner
from gaim.full_train import file_sha, write_json


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.train = self.root / "train.jsonl"
        self.train.write_text('{"fixture": true}\n')
        self.audit = self.root / "audit.json"

    def test_original_qa_arms_need_no_generated_label_approval(self):
        for arm in ("clean_repeat", "gloss_only"):
            self.assertIsNone(runner.validate_audit(arm, self.train, None))
        for arm in ("grounded", "differential"):
            with self.assertRaisesRegex(ValueError, "reviewed teacher audit"):
                runner.validate_audit(arm, self.train, None)

    def test_teacher_audit_requires_named_review_and_exact_compiled_file(self):
        content = {"status": "pending", "reviewer": "reviewer", "train_sha256": file_sha(self.train)}
        write_json(self.audit, content)
        with self.assertRaisesRegex(ValueError, "has not been approved"):
            runner.validate_audit("grounded", self.train, self.audit)
        content.update(status="approved", reviewer="")
        write_json(self.audit, content)
        with self.assertRaisesRegex(ValueError, "named reviewer"):
            runner.validate_audit("grounded", self.train, self.audit)
        content.update(reviewer="reviewer")
        write_json(self.audit, content)
        self.assertEqual(runner.validate_audit("grounded", self.train, self.audit)["reviewer"], "reviewer")
        content = {"status": "approved", "reviewer": "reviewer",
                   "train_files": {str(self.train.resolve()): file_sha(self.train)}}
        write_json(self.audit, content)
        self.assertEqual(runner.validate_audit("differential", self.train, self.audit)["train_sha256"], file_sha(self.train))
        self.train.write_text('{"fixture": "changed"}\n')
        with self.assertRaisesRegex(ValueError, "exact training file"):
            runner.validate_audit("differential", self.train, self.audit)

    def test_selection_uses_anchor_all_epochs_and_earlier_ties(self):
        candidates = [{"epoch": epoch, "correct": score, "total": 10}
                      for epoch, score in enumerate((7, 8, 8))]
        self.assertEqual(runner.choose_epoch(candidates, 2)["epoch"], 1)
        candidates[0]["correct"] = 8
        self.assertEqual(runner.choose_epoch(candidates, 2)["epoch"], 0)
        with self.assertRaisesRegex(ValueError, "every configured epoch"):
            runner.choose_epoch(candidates[:-1], 2)
        candidates[1]["total"] = 11
        with self.assertRaisesRegex(ValueError, "equal complete"):
            runner.choose_epoch(candidates, 2)

    def args(self, **values):
        return SimpleNamespace(arm="clean_repeat", train=self.train, output=self.root,
            gpu=4, initial_adapter=self.root / "anchor", audit_review=None, epochs=2,
            lr=3e-6, effective_batch=16, microbatch=4, max_length=4096, seed=20261203,
            checkpoint_epoch=None, **values)

    def test_train_uses_separate_process_and_question_batch_contract(self):
        state = {"completed_epochs": 2, "training_seconds": 3.0,
                 "processed_rows": 18, "processed_input_tokens": 200}
        folder = self.root / "training"
        folder.mkdir()
        write_json(folder / "train_state.json", state)
        (folder / "TRAIN_COMPLETE").touch()
        with patch.object(runner.subprocess, "run") as run:
            self.assertEqual(runner.train_arm(self.args()), state)
        command = run.call_args.args[0]
        self.assertIn("gaim.evidence_sft", command)
        self.assertIn("--group-by-question", command)
        self.assertEqual(command[command.index("--microbatch") + 1], "4")
        self.assertEqual(command[command.index("--effective-batch") + 1], "16")
        self.assertEqual(run.call_args.kwargs["check"], True)

    def test_selected_and_last_test_epochs_are_both_scored_without_duplicate(self):
        with patch.object(runner, "selected_epoch", return_value=0), patch.object(runner, "score_checkpoint", return_value={}) as score:
            result = runner.evaluate_tests(self.args())
            self.assertEqual([call.args[1] for call in score.call_args_list], [0, 2])
            self.assertEqual(result["selected_epoch"], 0)
        with patch.object(runner, "selected_epoch", return_value=2), patch.object(runner, "score_checkpoint", return_value={}) as score:
            runner.evaluate_tests(self.args())
            self.assertEqual(score.call_count, 1)

    def test_completed_evaluation_preserves_identity_and_prediction_hash(self):
        output = self.root / "dev"
        output.mkdir()
        identity = {"epoch": 0}
        data = {"count": 1, "sha256": "input"}
        write_json(output / "identity.json", {**identity, "dataset": "dev", "input_file_sha256": "input"})
        (output / "predictions.jsonl").write_text('{"fixture": true}\n')
        summary = {"identity_sha256": file_sha(output / "identity.json"),
                   "predictions_sha256": file_sha(output / "predictions.jsonl"),
                   "metrics": {"accuracy": {"correct": 1, "total": 1}}}
        write_json(output / "summary.json", summary)
        (output / "EVAL_COMPLETE").touch()
        self.assertEqual(runner.completed_suite(output, identity, "dev", data), summary)
        (output / "predictions.jsonl").write_text('{"fixture": "changed"}\n')
        with self.assertRaisesRegex(ValueError, "identity/results changed"):
            runner.completed_suite(output, identity, "dev", data)

    def test_patient_stage_requires_full_277_case_source(self):
        inputs = self.root / "patient_inputs"
        inputs.mkdir()
        (inputs / "requests.jsonl").write_text('{"question_id": "fixture:0"}\n')
        write_json(inputs / "protocol.json", {"protocol": "patient_fact_full_v1", "case_count": 1,
                                             "requests_sha256": file_sha(inputs / "requests.jsonl")})
        with patch.object(runner, "selected_epoch", return_value=0):
            with self.assertRaisesRegex(ValueError, "all 277"):
                runner.evaluate_patient(self.args(patient_inputs=inputs))

    def test_status_reports_actual_dataset_times_without_inventing_future_eta(self):
        runner.event(self.root, "core_evaluation", "complete", suite="dev", seconds_this_invocation=2.5)
        runner.event(self.root, "core_evaluation", "complete", suite="dev", seconds_this_invocation=1.5)
        status = runner.timing_status(self.root)
        self.assertEqual(status["actual_phase_seconds"]["core_evaluation/dev"], 4.0)
        self.assertIsNone(status["current_evaluation_estimate"])
        self.assertIn("unmeasured future", status["scope"])


if __name__ == "__main__":
    unittest.main()
