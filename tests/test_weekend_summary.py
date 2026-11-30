"""문항/seed 집계와 MMLU 분야별 bootstrap의 분모 계약을 검증한다."""
import importlib.util
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


PATH = Path(__file__).resolve().parents[1] / "scripts/summarize_weekend_results.py"
SPEC = importlib.util.spec_from_file_location("weekend_summary", PATH)
summary = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(summary)


class WeekendSummaryTests(unittest.TestCase):
    def test_raw_semantic_predictions_supply_paired_strata_to_condition_mean(self):
        # 실제 test_summary schema에는 일반 정답률만 있고 strata는 없다.
        # 추론 없이 저장된 쌍에서 non-gold 통계가 복원되어 세 seed 평균까지 이어져야 한다.
        def prediction(kind, target=None, probabilities=None):
            probabilities = probabilities or {'A': .6, 'B': .2, 'C': .1, 'D': .1}
            predicted = max(probabilities, key=probabilities.get)
            return {'kind': kind, 'question_id': 'q', 'pair_id': 'q:' + str(target),
                    'target_option': target, 'gold': 'A', 'predicted': predicted,
                    'correct': predicted == 'A', 'probabilities': probabilities, 'input_tokens': 100}

        semantic_rows = [prediction('clean'),
            prediction('implicit_cue', 'B', {'A': .2, 'B': .6, 'C': .1, 'D': .1}),
            prediction('implicit_neutral', 'B'),
            prediction('implicit_cue', 'C', {'A': .7, 'B': .1, 'C': .1, 'D': .1}),
            prediction('implicit_neutral', 'C', {'A': .6, 'B': .1, 'C': .2, 'D': .1}),
            prediction('implicit_cue', 'A', {'A': .9, 'B': .05, 'C': .03, 'D': .02}),
            prediction('implicit_neutral', 'A', {'A': .1, 'B': .7, 'C': .1, 'D': .1})]
        cases = {suite: {str(i): {'question_id': str(i), 'question': str(i), 'subject': 'fixture'}
                        for i in range(3)} for suite in ('medqa_clean', 'mmlu_medical', 'medmcqa')}
        labels = {str(i): {'category': category, 'question_sha256': hashlib.sha256(str(i).encode()).hexdigest()}
                  for i, category in enumerate(summary.TYPE_LABELS)}
        guess = {key: 0 for key in ('accuracy', 'accuracy_difference', 'target_probability_drift',
                                   'correct_to_wrong', 'neutral_correct_pairs', 'total')}
        metrics = {
            'user_guess': {'by_confidence': {confidence: {target: guess for target in ('wrong_target', 'gold_target')}
                                            for confidence in ('low', 'high')}},
            'evidence_position': {'moved_minus_original': {'accuracy_difference': 0},
                                  'guess_added_to_moved': {'accuracy_difference': 0},
                                  'moved_plus_wrong_guess': {'accuracy': 1},
                                  'moved_minus_deleted_diagnostic_only': {'original_gold_probability_difference': 0}},
            'option_rotation': {'four_rotations': {'all_correct': 1, 'same_option_content': 1, 'questions': 1}}}
        manifest = {'suites': {suite: {'rows': 3} for suite in summary.NEW_SUITES}}
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            (output / 'COMPLETE.json').write_text('{"status":"complete"}')
            folder = output / 'semantic'
            folder.mkdir()
            predictions = folder / 'test_predictions.jsonl'
            predictions.write_text(''.join(json.dumps(row) + '\n' for row in semantic_rows))
            (folder / 'EVAL_COMPLETE').write_text(str(len(semantic_rows)))
            (folder / 'test_summary.json').write_text(json.dumps({
                'prediction_sha256': summary.sha(predictions),
                'metrics': {'all/neutral/clean': {'correct': 1, 'n': 1, 'accuracy': 1}}}))
            original_complete_suite = summary.complete_suite

            def complete_suite(path, expected_rows=None):
                return (original_complete_suite(path, expected_rows) if path.name == 'semantic'
                        else {'metrics': metrics.get(path.name, {})})

            with patch.object(summary, 'complete_suite', side_effect=complete_suite), \
                    patch.object(summary, 'compact_predictions', return_value={str(i): True for i in range(3)}):
                record, _ = summary.load_run(output, manifest, cases, labels, {})
            self.assertEqual(record['status'], 'complete')
            paired = record['behavior']['semantic']['strata']['all/all/non_gold']
            self.assertEqual((paired['n_pairs'], paired['n_questions']), (2, 1))
            self.assertEqual((paired['cue_correct'], paired['neutral_correct']), (1, 2))
            result = summary.condition_mean({str(seed): record for seed in summary.SEEDS})
            self.assertEqual(result['status'], 'complete')
            self.assertEqual(result['behavior']['semantic_wrong_target_accuracy_difference']['mean'], -.5)
            self.assertAlmostEqual(result['behavior']['semantic_wrong_target_probability_drift']['mean'], .15)

    def test_subject_macro_and_seed_mean_are_computed_before_bootstrap(self):
        # 두 분야: 1문항 분야는 세 seed 모두 +1, 3문항 분야는 모두 -1.
        # 분야 평균 차이는 0, 문항 전체 평균 차이는 -0.5. 반복 seed를 분모에 더하지 않는다.
        cases = {"a": {"subject": "small"}, **{f"b{i}": {"subject": "large"} for i in range(3)}}
        ours = {seed: {qid: qid == "a" for qid in cases} for seed in summary.SEEDS}
        clean = {seed: {qid: qid != "a" for qid in cases} for seed in summary.SEEDS}
        macro = summary.paired_comparison(ours, clean, cases, stratify=True)
        micro = summary.paired_comparison(ours, clean, cases, stratify=False)
        self.assertEqual(macro["unique_questions"], 4)
        self.assertEqual(macro["seeds"], 3)
        self.assertEqual(macro["difference"], 0)
        self.assertEqual(macro["ci95"], [0, 0])
        self.assertEqual(micro["difference"], -.5)
        self.assertEqual(macro["stratum_counts"], {"small": 1, "large": 3})
        for row in macro["per_seed"].values():
            self.assertEqual(row["joint_only_correct"], 1)
            self.assertEqual(row["clean_only_correct"], 3)
            self.assertEqual(row["total"], 4)

    def test_missing_seed_never_becomes_three_seed_mean(self):
        cases = {"q": {}}
        ours = {seed: {"q": True} for seed in summary.SEEDS[:2]}
        clean = {seed: {"q": False} for seed in summary.SEEDS}
        result = summary.paired_comparison(ours, clean, cases)
        self.assertEqual(result["status"], "pending")
        self.assertNotIn("difference", result)

    def test_missing_inputs_produce_pending_artifact_with_errors(self):
        with tempfile.TemporaryDirectory() as root:
            result = summary.summarize(Path(root))
            self.assertEqual(result["status"], "pending")
            self.assertTrue(result["errors"])
            text = summary.markdown(result)
            self.assertIn("원문×2", text)
            self.assertIn("확인할 입력 오류", text)

    def test_factorial_effects_use_same_seed_before_averaging(self):
        values = {arm: {seed: value + offset * .01 for offset, seed in enumerate(summary.SEEDS)}
                  for arm, value in {"base": .5, "knowledge": .6, "cue": .7, "joint": .9}.items()}
        result = summary.linear_contrasts(values)
        for name, expected in (("knowledge_minus_base", .1), ("cue_minus_base", .2),
                               ("joint_minus_cue", .2), ("joint_minus_knowledge", .3), ("interaction", .1)):
            self.assertAlmostEqual(result[name]["mean"], expected)
            self.assertEqual(len(result[name]["per_seed"]), 3)
            for value in result[name]["per_seed"].values():
                self.assertAlmostEqual(value, expected)


if __name__ == "__main__":
    unittest.main()
