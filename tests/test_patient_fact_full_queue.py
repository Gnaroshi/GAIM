"""CPU-only regression for sequential predecessor jobs and subsequent GPU users."""
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch


spec = importlib.util.spec_from_file_location(
    "patient_fact_queue", Path(__file__).resolve().parents[1] / "scripts/run_patient_fact_full_queue.py")
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)


class QueuePredecessorTest(unittest.TestCase):
    def mapping(self):
        return {str(gpu): {"pid": 100 + gpu, "start_ticks": 200 + gpu}
                for gpu in (4, 5, 6, 7)}

    def test_mapping_rejects_missing_extra_and_invalid_identities(self):
        mapping = self.mapping()
        invalid = [[], {"4": mapping["4"]}, dict(mapping, **{"8": mapping["4"]})]
        for identity in ({"pid": 1}, {"pid": True, "start_ticks": 1},
                         {"pid": 0, "start_ticks": 1}, {"pid": 1, "start_ticks": -1},
                         {"pid": "1", "start_ticks": 1}, {"pid": 1, "start_ticks": 1.5},
                         {"pid": 1, "start_ticks": 1, "state": "S"}):
            invalid.append(dict(mapping, **{"4": identity}))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predecessors.json"
            path.write_text(json.dumps(mapping))
            self.assertEqual(queue.load_predecessors(path), mapping)
            for value in invalid:
                with self.subTest(value=value):
                    path.write_text(json.dumps(value))
                    with self.assertRaises(ValueError):
                        queue.load_predecessors(path)

    def test_each_worker_waits_for_its_gpu_predecessor_and_preserves_shards(self):
        mapping = self.mapping()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "patient_fact_full_20261130"
            output.mkdir()
            for worker_index, (gpu, model, shards) in enumerate(queue.ASSIGNMENTS):
                with self.subTest(gpu=gpu), \
                        patch.object(queue, "wait_for_predecessor") as wait, \
                        patch.object(queue, "wait_until_free") as free, \
                        patch.object(queue.subprocess, "Popen") as popen:
                    popen.return_value.pid = 999
                    popen.return_value.wait.return_value = 0
                    args = SimpleNamespace(run_root=root, worker=worker_index,
                                           wait_for_pid=None, wait_for_start_ticks=None,
                                           predecessors=mapping)
                    self.assertEqual(queue.worker(args), 0)
                    self.assertEqual([call.args[0] for call in wait.call_args_list],
                                     [dict(mapping[str(gpu)], gpus=[gpu])] * 2)
                    self.assertEqual([call.args[0] for call in free.call_args_list], [gpu] * 2)
                    commands = [call.args[0] for call in popen.call_args_list]
                    self.assertEqual([cmd[cmd.index("--gpu") + 1] for cmd in commands], [str(gpu)] * 2)
                    self.assertEqual([cmd[cmd.index("--shard-index") + 1] for cmd in commands],
                                     [str(shard) for shard in shards])
                    state = json.loads((output / f"queue_gpu{gpu}.json").read_text())
                    self.assertEqual(state["model"], model)
                    self.assertEqual(state["status"], "completed")

    def test_launch_forwards_mapping_and_records_host_and_original_assignments(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "patient_fact_full_20261130"
            (output / "inputs").mkdir(parents=True)
            (output / "inputs/protocol.json").write_text("{}")
            path = root / "predecessors.json"
            path.write_text(json.dumps(self.mapping()))
            argv = ["queue", "--run-root", str(root), "--predecessors-json", str(path)]
            with patch.object(queue.sys, "argv", argv), \
                    patch.object(queue.subprocess, "Popen") as popen, \
                    patch.object(queue.socket, "gethostname", return_value="fixture-server"), \
                    patch.object(queue.sys, "stdout", new_callable=io.StringIO):
                popen.return_value.pid = 999
                queue.main()
            commands = [call.args[0] for call in popen.call_args_list]
            self.assertEqual(len(commands), 5)
            for command in commands[:4]:
                self.assertEqual(command[-2:], ["--predecessors-json", str(path.resolve())])
            manifest = json.loads((output / "launch.json").read_text())
            self.assertEqual(manifest["hostname"], "fixture-server")
            self.assertEqual(manifest["predecessors"], self.mapping())
            self.assertEqual([(q["gpu"], q["model"], tuple(q["shards"])) for q in manifest["queues"]],
                             list(queue.ASSIGNMENTS))

    def test_shared_predecessor_still_reaches_every_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "patient_fact_full_20261130"
            (output / "inputs").mkdir(parents=True)
            (output / "inputs/protocol.json").write_text("{}")
            argv = ["queue", "--run-root", str(root), "--wait-for-pid", "123",
                    "--wait-for-start-ticks", "456"]
            with patch.object(queue.sys, "argv", argv), \
                    patch.object(queue.subprocess, "Popen") as popen, \
                    patch.object(queue.sys, "stdout", new_callable=io.StringIO):
                popen.return_value.pid = 999
                queue.main()
            for call in popen.call_args_list[:4]:
                self.assertEqual(call.args[0][-4:], ["--wait-for-pid", "123",
                                                     "--wait-for-start-ticks", "456"])
            manifest = json.loads((output / "launch.json").read_text())
            self.assertEqual(manifest["predecessor"],
                             {"pid": 123, "start_ticks": 456, "gpus": [4, 5, 6, 7]})

    def test_phase_gap_cannot_start_gpu_work_and_later_occupant_is_respected(self):
        predecessor = {"pid": 123, "start_ticks": 456, "gpus": [4, 5, 6, 7]}
        identities = [dict(pid=123, start_ticks=456, state="S"),
                      dict(pid=123, start_ticks=456, state="R"),
                      dict(pid=123, start_ticks=789, state="S")]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            state = {}
            with patch.object(queue, "process_identity", side_effect=identities), \
                    patch.object(queue.time, "sleep") as sleep, \
                    patch.object(queue.subprocess, "run") as gpu_query:
                queue.wait_for_predecessor(predecessor, state, path)
                gpu_query.assert_not_called()
                self.assertEqual(sleep.call_count, 2)
                self.assertEqual(json.loads(path.read_text())["status"], "waiting_for_predecessor")
                self.assertIn("predecessor_completed_at", state)
                gpu_query.side_effect = [subprocess.CompletedProcess([], 0, "999\n", ""),
                                         subprocess.CompletedProcess([], 0, "", "")]
                queue.wait_until_free(4, state, path)
                self.assertEqual(sleep.call_count, 3)
                self.assertEqual(gpu_query.call_count, 2)
                self.assertEqual(state["status"], "running")
                self.assertTrue(all(call.args[0][2] == "4" for call in gpu_query.call_args_list))


if __name__ == "__main__":
    unittest.main()
