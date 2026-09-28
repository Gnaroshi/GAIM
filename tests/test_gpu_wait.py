"""실제 GPU나 대기 없이 다른 작업 보호와 조회 실패 시 재시도를 확인한다."""

import subprocess
import unittest
from unittest.mock import patch

from gaim.full_pipeline import wait_for_gpu


class GPUWaitTest(unittest.TestCase):
    def test_low_memory_compute_job_still_blocks_start_until_its_process_exits(self):
        # 메모리가 충분해도 PID 321이 있는 첫 조회에서는 시작하지 않아야 한다.
        with patch('gaim.full_pipeline.subprocess.check_output',
                   side_effect=['24000\n', '321\n', '24000\n', '']) as query, \
                patch('gaim.full_pipeline.time.sleep') as sleep, \
                patch('gaim.full_pipeline.os.getpid', return_value=999):
            wait_for_gpu(4)
        sleep.assert_called_once_with(60)
        self.assertEqual(query.call_count, 4)
        for call in query.call_args_list:
            self.assertEqual(call.args[0][:3], ['nvidia-smi', '-i', '4'])
            self.assertEqual(call.kwargs['timeout'], 15)
        self.assertEqual(query.call_args_list[1].args[0][3], '--query-compute-apps=pid')


    def test_empty_process_list_still_requires_enough_free_memory(self):
        with patch('gaim.full_pipeline.subprocess.check_output',
                   side_effect=['21000\n', '', '23000\n', '']), \
                patch('gaim.full_pipeline.time.sleep') as sleep:
            wait_for_gpu(5)
        sleep.assert_called_once_with(60)


    def test_query_failure_waits_and_retries_without_treating_gpu_as_empty(self):
        failures = [subprocess.CalledProcessError(1, 'nvidia-smi'),
                    subprocess.TimeoutExpired('nvidia-smi', 15),
                    OSError('nvidia-smi temporarily unavailable')]
        for failure in failures:
            with self.subTest(failure=type(failure).__name__), \
                    patch('gaim.full_pipeline.subprocess.check_output',
                          side_effect=[failure, '24000\n', '']), \
                    patch('gaim.full_pipeline.time.sleep') as sleep:
                wait_for_gpu(6)
                sleep.assert_called_once_with(60)


    def test_unparseable_process_output_waits_but_own_scoring_context_does_not_deadlock(self):
        with patch('gaim.full_pipeline.subprocess.check_output',
                   side_effect=['24000\n', 'N/A\n', '24000\n', '999\n']), \
                patch('gaim.full_pipeline.time.sleep') as sleep, \
                patch('gaim.full_pipeline.os.getpid', return_value=999):
            wait_for_gpu(7)
        sleep.assert_called_once_with(60)
