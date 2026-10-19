"""Host checks for the sourceable runtime setup; no CANN or NPU required."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ENV_SCRIPT = Path(__file__).resolve().parents[1] / 'pytorch/setup.sh'


class RuntimeEnvironmentTests(unittest.TestCase):
    def run_environment(self, preload, cann_exists=True, device=None):
        with tempfile.TemporaryDirectory() as tmp:
            cann = Path(tmp)
            if cann_exists:
                (cann / 'set_env.sh').write_text('export LD_LIBRARY_PATH=/fake/cann/lib\n')
            env = dict(os.environ, CANN_ROOT=tmp, FCONV_ENABLE='0',
                       FCONV_LOG_SHAPES='1', FCONV_REPORT_AT_EXIT='0',
                       TASK_QUEUE_ENABLE='1')
            env.pop('LD_PRELOAD', None)
            env.pop('ASCEND_RT_VISIBLE_DEVICES', None)
            if device is not None:
                env['ASCEND_RT_VISIBLE_DEVICES'] = device
            result = subprocess.run([
                'bash', '-c',
                'export LD_PRELOAD="$1"; source "$2" || exit $?; '
                'printf "%s\\n" "${LD_PRELOAD-}" "$ASCEND_CUSTOM_OPP_PATH" '
                '"$LD_LIBRARY_PATH" "$TASK_QUEUE_ENABLE" "$FCONV_ENABLE" '
                '"$FCONV_LOG_SHAPES" "$FCONV_REPORT_AT_EXIT" "$ASCEND_RT_VISIBLE_DEVICES"',
                'check-runtime-env', preload, str(ENV_SCRIPT),
            ], env=env, text=True, capture_output=True, timeout=10)
            return result, tmp

    def test_preloads_are_cleared(self):
        result, cann = self.run_environment(
            '/old/vendors/custom_nn/op_api/lib/libcust_opapi.so:/allocator/libjemalloc.so.2:'
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual(lines[0], '')
        self.assertEqual(lines[1], cann + '/opp/vendors/custom_nn')
        self.assertEqual(lines[2], cann + '/opp/vendors/custom_nn/op_api/lib:/fake/cann/lib')
        self.assertEqual(lines[3:], ['1', '0', '1', '0', '0'])

    def test_explicit_device_is_preserved(self):
        result, _ = self.run_environment('', device='3')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines()[-1], '3')

    def test_space_separated_preloads_are_cleared(self):
        result, _ = self.run_environment('libcust_opapi.so /allocator/libjemalloc.so.2')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines()[0], '')

    def test_no_preload_required(self):
        result, _ = self.run_environment('')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines()[0], '')

    def test_missing_cann_fails(self):
        result, _ = self.run_environment('', cann_exists=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('set_env.sh', result.stderr)


if __name__ == '__main__':
    unittest.main()
