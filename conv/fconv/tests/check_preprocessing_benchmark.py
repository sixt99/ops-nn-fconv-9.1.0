"""Check that the hardware runner rejects errors and compares the intended paths."""
import csv
import os
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest

BENCHMARK = Path(__file__).resolve().parents[1] / 'benchmark'
sys.path.insert(0, str(BENCHMARK))
spec = importlib.util.spec_from_file_location('preprocessing_benchmark', BENCHMARK / 'benchmark_preprocessing.py')
bench = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = bench
spec.loader.exec_module(bench)


def result(stdout, code=0):
    return types.SimpleNamespace(stdout=stdout, returncode=code)


class BenchmarkTests(unittest.TestCase):
    config = 'Fconv preprocessing config: mode=0 input_tile=1536 weight_tile=768\n'

    def test_stage_timing(self):
        us, tiles = bench.parse_sample(result(self.config + 'Fconv preprocessing time: 0.123 ms\n'), 'weights')
        self.assertAlmostEqual(us, 123)
        self.assertEqual(tiles, (0, 1536, 768))

    def test_only_expected_full_correctness_exit_is_accepted(self):
        text = self.config + 'Fconv time: 0.5 ms\nCorrectness check FAILED (42 mismatches\n'
        self.assertEqual(bench.parse_sample(result(text, 32), 'full')[0], 500)
        for stage, code in [('weights', 32), ('full', 1), ('full', -11)]:
            with self.assertRaises(RuntimeError):
                bench.parse_sample(result(text, code), stage)

    def test_invalid_and_old_binaries_rejected(self):
        for text in ['Fconv time: 1 ms\n', self.config, self.config + 'Fconv time: 0 ms\n',
                     self.config + 'Fconv time: 1 ms\nFconv time: 2 ms\n']:
            with self.assertRaises(RuntimeError):
                bench.parse_sample(result(text), 'full')

    def test_variant_selection(self):
        self.assertEqual([v.algorithm for v in bench.variants('fp32', 'weights', False)],
                         ['baseline', 'gather', 'gather-table'])
        self.assertEqual([v.algorithm for v in bench.variants('bf16', 'input', False)], ['baseline'])
        self.assertEqual([v.algorithm for v in bench.variants('bf16', 'weights', False)],
                         ['baseline', 'gather', 'gather-table'])
        self.assertGreater(len(bench.variants('bf16', 'both', True)), 3)

    def test_end_to_end_collection_with_fake_device_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / 'fake_example'
            exe.write_text('''#!/usr/bin/env python3
import os, sys
mode={'baseline':0,'gather':1,'gather-table':2}[os.environ['FCONV_WEIGHT_TRANSPOSE']]
assert 'FCONV_BENCH_PREPROCESS' not in os.environ
print(f'Fconv preprocessing config: mode={mode} input_tile=1536 weight_tile=512')
if any(a.startswith('--preprocess-only=') for a in sys.argv):
    print(f'Fconv preprocessing time: {1/(mode+1)} ms')
else:
    print(f'Fconv time: {1/(mode+1)} ms')
    print('Correctness check FAILED (123 mismatches')
    sys.exit(32)
''')
            exe.chmod(0o755)
            output = root / 'comparison.csv'
            run = subprocess.run([sys.executable, str(BENCHMARK / 'benchmark_preprocessing.py'),
                                  '--exe', str(exe), '--samples', '1', '--output', str(output)],
                                 capture_output=True, text=True, timeout=30)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            with output.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 40)
            for row in rows:
                expected = {'baseline':1, 'gather':2, 'gather-table':3}[row['variant'].split('-p')[0]]
                self.assertAlmostEqual(float(row['speedup']), expected)
            with output.with_suffix('.samples.csv').open() as stream:
                raw = list(csv.DictReader(stream))
            self.assertEqual(len(raw), 40)
            self.assertTrue(all(Path(row['log']).is_file() for row in raw))
            # A run must never overwrite previous experiment artifacts.
            again = subprocess.run([sys.executable, str(BENCHMARK / 'benchmark_preprocessing.py'),
                                    '--exe', str(exe), '--samples', '1', '--output', str(output)],
                                   capture_output=True, text=True, timeout=30)
            self.assertNotEqual(again.returncode, 0)


    def test_shell_comparison_preserves_shapes_and_handles_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / 'fake example'
            exe.write_text('''#!/usr/bin/env python3
import os, sys
assert sys.argv[1:5] == ['1,1024,20,42,130', '2048,1024,3,3,3', '1,2048,18,40,128', 'fp32']
assert sys.argv[5] in ['--no-bias','--bias']
assert 'FCONV_BENCH_PREPROCESS' not in os.environ
assert os.environ['FCONV_PREPROCESS_REPORT']=='1'
mode=os.environ['FCONV_WEIGHT_TRANSPOSE']
print('EXEC '+mode+' '+sys.argv[5])
if os.environ.get('FAIL_GATHER') and mode=='gather': sys.exit(106)
sys.exit(32)
''')
            exe.chmod(0o755)
            command = ['bash', str(BENCHMARK / 'compare_transpose.sh'), 'fp32',
                       '1,1024,20,42,130', '2048,1024,3,3,3', '1,2048,18,40,128']
            env = dict(os.environ, FCONV_EXE=str(exe), FCONV_BENCH_PREPROCESS='weights')
            run = subprocess.run(command, env=env, text=True, capture_output=True, timeout=30)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertEqual([line for line in run.stdout.splitlines() if line.startswith('EXEC ')],
                             [f'EXEC {mode} {bias}' for mode in ['baseline','gather','gather-table']
                              for bias in ['--no-bias','--bias']])
            run = subprocess.run(command, env=dict(env, FAIL_GATHER='1'), text=True,
                                 capture_output=True, timeout=30)
            self.assertEqual(run.returncode, 106)
            self.assertNotIn('gather-table', run.stdout)
            self.assertIn('Execution failed', run.stderr)


if __name__ == '__main__':
    unittest.main()
