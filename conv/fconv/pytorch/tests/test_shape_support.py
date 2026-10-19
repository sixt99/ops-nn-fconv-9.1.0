"""Shape eligibility can be tested without TorchNPU or an NPU device."""
import importlib.util
from pathlib import Path
import unittest

path = Path(__file__).resolve().parents[1] / 'fconv_npu/shape_support.py'
spec = importlib.util.spec_from_file_location('shape_support', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
check = module.shape_unsupported_reason


class ShapeSupportTests(unittest.TestCase):
    def test_dispatch_boundaries(self):
        cases = [
            ((1, 1024, 20, 42, 130), (2048, 1024, 3, 3, 3), None),
            ((1, 3, 1, 6, 6), (7, 3, 1, 1, 1), None),
            ((2, 32, 3, 18, 18), (16, 32, 3, 3, 3), 'batch_not_1'),
            ((1, 32, 3, 18), (16, 32, 3, 3, 3), 'rank_not_5'),
            ((1, 32, 3, 18, 18), (16, 64, 3, 3, 3), 'channel_mismatch'),
            ((1, 32, 3, 18, 18), (16, 32, 5, 3, 3), 'kernel_larger_than_input'),
            ((1, 32, 3, 18, 18), (16, 32, 3, 3, 2), 'direct_kw_not_3'),
            ((1, 31, 3, 18, 18), (16, 31, 3, 3, 3), 'direct_cin_unaligned'),
            ((1, 32, 3, 18, 18), (15, 32, 3, 3, 3), 'direct_cout_unaligned'),
            ((1, 32, 3, 18, 17), (16, 32, 3, 3, 3), 'direct_wout_unaligned'),
            ((1, 32, 3, 18, 19), (16, 32, 3, 3, 3), 'direct_wout_unaligned'),
            ((1, 32, 3, 18, 65538), (16, 32, 3, 3, 3), 'direct_win_too_large'),
        ]
        for inputs, weights, reason in cases:
            with self.subTest(inputs=inputs, weights=weights):
                self.assertEqual(check(inputs, weights), reason)


if __name__ == '__main__':
    unittest.main()
