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
            ((1, 3, 1, 6, 6), (7, 3, 1, 1, 1), 'direct_kw_not_3'),
            ((1, 32, 2, 4, 16), (16, 32, 1, 1, 1), 'direct_kw_not_3'),
            ((1, 256, 4, 48, 64), (128, 256, 1, 1, 1), 'direct_kw_not_3'),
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


    def test_pointwise_bridge_falls_back_before_loading_extension(self):
        # Execute the real bridge functions with minimal tensor/native stubs.
        # This verifies dispatch and argument preservation without TorchNPU.
        import ast
        import __future__
        from collections import Counter
        import threading
        from types import SimpleNamespace
        from unittest.mock import Mock

        bridge_path = path.with_name("__init__.py")
        tree = ast.parse(bridge_path.read_text())
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name in {"_triple", "unsupported_reason", "fconv3d"}]
        native = Mock(return_value=object())
        extension = Mock(side_effect=AssertionError("pointwise must not load Fconv"))
        namespace = {
            "torch": SimpleNamespace(float32="fp32", float16="fp16", bfloat16="bf16"),
            "F": SimpleNamespace(conv3d=native),
            "shape_unsupported_reason": check,
            "_stats_lock": threading.Lock(),
            "_fallback_reasons": Counter(),
            "_load_extension": extension,
        }
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(bridge_path),
                     "exec", flags=__future__.annotations.compiler_flag), namespace)
        device = SimpleNamespace(type="npu")
        for dtype in ("fp32", "fp16", "bf16"):
            for bias in (None, object()):
                x = SimpleNamespace(device=device, dtype=dtype, ndim=5, shape=(1,32,2,4,16))
                w = SimpleNamespace(device=device, dtype=dtype, ndim=5, shape=(16,32,1,1,1))
                result = namespace["fconv3d"](x, w, bias)
                self.assertIs(result, native.return_value)
                native.assert_called_with(x, w, bias, 1, 0, 1, 1)
        extension.assert_not_called()
        self.assertEqual(namespace["_fallback_reasons"], {"direct_kw_not_3": 6})
        with self.assertRaisesRegex(RuntimeError, "direct_kw_not_3"):
            namespace["fconv3d"](x, w, strict=True)


if __name__ == '__main__':
    unittest.main()
