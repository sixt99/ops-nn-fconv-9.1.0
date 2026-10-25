import unittest

import torch
import torch_npu

from fconv_npu import fconv3d, get_stats, reset_stats


class FconvTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_stats()

    def test_cpu_fallback(self) -> None:
        input = torch.randn(1, 4, 5, 6, 7)
        weight = torch.randn(8, 4, 3, 3, 3)
        bias = torch.randn(8)
        expected = torch.nn.functional.conv3d(input, weight, bias, padding=1)
        torch.testing.assert_close(fconv3d(input, weight, bias, padding=1), expected)
        self.assertEqual(get_stats().fallback_reasons, {"not_npu": 1})

    def test_pointwise_uses_native_fallback(self) -> None:
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for with_bias in (False, True):
                with self.subTest(dtype=dtype, bias=with_bias):
                    reset_stats()
                    x = torch.randn(1, 32, 2, 4, 16, dtype=dtype, device="npu")
                    w = torch.randn(16, 32, 1, 1, 1, dtype=dtype, device="npu")
                    bias = torch.randn(16, dtype=dtype, device="npu") if with_bias else None
                    expected = torch.nn.functional.conv3d(x, w, bias)
                    actual = fconv3d(x, w, bias)
                    torch.testing.assert_close(actual.cpu(), expected.cpu())
                    self.assertEqual(get_stats().fconv_calls, 0)
                    self.assertEqual(get_stats().fallback_reasons, {"direct_kw_not_3": 1})

    def test_direct_npu(self) -> None:
        input = torch.randn(1, 32, 3, 18, 18, dtype=torch.float32, device="npu")
        weight = torch.randn(16, 32, 3, 3, 3, dtype=torch.float32, device="npu")
        expected = torch.nn.functional.conv3d(input, weight)
        actual = fconv3d(input, weight, strict=True)
        torch.testing.assert_close(
            actual.cpu(), expected.cpu(), rtol=5e-3, atol=5e-3
        )
        self.assertEqual(get_stats().fconv_calls, 1)

    def test_direct_npu_private_formats_are_normalized(self) -> None:
        input = torch.randn(1, 32, 3, 18, 18, dtype=torch.bfloat16, device="npu")
        weight = torch.randn(16, 32, 3, 3, 3, dtype=torch.bfloat16, device="npu")
        input = torch_npu.npu_format_cast(input, 32)  # ACL_FORMAT_NDC1HWC0
        weight = torch_npu.npu_format_cast(weight, 33)  # ACL_FORMAT_FRACTAL_Z_3D
        expected = torch.nn.functional.conv3d(input, weight)
        actual = fconv3d(input, weight, strict=True)
        torch.npu.synchronize()
        torch.testing.assert_close(
            actual.float().cpu(), expected.float().cpu(), rtol=2e-2, atol=2e-2
        )
        self.assertEqual(torch_npu.get_npu_format(actual), 2)
        self.assertEqual(get_stats().fconv_calls, 1)

    def test_direct_npu_with_bias(self) -> None:
        input = torch.randn(1, 32, 3, 18, 18, dtype=torch.float32, device="npu")
        weight = torch.randn(16, 32, 3, 3, 3, dtype=torch.float32, device="npu")
        bias = torch.randn(16, dtype=torch.float32, device="npu")
        expected = torch.nn.functional.conv3d(input, weight, bias)
        actual = fconv3d(input, weight, bias, strict=True)
        torch.testing.assert_close(
            actual.cpu(), expected.cpu(), rtol=5e-3, atol=5e-3
        )
        self.assertEqual(get_stats().fconv_calls, 1)

    def test_fused_bias_broadcast_and_reduction(self) -> None:
        # Split direct reductions and distinct per-channel bias catch axis bugs.
        cases = [
            ((1, 32, 5, 7, 18), (16, 32, 3, 3, 3)),
            ((1, 288, 3, 3, 18), (144, 288, 3, 3, 3)),
        ]
        for dtype, bias_dtype in (
            (torch.float32, torch.float32),
            (torch.float16, torch.float32),
            (torch.float16, torch.float16),
            (torch.bfloat16, torch.float32),
            (torch.bfloat16, torch.bfloat16),
        ):
            for input_shape, weight_shape in cases:
                for zero_input in (True, False):
                    with self.subTest(dtype=dtype, bias_dtype=bias_dtype, shape=input_shape, zero=zero_input):
                        reset_stats()
                        x = (torch.randn(input_shape) * 0.1).to(dtype)
                        w = (torch.randn(weight_shape) * 0.1).to(dtype)
                        if zero_input:
                            x.zero_()
                        bias = torch.linspace(-1, 1, weight_shape[0]).to(bias_dtype)
                        expected = torch.nn.functional.conv3d(x.float(), w.float(), bias.float())
                        actual = fconv3d(x.npu(), w.npu(), bias.npu(), strict=True).float().cpu()
                        torch.testing.assert_close(actual, expected,
                                                   rtol=3e-2 if dtype == torch.bfloat16 else 5e-3,
                                                   atol=3e-2 if dtype == torch.bfloat16 else 5e-3)
                        if zero_input:
                            expected_bias = bias.to(dtype).float().view(1, -1, 1, 1, 1)
                            torch.testing.assert_close(actual, expected_bias.expand_as(actual), rtol=0, atol=0)
                        self.assertEqual(get_stats().fconv_calls, 1)

    def test_padding_uses_native_fallback(self) -> None:
        input = torch.randn(1, 32, 3, 16, 16, dtype=torch.float32, device="npu")
        weight = torch.randn(16, 32, 3, 3, 3, dtype=torch.float32, device="npu")
        expected = torch.nn.functional.conv3d(input, weight, padding=1)
        actual = fconv3d(input, weight, padding=1)
        torch.testing.assert_close(actual.cpu(), expected.cpu())
        self.assertEqual(get_stats().fconv_calls, 0)
        self.assertEqual(
            get_stats().fallback_reasons,
            {"padding_not_zero": 1},
        )


if __name__ == "__main__":
    unittest.main()
