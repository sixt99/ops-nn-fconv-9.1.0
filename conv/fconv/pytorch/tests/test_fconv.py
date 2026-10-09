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

    def test_pointwise_npu(self) -> None:
        input = torch.randn(1, 32, 2, 4, 16, dtype=torch.float32, device="npu")
        weight = torch.randn(16, 32, 1, 1, 1, dtype=torch.float32, device="npu")
        expected = torch.nn.functional.conv3d(input, weight)
        actual = fconv3d(input, weight, strict=True)
        torch.testing.assert_close(
            actual.cpu(), expected.cpu(), rtol=5e-3, atol=5e-3
        )
        self.assertEqual(get_stats().fconv_calls, 1)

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
