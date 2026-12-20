"""Native numerical tests on the supported host. No model weights required."""

import unittest
from pathlib import Path

import torch
from torch import nn

from backend import Kernels, Packed


def supported():
    p = Path("/proc/cpuinfo")
    if not p.is_file() or not Path(__file__).with_name("packed.so").is_file():
        return False
    info = p.read_text().lower()
    return (
        "avx512_bf16" in info
        and "epyc 9v74" in info
        and torch.__version__ == "2.9.1+cpu"
    )


@unittest.skipUnless(supported(), "requires the pinned CPU, torch and local build")
class NativeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.lib = Kernels()

    @torch.inference_mode()
    def test_shape_and_pointer_guards(self):
        self.assertLess(self.lib.pack(None, None, 2048, 2048), 0)
        self.assertLess(self.lib.linear(None, None, None, 4, 2048, 2048), 0)
        with self.assertRaises(ValueError):
            Packed(nn.Linear(17, 2, dtype=torch.bfloat16, bias=False), self.lib)
        with self.assertRaises(ValueError):
            Packed(nn.Linear(2048, 1024, dtype=torch.bfloat16), self.lib)
        w = Packed(nn.Linear(2048, 1024, dtype=torch.bfloat16, bias=False), self.lib)
        with self.assertRaises(ValueError):
            w(torch.randn(1, 2048))
        with self.assertRaises(ValueError):
            w(torch.randn(1, 1, dtype=torch.bfloat16))
        with self.assertRaises(RuntimeError):
            w(torch.empty(0, 2048, dtype=torch.bfloat16))

    @torch.inference_mode()
    def test_random_inputs_all_widths(self):
        torch.manual_seed(5094)
        for v, d in [(1024, 2048), (2048, 2048), (6144, 2048), (2048, 6144)]:
            layer = nn.Linear(d, v, bias=False, dtype=torch.bfloat16).eval()
            layer.weight.copy_(torch.randn(v, d) * 0.02)
            packed = Packed(layer, self.lib)
            for scale in (0.003, 1.0, 70.0):
                x = (torch.randn(9, d * 2) * scale).bfloat16()[:, ::2]
                ref = torch.cat([layer(s.contiguous()) for s in x[:8].split(1)])
                for width in range(1, 9):
                    got = packed(x[:width])
                    self.assertTrue(
                        torch.equal(
                            got.view(torch.uint16), ref[:width].view(torch.uint16)
                        ),
                        (v, d, width, scale),
                    )
                self.assertTrue(torch.equal(packed(x), layer(x)))


if __name__ == "__main__":
    unittest.main()
