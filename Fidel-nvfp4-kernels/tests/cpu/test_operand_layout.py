"""CPU check of the CUDA packer's inverse interleave; GPU checks test bytes."""
import unittest
import torch
from fidel_nvfp4.runtime import _blocked_scales


class LayoutTests(unittest.TestCase):
    def test_inverse_layout_all_coordinates(self):
        for rows, cols in ((128, 16), (256, 48), (384, 64)):
            source = torch.arange(rows * cols).reshape(rows, cols)
            expected = _blocked_scales(source)
            i = torch.arange(rows * cols)
            tile, inner = i // 512, i % 512
            row = tile // (cols // 4) * 128 + (inner % 16) // 4 * 32 + inner // 16
            col = tile % (cols // 4) * 4 + inner % 4
            self.assertTrue(torch.equal(expected, source[row, col]))


if __name__ == '__main__': unittest.main()
