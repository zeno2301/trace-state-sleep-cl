"""LatentBuffer.remove: swap-with-last eviction keeps all arrays consistent."""
import unittest

import torch

from src.buffers import LatentBuffer


class LatentBufferRemoveTest(unittest.TestCase):
    def test_remove_keeps_survivors_and_bookkeeping(self):
        buf = LatentBuffer(capacity=8, dim=4, quantize="int8", seed=0)
        for i in range(6):
            z = torch.full((1, 4), float(i))
            buf.add(z, torch.tensor([i % 3]), task=i % 2)
        self.assertEqual(buf.n, 6)
        removed = buf.remove([1, 3, 4])
        self.assertEqual(removed, 3)
        self.assertEqual(buf.n, 3)
        # survivors: original positions {0, 2, 5} (latents encode them,
        # labels are i % 3, tasks are i % 2)
        y = buf.y[:3].tolist()
        task = buf.task[:3].tolist()
        self.assertEqual(sorted(y), [0, 2, 2])
        self.assertEqual(sorted(task), [0, 0, 1])
        # labels and tasks stay paired with their latents
        for i in range(3):
            val = int(round(float(buf.decode(torch.tensor([i]))[0][0])))
            self.assertIn(val, (0, 2, 5))
            self.assertEqual(y[i], val % 3)
            self.assertEqual(task[i], val % 2)

    def test_remove_with_logits(self):
        buf = LatentBuffer(capacity=4, dim=2, quantize="none", seed=0)
        for i in range(4):
            z = torch.eye(2)[[i % 2]]
            buf.add(z, torch.tensor([i]), task=i)
        buf.logits = torch.arange(4, dtype=torch.float16).view(4, 1) * 7
        buf.remove([0, 2])
        self.assertEqual(buf.n, 2)
        y = buf.y[:2].tolist()
        lg = buf.logits[:2].float().view(-1).tolist()
        self.assertEqual(sorted(y), [1, 3])
        self.assertEqual(sorted(lg), sorted([7.0, 21.0]))

    def test_remove_out_of_range_raises(self):
        buf = LatentBuffer(capacity=4, dim=2, quantize="int8", seed=0)
        buf.add(torch.ones(1, 2), torch.tensor([0]), task=0)
        with self.assertRaises(ValueError):
            buf.remove([5])
        self.assertEqual(buf.n, 1)

    def test_remove_all(self):
        buf = LatentBuffer(capacity=3, dim=2, quantize="int8", seed=0)
        for i in range(3):
            buf.add(torch.ones(1, 2) * i, torch.tensor([i]), task=0)
        self.assertEqual(buf.remove([0, 1, 2]), 3)
        self.assertEqual(buf.n, 0)


if __name__ == "__main__":
    unittest.main()
