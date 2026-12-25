import unittest

import torch

from vessels.models import build
from vessels.train import loss


class Models(unittest.TestCase):
    def test_small_batch(self):
        torch.set_num_threads(2)
        for name in ("mlp", "fcn", "unet"):
            torch.manual_seed(42)
            model = build(name, 4)
            x = torch.randn(2, 1, 32, 32) if name != "mlp" else torch.randn(16, 10)
            y = (x[:, :1] > 0).float()
            opt = torch.optim.Adam(model.parameters(), lr=0.01)
            history = []
            for _ in range(20):
                opt.zero_grad()
                p = model(x)
                self.assertEqual(p.shape, y.shape)
                v = loss(p, y, torch.ones_like(y), name != "mlp")
                v.backward()
                opt.step()
                history.append(v.item())
            self.assertLess(history[-1], history[0])
            copy = build(name, 4)
            copy.load_state_dict(model.state_dict())
            torch.testing.assert_close(copy(x), model(x))
        self.assertEqual(build("unet", 4).decode[0][0].in_channels, 64)
        self.assertEqual(build("fcn", 4).decode[0][0].in_channels, 32)
