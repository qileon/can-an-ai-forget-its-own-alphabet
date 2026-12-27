import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from alphabet import chain
from alphabet.data import labels, load
from alphabet.judge import train_readers
from alphabet.metrics import Evaluator, compute, moments, time_of_loss
from alphabet.models import FlowModel, VAEModel


class Experiments(unittest.TestCase):
    def setUp(self):
        old = torch.are_deterministic_algorithms_enabled()
        self.addCleanup(torch.use_deterministic_algorithms, old)
        torch.use_deterministic_algorithms(True)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        y = labels(12, "cpu").byte()
        x = torch.arange(len(y)).view(-1, 1, 1).expand(-1, 28, 28) % 12 + 1
        x[:, 0, 0] = y
        self.train = x.byte(), y
        self.cfg = chain.Config(260, 1, 8, 2, 2, 1)

    def test_metrics(self):
        y = labels(2, "cpu")
        pred = y.clone()
        pred[0] = 1
        probs = torch.nn.functional.one_hot(pred, 26).float() * .75 + .25 / 26
        features = torch.tensor([[1., 2.], [5., 6.]]).repeat(26, 1)
        real = torch.tensor([[0., 1.], [2., 3.]]).repeat(26, 1)
        row = compute(y, probs, y, features, moments(real, y))
        self.assertEqual(row["read"], [.5] + [1.] * 25)
        self.assertEqual(row["read2"], [1.] * 26)
        self.assertAlmostEqual(row["conf"][0], .375 + .25 / 26)
        self.assertEqual(row["spread"], [2.] * 26)
        self.assertEqual(row["drift"], [10.] * 26)
        self.assertEqual(row["confusion"][0], [1, 1] + [0] * 24)
        self.assertEqual(time_of_loss([row, {"read": [.49] + [1.] * 25}]),
                         [1] + ["never"] * 25)

    def test_archive_and_pairing(self):
        fits, draws = [], []

        class Spy:
            def __init__(self, *args):
                pass

            def fit(self, x, y, steps, seed):
                fits.append((seed, x.reshape(26, 10, 28, 28).clone()))

            def sample(self, y, seed):
                draws.append(seed)
                return torch.full((len(y), 28, 28), 255, dtype=torch.uint8)

        def evaluate(x, y):
            return {"read": [1.] * 26}

        with patch.dict(chain.MODELS, flow=Spy), redirect_stdout(io.StringIO()):
            for r in (.25, .4, 0):
                chain.run_chain("flow", r, 7, 3, self.train, evaluate, self.cfg, self.root)
        self.assertEqual(len(fits), 10)
        self.assertTrue(torch.equal(fits[0][1][:, :, 0, 0].flatten(), labels(10, "cpu")))
        for start, k in [(1, 2), (4, 4), (7, 0)]:
            for j in range(3):
                seed, x = fits[start + j]
                self.assertEqual(seed, fits[1 + j][0])
                self.assertTrue(torch.equal(x[:, :k], fits[0][1][:, :k]))
                self.assertTrue((x[:, k:] == 255).all())
                offset = 3 * (start + j)
                self.assertEqual(draws[offset:offset+3], draws[3+3*j:6+3*j])
        self.assertEqual(len(set(draws[2::3])), 1)
        self.assertEqual(len(set(draws[:6])), 5)

    def test_resume_between_checkpoint_and_export(self):
        x, y = self.train
        readers = train_readers(x, y, 1, 8)
        evaluate = Evaluator(readers, x, y)
        full, broken = self.root / "full", self.root / "broken"

        def run(root):
            with redirect_stdout(io.StringIO()):
                return chain.run_chain("vae", .2, 0, 3, self.train, evaluate, self.cfg, root)

        publish = chain.publish

        def interrupt(root, name, info, rows, samples):
            if len(rows) == 3:
                raise KeyboardInterrupt
            publish(root, name, info, rows, samples)

        expected = run(full)
        with patch.object(chain, "publish", interrupt), self.assertRaises(KeyboardInterrupt):
            run(broken)
        with np.load(broken / "cache/vae_r20_s0.npz") as z:
            self.assertEqual(int(z["generation"]), 2)
        path = "vae_r20_s0.json"
        self.assertEqual(len(json.loads((broken / path).read_text())["generations"]), 2)
        self.assertEqual(run(broken), expected)
        for file in full.rglob("*"):
            if file.is_file():
                self.assertEqual(file.read_bytes(), (broken / file.relative_to(full)).read_bytes())

    def test_load_and_models(self):
        x, y = self.train
        path = self.root / "synthetic.npz"
        np.savez(path, x_train=x.numpy(), y_train=y.numpy(), x_test=x.numpy(), y_test=y.numpy())
        with patch.dict(os.environ, LETTERS_NPZ=str(path)):
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(load("cpu"), (x, y, x, y))))
        for cls in (FlowModel, VAEModel):
            model = cls(4, 2)
            model.fit(x, y, 1, 42)
            sample = model.sample(y[:7], 10)
            self.assertEqual(sample.shape, (7, 28, 28))
            self.assertEqual(sample.dtype, torch.uint8)
            self.assertTrue(torch.equal(sample, model.sample(y[:7], 10)))

