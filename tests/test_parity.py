from __future__ import annotations

import hashlib
import unittest
from pathlib import Path

import torch

from unified_training.augmentation import Augmentation
from unified_training.config import load_config
from unified_training.models import PairQMLP, build_model
from unified_training.problem import load_problem
from unified_training.sampler import RandomWalkMiddleSampler, make_generator


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def digest(*tensors: torch.Tensor) -> str:
    result = hashlib.sha256()
    for tensor in tensors:
        raw = tensor.detach().cpu().contiguous().view(torch.uint8).flatten().tolist()
        result.update(bytes(raw))
    return result.hexdigest()


class LegacyParityTest(unittest.TestCase):
    def sample(self, name: str):
        config, path = load_config(CONFIGS / f"{name}.json")
        device = torch.device("cpu")
        problem = load_problem(config["problem"], path, device)
        generator = make_generator(device, 42, config["sampler"].get("rng_device", "training_device"))
        batch = RandomWalkMiddleSampler(problem, config["sampler"], generator).sample(32, debug=True)
        return config, path, problem, batch

    def test_megaminx_sampler_matches_legacy_sequence(self):
        _, _, _, batch = self.sample("megaminx_p900_t000_piece_transformer")
        self.assertEqual(
            digest(batch.states, batch.pivots, batch.previous_actions, batch.next_actions),
            "5aa992a14cd295dea366556f258cd4ebd3c89557d12e3dc71bde1b48f6ca4705",
        )

    def test_ihes_sampler_matches_legacy_sequence(self):
        _, _, _, batch = self.sample("ihes_p901_t000_piece_transformer")
        self.assertEqual(
            digest(batch.states, batch.pivots, batch.previous_actions, batch.next_actions),
            "0556eb699c766cd0c99e6caa3965c0943296903ffcb5b1c3e3a8e68ab844156e",
        )

    def test_pair56_sampler_matches_legacy_sequence(self):
        _, _, _, batch = self.sample("phase_pair56_qmlp")
        self.assertEqual(
            digest(batch.states, batch.pivots, batch.previous_actions, batch.next_actions),
            "018742a3e43fed3bf49ab6fedea6ca0d7fda1430f067890a6e4f77938aa27111",
        )

    def test_megaminx_symmetry_coverage_matches_legacy_sequence(self):
        config, path, problem, batch = self.sample("megaminx_p900_t000_piece_transformer")
        prepared = Augmentation(config["augmentation"], problem, config["sampler"], path).prepare(batch)
        self.assertEqual(
            digest(prepared.states, prepared.targets, prepared.mask, prepared.identity_rows),
            "227339c68f3b9057f5ee09ed89b7113f549db729f9ce117629befc00bdacfce5",
        )
        self.assertTrue(torch.equal(prepared.states[prepared.identity_rows], batch.states))

    def test_pair_qmlp_has_publication_architecture(self):
        model34 = PairQMLP(120, 43, 28, 64, 256, 2, 0.0)
        model56 = PairQMLP(120, 67, 20, 64, 256, 2, 0.0)
        self.assertEqual(sum(parameter.numel() for parameter in model34.parameters()), 619_996)
        self.assertEqual(sum(parameter.numel() for parameter in model56.parameters()), 802_260)

    def test_native_piece_transformers_have_released_architectures(self):
        expected = {
            "megaminx_p900_t000_piece_transformer": 3_468_824,
            "ihes_p901_t000_piece_transformer": 3_508_498,
        }
        for name, parameters in expected.items():
            config, path = load_config(CONFIGS / f"{name}.json")
            problem = load_problem(config["problem"], path, torch.device("cpu"))
            model = build_model(config["model"], problem, path, torch.device("cpu"))
            self.assertEqual(sum(value.numel() for value in model.parameters()), parameters)


if __name__ == "__main__":
    unittest.main()
