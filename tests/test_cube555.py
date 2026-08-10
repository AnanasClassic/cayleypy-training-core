from __future__ import annotations

import json
import unittest
from pathlib import Path

import torch

from unified_training.models import build_model, count_parameters
from unified_training.problem import load_problem
from unified_training.sampler import RandomWalkMiddleSampler, make_generator


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "cube555_molab_generic_transformer.json"
EXPECTED_NAMES = [
    "f0", "-f0", "f1", "-f1", "f2", "-f2", "f3", "-f3", "f4", "-f4",
    "r0", "-r0", "r1", "-r1", "r2", "-r2", "r3", "-r3", "r4", "-r4",
    "d0", "-d0", "d1", "-d1", "d2", "-d2", "d3", "-d3", "d4", "-d4",
]


class Cube555Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        cls.problem = load_problem(cls.config["problem"], CONFIG_PATH, torch.device("cpu"))

    def test_kaggle_generator_manifest(self) -> None:
        self.assertEqual(self.problem.state_size, 150)
        self.assertEqual(self.problem.num_actions, 30)
        self.assertEqual(self.problem.num_classes, 150)
        self.assertEqual(self.problem.move_names, EXPECTED_NAMES)
        self.assertEqual(len(self.problem.metadata.get("generator_shards", [])), 6)

    def test_generators_are_permutations_closed_under_inverse(self) -> None:
        identity = torch.arange(150)
        for action in self.problem.actions:
            self.assertTrue(torch.equal(torch.sort(action).values, identity))
        for action_idx, inverse_idx in enumerate(self.problem.inverse_actions.tolist()):
            composed = self.problem.actions[action_idx].index_select(0, self.problem.actions[inverse_idx])
            self.assertTrue(torch.equal(composed, identity))

    def test_molab_recipe_uses_requested_depth_and_gpu_friendly_sampler(self) -> None:
        sampler = self.config["sampler"]
        training = self.config["training"]
        self.assertEqual(sampler["k_max"], 70)
        self.assertEqual(sampler["rng_device"], "training_device")
        self.assertEqual(sampler["selection"], "skip_index")
        self.assertEqual(training["amp"], "bf16")
        self.assertEqual(training["save_every"], 1)

    def test_generic_transformer_builds_for_150_facelets(self) -> None:
        model = build_model(self.config["model"], self.problem, CONFIG_PATH, torch.device("cpu"))
        self.assertEqual(model.num_pieces, 150)
        self.assertEqual(model.output_dim, 30)
        self.assertGreater(count_parameters(model), 0)

    def test_sampler_smoke(self) -> None:
        generator = make_generator(torch.device("cpu"), 123, "training_device")
        sampler = RandomWalkMiddleSampler(self.problem, self.config["sampler"], generator)
        batch = sampler.sample(8, debug=True)
        self.assertEqual(tuple(batch.states.shape), (8, 150))
        self.assertTrue(bool((batch.pivots >= 1).all()))
        self.assertTrue(bool((batch.pivots <= 69).all()))


if __name__ == "__main__":
    unittest.main()
