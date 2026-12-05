"""GA operators and controlled evaluation for the course's evolutionary agent."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from agents.cem_agent import run_episode as current_episode
from agents.evolutionary_agent import crossover_and_mutate, next_generation, optimize, run_episode


class TestEvolutionaryAgent(unittest.TestCase):
    def test_controller_matches_current_agent_before_optimizer_changes(self):
        current = current_episode("optimized", 23, seconds=4, measure_latency=False)
        evolutionary = run_episode("optimized", 23, seconds=4, measure_latency=False)
        self.assertEqual(current["trace_sha256"], evolutionary["trace_sha256"])
        self.assertEqual(current["score"], evolutionary["score"])

    def test_crossover_and_mutation_are_seeded_and_stay_inside_bounds(self):
        first, second = np.zeros(9), np.ones(9)
        left = crossover_and_mutate(first, second, np.random.default_rng(12), mutation_probability=1.0)
        right = crossover_and_mutate(first, second, np.random.default_rng(12), mutation_probability=1.0)
        np.testing.assert_array_equal(left, right)
        self.assertTrue(np.all((left >= 0) & (left <= 1)))
        self.assertTrue(np.any((left > 0) & (left < 1)))

    def test_elitism_preserves_best_individuals_before_breeding(self):
        vectors = np.asarray([[0.1] * 9, [0.3] * 9, [0.5] * 9, [0.7] * 9])
        metrics: list[dict[str, float]] = [
            {"mean": score, "lives_lost": 0, "waves": 0} for score in (1, 5, 3, 7)
        ]
        children = next_generation(vectors, metrics, np.random.default_rng(7), elite_count=2)
        np.testing.assert_array_equal(children[0], vectors[3])
        np.testing.assert_array_equal(children[1], vectors[1])
        self.assertEqual(children.shape, vectors.shape)
        self.assertTrue(np.all((children >= 0) & (children <= 1)))

    def test_training_writes_reproducible_ga_configuration_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            results = []
            for label in ("first", "repeat"):
                path = Path(directory) / f"{label}.json"
                model = optimize(generations=1, population=4, train_seeds=[0], validation_seeds=[1000],
                                 seconds=0.1, seed=42, output=path)
                self.assertEqual(model["training"]["method"], "real_coded_genetic_algorithm")
                self.assertEqual(model["training"]["episode_evaluations"], 7)
                self.assertEqual(model["training"]["crossover"], "BLX-alpha")
                self.assertTrue(path.with_suffix(".history.csv").exists())
                self.assertEqual(json.loads(path.read_text())["parameters"], model["parameters"])
                results.append(model)
            self.assertEqual(results[0], results[1])


if __name__ == "__main__":
    unittest.main()
