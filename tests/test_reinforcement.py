"""Bellman updates, action constraints, and frozen-policy reproducibility."""

import copy
import hashlib
import json
import sys
import tempfile
import unittest
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
from pathlib import Path
from typing import cast
from unittest import mock

import numpy as np

from agents.reinforcement_agent import (
    FEATURE_SCHEMA,
    ObservationEncoder,
    QLearningPolicy,
    ReinforcementAgent,
    load_parameters,
    run_episode,
    train,
    training_reward,
    valid_indices,
)


class TestReinforcement(unittest.TestCase):
    def test_bellman_update_uses_only_legal_next_actions(self):
        policy = QLearningPolicy(alpha=1.0, gamma=0.5)
        policy.q["next"] = np.array([100.0, 2.0, 8.0, 1.0])
        policy.update("state", 1, 3.0, "next", [1, 3], terminal=False)
        self.assertEqual(policy.q["state"][1], 4.0)

    def test_terminal_bootstrap_zero_but_time_truncation_keeps_it(self):
        policy = QLearningPolicy(alpha=1.0, gamma=0.5)
        policy.q["next"] = np.array([10.0, 2.0, 8.0, 1.0])
        policy.update("terminal", 0, -3.0, "next", [0, 1, 2, 3], terminal=True)
        policy.update("truncated", 0, -3.0, "next", [0, 1, 2, 3], terminal=False)
        self.assertEqual(policy.q["terminal"][0], -3.0)
        self.assertEqual(policy.q["truncated"][0], 2.0)

    def test_action_mask_and_frozen_greedy_selection(self):
        state = {"valid_actions": [{"action": "move", "direction": "EAST"}]}
        self.assertEqual(valid_indices(state), [2, 3])
        policy = QLearningPolicy()
        policy.q["state"] = np.array([100.0, 200.0, 3.0, 1.0])
        before = policy.table()
        self.assertEqual(policy.choose("state", [2, 3]), 2)
        self.assertEqual(policy.choose("unseen", [2, 3]), 2)
        self.assertEqual(policy.table(), before)

    def test_model_roundtrip_validation_and_public_episode_replay(self):
        payload = {"feature_schema": FEATURE_SCHEMA, "q_table": {"example": [0.0, 1.0, 2.0, 3.0]}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            path.write_text(json.dumps(payload))
            model = load_parameters(path)
            before = copy.deepcopy(model)
            first = run_episode("reinforcement", 7, seconds=2, parameters=model, measure_latency=False)
            second = run_episode("reinforcement", 7, seconds=2, parameters=model, measure_latency=False)
            self.assertEqual(first, second)
            self.assertEqual(model, before)
            payload["q_table"]["example"] = [1, 2, 3]
            path.write_text(json.dumps(payload))
            with self.assertRaises(ValueError):
                load_parameters(path)

    def test_training_performs_updates_reproducibly_and_separates_seeds(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "model.json"
            with self.assertRaisesRegex(ValueError, "disjoint"):
                train(episodes=1, train_seeds=[0], validation_seeds=[0], output=output)
            self.assertFalse(output.exists())
            # Tiny training runs test actual update execution/artifacts, without
            # making a performance assertion from a few simulation frames.
            first = train(episodes=2, train_seeds=[0], validation_seeds=[1000], seconds=0.2,
                          validate_every=1, output=output)
            second = train(episodes=2, train_seeds=[0], validation_seeds=[1000], seconds=0.2,
                           validate_every=1, output=Path(directory) / "repeat.json")
            self.assertEqual(first, second)
            self.assertEqual(first["training"]["environment_steps"], 12)
            history = output.with_suffix(".history.csv").read_text()
            self.assertIn("states", history)
            self.assertTrue(output.with_suffix(".manifest.json").exists())

    def test_zero_shaping_preserves_score_and_life_reward(self):
        state = {"score": 200, "lives": 3}
        following = {"score": 100, "lives": 2, "game_over": False}
        self.assertEqual(training_reward(state, following, 2, 100, shaping_weight=0), -25)
        self.assertAlmostEqual(training_reward(state, following, 2, 100, gamma=0.5), 13.4)
        terminal = following | {"game_over": True}
        self.assertAlmostEqual(training_reward(state, terminal, 2, 100, gamma=0.5), -26.6)

    def test_prediction_ablation_changes_only_aim_representation(self):
        from server.logic import SpaceInvaders
        state = SpaceInvaders(seed=7).get_state()
        state["player_x"] = 5
        state["aliens"] = [{"index": 0, "x": 5.0, "y": 8.0, "is_diving": False}]
        with mock.patch.object(ObservationEncoder, "_formation", return_value=(8.0, 8.0)):
            predicted_key, predicted_potential = ObservationEncoder().observe(copy.deepcopy(state))
            observed_key, observed_potential = ObservationEncoder(prediction=False).observe(copy.deepcopy(state))
        self.assertNotEqual(predicted_key, observed_key)
        self.assertEqual(observed_key.split("|")[2:5], ["1", "2", "1"])
        self.assertEqual(observed_key.split("|")[5], "0")
        self.assertEqual(predicted_potential, observed_potential)
        # Defense still uses the same clearance calculation and danger boundary.
        state["aliens"] = [{"index": 0, "x": 5.0, "y": 1.0, "is_diving": True}]
        with mock.patch.object(ObservationEncoder, "_dive_x", return_value=7.0), \
             mock.patch.object(ObservationEncoder, "_clearance", side_effect=[1.5, 0.2, 0.5] * 2):
            predicted_key, predicted_potential = ObservationEncoder().observe(copy.deepcopy(state))
            observed_key, observed_potential = ObservationEncoder(prediction=False).observe(copy.deepcopy(state))
        self.assertEqual(predicted_key.split("|")[:6], observed_key.split("|")[:6])
        self.assertEqual(observed_key.split("|")[0], "danger")
        self.assertEqual(predicted_potential, observed_potential)

    def test_ablation_training_persists_configuration_and_uses_zero_shaping(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "ablation.json"
            with mock.patch("agents.reinforcement_agent.training_reward", wraps=training_reward) as reward:
                train(episodes=2, train_seeds=[0], validation_seeds=[1100], seconds=0.2,
                      validate_every=1, shaping_weight=0, prediction=False, fps=15, output=output)
            self.assertGreater(reward.call_count, 0)
            self.assertTrue(all(call.kwargs["shaping_weight"] == 0 for call in reward.call_args_list))
            model = load_parameters(output)
            self.assertEqual(model["feature_config"], {"prediction": False, "fps": 15})
            self.assertEqual(model["training"]["shaping_weight"], 0)
            self.assertFalse(model["training"]["prediction"])
            policy = QLearningPolicy(model)
            self.assertFalse(policy.encoder.prediction)
            self.assertEqual(policy.encoder.dt, 1 / 15)
            manifest = json.loads(output.with_suffix(".manifest.json").read_text())
            self.assertEqual(manifest["feature_config"], model["feature_config"])
            before = copy.deepcopy(model)
            first = run_episode("ablation", 7, seconds=2, parameters=model, measure_latency=False)
            second = run_episode("ablation", 7, seconds=2, parameters=model, measure_latency=False)
            self.assertEqual(first, second)
            self.assertEqual(model, before)

    def test_legacy_checkpoint_preserves_recorded_trajectory(self):
        import csv
        root = Path(__file__).resolve().parents[1]
        with (root / "results/comparison/episodes.csv").open(encoding="utf-8") as stream:
            reference = next(row for row in csv.DictReader(stream)
                             if row["agent"] == "reinforcement" and row["game_seed"] == "4000")
        model = load_parameters(root / "models/reinforcement.json")
        self.assertNotIn("feature_config", model)
        replay = run_episode("reinforcement", 4000, seconds=60, parameters=model,
                             agent_seed=4000, measure_latency=False)
        # Compare full trajectories against the original implementation on the
        # same runtime. libm rounding can change float hashes across platforms.
        archive = json.loads((root / "results/comparison/source_archive.json").read_text(encoding="utf-8"))
        source = archive["sources"]["agents/reinforcement_agent.py"]
        snapshot = root / source["archive"]
        self.assertEqual(hashlib.sha256(snapshot.read_bytes()).hexdigest(), source["sha256"])
        loader = SourceFileLoader("_original_rl_regression", str(snapshot))
        spec = spec_from_loader(loader.name, loader)
        if spec is None:
            self.fail("Unable to load the archived reinforcement agent")
        original = module_from_spec(spec)
        loader.exec_module(original)
        expected = original.run_episode("reinforcement", 4000, seconds=60, parameters=model,
                                        agent_seed=4000, measure_latency=False)
        self.assertEqual(replay["trace_sha256"], expected["trace_sha256"])
        if sys.platform == "win32":
            self.assertEqual(replay["trace_sha256"], reference["trace_sha256"])
        for metric in ("score", "waves_cleared", "lives_lost", "steps", "shots", "kills"):
            self.assertEqual(replay[metric], int(reference[metric]))

    def test_invalid_ablation_configuration_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "invalid.json"
            for weight in (-1, float("nan"), float("inf")):
                with self.assertRaisesRegex(ValueError, "shaping_weight"):
                    train(episodes=1, shaping_weight=weight, output=output)
            with self.assertRaisesRegex(ValueError, "prediction"):
                # Exercise runtime validation with a deliberately invalid input type.
                train(episodes=1, prediction=cast(bool, 0), output=output)
            self.assertFalse(output.exists())
            output.write_text(json.dumps({"feature_schema": FEATURE_SCHEMA, "q_table": {},
                                          "feature_config": {"prediction": "false"}}))
            with self.assertRaisesRegex(ValueError, "prediction"):
                load_parameters(output)


class TestReinforcementLive(unittest.IsolatedAsyncioTestCase):
    async def test_pause_preserves_memory_and_manual_reset_resets_clock_only(self):
        from server.logic import SpaceInvaders
        game = SpaceInvaders(seed=7)
        player = ReinforcementAgent()
        player.policy.q["preserved"] = np.ones(4)
        for _ in range(10):
            player.current_state = game.get_state()
            await player.deliberate()
            game.update(1 / 30)
        elapsed = player.policy.encoder.elapsed
        player.current_state = game.get_state() | {"_framework": {"state": "LOBBY"}}
        self.assertIsNone(await player.deliberate())
        self.assertEqual(player.policy.encoder.elapsed, elapsed)
        player.current_state = game.get_state()
        await player.deliberate()
        self.assertAlmostEqual(player.policy.encoder.elapsed, elapsed + 1 / 30)
        game.reset_game()
        player.current_state = game.get_state()
        await player.deliberate()
        self.assertEqual(player.policy.encoder.elapsed, 0)
        np.testing.assert_array_equal(player.policy.q["preserved"], np.ones(4))


if __name__ == "__main__":
    unittest.main()
