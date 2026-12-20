"""Checks for fair experiments, reproducibility, and validation selection."""

import asyncio
import csv
import io
import json
import logging
import tempfile
import unittest
from collections.abc import Sequence
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from agents import cem_agent, evolutionary_agent
from agents.cem_agent import DummyPolicy, PolicyParameters, main, optimize, parse_seeds, run_episode
from agents.dummy_agent import DummyAgent


class TestExperiments(unittest.TestCase):
    def test_dummy_adapter_matches_professor_agent(self):
        async def compare():
            original = DummyAgent(seed=123)
            adapter = DummyPolicy(seed=123)
            for step in range(80):
                state = {
                    "valid_actions": [{"action": "move", "direction": "EAST"}, {"action": "shoot"}]
                    if step % 2 else [{"action": "move", "direction": "WEST"}],
                    "game_over": False,
                }
                original.current_state = state
                self.assertEqual(await original.deliberate(), adapter.decide(state))
        previous_level = logging.root.manager.disable
        try:
            logging.disable(logging.CRITICAL)
            asyncio.run(compare())
        finally:
            logging.disable(previous_level)

    def test_entire_episode_trace_replays(self):
        first = run_episode("dummy", 7, seconds=2, agent_seed=42)
        replay = run_episode("dummy", 7, seconds=2, agent_seed=42)
        changed = run_episode("dummy", 7, seconds=2, agent_seed=43)
        self.assertEqual(first["trace_sha256"], replay["trace_sha256"])
        self.assertNotEqual(first["trace_sha256"], changed["trace_sha256"])
        self.assertEqual(first["steps"], 60)
        self.assertTrue(first["truncated"])

    def test_predictive_episode_is_legal_and_replays(self):
        first = run_episode("predictive", 19, seconds=5, measure_latency=False)
        replay = run_episode("predictive", 19, seconds=5, measure_latency=False)
        self.assertEqual(first, replay)
        self.assertGreater(first["shots"], 0)

    def test_illegal_policy_action_is_rejected(self):
        class IllegalPolicy:
            def decide(self, state):
                return {"action": "teleport"}
        with (
            patch("agents.cem_agent.create_policy", return_value=IllegalPolicy()),
            self.assertRaisesRegex(ValueError, "illegal action"),
        ):
            run_episode("predictive", 0, seconds=1)

    def test_end_exclusive_seed_ranges(self):
        self.assertEqual(parse_seeds("2:5,9"), [2, 3, 4, 9])

    def test_training_rejects_overlapping_seeds_before_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "model.json"
            with self.assertRaisesRegex(ValueError, "disjoint"):
                optimize(train_seeds=[1, 2], validation_seeds=[2, 3], output=output)
            self.assertFalse(output.exists())

    def test_validation_can_retain_baseline_despite_higher_training_score(self):
        def result(score):
            return {"mean": float(score), "std": 0.0, "waves": 0.0, "lives_lost": 0.0}
        # Baseline validation=20. The generation's training winner scores only 5
        # on validation, so exporting that overfit candidate would be incorrect.
        scores = [10, 20, 10, 50, 30, 40, 5]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "model.json"
            with patch("agents.cem_agent.evaluate_parameters", side_effect=[result(x) for x in scores]) as evaluate:
                model = optimize(generations=1, population=4, train_seeds=[0], validation_seeds=[1000],
                                 seconds=1, seed=11, output=output)
            self.assertEqual(model["training"]["selected_generation"], 0)
            self.assertEqual(model["parameters"], PolicyParameters().to_dict())
            self.assertEqual(json.loads(output.read_text())["selected"]["validation"]["mean"], 20)
            self.assertEqual([call.args[1] for call in evaluate.call_args_list],
                             [[0], [1000], [0], [0], [0], [0], [1000]])


class TestAgentCLI(unittest.TestCase):
    def test_live_dispatches_selected_policy_without_connecting(self):
        for policy, class_name in (("predictive", "PredictiveAgent"), ("scripted", "ScriptedAgent")):
            with (
                self.subTest(policy=policy),
                patch(f"agents.cem_agent.{class_name}") as controller,
                patch("agents.cem_agent.asyncio.run") as run,
            ):
                sentinel = object()
                controller.return_value.run.return_value = sentinel
                main(["live", "--policy", policy, "--uri", "ws://localhost:9999/ws", "--fps", "20"])
                self.assertEqual(controller.call_args.kwargs["server_uri"], "ws://localhost:9999/ws")
                self.assertEqual(controller.call_args.kwargs["fps"], 20)
                controller.return_value.run.assert_called_once_with()
                run.assert_called_once_with(sentinel)

    def test_train_dispatch_preserves_seed_splits_and_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "model.json"
            with patch("agents.cem_agent.optimize") as train:
                main(["train", "--generations", "1", "--population", "4", "--train-seeds", "0:2",
                      "--validation-seeds", "1000", "--seconds", "2", "--seed", "11", "--output", str(output)])
            train.assert_called_once()
            configuration = train.call_args.kwargs
            self.assertEqual(configuration["train_seeds"], [0, 1])
            self.assertEqual(configuration["validation_seeds"], [1000])
            self.assertEqual(configuration["generations"], 1)
            self.assertEqual(configuration["population"], 4)
            self.assertEqual(configuration["seconds"], 2)
            self.assertEqual(configuration["seed"], 11)
            self.assertEqual(configuration["output"], output)

    def test_evaluate_command_writes_reproducible_result_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "evaluation"
            with redirect_stdout(io.StringIO()):
                main(["evaluate", "--agents", "scripted", "--seeds", "17", "--seconds", "0.1",
                      "--fps", "30", "--output", str(output)])
            with (output / "episodes.csv").open(newline="", encoding="utf-8") as stream:
                episodes = list(csv.DictReader(stream))
            self.assertEqual(len(episodes), 1)
            self.assertEqual(episodes[0]["agent"], "scripted")
            self.assertEqual(episodes[0]["game_seed"], "17")
            self.assertEqual(episodes[0]["steps"], "3")
            self.assertEqual(len(episodes[0]["trace_sha256"]), 64)
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["game_seeds"], [17])
            self.assertIn("agents/cem_agent.py", manifest["source_sha256"])
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["scripted"]["episodes"], 1)


class TestEvaluationSeedSplits(unittest.TestCase):
    modules = (cem_agent, evolutionary_agent)
    trained_agents = ("optimized", "no_prediction", "no_dodge")

    @staticmethod
    def arguments(checkpoint: Path, output: Path, agents: Sequence[str], seeds: str = "2000") -> list[str]:
        return ["evaluate", "--agents", *agents, "--params", str(checkpoint), "--seeds", seeds,
                "--seconds", "0.1", "--output", str(output)]

    def assert_rejected_before_writing(self, module, checkpoint, output, agents, seeds, message):
        errors = io.StringIO()
        with (
            redirect_stderr(errors), redirect_stdout(io.StringIO()),
            patch.object(module, "run_episode") as run,
            self.assertRaises(SystemExit) as failure,
        ):
            module.main(self.arguments(checkpoint, output, agents, seeds))
        self.assertEqual(failure.exception.code, 2)
        self.assertIn(message, errors.getvalue())
        self.assertFalse(output.exists())
        run.assert_not_called()

    def test_trained_variants_reject_training_and_validation_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoint.json"
            for module in self.modules:
                checkpoint.write_text(json.dumps({"parameters": module.PolicyParameters().to_dict(),
                                                  "training": {"train_seeds": [0, 1],
                                                               "validation_seeds": [1000]}}), encoding="utf-8")
                for agent in self.trained_agents:
                    for seed in (0, 1000):
                        with self.subTest(module=module.__name__, agent=agent, seed=seed):
                            output = root / f"{module.__name__}_{agent}_{seed}"
                            self.assert_rejected_before_writing(
                                module, checkpoint, output, [agent], f"{seed},2000", "overlap"
                            )

    def test_mixed_baseline_and_trained_evaluation_rejects_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoint.json"
            for module in self.modules:
                with self.subTest(module=module.__name__):
                    checkpoint.write_text(json.dumps({"parameters": module.PolicyParameters().to_dict(),
                                                      "training": {"train_seeds": [0],
                                                                   "validation_seeds": [1000]}}), encoding="utf-8")
                    self.assert_rejected_before_writing(
                        module, checkpoint, root / module.__name__, ["scripted", "optimized"], "0", "overlap"
                    )

    def test_disjoint_checkpoint_evaluation_succeeds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoint.json"
            for module in self.modules:
                with self.subTest(module=module.__name__):
                    checkpoint.write_text(json.dumps({"parameters": module.PolicyParameters().to_dict(),
                                                      "training": {"train_seeds": [0],
                                                                   "validation_seeds": [1000]}}), encoding="utf-8")
                    output = root / module.__name__
                    with redirect_stdout(io.StringIO()):
                        module.main(self.arguments(checkpoint, output, self.trained_agents))
                    with (output / "episodes.csv").open(newline="", encoding="utf-8") as stream:
                        rows = list(csv.DictReader(stream))
                    self.assertEqual({row["agent"] for row in rows}, set(self.trained_agents))
                    self.assertEqual({row["game_seed"] for row in rows}, {"2000"})
                    self.assertTrue((output / "summary.json").is_file())

    def test_parameter_files_without_training_metadata_remain_supported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "parameters.json"
            for module in self.modules:
                parameters = module.PolicyParameters().to_dict()
                for index, payload in enumerate((parameters, {"parameters": parameters}, {"params": parameters})):
                    with self.subTest(module=module.__name__, format=index):
                        checkpoint.write_text(json.dumps(payload), encoding="utf-8")
                        output = root / f"{module.__name__}_{index}"
                        with redirect_stdout(io.StringIO()):
                            module.main(self.arguments(checkpoint, output, self.trained_agents, "0"))
                        with (output / "episodes.csv").open(newline="", encoding="utf-8") as stream:
                            rows = list(csv.DictReader(stream))
                        self.assertEqual({row["agent"] for row in rows}, set(self.trained_agents))

    def test_baselines_ignore_unused_checkpoint_seed_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoint.json"
            agents = ["dummy", "scripted", "predictive"]
            for module in self.modules:
                with self.subTest(module=module.__name__):
                    checkpoint.write_text(json.dumps({"parameters": module.PolicyParameters().to_dict(),
                                                      "training": {"train_seeds": [0],
                                                                   "validation_seeds": [1000]}}), encoding="utf-8")
                    output = root / module.__name__
                    with redirect_stdout(io.StringIO()):
                        module.main(self.arguments(checkpoint, output, agents, "0"))
                    with (output / "episodes.csv").open(newline="", encoding="utf-8") as stream:
                        rows = list(csv.DictReader(stream))
                    self.assertEqual({row["agent"] for row in rows}, set(agents))

    def test_malformed_training_seed_metadata_fails_before_writing(self):
        malformed = [None, [], "invalid", {}, {"train_seeds": [0]}, {"validation_seeds": [1000]}]
        for field in ("train_seeds", "validation_seeds"):
            for value in (None, "0", [], [True], [-1], [0.0], [[0]], [0, 0]):
                malformed.append({"train_seeds": [0], "validation_seeds": [1000], field: value})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoint.json"
            for module in self.modules:
                for index, training in enumerate(malformed):
                    with self.subTest(module=module.__name__, case=index):
                        checkpoint.write_text(json.dumps({"parameters": module.PolicyParameters().to_dict(),
                                                          "training": training}), encoding="utf-8")
                        self.assert_rejected_before_writing(
                            module, checkpoint, root / f"{module.__name__}_{index}",
                            ["optimized"], "2000", "checkpoint training"
                        )


if __name__ == "__main__":
    unittest.main()
