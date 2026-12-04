"""Fair protocol and seed isolation in the cross-family comparison."""

from contextlib import redirect_stdout, redirect_stderr
import copy
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

from agents.cem_agent import main, PolicyParameters
import agents.cem_agent as agent


class TestComparison(unittest.TestCase):
    def test_baselines_share_seeds_and_only_first_seed_is_traced(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "comparison"
            traces = Path(directory) / "traces"
            with redirect_stdout(io.StringIO()):
                main(["compare", "--agents", "dummy", "scripted", "--seeds", "17:19",
                      "--seconds", "0.1", "--output", str(output), "--trace-dir", str(traces)])
            with (output / "episodes.csv").open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 4)
            self.assertEqual({row["agent"] for row in rows}, {"dummy", "scripted"})
            self.assertEqual({row["game_seed"] for row in rows}, {"17", "18"})
            self.assertTrue(all(row["steps"] == "3" for row in rows))
            self.assertEqual(sorted(path.name for path in traces.glob("*.csv")),
                             ["dummy_17.csv", "scripted_17.csv"])

    def test_test_seed_overlap_is_rejected_before_episode_output(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.json"
            output = Path(directory) / "comparison"
            checkpoint.write_text(json.dumps({"parameters": PolicyParameters().to_dict(),
                                              "training": {"train_seeds": [17], "validation_seeds": [18]}}))
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                main(["compare", "--agents", "current", "--current-params", str(checkpoint),
                      "--seeds", "17", "--seconds", "0.1", "--output", str(output)])
            self.assertEqual(error.exception.code, 2)
            self.assertFalse((output / "episodes.csv").exists())


class TestExtendedStudy(unittest.TestCase):
    """Small declared studies exercise inference and artifact integrity, without training."""

    def protocol(self, root):
        checkpoint = root / "original.json"
        checkpoint.write_text(json.dumps({"training": {"train_seeds": [1], "validation_seeds": [1100]}}),
                              encoding="utf-8")
        return {
            "fps": 30,
            "training_seeds": [42, 43],
            "test_game_seeds": [5000, 5001],
            "selected_training_seeds": {family: 42 for family in ("current", "evolutionary", "reinforcement")},
            "original_checkpoints": {family: {"42": str(checkpoint), "43": str(checkpoint)}
                                     for family in ("current", "evolutionary", "reinforcement")},
            "rl_training": {"episodes": 2, "train_seeds": [1], "validation_seeds": [1100],
                            "seconds": 60.0, "validate_every": 1, "gamma": 0.99},
            "rl_conditions": [
                {"name": "reinforcement", "alpha": 0.15, "shaping_weight": 0.8, "prediction": True},
                {"name": "no_shaping", "alpha": 0.15, "shaping_weight": 0.0, "prediction": True},
            ],
            "phases": {"replicas": {"seconds": 60.0, "episodes": 12},
                       "long_horizon": {"seconds": 180.0, "episodes": 6},
                       "rl_ablation": {"seconds": 60.0, "episodes": 8}},
            "inference": {"bootstrap_resamples": 500, "bootstrap_seed": 17},
            "expected_test_episodes": 26,
        }

    def rows(self, protocol):
        rows = []

        def append(phase, condition, training_seed, base):
            for game, delta in ((5000, -10), (5001, 10)):
                rows.append({"phase": phase, "condition": condition, "training_seed": training_seed,
                             "game_seed": game, "seconds_limit": protocol["phases"][phase]["seconds"],
                             "score": base + delta, "waves_cleared": 2, "lives_lost": 1,
                             "simulated_seconds": 60, "truncated": game == 5000})

        for family, base in (("current", 100), ("evolutionary", 105), ("reinforcement", 60)):
            for seed in protocol["training_seeds"]:
                append("replicas", family, seed, base + 40 * (seed - 42))
            append("long_horizon", family, 42, base + 100)
        for condition, base in (("reinforcement", 80), ("no_shaping", 70)):
            for seed in protocol["training_seeds"]:
                append("rl_ablation", condition, seed, base + 40 * (seed - 42))
        return rows

    def test_protocol_rejects_train_validation_test_and_historical_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protocol = self.protocol(root)
            path = root / "protocol.json"
            path.write_text(json.dumps(protocol), encoding="utf-8")
            self.assertEqual(agent.read_study_protocol(path), protocol)
            for field, value in (("train_seeds", [5000]), ("validation_seeds", [5000]),
                                 ("validation_seeds", [1])):
                with self.subTest(field=field, value=value):
                    invalid = copy.deepcopy(protocol)
                    invalid["rl_training"][field] = value
                    path.write_text(json.dumps(invalid), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "disjoint"):
                        agent.read_study_protocol(path)
            protocol["historical_test_seeds_excluded"] = [5000]
            path.write_text(json.dumps(protocol), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "new test seeds"):
                agent.read_study_protocol(path)

    def test_protocol_rejects_original_checkpoint_seed_leakage_and_hash_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protocol = self.protocol(root)
            checkpoint = root / "original.json"
            protocol["original_model_sha256"] = {str(checkpoint): hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
            path = root / "protocol.json"
            path.write_text(json.dumps(protocol), encoding="utf-8")
            agent.read_study_protocol(path)
            checkpoint.write_text(json.dumps({"training": {"train_seeds": [5000]}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "overlap"):
                agent.read_study_protocol(path)
            checkpoint.write_text(json.dumps({"training": {"train_seeds": [2]}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checkpoint changed"):
                agent.read_study_protocol(path)

    def test_summary_separates_training_and_game_spread_and_keeps_pairing(self):
        with tempfile.TemporaryDirectory() as directory:
            protocol = self.protocol(Path(directory))
            result = agent.summarize_study(self.rows(protocol), protocol)
            current = next(item for item in result["conditions"]
                           if item["phase"] == "replicas" and item["condition"] == "current")
            scores = current["metrics"]["score"]
            self.assertEqual(scores["training_means"], [100.0, 140.0])
            self.assertEqual(scores["mean"], 120.0)
            self.assertAlmostEqual(scores["std_between_training_means"], math.sqrt(800))
            for spread in scores["game_std_per_training_run"]:
                self.assertAlmostEqual(spread, math.sqrt(200))
            self.assertEqual(current["reached_limit_rate"], 0.5)
            # Pairwise differences are constant although raw scores vary by run and game.
            for comparison in result["selected_policy_differences"]:
                self.assertEqual(comparison["mean"], 5.0)
                self.assertEqual(comparison["ci95"], [5.0, 5.0])
            ablation = result["rl_paired_differences"][0]
            self.assertEqual(ablation["mean"], -10.0)
            self.assertEqual(ablation["ci95"], [-10.0, -10.0])

    def test_summary_rejects_missing_or_duplicate_unselected_replica(self):
        with tempfile.TemporaryDirectory() as directory:
            protocol = self.protocol(Path(directory))
            rows = self.rows(protocol)
            index = next(i for i, row in enumerate(rows)
                         if (row["phase"], row["condition"], row["training_seed"], row["game_seed"])
                         == ("replicas", "reinforcement", 43, 5000))
            missing = rows[:index] + rows[index + 1:]
            duplicate = copy.deepcopy(rows)
            duplicate[index] = copy.deepcopy(rows[index + 1])
            for invalid in (missing, duplicate):
                with self.subTest(rows=len(invalid)), self.assertRaisesRegex(ValueError, "missing, duplicated"):
                    agent.summarize_study(invalid, protocol)

    def checkpoint(self, root):
        settings = {"episodes": 2, "train_seeds": [1], "validation_seeds": [1100], "seconds": 60.0,
                    "fps": 30, "alpha": 0.15, "gamma": 0.99, "shaping_weight": 0.8,
                    "prediction": True, "validate_every": 1, "seed": 42,
                    "output": str(root / "model.json")}
        metadata = {name: value for name, value in settings.items()
                    if name not in ("output", "validate_every", "seed")}
        metadata |= {"validation_every": 1, "optimizer_seed": 42, "environment_steps": 99,
                     "validation_episode_evaluations": 3}
        payload = {"training": metadata, "q_table": {"example": [0.0, 1.0, 2.0, 3.0]}}
        output = Path(settings["output"])
        output.write_text(json.dumps(payload), encoding="utf-8")
        source = root / "source_snapshot.txt"
        source.write_text("frozen source\n", encoding="utf-8")
        manifest = metadata | {"wall_seconds": 1.25,
                               "source_sha256": {str(source): hashlib.sha256(source.read_bytes()).hexdigest()}}
        output.with_suffix(".manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        output.with_suffix(".history.csv").write_text("episode,environment_steps\n0,0\n2,99\n", encoding="utf-8")
        return settings, payload

    def test_checkpoint_requires_completed_history_and_final_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            settings, payload = self.checkpoint(root)
            self.assertEqual(agent.validate_study_checkpoint(settings), payload)
            Path(settings["output"]).with_suffix(".history.csv").write_text("episode,environment_steps\n0,0\n1,40\n",
                                                                           encoding="utf-8")
            with self.assertRaises(ValueError):
                agent.validate_study_checkpoint(settings)
            for wall in (None, float("nan"), float("inf")):
                with self.subTest(wall=wall):
                    settings, _ = self.checkpoint(root)
                    manifest = Path(settings["output"]).with_suffix(".manifest.json")
                    content = json.loads(manifest.read_text(encoding="utf-8"))
                    if wall is None:
                        del content["wall_seconds"]
                    else:
                        content["wall_seconds"] = wall
                    manifest.write_text(json.dumps(content), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        agent.validate_study_checkpoint(settings)

    def test_checkpoint_rejects_condition_or_budget_different_from_declaration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for key, value in (("prediction", False), ("shaping_weight", 0.0), ("alpha", 0.3),
                               ("episodes", 3), ("train_seeds", [2]), ("validation_seeds", [1101]),
                               ("fps", 15), ("seconds", 180.0), ("gamma", 0.5),
                               ("validation_every", 2), ("optimizer_seed", 43)):
                with self.subTest(key=key):
                    settings, payload = self.checkpoint(root)
                    payload["training"][key] = value
                    Path(settings["output"]).write_text(json.dumps(payload), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        agent.validate_study_checkpoint(settings)

    def test_checkpoint_rejects_step_validation_budget_or_source_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for key, value in (("environment_steps", 100), ("validation_episode_evaluations", 4)):
                with self.subTest(key=key):
                    settings, payload = self.checkpoint(root)
                    payload["training"][key] = value
                    Path(settings["output"]).write_text(json.dumps(payload), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        agent.validate_study_checkpoint(settings)
            settings, _ = self.checkpoint(root)
            (root / "source_snapshot.txt").write_text("changed after training\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "training source changed"):
                agent.validate_study_checkpoint(settings)


if __name__ == "__main__":
    unittest.main()
