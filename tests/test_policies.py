"""Public-observation contract and safety tests for the added controllers."""

import json
import math
import tempfile
import unittest
from pathlib import Path

from agents.cem_agent import PolicyParameters, PredictivePolicy, ScriptedPolicy, load_parameters


def observation(x=5.0, aliens=None, shoot=True):
    actions = []
    if x > 0:
        actions.append({"action": "move", "direction": "WEST"})
    if x < 10:
        actions.append({"action": "move", "direction": "EAST"})
    if shoot:
        actions.append({"action": "shoot"})
    return {
        "width": 11, "height": 11, "player_x": x, "player_y": 0.0,
        "wave": 1, "score": 0, "lives": 3, "game_over": False,
        "aliens": aliens or [], "lasers": [], "valid_actions": actions,
    }


class TestPolicies(unittest.TestCase):
    def test_checkpoint_loading(self):
        parameters = PolicyParameters()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "parameters.json"
            for payload in (parameters.to_dict(), {"parameters": parameters.to_dict()},
                            {"params": parameters.to_dict()}):
                path.write_text(json.dumps(payload), encoding="utf-8")
                self.assertEqual(load_parameters(path), parameters)
            for payload in ([], {"parameters": []}, {"unknown": 123}):
                path.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_parameters(path)

    def test_parameter_file_rejects_invalid_values(self):
        for values in ({"aim_tolerance": math.nan}, {"shot_bias": 2}, {"unknown": 1}, {"lead_scale": True}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                PolicyParameters.from_dict(values)
        parameters = PolicyParameters()
        self.assertEqual(parameters, PolicyParameters.from_dict(parameters.to_dict()))

    def test_scripted_prioritizes_available_shot(self):
        state = observation(aliens=[{"index": 0, "x": 1, "y": 8, "active": True, "is_diving": False}])
        self.assertEqual(ScriptedPolicy().decide(state), {"action": "shoot"})

    def test_imminent_collision_is_dodged_instead_of_shot(self):
        alien = {"index": 0, "x": 5.0, "y": 0.35, "active": True, "is_diving": True}
        action = PredictivePolicy().decide(observation(aliens=[alien]))
        assert action is not None
        self.assertEqual(action.get("action"), "move")

    def test_actions_are_legal_at_edges(self):
        for x in (0.0, 10.0):
            for shoot in (False, True):
                state = observation(x=x, shoot=shoot, aliens=[
                    {"index": 0, "x": -0.4, "y": 8.0, "active": True, "is_diving": False},
                    {"index": 9, "x": 10.4, "y": 9.0, "active": True, "is_diving": False},
                ])
                action = PredictivePolicy().decide(state)
                self.assertTrue(action is None or action in state["valid_actions"])

    def test_reset_replays_same_public_observation_sequence(self):
        states = [observation(aliens=[
            {"index": 0, "x": 2.0 + 0.1 * step, "y": 8.0, "active": True, "is_diving": False},
        ], shoot=step == 0) for step in range(8)]
        policy = PredictivePolicy()
        first = [policy.decide(state) for state in states]
        policy.reset()
        self.assertEqual(first, [policy.decide(state) for state in states])

    def test_game_over_has_no_action(self):
        state = observation()
        state["game_over"] = True
        for policy in (ScriptedPolicy(), PredictivePolicy()):
            self.assertIsNone(policy.decide(state))

    def test_duplicate_framework_broadcast_does_not_advance_or_act(self):
        state = observation(aliens=[
            {"index": 0, "x": 2.0, "y": 8.0, "active": True, "is_diving": False},
        ])
        policy = PredictivePolicy()
        policy.decide(state)
        elapsed = policy.elapsed
        self.assertIsNone(policy.decide(dict(state)))
        self.assertEqual(policy.elapsed, elapsed)

    def test_escape_from_edge_can_cross_an_intermediate_danger_column(self):
        alien = {"index": 0, "x": 4.49, "y": 2.89, "active": True, "is_diving": True}
        state = observation(x=0.0, aliens=[alien], shoot=False)
        state.update(wave=3, score=420)
        self.assertEqual(PredictivePolicy().decide(state), {"action": "move", "direction": "EAST"})

    def test_aiming_does_not_immediately_undo_locked_target_dodge(self):
        policy = PredictivePolicy()
        first = observation(x=2.0, shoot=False, aliens=[
            {"index": 9, "x": 5.3, "y": 2.2, "active": True, "is_diving": True},
        ])
        self.assertEqual(policy.decide(first), {"action": "move", "direction": "WEST"})
        second = observation(x=1.0, shoot=False, aliens=[
            {"index": 9, "x": 4.9, "y": 1.92, "active": True, "is_diving": True},
        ])
        self.assertNotEqual(policy.decide(second), {"action": "move", "direction": "EAST"})


if __name__ == "__main__":
    unittest.main()
