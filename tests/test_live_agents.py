"""Check that live adapters use the same legal decisions as headless policies."""

import asyncio
import unittest

from agents.cem_agent import PredictiveAgent, PredictivePolicy, ScriptedAgent
from server.logic import SpaceInvaders


class TestLiveAgents(unittest.IsolatedAsyncioTestCase):
    async def test_predictive_adapter_matches_headless_decisions(self):
        game = SpaceInvaders(seed=7)
        adapter = PredictiveAgent(fps=30)
        policy = PredictivePolicy(fps=30)
        for _ in range(120):
            state = game.get_state()
            adapter.current_state = state
            action = await adapter.deliberate()
            self.assertEqual(action, policy.decide(state))
            if action:
                self.assertIn(action, state["valid_actions"])
                if action["action"] == "shoot":
                    game.shoot_laser()
                else:
                    game.move_player(action["direction"])
            game.update(1 / 30)
            await asyncio.sleep(0)

    async def test_pause_preserves_clock_and_reset_restarts_it(self):
        game = SpaceInvaders(seed=7)
        adapter = PredictiveAgent()
        for _ in range(15):
            adapter.current_state = game.get_state()
            await adapter.deliberate()
            game.update(1 / 30)
        elapsed = adapter.policy.elapsed
        adapter.current_state = game.get_state() | {"_framework": {"state": "LOBBY"}}
        self.assertIsNone(await adapter.deliberate())
        self.assertEqual(adapter.policy.elapsed, elapsed)
        adapter.current_state = game.get_state() | {"_framework": {"state": "RUNNING"}}
        await adapter.deliberate()
        self.assertAlmostEqual(adapter.policy.elapsed, elapsed + 1 / 30)
        game.reset_game()
        adapter.current_state = game.get_state()
        await adapter.deliberate()
        self.assertEqual(adapter.policy.elapsed, 0)

    async def test_lobby_and_terminal_observations_do_not_act(self):
        game = SpaceInvaders(seed=1)
        for adapter in (PredictiveAgent(), ScriptedAgent()):
            adapter.current_state = game.get_state() | {"_framework": {"state": "LOBBY"}}
            self.assertIsNone(await adapter.deliberate())
            adapter.current_state = game.get_state() | {"game_over": True}
            self.assertIsNone(await adapter.deliberate())


if __name__ == "__main__":
    unittest.main()
