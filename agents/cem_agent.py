"""Cross-Entropy Method controller, live agent, training, and evaluation.

Run from the repository root:
    python -m agents.cem_agent live --params models/optimized.json
    python -m agents.cem_agent train --help
    python -m agents.cem_agent evaluate --help

Plotting is kept separately in agents.cem_plots. The professor's game is unchanged.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import importlib.metadata
import json
import logging
import math
import os
import platform
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from agents.base_agent import BaseAgent

logger = logging.getLogger(__name__)

# Policy parameters and decision logic

Action = dict[str, Any] | None


SEARCH_SPACE: dict[str, tuple[float, float]] = {
    "aim_tolerance": (0.25, 0.79),
    "move_penalty": (0.0, 0.3),
    "danger_horizon": (0.12, 0.6),
    "dodge_margin": (0.02, 0.45),
    "diver_priority": (0.5, 4.0),
    "covered_weight": (0.0, 0.6),
    "lead_scale": (0.5, 1.3),
    "shoot_threshold": (0.2, 0.85),
    "shot_bias": (0.0, 0.6),
}


@dataclass(frozen=True)
class PolicyParameters:
    """Interpretable controller settings, including the untuned baseline."""

    aim_tolerance: float = 0.6
    move_penalty: float = 0.055
    danger_horizon: float = 0.34
    dodge_margin: float = 0.16
    diver_priority: float = 2.0
    covered_weight: float = 0.18
    lead_scale: float = 1.0
    shoot_threshold: float = 0.48
    shot_bias: float = 0.18

    def __post_init__(self) -> None:
        for name, (low, high) in SEARCH_SPACE.items():
            value = getattr(self, name)
            is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
            if not is_number:
                raise ValueError(f"{name} must be a finite number")
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"{name} must be between {low} and {high}")

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> PolicyParameters:
        unknown = set(values) - set(SEARCH_SPACE)
        if unknown:
            raise ValueError(f"Unknown policy parameters: {', '.join(sorted(unknown))}")
        return cls(**dict(values))


def load_parameters(path: str | Path) -> PolicyParameters:
    """Load a parameter dictionary or an annotated optimizer checkpoint."""
    with Path(path).open(encoding="utf-8") as stream:
        payload = json.load(stream)
    is_parameter_file = isinstance(payload, dict)
    if not is_parameter_file:
        raise ValueError("The parameter file must contain a JSON object.")
    values = payload.get("parameters", payload.get("params", payload))
    is_parameter_object = isinstance(values, dict)
    if not is_parameter_object:
        raise ValueError("The parameters must be a JSON object.")
    return PolicyParameters.from_dict(values)


def _valid(state: Mapping[str, Any], action: Action) -> bool:
    return action is None or action in state.get("valid_actions", [])


def _move(state: Mapping[str, Any], target: float) -> Action:
    x = float(state["player_x"])
    if target < x - 0.01:
        action = {"action": "move", "direction": "WEST"}
    elif target > x + 0.01:
        action = {"action": "move", "direction": "EAST"}
    else:
        return None
    return action if _valid(state, action) else None


class ScriptedPolicy:
    """Simple baseline: fire when ready; otherwise follow the nearest alien."""

    def __init__(self, fps: int = 30):
        if fps <= 0:
            raise ValueError("fps must be positive")

    def reset(self) -> None:
        pass

    def decide(self, state: Mapping[str, Any]) -> Action:
        if state.get("game_over"):
            return None
        if _valid(state, {"action": "shoot"}):
            return {"action": "shoot"}
        aliens = [a for a in state.get("aliens", []) if a.get("active", True)]
        if not aliens:
            return None
        x = float(state["player_x"])
        target = min(aliens, key=lambda a: (abs(float(a["x"]) - x), float(a["y"])))
        # A half-cell deadband prevents pointless oscillation about a float x.
        target_x = float(target["x"])
        return _move(state, target_x) if abs(target_x - x) > 0.5 else None


class PredictivePolicy:
    """Aim at future intercepts and evade diving aliens with locked targets.

    Exactly one legal action (or idle) is returned per observation. ``fps`` is
    the observation/decision rate and must match the server/evaluator. Formation
    predictions use the game's public rules; dive speed and lock position are
    estimated from history. Disable prediction or dodging for ablation studies.
    """

    def __init__(
        self,
        parameters: PolicyParameters | None = None,
        fps: int = 30,
        use_prediction: bool = True,
        use_dodge: bool = True,
    ):
        if isinstance(fps, bool) or fps <= 0:
            raise ValueError("fps must be positive")
        self.parameters = parameters or PolicyParameters()
        self.fps = fps
        self.dt = 1.0 / fps
        self.use_prediction = use_prediction
        self.use_dodge = use_dodge
        self.reset()

    def reset(self) -> None:
        self.elapsed = 0.0
        self._previous: dict[str, Any] | None = None
        self._dives: dict[int, tuple[float, float]] = {}
        self._last_shot = -1.0
        self._signature: tuple[Any, ...] | None = None

    @staticmethod
    def _observation_signature(state: Mapping[str, Any]) -> tuple[Any, ...]:
        # The framework also broadcasts when a viewer connects or sends a
        # command. Those broadcasts must not advance the policy's clock or
        # trigger an additional action in the same simulation frame.
        return (
            state.get("wave"), state.get("score"), state.get("lives"),
            state.get("player_x"), state.get("game_over"),
            tuple((a["index"], a["x"], a["y"], a.get("is_diving")) for a in state.get("aliens", [])),
            tuple((a["x"], a["y"]) for a in state.get("lasers", [])),
            tuple((a.get("action"), a.get("direction")) for a in state.get("valid_actions", [])),
        )

    @staticmethod
    def _difficulty(state: Mapping[str, Any]) -> float:
        return min(14.0, 8.0 + 0.01 * float(state["score"]) + 0.5 * (int(state["wave"]) - 1))

    @staticmethod
    def _formation(index: int, wave: int, when: float, scale: float) -> tuple[float, float]:
        column = 2.0 + 1.5 * (index % 5)
        bottom = 8.0 if wave < 3 else 7.0
        row = bottom + index // 5
        frequency = 1.0 + 0.15 * (index % 4)
        phase = 2.0 * math.pi * index / 10.0
        x = column + 1.5 * math.sin(1.2 * scale * when)
        x += (0.8 + 0.1 * (index % 3)) * math.sin(frequency * scale * when + phase)
        y = row + (0.5 + 0.05 * (index % 2)) * math.sin(2.0 * frequency * scale * when + phase)
        return x, y

    def _observe(self, state: Mapping[str, Any]) -> None:
        previous = self._previous
        if previous is not None:
            restarted = int(state["wave"]) < int(previous["wave"]) or int(state["lives"]) > int(previous["lives"])
            if restarted or (previous.get("game_over") and not state.get("game_over")):
                self.reset()
                previous = None
            else:
                self.elapsed += self.dt

        aliens = [a for a in state.get("aliens", []) if a.get("active", True)]
        old_aliens = {int(a["index"]): a for a in previous.get("aliens", [])} if previous else {}
        estimates: dict[int, tuple[float, float]] = {}
        for alien in aliens:
            if not alien.get("is_diving"):
                continue
            index = int(alien["index"])
            old = old_aliens.get(index)
            speed, target = self._dives.get(index, (self._difficulty(state), float(state["player_x"])))
            if old and old.get("is_diving"):
                measured = (float(old["y"]) - float(alien["y"])) / self.dt
                if measured > 0.0:
                    speed = measured
                if float(old["y"]) > 3.0:
                    target = float(state["player_x"])
            elif float(alien["y"]) > 3.0:
                target = float(state["player_x"])
            estimates[index] = (speed, target)
        self._dives = estimates

        # Usually the first observation is t=0. If the live server sends its
        # first observation after a tick, align the local clock from positions.
        # Do this only once: score changes can make the visible formation use
        # the preceding frame's difficulty, and new waves spawn at base points.
        if previous is None:
            formation = [a for a in aliens if not a.get("is_diving")]
            if formation:
                scale = self._difficulty(state) / 8.0
                wave = int(state["wave"])
                candidates = [i * self.dt for i in range(5)]
                def error(when: float) -> float:
                    return sum(
                        (self._formation(int(a["index"]), wave, when, scale)[0] - float(a["x"])) ** 2
                        + (self._formation(int(a["index"]), wave, when, scale)[1] - float(a["y"])) ** 2
                        for a in formation
                    )
                # At reset aliens are at base points, before their first
                # sinusoidal update. Recognize that observation explicitly.
                at_spawn = all(
                    abs(float(a["x"]) - (2.0 + 1.5 * (int(a["index"]) % 5))) < 1e-9
                    and abs(float(a["y"]) - ((8.0 if wave < 3 else 7.0) + int(a["index"]) // 5)) < 1e-9
                    for a in formation
                )
                self.elapsed = 0.0 if at_spawn else min(candidates, key=error)

    def _dive_position(self, alien: Mapping[str, Any], horizon: float, player_x: float) -> tuple[float, float]:
        x, y = float(alien["x"]), float(alien["y"])
        speed, target = self._dives[int(alien["index"])]
        remaining = horizon
        # Short rollouts preserve the game's homing cutoff and speed cap.
        while remaining > 1e-9:
            dt = min(self.dt, remaining)
            if y > 3.0:
                target = player_x
            velocity = (target - x) / max(0.1, y / speed)
            velocity = max(-1.5 * speed, min(1.5 * speed, velocity))
            x += velocity * dt
            y -= speed * dt
            remaining -= dt
        return x, y

    def _position(self, alien: Mapping[str, Any], horizon: float, state: Mapping[str, Any],
                  player_x: float) -> tuple[float, float]:
        if not self.use_prediction:
            return float(alien["x"]), float(alien["y"])
        if alien.get("is_diving"):
            return self._dive_position(alien, horizon, player_x)
        return self._formation(
            int(alien["index"]), int(state["wave"]),
            self.elapsed + horizon * self.parameters.lead_scale,
            self._difficulty(state) / 8.0,
        )

    def _intercept(self, alien: Mapping[str, Any], state: Mapping[str, Any], column: float,
                   delay: float = 0.0, laser_y: float = 1.0) -> tuple[float, float]:
        if alien.get("is_diving"):
            speed = self._dives[int(alien["index"])][0] if self.use_prediction else 0.0
            flight = max(0.0, (float(alien["y"]) - speed * delay - laser_y) / (8.0 + speed))
        else:
            flight = max(0.0, (float(alien["y"]) - laser_y) / 8.0)
            if self.use_prediction:
                for _ in range(2):
                    _, y = self._position(alien, delay + flight, state, column)
                    flight = max(0.0, (y - laser_y) / 8.0)
        x, y = self._position(alien, delay + flight, state, column)
        return x, y

    def _clearance(self, alien: Mapping[str, Any], column: float, escape: int = 0, width: int = 11) -> float:
        # Test all simulated positions, rather than only the ground intercept:
        # collisions use a radius and can happen before the alien reaches y=0.
        speed, target = self._dives[int(alien["index"])]
        x, y = float(alien["x"]), float(alien["y"])
        horizon = min(self.parameters.danger_horizon, max(0.0, (float(alien["y"]) + 0.8) / speed))
        closest = math.inf
        steps = max(1, math.ceil(horizon / self.dt))
        for step in range(steps):
            # In an escape rollout, continue for up to three cells. Otherwise
            # an edge trap can look safer than crossing an unsafe intermediate
            # cell to reach safety before the diver arrives.
            player_x = min(width - 1.0, max(0.0, column + escape * min(step + 1, 3)))
            if y > 3.0:
                target = player_x
            velocity = (target - x) / max(0.1, y / speed)
            velocity = max(-1.5 * speed, min(1.5 * speed, velocity))
            x += velocity * self.dt
            y -= speed * self.dt
            closest = min(closest, math.hypot(x - player_x, y))
        return closest

    def _escape(self, state: Mapping[str, Any], divers: list[Mapping[str, Any]]) -> Action:
        x = float(state["player_x"])
        width = int(state["width"])
        choices: list[tuple[float, Action]] = [(min(self._clearance(a, x) for a in divers), None)]
        for direction, label in ((-1, "WEST"), (1, "EAST")):
            action = {"action": "move", "direction": label}
            if _valid(state, action):
                clearance = min(self._clearance(a, x, escape=direction, width=width) for a in divers)
                choices.append((clearance, action))
        return max(choices, key=lambda item: item[0])[1]

    def _protect_move(self, state: Mapping[str, Any], action: Action) -> Action:
        """Keep aiming from undoing a safe dodge on the following frame."""
        if not self.use_dodge or not action or action.get("action") != "move":
            return action
        divers = [a for a in state.get("aliens", []) if a.get("active", True) and a.get("is_diving")]
        if not divers:
            return action
        x = float(state["player_x"])
        next_x = x + (-1.0 if action["direction"] == "WEST" else 1.0)
        margin = 0.8 + self.parameters.dodge_margin
        def clearance(column: float) -> float:
            return min(self._clearance(a, column) for a in divers)
        if clearance(next_x) >= margin:
            return action
        if clearance(x) >= margin:
            return None
        return self._escape(state, divers)

    def decide(self, state: Mapping[str, Any]) -> Action:
        if state.get("game_over"):
            self._previous = dict(state)
            return None
        signature = self._observation_signature(state)
        if signature == self._signature:
            return None
        self._observe(state)
        self._signature = signature
        action = self._protect_move(state, self._choose(state))
        if action and action.get("action") == "shoot":
            self._last_shot = self.elapsed
        # A shallow copy is enough: observations are not mutated by this policy.
        self._previous = dict(state)
        return action

    def _choose(self, state: Mapping[str, Any]) -> Action:
        aliens = [a for a in state.get("aliens", []) if a.get("active", True)]
        if not aliens:
            return None
        p = self.parameters
        x = float(state["player_x"])
        width = int(state["width"])
        shoot_ready = _valid(state, {"action": "shoot"})
        divers = [a for a in aliens if a.get("is_diving")]

        if self.use_dodge and divers:
            dangerous = [a for a in divers if self._clearance(a, x) < 0.8 + p.dodge_margin]
            if dangerous:
                # A guaranteed short intercept is preferable to giving up a
                # shot, but never try firing beneath the laser's spawn point.
                if shoot_ready and all(
                    float(a["y"]) > 1.25
                    and abs(self._intercept(a, state, x)[0] - x) < min(0.6, p.aim_tolerance)
                    for a in dangerous
                ):
                    return {"action": "shoot"}
                escape = self._escape(state, divers)
                if escape is not None:
                    return escape

        # Downweight aliens that already have a laser on an apparent collision
        # course, so successive shots cover different targets when possible.
        weights: dict[int, float] = {}
        for alien in aliens:
            weight = p.diver_priority if alien.get("is_diving") else 1.0
            for laser in state.get("lasers", []):
                if float(laser["y"]) > float(alien["y"]) + 0.8:
                    continue
                hit_x, hit_y = self._intercept(alien, state, float(laser["x"]), laser_y=float(laser["y"]))
                if hit_y >= float(laser["y"]) - 0.1 and abs(hit_x - float(laser["x"])) < 0.6:
                    weight *= p.covered_weight
                    break
            weights[int(alien["index"])] = weight

        cooldown = 0.0 if shoot_ready else max(0.0, 0.5 - (self.elapsed - self._last_shot))
        utilities: list[tuple[float, float, int]] = []
        for column in range(width):
            delay = max(cooldown, abs(column - x) * self.dt)
            values = []
            for alien in aliens:
                if alien.get("is_diving") and float(alien["y"]) - self._dives[int(alien["index"])][0] * delay < 0.7:
                    continue
                hit_x, hit_y = self._intercept(alien, state, float(column), delay)
                if hit_y < 0.7:
                    continue
                distance = abs(hit_x - column)
                quality = math.exp(-0.5 * (distance / p.aim_tolerance) ** 2)
                values.append(quality * weights[int(alien["index"])])
            quality = max(values, default=0.0) + 0.08 * sum(values)
            utility = quality - p.move_penalty * abs(column - x)
            utilities.append((utility, quality, column))
        best_utility, _, target = max(utilities, key=lambda item: (item[0], -abs(item[2] - x), -item[2]))
        _, current_quality, _ = utilities[int(x)]
        if shoot_ready and current_quality >= p.shoot_threshold and current_quality + p.shot_bias >= best_utility:
            return {"action": "shoot"}
        return _move(state, target)


# Live WebSocket adapters

class PredictiveAgent(BaseAgent):
    """Small transport adapter; training and live play share the same policy."""

    def __init__(
        self,
        server_uri: str = "ws://localhost:8765/ws",
        parameters: PolicyParameters | None = None,
        fps: int = 30,
        use_prediction: bool = True,
        use_dodge: bool = True,
    ) -> None:
        super().__init__(server_uri=server_uri)
        self.policy = PredictivePolicy(
            parameters=parameters, fps=fps,
            use_prediction=use_prediction, use_dodge=use_dodge,
        )
        self._at_initial_state = False

    @staticmethod
    def _is_initial_state(state: dict[str, Any]) -> bool:
        """Recognize an actual game reset, rather than a pause in the lobby."""
        aliens = state.get("aliens", [])
        return (
            state.get("wave") == 1 and state.get("score") == 0
            and state.get("lives") == 3 and not state.get("lasers")
            and len(aliens) == 10
            and all(
                not alien.get("is_diving")
                and alien["x"] == 2.0 + 1.5 * (int(alien["index"]) % 5)
                and alien["y"] == 8.0 + int(alien["index"]) // 5
                for alien in aliens
            )
        )

    async def deliberate(self) -> dict[str, Any] | None:
        if not self.current_state:
            return None
        initial = self._is_initial_state(self.current_state)
        if initial and not self._at_initial_state:
            self.policy.reset()
        self._at_initial_state = initial
        framework = self.current_state.get("_framework", {})
        running = framework.get("state", "RUNNING") == "RUNNING"
        if not running or self.current_state.get("game_over"):
            return None
        return self.policy.decide(self.current_state)


class ScriptedAgent(BaseAgent):
    def __init__(self, server_uri: str = "ws://localhost:8765/ws", fps: int = 30) -> None:
        super().__init__(server_uri=server_uri)
        self.policy = ScriptedPolicy(fps=fps)

    async def deliberate(self) -> dict[str, Any] | None:
        if not self.current_state or self.current_state.get("game_over"):
            return None
        if self.current_state.get("_framework", {}).get("state", "RUNNING") != "RUNNING":
            self.policy.reset()
            return None
        return self.policy.decide(self.current_state)


# Fixed-step evaluation

AGENTS = ("dummy", "scripted", "predictive", "optimized", "no_prediction", "no_dodge")


EPISODE_FIELDS: tuple[str, ...] = (
    "agent", "game_seed", "agent_seed", "score", "waves_cleared", "lives_lost",
    "simulated_seconds", "steps", "truncated", "shots", "kills",
    "decision_ms_mean", "decision_ms_p95", "decision_ms_max", "trace_sha256",
)


TRACE_FIELDS: tuple[str, ...] = (
    "step", "time", "player_x", "score", "wave", "lives", "aliens", "divers",
    "lasers", "action", "direction",
)


class Policy(Protocol):
    def decide(self, state: dict[str, Any]) -> dict[str, Any] | None: ...


class DummyPolicy:
    """Exactly the supplied dummy's valid-actions-plus-idle sampling rule.

    The game always provides nonempty valid_actions while an episode is active,
    so the original agent's legacy fallback is not needed here. Keeping this
    adapter synchronous avoids making a WebSocket dependency part of training.
    """

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def decide(self, state: dict[str, Any]) -> dict[str, Any] | None:
        if state.get("game_over"):
            return None
        choices = [*state.get("valid_actions", []), None]
        return choices[int(self.rng.integers(len(choices)))]


def parse_seeds(value: str) -> list[int]:
    """Accept comma-separated seeds and Python-style end-exclusive ranges."""
    seeds: list[int] = []
    try:
        for part in value.split(","):
            if ":" in part:
                limits = [int(item) for item in part.split(":")]
                if len(limits) != 2 or limits[0] >= limits[1]:
                    raise ValueError("ranges must have start < stop")
                seeds.extend(range(*limits))
            else:
                seeds.append(int(part))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use seeds such as 1,7,12 or 2000:2030 (stop excluded)") from exc
    if not seeds or any(seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError("seeds must be nonnegative, nonempty, and unique")
    return seeds


def create_policy(name: str, *, fps: int, agent_seed: int = 0,
                  parameters: PolicyParameters | None = None) -> Policy:
    if name == "dummy":
        return DummyPolicy(agent_seed)
    if name == "scripted":
        return ScriptedPolicy(fps=fps)
    if name not in AGENTS:
        raise ValueError(f"unknown agent: {name}")
    return PredictivePolicy(
        parameters=parameters if name != "predictive" else None,
        fps=fps,
        use_prediction=name != "no_prediction",
        use_dodge=name != "no_dodge",
    )


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _trace_row(step: int, fps: int, state: dict[str, Any], action: dict[str, Any] | None) -> dict[str, Any]:
    return {
        "step": step, "time": step / fps, "player_x": state["player_x"],
        "score": state["score"], "wave": state["wave"], "lives": state["lives"],
        "aliens": len(state["aliens"]),
        "divers": sum(bool(alien["is_diving"]) for alien in state["aliens"]),
        "lasers": len(state["lasers"]),
        "action": action.get("action", "idle") if action else "idle",
        "direction": action.get("direction", "") if action else "",
    }


def run_episode(name: str, seed: int, *, seconds: float = 120.0, fps: int = 30,
                parameters: PolicyParameters | None = None, agent_seed: int = 0,
                trace_path: str | Path | None = None, record_hash: bool = True,
                measure_latency: bool = True) -> dict[str, Any]:
    """Run one fresh seeded game. Policies never receive the game instance.

    Trace hashes include every public observation and chosen action, but exclude
    wall-clock measurements. Compare them to check a complete deterministic
    replay, rather than merely checking that terminal scores happen to match.
    """
    if fps <= 0 or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("fps and seconds must be positive and finite")
    if seed < 0 or agent_seed < 0:
        raise ValueError("seeds must be nonnegative")
    from server.logic import SpaceInvaders

    game = SpaceInvaders(fps=fps, seed=seed)
    policy = create_policy(name, fps=fps, agent_seed=agent_seed, parameters=parameters)
    state = game.get_state()
    digest = hashlib.sha256()
    if record_hash:
        digest.update(_canonical({"fps": fps, "initial_state": state}))
    decisions_ns: list[int] = []
    shots = kills = steps = 0
    trace_stream = None
    try:
        writer = None
        if trace_path is not None:
            path = Path(trace_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            trace_stream = path.open("w", newline="", encoding="utf-8")
            writer = csv.DictWriter(trace_stream, fieldnames=TRACE_FIELDS)
            writer.writeheader()
            writer.writerow(_trace_row(0, fps, state, None))
        for step in range(1, math.ceil(seconds * fps) + 1):
            start = time.perf_counter_ns() if measure_latency else 0
            action = policy.decide(state)
            if measure_latency:
                decisions_ns.append(time.perf_counter_ns() - start)
            if action is not None:
                if action not in state["valid_actions"]:
                    raise ValueError(f"{name} chose an illegal action at step {step}: {action}")
                if action["action"] == "move":
                    game.move_player(action["direction"])
                elif action["action"] == "shoot":
                    game.shoot_laser()
                    shots += 1
            game.update(1.0 / fps)
            next_state = game.get_state()
            if next_state["wave"] > state["wave"]:
                kills += len(state["aliens"])
            else:
                kills += max(0, len(state["aliens"]) - len(next_state["aliens"]))
            if record_hash:
                digest.update(_canonical({"step": step, "action": action, "state": next_state}))
            if writer is not None:
                writer.writerow(_trace_row(step, fps, next_state, action))
            steps = step
            state = next_state
            if state["game_over"]:
                break
    finally:
        if trace_stream is not None:
            trace_stream.close()
    latencies = np.asarray(decisions_ns, dtype=float) / 1_000_000
    return {
        "agent": name, "game_seed": seed, "agent_seed": agent_seed,
        "score": int(state["score"]), "waves_cleared": int(state["wave"] - 1),
        "lives_lost": int(3 - state["lives"]), "simulated_seconds": steps / fps,
        "steps": steps, "truncated": not bool(state["game_over"]),
        "shots": shots, "kills": kills,
        "decision_ms_mean": float(latencies.mean()) if len(latencies) else 0.0,
        "decision_ms_p95": float(np.percentile(latencies, 95)) if len(latencies) else 0.0,
        "decision_ms_max": float(latencies.max()) if len(latencies) else 0.0,
        "trace_sha256": digest.hexdigest() if record_hash else "",
    }


def environment_manifest() -> dict[str, Any]:
    versions: dict[str, str | None] = {}
    for name in ("numpy", "websockets", "ai-game-framework"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    root = Path(__file__).resolve().parents[1]
    sources = [root / "server" / "logic.py", Path(__file__).resolve()]
    return {
        "python": platform.python_version(), "platform": platform.platform(), "packages": versions,
        "source_sha256": {str(path.relative_to(root)).replace("\\", "/"):
                          hashlib.sha256(path.read_bytes()).hexdigest() for path in sources if path.exists()},
        "protocol": "fresh game; public get_state only; <=1 legal action then update(1/fps) per tick",
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["agent"]].append(row)
    summary: dict[str, Any] = {}
    for name, episodes in grouped.items():
        metrics = {}
        for metric in ("score", "waves_cleared", "lives_lost", "simulated_seconds", "kills", "shots",
                       "decision_ms_mean"):
            values = [float(row[metric]) for row in episodes]
            metrics[metric] = {
                "mean": statistics.mean(values), "std": statistics.stdev(values) if len(values) > 1 else 0.0,
                "median": statistics.median(values), "min": min(values), "max": max(values),
            }
        summary[name] = {"episodes": len(episodes), "truncation_rate": statistics.mean(
            bool(row["truncated"]) for row in episodes), "metrics": metrics}
    return summary


# Cross-entropy parameter optimization

HISTORY_FIELDS: tuple[str, ...] = (
    "generation", "evaluations", "train_mean", "train_std", "validation_mean",
    "validation_std", "best_validation_mean", "selected", "parameters_json",
)


def evaluate_parameters(parameters: PolicyParameters, seeds: list[int], *,
                        seconds: float, fps: int) -> dict[str, float]:
    rows = [run_episode("optimized", seed, seconds=seconds, fps=fps, parameters=parameters,
                        record_hash=False, measure_latency=False) for seed in seeds]
    scores = [float(row["score"]) for row in rows]
    return {"mean": statistics.mean(scores), "std": statistics.stdev(scores) if len(scores) > 1 else 0.0,
            "waves": statistics.mean(row["waves_cleared"] for row in rows),
            "lives_lost": statistics.mean(row["lives_lost"] for row in rows)}


def _rank(metrics: dict[str, float]) -> tuple[float, float, float]:
    # Score is the objective. Extra metrics only break exact score ties.
    return metrics["mean"], -metrics["lives_lost"], metrics["waves"]


def optimize(*, generations: int = 6, population: int = 12, train_seeds: list[int] | None = None,
             validation_seeds: list[int] | None = None, seconds: float = 60.0, fps: int = 30,
             seed: int = 42, output: str | Path = "models/optimized.json",
             elite_fraction: float = 0.25, overwrite: bool = False) -> dict[str, Any]:
    train_seeds = list(range(8)) if train_seeds is None else list(train_seeds)
    validation_seeds = list(range(1000, 1004)) if validation_seeds is None else list(validation_seeds)
    if not train_seeds or not validation_seeds or set(train_seeds) & set(validation_seeds):
        raise ValueError("training and validation seeds must be nonempty and disjoint")
    if any(value < 0 for value in [*train_seeds, *validation_seeds, seed]):
        raise ValueError("seeds must be nonnegative")
    if len(set(train_seeds)) != len(train_seeds) or len(set(validation_seeds)) != len(validation_seeds):
        raise ValueError("duplicate seeds are not allowed")
    if generations < 1 or population < 4 or not 0 < elite_fraction <= 0.5:
        raise ValueError("generations >= 1, population >= 4, and 0 < elite_fraction <= 0.5 are required")
    if fps <= 0 or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("fps and seconds must be positive and finite")
    output = Path(output)
    if output.exists() and not overwrite:
        raise FileExistsError(f"{output} exists; choose another output or use --overwrite")
    output.parent.mkdir(parents=True, exist_ok=True)
    history_path = output.with_suffix(".history.csv")
    manifest_path = output.with_suffix(".manifest.json")
    rng = np.random.default_rng(seed)
    names = list(SEARCH_SPACE)
    bounds = np.asarray([SEARCH_SPACE[name] for name in names], dtype=float)
    lows, spans = bounds[:, 0], bounds[:, 1] - bounds[:, 0]
    default = PolicyParameters()
    defaults = default.to_dict()
    mean = (np.asarray([defaults[name] for name in names]) - lows) / spans
    deviation = np.full(len(names), 0.25)
    incumbent_vector = mean.copy()
    best_parameters = default
    baseline_train = evaluate_parameters(default, train_seeds, seconds=seconds, fps=fps)
    baseline_validation = evaluate_parameters(default, validation_seeds, seconds=seconds, fps=fps)
    best_validation = baseline_validation
    best_train = baseline_train
    best_generation = 0
    evaluations = len(train_seeds) + len(validation_seeds)
    config = {
        "method": "cross_entropy", "optimizer_seed": seed, "generations": generations,
        "population": population, "elite_fraction": elite_fraction, "fps": fps, "seconds": seconds,
        "train_seeds": train_seeds, "validation_seeds": validation_seeds,
        "selection": "highest validation mean score; ties prefer fewer lives lost, then more waves",
        "training_objective": "mean score; ties prefer fewer lives lost, then more waves",
        "search_space": SEARCH_SPACE, "initial_std_normalized": 0.25,
        "minimum_std_normalized": 0.025, "update_smoothing": 0.6,
    }
    manifest_path.write_text(json.dumps(environment_manifest() | config, indent=2) + "\n", encoding="utf-8")

    def save_best() -> dict[str, Any]:
        model = {
            "schema_version": 1, "parameters": best_parameters.to_dict(),
            "training": config | {"selected_generation": best_generation, "episode_evaluations": evaluations},
            "baseline": {"train": baseline_train, "validation": baseline_validation},
            "selected": {"train": best_train, "validation": best_validation},
            "note": "Selected using validation only. Evaluate on separate untouched test seeds.",
        }
        temporary = output.with_suffix(output.suffix + ".tmp")
        temporary.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output)
        return model

    def history_row(generation: int, train: dict[str, float], validation: dict[str, float],
                    parameters: PolicyParameters, selected: bool) -> dict[str, Any]:
        return {
            "generation": generation, "evaluations": evaluations,
            "train_mean": train["mean"], "train_std": train["std"],
            "validation_mean": validation["mean"], "validation_std": validation["std"],
            "best_validation_mean": best_validation["mean"], "selected": selected,
            "parameters_json": json.dumps(parameters.to_dict(), sort_keys=True),
        }

    with history_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        writer.writerow(history_row(0, baseline_train, baseline_validation, default, True))
        stream.flush()
        save_best()
        print(f"generation=0 train={baseline_train['mean']:.2f} validation={baseline_validation['mean']:.2f}",
              flush=True)
        for generation in range(1, generations + 1):
            samples = np.clip(rng.normal(mean, deviation, size=(population, len(names))), 0.0, 1.0)
            samples[0] = incumbent_vector  # Never drop the best previously evaluated training candidate.
            samples[1] = mean
            candidates = []
            for index, vector in enumerate(samples):
                values = dict(defaults)
                values.update(dict(zip(names, (lows + vector * spans).tolist())))
                parameters = PolicyParameters.from_dict(values)
                metrics = evaluate_parameters(parameters, train_seeds, seconds=seconds, fps=fps)
                evaluations += len(train_seeds)
                candidates.append((metrics, parameters, vector))
                print(f"generation={generation} candidate={index + 1}/{population} train={metrics['mean']:.2f}",
                      flush=True)
            candidates.sort(key=lambda item: _rank(item[0]), reverse=True)
            elite_count = max(2, math.ceil(population * elite_fraction))
            elites = np.asarray([item[2] for item in candidates[:elite_count]])
            mean = 0.4 * mean + 0.6 * elites.mean(axis=0)
            deviation = np.maximum(0.025, 0.4 * deviation + 0.6 * elites.std(axis=0))
            train, parameters, incumbent_vector = candidates[0]
            validation = evaluate_parameters(parameters, validation_seeds, seconds=seconds, fps=fps)
            evaluations += len(validation_seeds)
            selected = _rank(validation) > _rank(best_validation)
            if selected:
                best_parameters, best_validation, best_train = parameters, validation, train
                best_generation = generation
            writer.writerow(history_row(generation, train, validation, parameters, selected))
            stream.flush()
            save_best()
            print(f"generation={generation} train={train['mean']:.2f} validation={validation['mean']:.2f} "
                  f"best_validation={best_validation['mean']:.2f} selected={selected}", flush=True)
    print(f"Saved {output} and {history_path}")
    return save_best()


# Command-line interface

LIVE_AGENTS = {
    "cem": ("agents.cem_agent", "models/current.json"),
    "current": ("agents.cem_agent", "models/current.json"),
    "evolutionary": ("agents.evolutionary_agent", "models/evolutionary.json"),
    "reinforcement": ("agents.reinforcement_agent", "models/reinforcement.json"),
}


def _ensure_port_available(host: str, port: int) -> None:
    """Fail before spawning if an existing server already owns this port."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as probe:
        if os.name == "nt":
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            probe.bind((host, port))
        except OSError as exc:
            raise RuntimeError(f"Cannot start a new server on {host}:{port}: port unavailable") from exc


def _wait_for_server(server: subprocess.Popen, url: str, timeout: float) -> None:
    """Wait for the framework's health endpoint, checking child failures too."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"Game server exited during startup (code {server.returncode})")
        try:
            with urllib.request.urlopen(url, timeout=0.3) as response:
                health = json.load(response)
            if health.get("game_loaded"):
                return
        except (OSError, ValueError, urllib.error.URLError):
            pass
        time.sleep(0.05)
    raise RuntimeError(f"Game server did not become ready within {timeout:g} seconds")


def _stop_process(process: subprocess.Popen | None) -> None:
    """Terminate only the child started by this launcher and reap it."""
    if process is None or process.poll() is not None:
        return
    if os.name == "nt":
        # A Windows venv executable can own a second interpreter process.
        # Stop the owned tree while the wrapper PID still exists.
        taskkill = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "taskkill.exe")
        result = subprocess.run([taskkill, "/PID", str(process.pid), "/T", "/F"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                creationflags=subprocess.CREATE_NO_WINDOW, check=False)
        if result.returncode == 0:
            process.wait(timeout=5)
            return
    try:
        process.terminate()
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def _enable_console_interrupts() -> Any:
    """Restore Ctrl+C when a Windows parent starts with interrupts ignored."""
    if os.name != "nt":
        return None
    import ctypes

    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    ctypes.windll.kernel32.SetConsoleCtrlHandler(None, False)
    return previous


def launch_game(agent: str = "cem", *, seed: int = 7, fps: int = 30,
                host: str = "127.0.0.1", port: int = 8765, delay: float = 1.0,
                startup_timeout: float = 10.0, params: str | Path | None = None) -> None:
    """Start the original server, then the chosen agent; Ctrl+C stops both."""
    if agent not in LIVE_AGENTS:
        raise ValueError(f"Unknown live agent: {agent}")
    if fps <= 0 or seed < 0 or not 1 <= port <= 65535:
        raise ValueError("fps must be positive, seed nonnegative, and port between 1 and 65535")
    if not math.isfinite(delay) or delay < 0 or not math.isfinite(startup_timeout) or startup_timeout <= 0:
        raise ValueError("delay must be nonnegative and startup-timeout positive and finite")
    root = Path(__file__).resolve().parents[1]
    module, default_params = LIVE_AGENTS[agent]
    checkpoint = Path(params) if params is not None else root / default_params
    if not checkpoint.is_absolute():
        checkpoint = root / checkpoint
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}. Train this agent first.")
    _ensure_port_available(host, port)
    connection_host = "127.0.0.1" if host == "0.0.0.0" else "::1" if host == "::" else host
    authority = f"[{connection_host}]" if ":" in connection_host else connection_host
    viewer = f"http://{authority}:{port}/"
    server_command = [sys.executable, "-B", "-m", "server.server", "--host", host,
                      "--port", str(port), "--seed", str(seed), "--fps", str(fps)]
    agent_command = [sys.executable, "-B", "-m", module, "live", "--params", str(checkpoint),
                     "--fps", str(fps), "--uri", f"ws://{authority}:{port}/ws"]
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    previous_interrupt_handler = _enable_console_interrupts()
    server = player = None
    try:
        print(f"Starting server; viewer: {viewer}", flush=True)
        server = subprocess.Popen(server_command, cwd=str(root), creationflags=creationflags)
        time.sleep(delay)
        _wait_for_server(server, viewer + "health", startup_timeout)
        print(f"Starting {agent} agent after {delay:g} second(s). Press Ctrl+C to stop both.", flush=True)
        player = subprocess.Popen(agent_command, cwd=str(root), creationflags=creationflags)
        while True:
            server_code = server.poll()
            player_code = player.poll()
            if server_code is not None:
                raise RuntimeError(f"Game server exited unexpectedly (code {server_code})")
            if player_code is not None:
                if player_code != 0:
                    raise RuntimeError(f"Agent exited with code {player_code}")
                return
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\nStopping agent and server.", flush=True)
    finally:
        _stop_process(player)
        _stop_process(server)
        if previous_interrupt_handler is not None:
            signal.signal(signal.SIGINT, previous_interrupt_handler)


def _check_evaluation_seeds(path: Path, seeds: list[int]) -> None:
    """Keep trained checkpoints separate from their training and validation games."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if "training" not in payload:
        return
    training = payload["training"]
    is_training_object = isinstance(training, dict)
    if not is_training_object:
        raise ValueError("checkpoint training metadata must be a JSON object")
    used_seeds: set[int] = set()
    for field in ("train_seeds", "validation_seeds"):
        recorded = training.get(field)
        error = f"checkpoint training.{field} must be a nonempty list of unique nonnegative integer seeds"
        if not isinstance(recorded, list) or not recorded:
            raise ValueError(error)
        if (any(not isinstance(seed, int) or isinstance(seed, bool) or seed < 0 for seed in recorded)
                or len(set(recorded)) != len(recorded)):
            raise ValueError(error)
        used_seeds.update(recorded)
    overlap = used_seeds & set(seeds)
    if overlap:
        raise ValueError(f"evaluation seeds overlap training/validation: {sorted(overlap)}")


def _evaluate(args: argparse.Namespace) -> None:
    if len(args.agents) != len(set(args.agents)):
        raise ValueError("each agent must be listed once")
    if args.agent_seed < 0 or args.fps <= 0 or not math.isfinite(args.seconds) or args.seconds <= 0:
        raise ValueError("agent-seed must be nonnegative; fps and seconds must be positive")
    uses_parameters = any(name in args.agents for name in ("optimized", "no_prediction", "no_dodge"))
    if uses_parameters and args.params is None:
        raise ValueError("--params is required for optimized and ablation agents")
    try:
        parameters = load_parameters(args.params) if args.params else None
        if uses_parameters and args.params is not None:
            _check_evaluation_seeds(args.params, args.seeds)
    except (OSError, ValueError, TypeError) as exc:
        raise ValueError(str(exc))
    args.output.mkdir(parents=True, exist_ok=True)
    episodes_path = args.output / "episodes.csv"
    if episodes_path.exists() and not args.overwrite:
        raise ValueError(f"{episodes_path} already exists; choose another output or pass --overwrite")
    manifest = environment_manifest() | {
        "agents": args.agents, "game_seeds": args.seeds, "base_agent_seed": args.agent_seed,
        "agent_seed_rule": "base_agent_seed + game_seed", "fps": args.fps, "seconds": args.seconds,
        "parameters": parameters.to_dict() if parameters else None,
        "seed_role": "evaluation; keep these seeds outside training and validation",
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    rows = []
    with episodes_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=EPISODE_FIELDS)
        writer.writeheader()
        for name in args.agents:
            for seed in args.seeds:
                trace = args.trace_dir / f"{name}_{seed}.csv" if args.trace_dir else None
                row = run_episode(name, seed, seconds=args.seconds, fps=args.fps, parameters=parameters,
                                  agent_seed=args.agent_seed + seed, trace_path=trace)
                rows.append(row)
                writer.writerow(row)
                stream.flush()
                print(f"{name:14s} seed={seed:5d} score={row['score']:5d} "
                      f"waves={row['waves_cleared']:3d} lives_lost={row['lives_lost']} "
                      f"seconds={row['simulated_seconds']:.1f}", flush=True)
    summary = summarize(rows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {episodes_path}")


def _compare_agents(args: argparse.Namespace) -> None:
    """Evaluate the three independent policies under one unchanged game protocol."""
    from importlib import import_module

    if len(args.agents) != len(set(args.agents)):
        raise ValueError("each agent must be listed once")
    if args.agent_seed < 0 or not math.isfinite(args.seconds) or args.seconds <= 0:
        raise ValueError("agent-seed must be nonnegative and seconds positive and finite")
    args.output.mkdir(parents=True, exist_ok=True)
    episodes_path = args.output / "episodes.csv"
    if episodes_path.exists() and not args.overwrite:
        raise FileExistsError(f"{episodes_path} exists; choose another output or use --overwrite")

    choices = {
        "dummy": (None, "dummy", None),
        "scripted": (None, "scripted", None),
        "current": (None, "optimized", args.current_params),
        "evolutionary": ("agents.evolutionary_agent", "optimized", args.evolutionary_params),
        "reinforcement": ("agents.reinforcement_agent", "reinforcement", args.reinforcement_params),
    }
    runners = {}
    checkpoints = {}
    source_files = {Path(__file__).resolve(), Path(__file__).resolve().parents[1] / "server" / "logic.py"}
    for name in args.agents:
        module_name, policy_name, path = choices[name]
        module = import_module(module_name) if module_name else sys.modules[__name__]
        parameters = module.load_parameters(path) if path else None
        if path:
            payload = json.loads(path.read_text(encoding="utf-8"))
            training = payload.get("training", {})
            used_seeds = set(training.get("train_seeds", [])) | set(training.get("validation_seeds", []))
            overlap = used_seeds & set(args.seeds)
            if overlap:
                raise ValueError(f"{name}: test seeds overlap training/validation: {sorted(overlap)}")
            checkpoints[name] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                 "training": training}
        runners[name] = (module.run_episode, policy_name, parameters)
        module_file = module.__file__
        if module_file is None:
            raise ValueError(f"{name}: agent module has no source file")
        source_files.add(Path(module_file).resolve())

    root = Path(__file__).resolve().parents[1]
    manifest = environment_manifest() | {
        "agents": args.agents, "game_seeds": args.seeds, "fps": args.fps, "seconds": args.seconds,
        "base_agent_seed": args.agent_seed, "agent_seed_rule": "base_agent_seed + game_seed",
        "checkpoints": checkpoints, "seed_role": "held-out comparison, excluded from selection",
        "trace_seed": args.seeds[0] if args.trace_dir else None,
        "source_sha256": {str(path.relative_to(root)).replace("\\", "/"):
                          hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(source_files)},
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    rows = []
    with episodes_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=EPISODE_FIELDS)
        writer.writeheader()
        for name in args.agents:
            run, policy_name, parameters = runners[name]
            for seed in args.seeds:
                trace = args.trace_dir / f"{name}_{seed}.csv" if args.trace_dir and seed == args.seeds[0] else None
                row = run(policy_name, seed, seconds=args.seconds, fps=args.fps, parameters=parameters,
                          agent_seed=args.agent_seed + seed, trace_path=trace)
                row["agent"] = name
                rows.append(row)
                writer.writerow(row)
                stream.flush()
                print(f"{name:14s} seed={seed:5d} score={row['score']:5d} "
                      f"waves={row['waves_cleared']:3d} lives_lost={row['lives_lost']} "
                      f"seconds={row['simulated_seconds']:.1f}", flush=True)
    (args.output / "summary.json").write_text(json.dumps(summarize(rows), indent=2) + "\n", encoding="utf-8")
    print(f"Saved {episodes_path}")


def read_study_protocol(path: Path) -> dict[str, Any]:
    """Validate the declared extension before training or exposing test results."""
    protocol = json.loads(path.read_text(encoding="utf-8"))
    training = protocol["rl_training"]
    train, validation, test = (set(training["train_seeds"]), set(training["validation_seeds"]),
                               set(protocol["test_game_seeds"]))
    if not all((train, validation, test)) or train & validation or (train | validation) & test:
        raise ValueError("study training, validation and test seeds must be nonempty and disjoint")
    if test & set(protocol.get("historical_test_seeds_excluded", [])):
        raise ValueError("the extension must use new test seeds")
    for values in (training["train_seeds"], training["validation_seeds"],
                   protocol["test_game_seeds"], protocol["training_seeds"]):
        if len(values) != len(set(values)) or any(not isinstance(v, int) or v < 0 for v in values):
            raise ValueError("study seeds must be unique nonnegative integers")
    if protocol["fps"] <= 0 or training["episodes"] <= 0 or training["validate_every"] <= 0:
        raise ValueError("study frame rate and training budgets must be positive")
    names = [condition["name"] for condition in protocol["rl_conditions"]]
    if len(names) != len(set(names)) or "reinforcement" not in names:
        raise ValueError("study conditions must be unique and include the full RL reference")
    for condition in protocol["rl_conditions"]:
        if not condition["name"].replace("_", "").isalnum():
            raise ValueError("invalid study condition name")
    for family, checkpoints in protocol["original_checkpoints"].items():
        if family not in ("current", "evolutionary", "reinforcement"):
            raise ValueError("unknown original study family")
        for checkpoint in checkpoints.values():
            metadata = json.loads(Path(checkpoint).read_text(encoding="utf-8")).get("training", {})
            if test & (set(metadata.get("train_seeds", [])) | set(metadata.get("validation_seeds", []))):
                raise ValueError("study test seeds overlap an original checkpoint's training/validation")
    for checkpoint, expected in protocol.get("original_model_sha256", {}).items():
        if hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() != expected:
            raise ValueError(f"published checkpoint changed: {checkpoint}")
    return protocol


def _study_train_job(job: dict[str, Any]) -> str:
    from contextlib import redirect_stdout

    from agents.reinforcement_agent import train

    settings = dict(job["settings"])
    output, log = Path(settings["output"]), Path(job["log"])
    log.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"{output}: use a new study model directory")
    with log.open("w", encoding="utf-8") as stream, redirect_stdout(stream):
        train(**settings)
    return str(output)


def _study_episode(job: dict[str, Any]) -> dict[str, Any]:
    from importlib import import_module

    condition = job["condition"]
    family = condition if condition in ("current", "evolutionary") else "reinforcement"
    module = import_module({"current": "agents.cem_agent", "evolutionary": "agents.evolutionary_agent",
                            "reinforcement": "agents.reinforcement_agent"}[family])
    parameters = module.load_parameters(job["checkpoint"])
    row = module.run_episode("reinforcement" if family == "reinforcement" else "optimized", job["game_seed"],
                             seconds=job["seconds_limit"], fps=job["fps"], parameters=parameters,
                             agent_seed=job["game_seed"], measure_latency=False,
                             trace_path=Path(job["trace"]) if job.get("trace") else None)
    return (row | {name: job[name] for name in ("phase", "condition", "training_seed", "seconds_limit")}
            | {"agent": condition})


def validate_study_checkpoint(settings: dict[str, Any]) -> dict[str, Any]:
    """Reject interrupted runs and configuration drift before any test episode."""
    path = Path(settings["output"])
    payload = json.loads(path.read_text(encoding="utf-8"))
    manifest = json.loads(path.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    with path.with_suffix(".history.csv").open(newline="", encoding="utf-8") as stream:
        history = list(csv.DictReader(stream))
    elapsed = manifest.get("wall_seconds", 0)
    if not history or int(history[-1]["episode"]) != settings["episodes"] or not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError(f"{path}: training is incomplete")
    metadata = payload["training"]
    for name in ("episodes", "train_seeds", "validation_seeds", "seconds", "fps", "alpha", "gamma",
                 "shaping_weight", "prediction", "validate_every", "seed"):
        key = {"validate_every": "validation_every", "seed": "optimizer_seed"}.get(name, name)
        if metadata.get(key) != settings[name] or manifest.get(key) != settings[name]:
            raise ValueError(f"{path}: checkpoint configuration differs from the protocol: {name}")
    if int(history[-1]["environment_steps"]) != metadata["environment_steps"]:
        raise ValueError(f"{path}: checkpoint and final history step counts disagree")
    expected_validations = len(settings["validation_seeds"]) * (
        1 + math.ceil(settings["episodes"] / settings["validate_every"]))
    if metadata["validation_episode_evaluations"] != expected_validations:
        raise ValueError(f"{path}: validation budget differs from the protocol")
    for source, expected in manifest["source_sha256"].items():
        if hashlib.sha256(Path(source).read_bytes()).hexdigest() != expected:
            raise ValueError(f"{path}: training source changed: {source}")
    return payload


def summarize_study(rows: list[dict[str, Any]], protocol: dict[str, Any]) -> dict[str, Any]:
    """Keep game variability separate from the three independent training runs."""
    expected = set()
    for family, paths in protocol["original_checkpoints"].items():
        for seed in paths:
            expected.update(("replicas", family, int(seed), game) for game in protocol["test_game_seeds"])
        expected.update(("long_horizon", family, protocol["selected_training_seeds"][family], game)
                        for game in protocol["test_game_seeds"])
    for condition in protocol["rl_conditions"]:
        expected.update(("rl_ablation", condition["name"], seed, game)
                        for seed in protocol["training_seeds"] for game in protocol["test_game_seeds"])
    actual = [(row["phase"], row["condition"], int(row["training_seed"]), int(row["game_seed"])) for row in rows]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError("study contains missing, duplicated or undeclared episodes")
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["phase"], row["condition"]].append(row)
    conditions = []
    for (phase, condition), values in sorted(groups.items()):
        seeds = sorted({int(row["training_seed"]) for row in values})
        metrics = {}
        for field in ("score", "waves_cleared", "lives_lost", "simulated_seconds"):
            run_values = [[float(row[field]) for row in values if int(row["training_seed"]) == seed] for seed in seeds]
            means = [statistics.mean(sample) for sample in run_values]
            metrics[field] = {"mean": statistics.mean(means), "training_means": means,
                              "std_between_training_means": statistics.stdev(means) if len(means) > 1 else 0.0,
                              "game_std_per_training_run": [statistics.stdev(sample) if len(sample) > 1 else 0.0
                                                            for sample in run_values]}
        conditions.append({"phase": phase, "condition": condition, "training_seeds": seeds,
                           "episodes": len(values), "metrics": metrics,
                           "reached_limit_rate": statistics.mean(
                               str(row["truncated"]).lower() == "true" for row in values)})
    settings = protocol["inference"]
    count, seed = settings["bootstrap_resamples"], settings["bootstrap_seed"]

    def interval(differences: np.ndarray, crossed: bool = False) -> list[float]:
        rng = np.random.default_rng(seed)
        if crossed:
            # Matched training seeds and game seeds are two crossed factors.
            train_index = rng.integers(differences.shape[0], size=(count, differences.shape[0]))
            game_index = rng.integers(differences.shape[1], size=(count, differences.shape[1]))
            samples = differences[train_index[:, :, None], game_index[:, None, :]].mean(axis=(1, 2))
        else:
            index = rng.integers(len(differences), size=(count, len(differences)))
            samples = differences[index].mean(axis=1)
        return np.quantile(samples, [0.025, 0.975]).tolist()

    def paired(phase: str, condition: str, training_seed: int) -> dict[int, float]:
        values = [row for row in groups[phase, condition] if int(row["training_seed"]) == training_seed]
        result = {int(row["game_seed"]): float(row["score"]) for row in values}
        if len(result) != len(values) or set(result) != set(protocol["test_game_seeds"]):
            raise ValueError(f"incomplete or duplicated game pairs: {phase}/{condition}/{training_seed}")
        return result

    selected_differences = []
    for phase in ("replicas", "long_horizon"):
        current = paired(phase, "current", protocol["selected_training_seeds"]["current"])
        evolutionary = paired(phase, "evolutionary", protocol["selected_training_seeds"]["evolutionary"])
        differences = np.array([evolutionary[s] - current[s] for s in sorted(current)])
        selected_differences.append({"phase": phase, "seconds_limit": protocol["phases"][phase]["seconds"],
                                     "comparison": "evolutionary-current", "mean": float(differences.mean()),
                                     "ci95": interval(differences), "n_game_seeds": len(differences)})
    rl_differences = []
    for condition in protocol["rl_conditions"]:
        name = condition["name"]
        if name == "reinforcement":
            continue
        differences = []
        for training_seed in protocol["training_seeds"]:
            full = paired("rl_ablation", "reinforcement", training_seed)
            variant = paired("rl_ablation", name, training_seed)
            differences.append([variant[s] - full[s] for s in sorted(full)])
        array = np.array(differences)
        rl_differences.append({"condition": name, "reference": "reinforcement", "mean": float(array.mean()),
                               "ci95": interval(array, crossed=True), "training_seeds": protocol["training_seeds"],
                               "n_game_seeds": array.shape[1]})
    return {"bootstrap": {"resamples": count, "seed": seed,
                           "method": "paired percentile bootstrap; RL crosses matched training and game seeds",
                           "caution": ("conditional selected-policy CIs; RL uses only three training seeds and "
                                       "four exploratory contrasts, without multiplicity correction")},
            "conditions": conditions, "selected_policy_differences": selected_differences,
            "rl_paired_differences": rl_differences}


def _run_study(args: argparse.Namespace) -> None:
    """Run the predeclared extension without replacing deployment checkpoints."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    if args.workers < 1:
        raise ValueError("workers must be positive")
    protocol = read_study_protocol(args.protocol)
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_hash = hashlib.sha256(args.protocol.read_bytes()).hexdigest()
    protocol_copy = args.output / "protocol.json"
    if protocol_copy.resolve() != args.protocol.resolve():
        if protocol_copy.exists() and protocol_copy.read_bytes() != args.protocol.read_bytes():
            raise ValueError("output directory contains a different study protocol")
        protocol_copy.write_bytes(args.protocol.read_bytes())
    plan_path = args.output / "training_plan.json"
    if plan_path.exists():
        previous_plan = json.loads(plan_path.read_text(encoding="utf-8"))
        if previous_plan["protocol_sha256"] != protocol_hash:
            raise ValueError("study protocol changed after training was declared")
    model_dir = args.model_output or Path(protocol["output_models"])
    training_jobs = []
    for condition in protocol["rl_conditions"]:
        for seed in protocol["training_seeds"]:
            path = model_dir / f"{condition['name']}_seed{seed}.json"
            settings = protocol["rl_training"] | {
                key: condition[key] for key in ("alpha", "shaping_weight", "prediction")}
            settings |= {"seed": seed, "fps": protocol["fps"], "output": str(path)}
            training_jobs.append({"settings": settings, "condition": condition["name"],
                                  "log": str(args.output / "logs" / f"train_{path.stem}.log")})
    if args.stage in ("all", "train"):
        # Preflight every target before starting any work.
        if any(Path(job["settings"]["output"]).exists() for job in training_jobs):
            raise FileExistsError("study training outputs exist; use a new model directory in a new protocol")
        (args.output / "training_plan.json").write_text(
            json.dumps({"protocol_sha256": protocol_hash, "jobs": training_jobs}, indent=2) + "\n", encoding="utf-8")
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(_study_train_job, job) for job in training_jobs]
            for future in as_completed(futures):
                print(f"Completed training: {future.result()}", flush=True)
    if args.stage in ("all", "evaluate"):
        episodes_path = args.output / "episodes.csv"
        if episodes_path.exists():
            raise FileExistsError(f"{episodes_path}: choose a new output directory")
        runs = []
        for job in training_jobs:
            payload = validate_study_checkpoint(job["settings"])
            path = Path(job["settings"]["output"])
            run_manifest = json.loads(path.with_suffix(".manifest.json").read_text(encoding="utf-8"))
            runs.append({"condition": job["condition"], "seed": job["settings"]["seed"], "checkpoint": str(path),
                         "selected_episode": payload["training"]["selected_episode"],
                         "validation": payload["selected"]["validation"],
                         "environment_steps": payload["training"]["environment_steps"],
                         "validation_episode_evaluations": payload["training"]["validation_episode_evaluations"],
                         "wall_seconds": run_manifest["wall_seconds"]})
        selections = {}
        for condition in protocol["rl_conditions"]:
            candidates = [run for run in runs if run["condition"] == condition["name"]]
            selections[condition["name"]] = max(candidates, key=lambda run: _rank(run["validation"]))["seed"]
        (args.output / "training_summary.json").write_text(json.dumps({"runs": runs,
            "validation_selected_training_seeds": selections, "deployment_models_replaced": False,
            "total_training_episodes": len(runs) * protocol["rl_training"]["episodes"],
            "total_training_environment_steps": sum(run["environment_steps"] for run in runs),
            "total_validation_episode_evaluations": sum(run["validation_episode_evaluations"] for run in runs)
        }, indent=2) + "\n", encoding="utf-8")
        jobs = []
        checkpoints = {}

        def add(phase: str, condition: str, seed: int, path: str) -> None:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
            metadata = payload.get("training", {})
            used = set(metadata.get("train_seeds", [])) | set(metadata.get("validation_seeds", []))
            if used & set(protocol["test_game_seeds"]):
                raise ValueError(f"{path}: test seeds overlap training/validation")
            checkpoints[path] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            seconds = protocol["phases"][phase]["seconds"]
            for game_seed in protocol["test_game_seeds"]:
                trace = (args.output / "traces" / f"{condition}_{phase}_{game_seed}.csv"
                         if phase == "long_horizon" and game_seed == protocol["test_game_seeds"][0] else None)
                jobs.append({"phase": phase, "condition": condition, "training_seed": seed, "checkpoint": path,
                             "game_seed": game_seed, "seconds_limit": seconds, "fps": protocol["fps"],
                             "trace": str(trace) if trace else None})

        for family, paths in protocol["original_checkpoints"].items():
            for seed, path in paths.items():
                add("replicas", family, int(seed), path)
            selected = str(protocol["selected_training_seeds"][family])
            add("long_horizon", family, int(selected), paths[selected])
        for job in training_jobs:
            add("rl_ablation", job["condition"], job["settings"]["seed"], job["settings"]["output"])
        if len(jobs) != protocol["expected_test_episodes"]:
            raise ValueError("study job count differs from the declared protocol")
        manifest = environment_manifest() | {"protocol_path": str(args.protocol), "protocol_sha256": protocol_hash,
                                             "checkpoints": checkpoints, "workers": args.workers,
                                             "latency_measurement": False, "evaluation_plan": jobs,
                                             "note": ("All checkpoints frozen before test; "
                                                      "deployment models are unchanged.")}
        for source in ("agents/evolutionary_agent.py", "agents/reinforcement_agent.py"):
            manifest["source_sha256"][source] = hashlib.sha256(Path(source).read_bytes()).hexdigest()
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        fields = [*EPISODE_FIELDS, "phase", "condition", "training_seed", "seconds_limit"]
        with episodes_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                # map preserves the predeclared ordering regardless of worker timing.
                for index, row in enumerate(pool.map(_study_episode, jobs), start=1):
                    writer.writerow(row)
                    stream.flush()
                    if index % 30 == 0:
                        print(f"Evaluated {index}/{len(jobs)} episodes", flush=True)
    if args.stage in ("all", "evaluate", "analyze"):
        evaluation_manifest = json.loads((args.output / "manifest.json").read_text(encoding="utf-8"))
        if evaluation_manifest["protocol_sha256"] != protocol_hash:
            raise ValueError("study protocol changed after evaluation was declared")
        with (args.output / "episodes.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != protocol["expected_test_episodes"]:
            raise ValueError("incomplete study: episode count differs from protocol")
        statistics_payload = summarize_study(rows, protocol)
        (args.output / "statistics.json").write_text(json.dumps(statistics_payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved study and statistics to {args.output}")


def main(argv: list[str] | None = None) -> None:
    """One entry point for live play, parameter training, and evaluation."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    live = commands.add_parser("live", help="Play through the original WebSocket server")
    train = commands.add_parser("train", help="Optimize parameters on training and validation seeds")
    evaluate = commands.add_parser("evaluate", help="Compare agents on fixed-step seeded episodes")
    launch = commands.add_parser("launch", help="Start the original server and a trained agent together")
    compare = commands.add_parser("compare", help="Compare current, evolutionary, and reinforcement agents")
    study = commands.add_parser("study", help="Reproduce the predeclared robustness and ablation study")
    study.add_argument("--protocol", type=Path, default=Path("results/extended/protocol.json"))
    study.add_argument("--output", type=Path, default=Path("results/extended"))
    study.add_argument("--stage", choices=("all", "train", "evaluate", "analyze"), default="all")
    study.add_argument("--workers", type=int, default=3)
    study.add_argument("--model-output", type=Path,
                       help="Alternate checkpoint directory for an independent reproduction")
    for command in (live, train, evaluate, launch, compare):
        command.add_argument("--fps", type=int, default=30)

    launch.add_argument("--agent", choices=LIVE_AGENTS, default="cem")
    launch.add_argument("--seed", type=int, default=7)
    launch.add_argument("--host", default="127.0.0.1")
    launch.add_argument("--port", type=int, default=8765)
    launch.add_argument("--delay", type=float, default=1.0)
    launch.add_argument("--startup-timeout", type=float, default=10.0)
    launch.add_argument("--params", type=Path, help="Override the selected agent's checkpoint")

    live.add_argument("--policy", choices=("predictive", "scripted"), default="predictive")
    live.add_argument("--uri", default="ws://localhost:8765/ws")
    live.add_argument("--params", type=Path, help="Optimized JSON checkpoint; omit for untuned parameters")
    live.add_argument("--no-prediction", action="store_true", help="Ablation: aim at current positions")
    live.add_argument("--no-dodge", action="store_true", help="Ablation: disable defensive overrides")

    train.add_argument("--generations", type=int, default=6)
    train.add_argument("--population", type=int, default=12)
    train.add_argument("--train-seeds", type=parse_seeds, default=parse_seeds("0:8"))
    train.add_argument("--validation-seeds", type=parse_seeds, default=parse_seeds("1000:1004"))
    train.add_argument("--seconds", type=float, default=60.0)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--elite-fraction", type=float, default=0.25)
    train.add_argument("--output", type=Path, default=Path("models/optimized.json"))
    train.add_argument("--overwrite", action="store_true")

    evaluate.add_argument("--agents", nargs="+", choices=AGENTS, default=["dummy", "scripted", "predictive"])
    evaluate.add_argument("--params", type=Path, help="Required for optimized and ablation agents")
    evaluate.add_argument("--seeds", type=parse_seeds, default=parse_seeds("2000:2030"))
    evaluate.add_argument("--agent-seed", type=int, default=0, help="Base seed; episode seed = base + game seed")
    evaluate.add_argument("--seconds", type=float, default=120.0)
    evaluate.add_argument("--output", type=Path, default=Path("results/evaluation"))
    evaluate.add_argument("--trace-dir", type=Path, help="Optional per-episode diagnostic CSV files")
    evaluate.add_argument("--overwrite", action="store_true")
    compare.add_argument("--agents", nargs="+",
                         choices=("dummy", "scripted", "current", "evolutionary", "reinforcement"),
                         default=["dummy", "scripted", "current", "evolutionary", "reinforcement"])
    compare.add_argument("--current-params", type=Path, default=Path("models/current.json"))
    compare.add_argument("--evolutionary-params", type=Path, default=Path("models/evolutionary.json"))
    compare.add_argument("--reinforcement-params", type=Path, default=Path("models/reinforcement.json"))
    compare.add_argument("--seeds", type=parse_seeds, default=parse_seeds("4000:4030"))
    compare.add_argument("--agent-seed", type=int, default=0)
    compare.add_argument("--seconds", type=float, default=60.0)
    compare.add_argument("--output", type=Path, default=Path("results/comparison"))
    compare.add_argument("--trace-dir", type=Path, help="Record the first declared seed for each agent")
    compare.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if getattr(args, "fps", 30) <= 0:
        parser.error("--fps must be positive")
    try:
        if args.command == "live":
            if args.policy == "scripted":
                if args.params or args.no_prediction or args.no_dodge:
                    parser.error("--params and ablation flags apply to the predictive policy")
                player = ScriptedAgent(server_uri=args.uri, fps=args.fps)
            else:
                parameters = load_parameters(args.params) if args.params else None
                logger.info("Using %s parameters", args.params or "untuned default")
                player = PredictiveAgent(
                    server_uri=args.uri, parameters=parameters, fps=args.fps,
                    use_prediction=not args.no_prediction, use_dodge=not args.no_dodge,
                )
            asyncio.run(player.run())
        elif args.command == "train":
            optimize(
                generations=args.generations, population=args.population, train_seeds=args.train_seeds,
                validation_seeds=args.validation_seeds, seconds=args.seconds, fps=args.fps,
                seed=args.seed, output=args.output, elite_fraction=args.elite_fraction, overwrite=args.overwrite,
            )
        elif args.command == "launch":
            launch_game(agent=args.agent, seed=args.seed, fps=args.fps, host=args.host,
                        port=args.port, delay=args.delay, startup_timeout=args.startup_timeout, params=args.params)
        elif args.command == "compare":
            _compare_agents(args)
        elif args.command == "study":
            _run_study(args)
        else:
            _evaluate(args)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

