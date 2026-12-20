"""Space Invaders controller optimized by the real-coded genetic algorithm from Class 02.

Run from the repository root:
    python -m agents.evolutionary_agent live --params models/evolutionary.json
    python -m agents.evolutionary_agent train --help
    python -m agents.evolutionary_agent evaluate --help

Plotting is kept separately in agents.evolutionary_plots. The professor's game is unchanged.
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
import platform
import statistics
import time
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from agents.base_agent import BaseAgent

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

    def _position(
        self, alien: Mapping[str, Any], horizon: float, state: Mapping[str, Any], player_x: float,
    ) -> tuple[float, float]:
        if not self.use_prediction:
            return float(alien["x"]), float(alien["y"])
        if alien.get("is_diving"):
            return self._dive_position(alien, horizon, player_x)
        return self._formation(
            int(alien["index"]), int(state["wave"]),
            self.elapsed + horizon * self.parameters.lead_scale,
            self._difficulty(state) / 8.0,
        )

    def _intercept(
        self, alien: Mapping[str, Any], state: Mapping[str, Any], column: float,
        delay: float = 0.0, laser_y: float = 1.0,
    ) -> tuple[float, float]:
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


# Real-coded genetic algorithm (Class 02, slides 56-57)

HISTORY_FIELDS: tuple[str, ...] = (
    "generation", "evaluations", "train_mean", "train_std", "validation_mean",
    "validation_std", "best_validation_mean", "selected", "parameters_json",
)


def evaluate_parameters(
    parameters: PolicyParameters, seeds: list[int], *, seconds: float, fps: int,
) -> dict[str, float]:
    rows = [run_episode("optimized", seed, seconds=seconds, fps=fps, parameters=parameters,
                        record_hash=False, measure_latency=False) for seed in seeds]
    scores = [float(row["score"]) for row in rows]
    return {"mean": statistics.mean(scores), "std": statistics.stdev(scores) if len(scores) > 1 else 0.0,
            "waves": statistics.mean(row["waves_cleared"] for row in rows),
            "lives_lost": statistics.mean(row["lives_lost"] for row in rows)}


def _rank(metrics: dict[str, float]) -> tuple[float, float, float]:
    # Score is the objective. Extra metrics only break exact score ties.
    return metrics["mean"], -metrics["lives_lost"], metrics["waves"]


def tournament_index(metrics: list[dict[str, float]], rng: np.random.Generator, size: int = 3) -> int:
    """Class 02 tournament selection: sample k individuals and retain the best."""
    candidates = rng.integers(0, len(metrics), size=size)
    return int(max(candidates, key=lambda index: _rank(metrics[int(index)])))


def crossover_and_mutate(parent_a: np.ndarray, parent_b: np.ndarray,
                         rng: np.random.Generator, *, alpha: float = 0.5,
                         mutation_probability: float | None = None,
                         mutation_sigma: float = 0.1) -> np.ndarray:
    """BLX-alpha followed by independent Gaussian mutation in normalized bounds.

    Slide 57 uses sigma_j = 0.1 * (upper_j-lower_j). In normalized [0,1]
    coordinates that is exactly mutation_sigma=0.1. Bound clipping keeps every
    child in the declared feasible set.
    """
    if parent_a.shape != parent_b.shape or parent_a.ndim != 1:
        raise ValueError("parents must be equal-size parameter vectors")
    probability = 1.0 / len(parent_a) if mutation_probability is None else mutation_probability
    if alpha < 0 or mutation_sigma < 0 or not 0 <= probability <= 1:
        raise ValueError("invalid genetic operator parameters")
    low = np.minimum(parent_a, parent_b)
    high = np.maximum(parent_a, parent_b)
    distance = high - low
    child = rng.uniform(low - alpha * distance, high + alpha * distance)
    mutations = rng.random(len(child)) < probability
    child += mutations * rng.normal(0.0, mutation_sigma, size=len(child))
    return np.clip(child, 0.0, 1.0)


def next_generation(vectors: np.ndarray, metrics: list[dict[str, float]],
                    rng: np.random.Generator, *, elite_count: int = 2,
                    tournament_size: int = 3, alpha: float = 0.5,
                    mutation_probability: float | None = None,
                    mutation_sigma: float = 0.1) -> np.ndarray:
    """Copy elites unchanged, then fill the population by selection and breeding."""
    if len(vectors) != len(metrics) or not 1 <= elite_count < len(vectors):
        raise ValueError("population/fitness mismatch or invalid elite count")
    if tournament_size < 1:
        raise ValueError("tournament_size must be positive")
    order = sorted(range(len(metrics)), key=lambda i: _rank(metrics[i]), reverse=True)
    children = [vectors[i].copy() for i in order[:elite_count]]
    while len(children) < len(vectors):
        first = tournament_index(metrics, rng, tournament_size)
        second = tournament_index(metrics, rng, tournament_size)
        children.append(crossover_and_mutate(
            vectors[first], vectors[second], rng, alpha=alpha,
            mutation_probability=mutation_probability, mutation_sigma=mutation_sigma,
        ))
    return np.asarray(children)


def optimize(*, generations: int = 4, population: int = 8, train_seeds: list[int] | None = None,
             validation_seeds: list[int] | None = None, seconds: float = 60.0, fps: int = 30,
             seed: int = 42, output: str | Path = "models/evolutionary.json",
             elite_fraction: float = 0.25, overwrite: bool = False) -> dict[str, Any]:
    """Optimize nine policy parameters with the slides' real-coded GA.

    Evaluation budget matches the current CEM: the default controller is evaluated
    once on training+validation seeds, then population candidates on training seeds
    and each generation's training winner on validation. No test seeds are used.
    """
    train_seeds = list(range(6)) if train_seeds is None else list(train_seeds)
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
    default_vector = (np.asarray([defaults[name] for name in names]) - lows) / spans
    # All methods begin from the same default controller. Other initial
    # chromosomes explore a bounded Gaussian neighborhood, not the CEM checkpoint.
    vectors = np.clip(rng.normal(default_vector, 0.25, size=(population, len(names))), 0.0, 1.0)
    vectors[0] = default_vector
    best_parameters = default
    baseline_train = evaluate_parameters(default, train_seeds, seconds=seconds, fps=fps)
    baseline_validation = evaluate_parameters(default, validation_seeds, seconds=seconds, fps=fps)
    best_validation = baseline_validation
    best_train = baseline_train
    best_generation = 0
    evaluations = len(train_seeds) + len(validation_seeds)
    elite_count = max(1, math.ceil(population * elite_fraction))
    config = {
        "method": "real_coded_genetic_algorithm", "optimizer_seed": seed, "generations": generations,
        "population": population, "elite_fraction": elite_fraction, "fps": fps, "seconds": seconds,
        "train_seeds": train_seeds, "validation_seeds": validation_seeds,
        "selection": "highest validation mean score; ties prefer fewer lives lost, then more waves",
        "training_objective": "mean score; ties prefer fewer lives lost, then more waves",
        "search_space": SEARCH_SPACE, "initial_std_normalized": 0.25,
        "tournament_size": 3, "crossover": "BLX-alpha", "crossover_alpha": 0.5,
        "mutation": "independent Gaussian", "mutation_probability": 1.0 / len(names),
        "mutation_sigma_normalized": 0.1, "elitism": elite_count,
        "course_reference": "Class 02, slides 56-57 (Merged.pdf pages 149-150)",
        "controller": "Same nine-parameter predictive controller as the current agent; only optimizer differs",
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
        print(
            f"generation=0 train={baseline_train['mean']:.2f} validation={baseline_validation['mean']:.2f}",
            flush=True,
        )
        for generation in range(1, generations + 1):
            candidates = []
            for index, vector in enumerate(vectors):
                values = dict(zip(names, (lows + vector * spans).tolist()))
                parameters = PolicyParameters.from_dict(values)
                candidate_metrics = evaluate_parameters(parameters, train_seeds, seconds=seconds, fps=fps)
                evaluations += len(train_seeds)
                candidates.append((candidate_metrics, parameters))
                print(
                    f"generation={generation} candidate={index + 1}/{population} train={candidate_metrics['mean']:.2f}",
                    flush=True,
                )
            metrics = [item[0] for item in candidates]
            best_index = max(range(len(candidates)), key=lambda i: _rank(metrics[i]))
            train, parameters = candidates[best_index]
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
            if generation < generations:
                vectors = next_generation(vectors, metrics, rng, elite_count=elite_count)
    print(f"Saved {output} and {history_path}")
    return save_best()


# Command-line interface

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


def main(argv: list[str] | None = None) -> None:
    """One entry point for live play, parameter training, and evaluation."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    live = commands.add_parser("live", help="Play through the original WebSocket server")
    train = commands.add_parser("train", help="Optimize parameters on training and validation seeds")
    evaluate = commands.add_parser("evaluate", help="Compare agents on fixed-step seeded episodes")
    for command in (live, train, evaluate):
        command.add_argument("--fps", type=int, default=30)

    live.add_argument("--policy", choices=("predictive", "scripted"), default="predictive")
    live.add_argument("--uri", default="ws://localhost:8765/ws")
    live.add_argument("--params", type=Path, help="Optimized JSON checkpoint; omit for untuned parameters")
    live.add_argument("--no-prediction", action="store_true", help="Ablation: aim at current positions")
    live.add_argument("--no-dodge", action="store_true", help="Ablation: disable defensive overrides")

    train.add_argument("--generations", type=int, default=4)
    train.add_argument("--population", type=int, default=8)
    train.add_argument("--train-seeds", type=parse_seeds, default=parse_seeds("0:6"))
    train.add_argument("--validation-seeds", type=parse_seeds, default=parse_seeds("1000:1004"))
    train.add_argument("--seconds", type=float, default=60.0)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--elite-fraction", type=float, default=0.25)
    train.add_argument("--output", type=Path, default=Path("models/evolutionary.json"))
    train.add_argument("--overwrite", action="store_true")

    evaluate.add_argument("--agents", nargs="+", choices=AGENTS, default=["dummy", "scripted", "predictive"])
    evaluate.add_argument("--params", type=Path, help="Required for optimized and ablation agents")
    evaluate.add_argument("--seeds", type=parse_seeds, default=parse_seeds("2000:2030"))
    evaluate.add_argument("--agent-seed", type=int, default=0, help="Base seed; episode seed = base + game seed")
    evaluate.add_argument("--seconds", type=float, default=120.0)
    evaluate.add_argument("--output", type=Path, default=Path("results/evaluation"))
    evaluate.add_argument("--trace-dir", type=Path, help="Optional per-episode diagnostic CSV files")
    evaluate.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.fps <= 0:
        parser.error("--fps must be positive")
    try:
        if args.command == "live":
            if args.policy == "scripted":
                if args.params or args.no_prediction or args.no_dodge:
                    parser.error("--params and ablation flags apply to the predictive policy")
                player = ScriptedAgent(server_uri=args.uri, fps=args.fps)
            else:
                parameters = load_parameters(args.params) if args.params else None
                logging.getLogger(__name__).info("Using %s parameters", args.params or "untuned default")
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
        else:
            _evaluate(args)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

