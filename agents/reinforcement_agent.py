"""Tabular Q-learning for Space Invaders, using only public observations.

Q-learning is listed in the official FAA Class 13 programme. The supplied merged
PDF introduces RL but does not contain those Class 13 slides. Prediction below
is feature engineering, not a teacher or an action override: the learned Q table
selects every primitive action. Plotting lives in reinforcement_plots.py.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

from agents.base_agent import BaseAgent

ACTIONS = ({"action": "shoot"}, {"action": "move", "direction": "WEST"},
           {"action": "move", "direction": "EAST"}, None)
EPISODE_FIELDS: tuple[str, ...] = ("agent", "game_seed", "agent_seed", "score", "waves_cleared", "lives_lost",
                  "simulated_seconds", "steps", "truncated", "shots", "kills", "decision_ms_mean",
                  "decision_ms_p95", "decision_ms_max", "trace_sha256")
TRACE_FIELDS: tuple[str, ...] = ("step", "time", "player_x", "score", "wave", "lives", "aliens", "divers",
                "lasers", "action", "direction")
HISTORY_FIELDS: tuple[str, ...] = ("episode", "environment_steps", "train_score_mean", "train_score_std",
                  "train_return_mean", "validation_mean", "validation_std", "best_validation_mean",
                  "epsilon", "selected", "states")
FEATURE_SCHEMA = "relative_shot_quality_and_dive_danger_v1"


def _feature_config(parameters: dict[str, Any]) -> dict[str, Any]:
    """Read the optional feature object from checkpoint data."""
    config = parameters.get("feature_config", {})
    if isinstance(config, dict):
        return config
    raise ValueError("feature_config must be an object")


def valid_indices(state: dict[str, Any]) -> list[int]:
    return [i for i, action in enumerate(ACTIONS) if action is None or action in state.get("valid_actions", [])]


def _bin_quality(value: float) -> int:
    return 0 if value < 0.2 else 1 if value < 0.65 else 2


def _sign(value: float, tolerance: float = 0.5) -> int:
    return -1 if value < -tolerance else 1 if value > tolerance else 0


class ObservationEncoder:
    """Small relative state, with a separate compact representation of danger.

    The full game is partially observed. The clock and dive velocity/locked
    target estimates use history; no simulator attribute or seed is accessible.
    """

    def __init__(self, fps: int = 30, prediction: bool = True):
        if fps <= 0:
            raise ValueError("fps must be positive")
        if prediction is not True and prediction is not False:
            raise ValueError("prediction must be a boolean")
        self.dt = 1.0 / fps
        self.prediction = prediction
        self.reset()

    def reset(self) -> None:
        self.elapsed = 0.0
        self.previous: dict[str, Any] | None = None
        self.dives: dict[int, tuple[float, float]] = {}

    @staticmethod
    def _formation(index: int, wave: int, when: float, scale: float) -> tuple[float, float]:
        frequency = 1.0 + 0.15 * (index % 4)
        phase = 2.0 * math.pi * index / 10.0
        x = 2.0 + 1.5 * (index % 5) + 1.5 * math.sin(1.2 * scale * when)
        x += (0.8 + 0.1 * (index % 3)) * math.sin(frequency * scale * when + phase)
        y = (8.0 if wave < 3 else 7.0) + index // 5
        y += (0.5 + 0.05 * (index % 2)) * math.sin(2.0 * frequency * scale * when + phase)
        return x, y

    def _dive_x(self, alien: dict[str, Any], horizon: float, column: float) -> float:
        x, y = float(alien["x"]), float(alien["y"])
        speed, target = self.dives[int(alien["index"])]
        remaining = horizon
        while remaining > 1e-9:
            dt = min(self.dt, remaining)
            if y > 3.0:
                target = column
            vx = (target - x) / max(0.1, y / speed)
            x += max(-1.5 * speed, min(1.5 * speed, vx)) * dt
            y -= speed * dt
            remaining -= dt
        return x

    def _clearance(self, alien: dict[str, Any], column: float) -> float:
        speed, target = self.dives[int(alien["index"])]
        x, y = float(alien["x"]), float(alien["y"])
        horizon = min(0.34, max(self.dt, (float(alien["y"]) + 0.8) / speed))
        closest = math.inf
        for _ in range(math.ceil(horizon / self.dt)):
            if y > 3.0:
                target = column
            vx = (target - x) / max(0.1, y / speed)
            x += max(-1.5 * speed, min(1.5 * speed, vx)) * self.dt
            y -= speed * self.dt
            closest = min(closest, math.hypot(x - column, y))
        return closest

    def observe(self, state: dict[str, Any]) -> tuple[str, float]:
        previous = self.previous
        if previous is not None:
            if state["wave"] < previous["wave"] or state["lives"] > previous["lives"]:
                self.reset()
                previous = None
            else:
                self.elapsed += self.dt
        speed_now = min(14.0, 8.0 + 0.01 * state["score"] + 0.5 * (state["wave"] - 1))
        old_aliens = {a["index"]: a for a in previous["aliens"]} if previous else {}
        estimates = {}
        for alien in state["aliens"]:
            if not alien.get("is_diving"):
                continue
            index = int(alien["index"])
            speed, target = self.dives.get(index, (speed_now, float(state["player_x"])))
            old = old_aliens.get(index)
            if old and old.get("is_diving"):
                measured = (old["y"] - alien["y"]) / self.dt
                if measured > 0:
                    speed = measured
                if old["y"] > 3.0:
                    target = float(state["player_x"])
            estimates[index] = (speed, target)
        self.dives = estimates
        if previous is None and state["aliens"]:
            # A handshake can arrive one or more ticks after the game starts.
            formation = [a for a in state["aliens"] if not a.get("is_diving")]
            spawn = all(a["x"] == 2.0 + 1.5 * (a["index"] % 5)
                        and a["y"] == (8.0 if state["wave"] < 3 else 7.0) + a["index"] // 5
                        for a in formation)
            if formation and not spawn:
                def error(when):
                    return sum((self._formation(a["index"], state["wave"], when, speed_now / 8)[0] - a["x"]) ** 2
                               + (self._formation(a["index"], state["wave"], when, speed_now / 8)[1] - a["y"]) ** 2
                               for a in formation)
                self.elapsed = min((i * self.dt for i in range(5)), key=error)

        x = float(state["player_x"])
        width = int(state["width"])
        columns = (max(0.0, x - 1), x, min(width - 1.0, x + 1))
        quality = [0.0, 0.0, 0.0]
        predicted_current_quality = 0.0
        diver_quality = 0.0
        target_x, target_utility = x, -math.inf
        divers = []
        for alien in state["aliens"]:
            diving = bool(alien.get("is_diving"))
            if diving:
                divers.append(alien)
                speed = self.dives[alien["index"]][0]
                flight = max(0.0, (alien["y"] - 1.0) / (8.0 + speed))
                hit_x = self._dive_x(alien, flight, x)
            else:
                flight = max(0.0, (alien["y"] - 1.0) / 8.0)
                hit_x, _ = self._formation(alien["index"], state["wave"], self.elapsed + flight, speed_now / 8)
            if alien["y"] < 0.7:
                continue
            if not self.prediction:
                # Keep the original predictive potential in this ablation:
                # only the tabular representation changes, not the reward.
                predicted_current_quality = max(predicted_current_quality,
                    math.exp(-0.5 * ((hit_x - x) / 0.65) ** 2))
                hit_x = float(alien["x"])
            for i, column in enumerate(columns):
                candidate = math.exp(-0.5 * ((hit_x - column) / 0.65) ** 2)
                quality[i] = max(quality[i], candidate)
                if diving and i == 1:
                    diver_quality = max(diver_quality, candidate)
            utility = (1.4 if diving else 1.0) / (1.0 + 0.15 * abs(hit_x - x))
            if utility > target_utility:
                target_x, target_utility = hit_x, utility
        clearance = [min((self._clearance(a, c) for a in divers), default=3.0) for c in columns]
        ready = int(0 in valid_indices(state))
        edge = -1 if x == 0 else 1 if x == width - 1 else 0
        if clearance[1] < 1.0:
            key = ("danger", ready, int(clearance[0] >= 1.0), int(clearance[2] >= 1.0),
                   _sign(clearance[2] - clearance[0], 0.05), edge, _bin_quality(diver_quality),
                   int(min((a["y"] for a in divers), default=4.0) < 1.25))
        else:
            covered = int(any(abs(laser["x"] - x) < 0.5 and laser["y"] < 8 for laser in state["lasers"]))
            key = ("aim", ready, *(_bin_quality(value) for value in quality),
                   _sign(target_x - x), edge, covered)
        # Potential-based shaping is explicit and never chooses an action.
        potential_quality = quality[1] if self.prediction else predicted_current_quality
        potential = 1.5 * potential_quality + 0.5 * min(2.0, clearance[1]) / 2.0
        self.previous = state
        return "|".join(map(str, key)), potential


class QLearningPolicy:
    """A sparse table; epsilon=0 evaluation reads it without adding states."""

    def __init__(self, parameters: dict[str, Any] | None = None, fps: int | None = None,
                 seed: int = 0, alpha: float = 0.15, gamma: float = 0.99):
        data = parameters or {}
        feature_config = _feature_config(data)
        training_config = data.get("training", {})
        prediction = feature_config.get("prediction", training_config.get("prediction", True))
        encoder_fps = fps if fps is not None else feature_config.get("fps", training_config.get("fps", 30))
        self.q = {key: np.asarray(values, dtype=float).copy() for key, values in data.get("q_table", {}).items()}
        self.alpha, self.gamma = alpha, gamma
        self.rng = np.random.default_rng(seed)
        self.encoder = ObservationEncoder(encoder_fps, prediction=prediction)
        self.signature = None

    def reset(self):
        self.encoder.reset()
        self.signature = None

    def choose(self, key: str, legal: list[int], epsilon: float = 0.0) -> int:
        if epsilon > 0 and self.rng.random() < epsilon:
            return int(self.rng.choice(legal))
        values = self.q.get(key)
        if values is None:
            return legal[0]
        return max(legal, key=lambda action: (values[action], -action))

    def update(self, key: str, action: int, reward: float, next_key: str,
               next_legal: list[int], terminal: bool) -> None:
        values = self.q.setdefault(key, np.zeros(4))
        following = self.q.get(next_key)
        bootstrap = 0.0 if terminal or following is None else max(following[a] for a in next_legal)
        target = reward + self.gamma * bootstrap
        values[action] += self.alpha * (target - values[action])

    def decide(self, state: dict[str, Any]) -> dict[str, Any] | None:
        if state.get("game_over"):
            return None
        signature = (state["wave"], state["score"], state["lives"], state["player_x"],
                     tuple((a["index"], a["x"], a["y"], a["is_diving"]) for a in state["aliens"]),
                     tuple((laser["x"], laser["y"]) for laser in state["lasers"]),
                     tuple((a.get("action"), a.get("direction")) for a in state["valid_actions"]))
        if signature == self.signature:
            return None
        self.signature = signature
        key, _ = self.encoder.observe(state)
        return ACTIONS[self.choose(key, valid_indices(state))]

    def table(self) -> dict[str, list[float]]:
        return {key: values.tolist() for key, values in sorted(self.q.items())}


def load_parameters(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if (not isinstance(data, dict) or data.get("feature_schema") != FEATURE_SCHEMA
            or not isinstance(data.get("q_table"), dict)):
        raise ValueError("not a compatible tabular Q-learning checkpoint")
    for values in data["q_table"].values():
        if (not isinstance(values, list) or len(values) != 4
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)):
            raise ValueError("Q-table rows must contain four finite numbers")
    feature_config = _feature_config(data)
    prediction = feature_config.get("prediction", True)
    if prediction is not True and prediction is not False:
        raise ValueError("feature_config prediction must be a boolean")
    config_fps = feature_config.get("fps", 30)
    if isinstance(config_fps, bool) or not isinstance(config_fps, int) or config_fps <= 0:
        raise ValueError("feature_config fps must be a positive integer")
    return data


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _trace_row(step, fps, state, action):
    return {"step": step, "time": step / fps, "player_x": state["player_x"], "score": state["score"],
            "wave": state["wave"], "lives": state["lives"], "aliens": len(state["aliens"]),
            "divers": sum(bool(a["is_diving"]) for a in state["aliens"]), "lasers": len(state["lasers"]),
            "action": action.get("action", "idle") if action else "idle",
            "direction": action.get("direction", "") if action else ""}


def _apply(game, action, state):
    if action is None:
        return
    if action not in state["valid_actions"]:
        raise ValueError(f"illegal action: {action}")
    if action["action"] == "shoot":
        game.shoot_laser()
    else:
        game.move_player(action["direction"])


def run_episode(name: str, seed: int, *, seconds: float = 60.0, fps: int = 30,
                parameters: dict[str, Any] | None = None, agent_seed: int = 0,
                trace_path: str | Path | None = None, record_hash: bool = True,
                measure_latency: bool = True) -> dict[str, Any]:
    if fps <= 0 or not math.isfinite(seconds) or seconds <= 0 or seed < 0 or agent_seed < 0:
        raise ValueError("positive finite episode settings and nonnegative seeds are required")
    from server.logic import SpaceInvaders
    game = SpaceInvaders(fps=fps, seed=seed)
    policy = QLearningPolicy(parameters, fps=fps, seed=agent_seed)
    state = game.get_state()
    digest = hashlib.sha256()
    if record_hash:
        digest.update(_canonical({"fps": fps, "initial_state": state}))
    decisions = []
    shots = kills = steps = 0
    stream = None
    try:
        writer = None
        if trace_path:
            path = Path(trace_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            stream = path.open("w", newline="", encoding="utf-8")
            writer = csv.DictWriter(stream, fieldnames=TRACE_FIELDS)
            writer.writeheader()
            writer.writerow(_trace_row(0, fps, state, None))
        for step in range(1, math.ceil(seconds * fps) + 1):
            start = time.perf_counter_ns() if measure_latency else 0
            action = policy.decide(state)
            if measure_latency:
                decisions.append(time.perf_counter_ns() - start)
            _apply(game, action, state)
            shots += int(action is not None and action["action"] == "shoot")
            game.update(1 / fps)
            following = game.get_state()
            kills += (len(state["aliens"]) if following["wave"] > state["wave"]
                      else max(0, len(state["aliens"]) - len(following["aliens"])))
            if record_hash:
                digest.update(_canonical({"step": step, "action": action, "state": following}))
            if writer:
                writer.writerow(_trace_row(step, fps, following, action))
            state, steps = following, step
            if state["game_over"]:
                break
    finally:
        if stream:
            stream.close()
    latencies = np.asarray(decisions, dtype=float) / 1e6
    return {"agent": name, "game_seed": seed, "agent_seed": agent_seed, "score": int(state["score"]),
            "waves_cleared": int(state["wave"] - 1), "lives_lost": int(3 - state["lives"]),
            "simulated_seconds": steps / fps, "steps": steps, "truncated": not bool(state["game_over"]),
            "shots": shots, "kills": kills, "decision_ms_mean": float(latencies.mean()) if len(latencies) else 0.0,
            "decision_ms_p95": float(np.percentile(latencies, 95)) if len(latencies) else 0.0,
            "decision_ms_max": float(latencies.max()) if len(latencies) else 0.0,
            "trace_sha256": digest.hexdigest() if record_hash else ""}


def environment_manifest():
    root = Path(__file__).resolve().parents[1]
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: importlib.metadata.version(name)
                         for name in ("numpy", "websockets", "ai-game-framework")},
            "source_sha256": {str(path.relative_to(root)).replace("\\", "/"):
                              hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in (root / "server" / "logic.py", Path(__file__).resolve())},
            "protocol": "fresh game; public get_state only; <=1 legal action then update(1/fps) per tick"}


def _evaluate_model(parameters, seeds, seconds, fps):
    rows = [run_episode("reinforcement", seed, seconds=seconds, fps=fps, parameters=parameters,
                        record_hash=False, measure_latency=False) for seed in seeds]
    scores = [float(row["score"]) for row in rows]
    return {"mean": statistics.mean(scores), "std": statistics.stdev(scores) if len(scores) > 1 else 0.0,
            "waves": statistics.mean(row["waves_cleared"] for row in rows),
            "lives_lost": statistics.mean(row["lives_lost"] for row in rows)}


def training_reward(state: dict[str, Any], following: dict[str, Any],
                    potential: float, next_potential: float, *,
                    gamma: float = 0.99, shaping_weight: float = 0.8) -> float:
    """Game-score and life reward, with an independently removable potential.

    Only game over clears the next potential. Time truncation keeps it, just as
    the Bellman update retains bootstrap for a truncated episode.
    """
    terminal = bool(following["game_over"])
    return ((following["score"] - state["score"]) / 10
            - 15 * (state["lives"] - following["lives"])
            + shaping_weight * (gamma * (0.0 if terminal else next_potential) - potential))


def train(*, episodes=1000, train_seeds=None, validation_seeds=None, seconds=60.0, fps=30,
          seed=42, output: str | Path = "models/reinforcement.json", validate_every=100,
          alpha=0.15, gamma=0.99, shaping_weight=0.8, prediction=True, overwrite=False):
    from server.logic import SpaceInvaders
    train_seeds = list(range(1000)) if train_seeds is None else list(train_seeds)
    validation_seeds = list(range(1000, 1004)) if validation_seeds is None else list(validation_seeds)
    if not train_seeds or not validation_seeds or set(train_seeds) & set(validation_seeds):
        raise ValueError("training and validation seeds must be nonempty and disjoint")
    if (min([seed, *train_seeds, *validation_seeds]) < 0 or episodes < 1 or validate_every < 1
            or fps <= 0 or not math.isfinite(seconds) or seconds <= 0):
        raise ValueError("invalid training settings")
    if len(set(train_seeds)) != len(train_seeds) or len(set(validation_seeds)) != len(validation_seeds):
        raise ValueError("duplicate seeds are not allowed")
    if not 0 < alpha <= 1 or not 0 <= gamma < 1:
        raise ValueError("alpha must be in (0,1], gamma in [0,1)")
    if not math.isfinite(shaping_weight) or shaping_weight < 0:
        raise ValueError("shaping_weight must be finite and nonnegative")
    if prediction is not True and prediction is not False:
        raise ValueError("prediction must be a boolean")
    output = Path(output)
    if output.exists() and not overwrite:
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    feature_config = {"prediction": prediction, "fps": fps}
    policy = QLearningPolicy({"feature_config": feature_config}, fps=fps, seed=seed, alpha=alpha, gamma=gamma)
    game_rng = np.random.default_rng(seed + 1)
    configuration = {"method": "tabular_q_learning", "optimizer_seed": seed, "episodes": episodes,
                     "train_seeds": train_seeds, "validation_seeds": validation_seeds,
                     "seconds": seconds, "fps": fps, "alpha": alpha, "gamma": gamma,
                     "shaping_weight": shaping_weight, "prediction": prediction,
                     "epsilon_start": 1.0, "epsilon_end": 0.05, "epsilon_decay_fraction": 0.85,
                     "validation_every": validate_every,
                     "reward": (f"(next_score-score)/10 - 15*lives_lost + "
                                f"{shaping_weight:g}*(gamma*next_potential-potential)"),
                     "potential": "1.5*predicted_current_column_shot_quality + 0.25*min(2,current_clearance)",
                     "terminal_shaping_potential": 0.0, "truncation_bootstrap": True,
                     "actions": ["shoot", "move WEST", "move EAST", "idle"],
                     "features": FEATURE_SCHEMA, "teacher_or_action_shield": False,
                     "feature_config": feature_config,
                     "ablation_control": ("prediction flag changes aim-state features only; defensive clearance "
                                          "and predictive shaping potential remain unchanged"),
                     "course_reference": ("Official FAA 2026/2027 programme: Class 13 lists Q-learning; "
                                          "Class 13 slides not in supplied Merged.pdf"),
                     "course_url": "https://github.com/detiuaveiro/faa#2-topics"}
    manifest = environment_manifest() | configuration
    manifest_path = output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    empty = {"feature_schema": FEATURE_SCHEMA, "feature_config": feature_config, "q_table": {}}
    baseline = _evaluate_model(empty, validation_seeds, seconds, fps)
    best = baseline
    selected_episode = total_steps = 0
    validation_episodes = len(validation_seeds)
    best_table = {}
    history_path = output.with_suffix(".history.csv")
    start_time = time.perf_counter()

    def save():
        model = {"schema_version": 1, "feature_schema": FEATURE_SCHEMA,
                 "feature_config": feature_config, "q_table": best_table,
                 "training": configuration | {"selected_episode": selected_episode, "environment_steps": total_steps,
                                                "validation_episode_evaluations": validation_episodes},
                 "baseline": {"validation": baseline}, "selected": {"validation": best},
                 "note": "Frozen greedy Q-table selected on validation only; game test seeds never used."}
        temporary = output.with_suffix(output.suffix + ".tmp")
        temporary.write_text(json.dumps(model, separators=(",", ":")) + "\n", encoding="utf-8")
        temporary.replace(output)
        return model

    scores, returns = [], []
    with history_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        writer.writerow({"episode": 0, "environment_steps": 0, "train_score_mean": 0,
                         "train_score_std": 0, "train_return_mean": 0, "validation_mean": baseline["mean"],
                         "validation_std": baseline["std"], "best_validation_mean": baseline["mean"],
                         "epsilon": 1.0, "selected": True, "states": 0})
        save()
        print(f"episode=0 validation={baseline['mean']:.2f}", flush=True)
        for episode in range(1, episodes + 1):
            game = SpaceInvaders(fps=fps, seed=int(game_rng.choice(train_seeds)))
            policy.reset()
            state = game.get_state()
            key, potential = policy.encoder.observe(state)
            epsilon = max(0.05, 1.0 - 0.95 * (episode - 1) / max(1, episodes * 0.85))
            episode_return = 0.0
            for _ in range(math.ceil(seconds * fps)):
                action_index = policy.choose(key, valid_indices(state), epsilon)
                _apply(game, ACTIONS[action_index], state)
                game.update(1 / fps)
                following = game.get_state()
                next_key, next_potential = policy.encoder.observe(following)
                terminal = bool(following["game_over"])
                reward = training_reward(state, following, potential, next_potential,
                                         gamma=gamma, shaping_weight=shaping_weight)
                policy.update(key, action_index, reward, next_key, valid_indices(following), terminal)
                episode_return += reward
                total_steps += 1
                state, key, potential = following, next_key, next_potential
                if terminal:
                    break
            scores.append(float(state["score"]))
            returns.append(episode_return)
            if episode % validate_every == 0 or episode == episodes:
                validation = _evaluate_model({"q_table": policy.table(), "feature_config": feature_config},
                                             validation_seeds, seconds, fps)
                validation_episodes += len(validation_seeds)
                selected = ((validation["mean"], -validation["lives_lost"], validation["waves"])
                            > (best["mean"], -best["lives_lost"], best["waves"]))
                if selected:
                    best, best_table, selected_episode = validation, policy.table(), episode
                writer.writerow({"episode": episode, "environment_steps": total_steps,
                                 "train_score_mean": statistics.mean(scores),
                                 "train_score_std": statistics.stdev(scores) if len(scores) > 1 else 0.0,
                                 "train_return_mean": statistics.mean(returns), "validation_mean": validation["mean"],
                                 "validation_std": validation["std"], "best_validation_mean": best["mean"],
                                 "epsilon": epsilon, "selected": selected, "states": len(policy.q)})
                stream.flush()
                save()
                print(f"episode={episode} steps={total_steps} train_score={statistics.mean(scores):.2f} "
                      f"validation={validation['mean']:.2f} best={best['mean']:.2f} states={len(policy.q)}", flush=True)
                scores.clear()
                returns.clear()
    manifest["wall_seconds"] = time.perf_counter() - start_time
    manifest["environment_steps"] = total_steps
    manifest["validation_episode_evaluations"] = validation_episodes
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return save()


class ReinforcementAgent(BaseAgent):
    def __init__(self, server_uri="ws://localhost:8765/ws", parameters=None, fps=30):
        super().__init__(server_uri=server_uri)
        self.policy = QLearningPolicy(parameters, fps=fps)
        self._at_initial_state = False

    async def deliberate(self):
        if not self.current_state:
            return None
        state = self.current_state
        initial = (state.get("wave") == 1 and state.get("score") == 0 and state.get("lives") == 3
                   and not state.get("lasers") and len(state.get("aliens", [])) == 10
                   and all(not alien.get("is_diving")
                           and alien["x"] == 2.0 + 1.5 * (int(alien["index"]) % 5)
                           and alien["y"] == 8.0 + int(alien["index"]) // 5
                           for alien in state["aliens"]))
        if initial and not self._at_initial_state:
            self.policy.reset()
        self._at_initial_state = initial
        if state.get("game_over"):
            return None
        if self.current_state.get("_framework", {}).get("state", "RUNNING") != "RUNNING":
            return None
        return self.policy.decide(self.current_state)


def parse_seeds(value):
    seeds = []
    try:
        for item in value.split(","):
            if ":" in item:
                start, stop = map(int, item.split(":"))
                if start >= stop:
                    raise ValueError()
                seeds.extend(range(start, stop))
            else:
                seeds.append(int(item))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use 1,7,12 or start:stop (stop excluded)") from exc
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise argparse.ArgumentTypeError("seeds must be unique nonnegative integers")
    return seeds


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    live = commands.add_parser("live")
    training = commands.add_parser("train")
    evaluation = commands.add_parser("evaluate")
    for command in (live, training, evaluation):
        command.add_argument("--fps", type=int, default=30)
    live.add_argument("--uri", default="ws://localhost:8765/ws")
    live.add_argument("--params", type=Path, default=Path("models/reinforcement.json"))
    training.add_argument("--episodes", type=int, default=1000)
    training.add_argument("--train-seeds", type=parse_seeds, default=parse_seeds("0:1000"))
    training.add_argument("--validation-seeds", type=parse_seeds, default=parse_seeds("1000:1004"))
    training.add_argument("--seconds", type=float, default=60)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--validate-every", type=int, default=100)
    training.add_argument("--alpha", type=float, default=0.15)
    training.add_argument("--gamma", type=float, default=0.99)
    training.add_argument("--shaping-weight", type=float, default=0.8,
                          help="Potential shaping coefficient; zero preserves only score/life reward")
    training.add_argument("--no-prediction", action="store_true",
                          help="Use observed alien x in aim-state features; preserve defense and shaping")
    training.add_argument("--output", type=Path, default=Path("models/reinforcement.json"))
    training.add_argument("--overwrite", action="store_true")
    evaluation.add_argument("--params", type=Path, default=Path("models/reinforcement.json"))
    evaluation.add_argument("--seeds", type=parse_seeds, default=parse_seeds("4000:4030"))
    evaluation.add_argument("--seconds", type=float, default=60)
    evaluation.add_argument("--output", type=Path, default=Path("results/reinforcement"))
    evaluation.add_argument("--trace-dir", type=Path)
    evaluation.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.fps <= 0:
        parser.error("fps must be positive")
    try:
        if args.command == "live":
            asyncio.run(ReinforcementAgent(args.uri, load_parameters(args.params), args.fps).run())
        elif args.command == "train":
            train(episodes=args.episodes, train_seeds=args.train_seeds, validation_seeds=args.validation_seeds,
                  seconds=args.seconds, fps=args.fps, seed=args.seed, output=args.output,
                  validate_every=args.validate_every, alpha=args.alpha, gamma=args.gamma,
                  shaping_weight=args.shaping_weight, prediction=not args.no_prediction, overwrite=args.overwrite)
        else:
            parameters = load_parameters(args.params)
            used = set(parameters["training"]["train_seeds"]) | set(parameters["training"]["validation_seeds"])
            if used & set(args.seeds):
                raise ValueError("evaluation seeds overlap training/validation")
            args.output.mkdir(parents=True, exist_ok=True)
            path = args.output / "episodes.csv"
            if path.exists() and not args.overwrite:
                raise FileExistsError(path)
            manifest = environment_manifest() | {"game_seeds": args.seeds, "fps": args.fps, "seconds": args.seconds,
                                                   "checkpoint": str(args.params),
                                                   "checkpoint_sha256":
                                                       hashlib.sha256(args.params.read_bytes()).hexdigest()}
            (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            rows = []
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=EPISODE_FIELDS)
                writer.writeheader()
                for seed in args.seeds:
                    trace = args.trace_dir / f"reinforcement_{seed}.csv" if args.trace_dir else None
                    row = run_episode("reinforcement", seed, seconds=args.seconds, fps=args.fps,
                                      parameters=parameters, agent_seed=seed, trace_path=trace)
                    rows.append(row)
                    writer.writerow(row)
                    print(f"seed={seed} score={row['score']} waves={row['waves_cleared']} lost={row['lives_lost']}")
            metrics = {}
            for metric in ("score", "waves_cleared", "lives_lost"):
                values = [row[metric] for row in rows]
                metrics[metric] = {"mean": statistics.mean(values),
                                   "std": statistics.stdev(values) if len(values) > 1 else 0.0}
            (args.output / "summary.json").write_text(json.dumps(metrics, indent=2) + "\n")
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
