"""Create static evaluation, optimization, and gameplay figures from raw CSV files.

Example:
    python -m agents.cem_plots --results results/evaluation/episodes.csv \
        --history models/optimized.history.csv --output results/figures

Matplotlib is optional: install it with ``pip install -e ".[evaluation]"``.
No game or agent is run by this module.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import Any

COLORS = ("#5e81ac", "#d08770", "#a3be8c", "#b48ead", "#88c0d0", "#bf616a")


def read_csv(path: Path, required: Sequence[str]) -> list[dict[str, str]]:
    """Read a nonempty CSV and explain missing columns before plotting."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns: {', '.join(sorted(missing))}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path}: no data rows")
    return rows


def number(row: dict[str, str], column: str) -> float:
    value = float(row[column])
    if not math.isfinite(value):
        raise ValueError(f"{column} must be finite, got {row[column]!r}")
    return value


def save_figure(figure: Any, output: Path, stem: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    figure.savefig(output / f"{stem}.png", dpi=180, bbox_inches="tight")


def plot_comparison(plt: Any, rows: list[dict[str, str]], output: Path) -> None:
    """Show every episode, the mean, and sample SD for required metrics."""
    agents = list(dict.fromkeys(row["agent"] for row in rows))
    metrics = (("score", "Final score"), ("waves_cleared", "Waves cleared"), ("lives_lost", "Lives lost"))
    figure, axes = plt.subplots(1, 3, figsize=(max(12, len(agents) * 2.7), 4.8), squeeze=False)
    counts = {agent: sum(row["agent"] == agent for row in rows) for agent in agents}
    labels = {"dummy": "Random", "scripted": "Scripted", "predictive": "Predictive",
              "optimized": "Optimized", "no_prediction": "No aim\nprediction", "no_dodge": "No dodge",
              "current": "Atual\n(CEM)", "evolutionary": "Genético\n(GA)",
              "reinforcement": "Q-learning", "untrained_rl": "RL sem treino"}
    for axis, (metric, label) in zip(axes[0], metrics):
        for index, agent in enumerate(agents):
            values = [number(row, metric) for row in rows if row["agent"] == agent]
            mean = statistics.mean(values)
            spread = statistics.stdev(values) if len(values) > 1 else 0.0
            color = COLORS[index % len(COLORS)]
            # Deterministic jitter is independent of evaluation/training RNGs.
            offsets = [((sample * 0.61803398875) % 1 - 0.5) * 0.32 for sample in range(len(values))]
            axis.scatter([index + offset for offset in offsets], values, color=color, alpha=0.45, s=18)
            axis.errorbar(index, mean, yerr=spread, fmt="D", color="#2e3440", capsize=6, markersize=6)
        axis.set_xticks(range(len(agents)), [f"{labels.get(agent, agent)}\n(n={counts[agent]})" for agent in agents])
        axis.tick_params(axis="x", labelsize=9)
        axis.set_ylabel(label)
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    figure.suptitle("Agent comparison: episodes, mean, and sample standard deviation")
    figure.tight_layout()
    save_figure(figure, output, "agent_comparison")
    plt.close(figure)


def plot_learning(plt: Any, rows: list[dict[str, str]], output: Path) -> None:
    """Plot logged candidate means, spread, and validation-selected incumbent."""
    x_column = "evaluations" if "evaluations" in rows[0] else "generation"
    x = [number(row, x_column) for row in rows]
    figure, axis = plt.subplots(figsize=(8.5, 4.7))
    for prefix, label, color in (
        ("train", "Training candidate", COLORS[0]), ("validation", "Validation candidate", COLORS[1]),
    ):
        means = [number(row, f"{prefix}_mean") for row in rows]
        axis.plot(x, means, marker="o", markersize=4, label=label, color=color)
        if f"{prefix}_std" in rows[0]:
            spreads = [number(row, f"{prefix}_std") for row in rows]
            axis.fill_between(x, [mean - sd for mean, sd in zip(means, spreads)],
                              [mean + sd for mean, sd in zip(means, spreads)], color=color, alpha=0.14)
    if "best_validation_mean" in rows[0]:
        axis.step(x, [number(row, "best_validation_mean") for row in rows], where="post",
                  color=COLORS[2], linestyle="--", label="Selected validation incumbent")
    axis.set_xlabel("Episode evaluations (training + validation)" if x_column == "evaluations" else "Generation")
    axis.set_ylabel("Mean final score")
    axis.set_title("Parameter optimization on separate training and validation seeds")
    axis.grid(alpha=0.2)
    axis.legend(fontsize=9)
    figure.tight_layout()
    save_figure(figure, output, "learning_curve")
    plt.close(figure)


def plot_training_runs(plt: Any, paths: list[Path], output: Path) -> None:
    """Display independent optimizer runs without confusing them with episode SD."""
    series = []
    for path in paths:
        rows = read_csv(path, ("best_validation_mean",))
        column = next(
            (name for name in ("evaluations", "environment_steps", "episode", "generation") if name in rows[0]), None,
        )
        if column is None:
            raise ValueError(f"{path}: missing evaluation or episode budget column")
        series.append((path, rows, column))
    columns = {column for _, _, column in series}
    if len(columns) != 1:
        raise ValueError("independent histories must use the same budget unit")
    column = columns.pop()
    figure, axis = plt.subplots(figsize=(8.5, 4.7))
    for index, (path, rows, _) in enumerate(series):
        axis.step([number(row, column) for row in rows],
                  [number(row, "best_validation_mean") for row in rows], where="post",
                  label=path.stem.replace(".history", ""), color=COLORS[index % len(COLORS)])
    labels = {"evaluations": "Total episode evaluations", "environment_steps": "Training environment steps",
              "episode": "Training episode", "generation": "Generation"}
    axis.set_xlabel(labels[column])
    axis.set_ylabel("Best validation mean game score")
    axis.set_title("Validation checkpoints across independent training seeds")
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8)
    figure.tight_layout()
    save_figure(figure, output, "training_runs")
    plt.close(figure)


def plot_trace(plt: Any, rows: list[dict[str, str]], output: Path) -> None:
    """Plot a complete recorded episode without selecting only successful frames."""
    times = [number(row, "time") for row in rows]
    figure, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1, 1, 1]})
    fields = (("score", "Score"), ("lives", "Lives remaining"), ("wave", "Current wave"), ("player_x", "Player column"))
    deaths = [
        times[index] for index in range(1, len(rows))
        if number(rows[index], "lives") < number(rows[index - 1], "lives")
    ]
    for index, (axis, (field, label)) in enumerate(zip(axes, fields)):
        axis.step(times, [number(row, field) for row in rows], where="post", color=COLORS[index])
        for death in deaths:
            axis.axvline(death, color="#bf616a", alpha=0.4, linestyle=":")
        axis.set_ylabel(label)
        axis.grid(alpha=0.2)
    axes[1].set_ylim(-0.1, 3.2)
    axes[1].set_yticks([0, 1, 2, 3])
    axes[-1].set_xlabel("Simulated time (seconds)")
    figure.suptitle("Recorded episode: progress, losses, and movement")
    figure.tight_layout()
    save_figure(figure, output, "episode_diagnostic")
    plt.close(figure)


def plot_study(plt: Any, study: Path, output: Path) -> None:
    """Keep variability between training runs separate from game-to-game SD."""
    rows = read_csv(study / "episodes.csv", ("phase", "condition", "training_seed", "seconds_limit",
                                           "game_seed", "score", "waves_cleared", "lives_lost"))
    with (study / "protocol.json").open(encoding="utf-8") as handle:
        selected = json.load(handle)["selected_training_seeds"]
    families = ("current", "evolutionary", "reinforcement")
    labels = ("CEM", "GA", "Q-learning")
    replicas = [row for row in rows if row["phase"] == "replicas" and float(row["seconds_limit"]) == 60]
    seeds = sorted({int(row["training_seed"]) for row in replicas if row["condition"] in families})
    if not seeds:
        raise ValueError("study contains no 60-second training-replica evaluations")
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for family_index, family in enumerate(families):
        for seed_index, seed in enumerate(seeds):
            episodes = [row for row in replicas if row["condition"] == family and int(row["training_seed"]) == seed]
            if not episodes:
                raise ValueError(f"study is missing {family} training seed {seed}")
            x = family_index + (seed_index - (len(seeds) - 1) / 2) * 0.16
            for axis, metric in zip(axes, ("score", "lives_lost")):
                values = [number(row, metric) for row in episodes]
                axis.errorbar(x, statistics.mean(values),
                              yerr=statistics.stdev(values) if len(values) > 1 else 0.0,
                              fmt="o", color=COLORS[seed_index % len(COLORS)], capsize=4, markersize=6,
                              label=f"Training seed {seed}" if family_index == 0 else None)
    for axis, label in zip(axes, ("Mean game score", "Mean lives lost")):
        axis.set_xticks(range(len(families)), labels)
        axis.set_ylabel(label)
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    figure.suptitle("Robustness across independently trained checkpoints")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=len(seeds), fontsize=9)
    figure.text(0.5, 0.012, "Each marker is one training run; bars show SD across its game seeds.",
                ha="center", fontsize=9)
    figure.tight_layout(rect=(0, 0.04, 1, 0.90))
    save_figure(figure, output, "robustness")
    plt.close(figure)

    # Only the checkpoints chosen before testing enter this horizon comparison.
    figure, axes = plt.subplots(1, 3, figsize=(12.5, 4.8))
    for family_index, family in enumerate(families):
        game_sets = []
        for horizon_index, (phase, seconds) in enumerate((("replicas", 60), ("long_horizon", 180))):
            episodes = [row for row in rows if row["phase"] == phase and row["condition"] == family
                        and int(row["training_seed"]) == int(selected[family])
                        and float(row["seconds_limit"]) == seconds]
            if not episodes:
                raise ValueError(f"study is missing selected {family} checkpoint at {seconds} seconds")
            game_sets.append({int(row["game_seed"]) for row in episodes})
            x = family_index + (-0.13 if horizon_index == 0 else 0.13)
            for axis, metric in zip(axes, ("score", "waves_cleared", "lives_lost")):
                values = [number(row, metric) for row in episodes]
                axis.errorbar(x, statistics.mean(values),
                              yerr=statistics.stdev(values) if len(values) > 1 else 0.0,
                              fmt="o", color=COLORS[horizon_index], capsize=4, markersize=6,
                              label=f"{seconds} seconds" if family_index == 0 else None)
        if game_sets[0] != game_sets[1]:
            raise ValueError(f"60/180-second game seeds do not match for {family}")
    for axis, label in zip(axes, ("Final score", "Waves cleared", "Lives lost")):
        axis.set_xticks(range(len(families)), labels)
        axis.set_ylabel(label)
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    figure.suptitle("Same selected checkpoints and game seeds at 60 and 180 seconds")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=2, fontsize=9)
    figure.text(0.5, 0.012, "Markers: game means; bars: sample SD. Episodes end at game over or the time limit.",
                ha="center", fontsize=9)
    figure.tight_layout(rect=(0, 0.04, 1, 0.90))
    save_figure(figure, output, "horizon")
    plt.close(figure)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, help="Evaluation episodes.csv")
    parser.add_argument("--agents", nargs="+", help="Optional agent labels to include from the results CSV")
    parser.add_argument("--history", type=Path, help="Optimizer .history.csv")
    parser.add_argument("--histories", nargs="+", type=Path, help="Independent training-run history CSVs")
    parser.add_argument("--trace", type=Path, help="One episode trace CSV")
    parser.add_argument("--study", type=Path, help="Complementary study directory (episodes.csv and protocol.json)")
    parser.add_argument("--output", type=Path, default=Path("results/figures"), help="Figure output directory")
    args = parser.parse_args(argv)
    if not any((args.results, args.history, args.histories, args.trace, args.study)):
        parser.error("provide --results, --history, --histories, --trace, or --study")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        parser.error('plotting requires matplotlib; install with: pip install -e ".[evaluation]"')
    try:
        if args.results:
            rows = read_csv(args.results, ("agent", "score", "waves_cleared", "lives_lost"))
            if args.agents:
                unknown = set(args.agents) - {row["agent"] for row in rows}
                if unknown:
                    raise ValueError("unknown result agents: " + ", ".join(sorted(unknown)))
                rows = [row for row in rows if row["agent"] in args.agents]
            plot_comparison(plt, rows, args.output)
        if args.history:
            rows = read_csv(args.history, ("generation", "train_mean", "validation_mean"))
            plot_learning(plt, rows, args.output)
        if args.histories:
            plot_training_runs(plt, args.histories, args.output)
        if args.trace:
            rows = read_csv(args.trace, ("time", "score", "lives", "wave", "player_x"))
            plot_trace(plt, rows, args.output)
        if args.study:
            plot_study(plt, args.study, args.output)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(f"PNG figures written to {args.output}")


if __name__ == "__main__":
    main()
