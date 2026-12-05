"""Create static evaluation, optimization, and gameplay figures from raw CSV files.

Example:
    python -m agents.evolutionary_plots --results results/evolutionary/episodes.csv \
        --history models/evolutionary.history.csv --output results/evolutionary/figures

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
              "optimized": "GA otimizado", "no_prediction": "No aim\nprediction", "no_dodge": "No dodge",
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
    axis.set_title("Genetic algorithm: training and validation")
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
    """Plot paired game differences and the study's precomputed bootstrap CIs."""
    rows = read_csv(study / "episodes.csv", ("phase", "condition", "training_seed", "seconds_limit",
                                           "game_seed", "score"))
    with (study / "protocol.json").open(encoding="utf-8") as handle:
        selected = json.load(handle)["selected_training_seeds"]
    with (study / "statistics.json").open(encoding="utf-8") as handle:
        study_statistics = json.load(handle)
    contrasts = study_statistics["selected_policy_differences"]
    figure, axis = plt.subplots(figsize=(9.5, 4.7))
    for index, (phase, seconds) in enumerate((("replicas", 60), ("long_horizon", 180))):
        conditions = {}
        for family in ("current", "evolutionary"):
            episodes = [row for row in rows if row["phase"] == phase and row["condition"] == family
                        and int(row["training_seed"]) == int(selected[family])
                        and float(row["seconds_limit"]) == seconds]
            conditions[family] = {int(row["game_seed"]): number(row, "score") for row in episodes}
            if len(conditions[family]) != len(episodes):
                raise ValueError(f"duplicate selected-checkpoint episodes for {family} at {seconds} seconds")
        if not conditions["current"] or conditions["current"].keys() != conditions["evolutionary"].keys():
            raise ValueError(f"CEM/GA paired game seeds do not match at {seconds} seconds")
        differences = [conditions["evolutionary"][seed] - conditions["current"][seed]
                       for seed in sorted(conditions["current"])]
        matches = [entry for entry in contrasts if entry["phase"] == phase
                   and float(entry["seconds_limit"]) == seconds
                   and entry["comparison"] == "evolutionary-current"]
        if len(matches) != 1:
            raise ValueError(f"statistics.json must contain one GA-CEM contrast at {seconds} seconds")
        contrast = matches[0]
        mean = float(contrast["mean"])
        low, high = map(float, contrast["ci95"])
        if (not all(math.isfinite(value) for value in (mean, low, high)) or low > high
                or len(differences) != int(contrast["n_game_seeds"])
                or not math.isclose(statistics.mean(differences), mean, abs_tol=1e-8)):
            raise ValueError("statistics.json does not match the paired episode CSV")
        offsets = [((sample * 0.61803398875) % 1 - 0.5) * 0.28 for sample in range(len(differences))]
        axis.scatter(differences, [index + offset for offset in offsets], color=COLORS[index],
                     alpha=0.5, s=25, label="Individual paired game difference" if index == 0 else None)
        axis.hlines(index, low, high, color="#2e3440", linewidth=2.5,
                    label="Mean and bootstrap 95% CI" if index == 0 else None)
        axis.plot((low, low), (index - 0.07, index + 0.07), color="#2e3440")
        axis.plot((high, high), (index - 0.07, index + 0.07), color="#2e3440")
        axis.scatter([mean], [index], color="#2e3440", marker="D", s=55, zorder=4)
    axis.axvline(0, color="#4c566a", linestyle="--", alpha=0.7)
    axis.set_yticks((0, 1), ("60 seconds", "180 seconds"))
    axis.set_ylim(-0.4, 1.5)
    axis.set_xlabel("Score difference (GA minus CEM)")
    axis.set_title("Paired comparison of validation-selected checkpoints")
    axis.grid(axis="x", alpha=0.2)
    axis.set_axisbelow(True)
    axis.legend(loc="upper right", fontsize=9)
    bootstrap = study_statistics["bootstrap"]
    figure.text(0.5, 0.012,
                f"Percentile bootstrap: {int(bootstrap['resamples']):,} paired resamples; "
                "uncertainty over game seeds only.",
                ha="center", fontsize=9)
    figure.tight_layout(rect=(0, 0.045, 1, 1))
    save_figure(figure, output, "paired_comparison")
    plt.close(figure)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, help="Evaluation episodes.csv")
    parser.add_argument("--agents", nargs="+", help="Optional agent labels to include from the results CSV")
    parser.add_argument("--history", type=Path, help="Optimizer .history.csv")
    parser.add_argument("--histories", nargs="+", type=Path, help="Independent training-run history CSVs")
    parser.add_argument("--trace", type=Path, help="One episode trace CSV")
    parser.add_argument("--study", type=Path, help="Complementary study directory with paired bootstrap statistics")
    parser.add_argument(
        "--output", type=Path, default=Path("results/evolutionary/figures"), help="Figure output directory",
    )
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
