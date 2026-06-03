from __future__ import annotations

import json
import os
import re
import sqlite3
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/retrieval_llm_rl_matplotlib")

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "diploma.db"
OUTPUT_DIR = ROOT / "artifacts" / "trackio_training_analysis"
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"
SMOOTHING_WINDOW = 10
FIGURE_SIZE = (10.5, 4.5)
PLOT_RECT = (0, 0, 0.78, 1)
LEGEND_ANCHOR = (1.01, 0.5)
METHOD_ORDER = {"DAPO": 0, "DR-GRPO": 1, "GRPO": 2}
REWARD_UNIT_ORDER = {"sequence": 0, "token": 1}

RAW_METRICS = [
    "train/rewards/reward_format/mean",
    "train/rewards/reward_format/std",
    "train/rewards/reward_ndcg/mean",
    "train/rewards/reward_ndcg/std",
    "train/reward",
    "train/reward_std",
    "train/frac_reward_zero_std",
    "train/completions/mean_length",
    "train/completions/min_length",
    "train/completions/max_length",
    "train/completions/clipped_ratio",
    "train/completions/mean_terminated_length",
    "train/completions/min_terminated_length",
    "train/completions/max_terminated_length",
    "train/completion_length",
]


def parse_run_name(run_name: str) -> dict[str, str]:
    name = run_name.removeprefix("esci-")
    reward_objective = name.rsplit("-ndcg-", maxsplit=1)[1]
    before_lora = name.split("-lora-rank-", maxsplit=1)[0]
    reward_unit = before_lora.rsplit("-", maxsplit=1)[1]
    algorithm = before_lora.removesuffix(f"-{reward_unit}").upper()

    return {
        "algorithm": algorithm,
        "reward_unit": reward_unit,
        "reward_objective": reward_objective,
    }


def load_metrics(db_path: Path) -> pd.DataFrame:
    with sqlite3.connect(db_path) as connection:
        rows = connection.execute("select run_name, step, metrics from metrics").fetchall()

    records = []
    for run_name, step, raw_metrics in rows:
        record = {"run_name": run_name, "step": step}
        record.update(json.loads(raw_metrics))
        record.update(parse_run_name(run_name))
        records.append(record)

    return pd.DataFrame(records).sort_values(["run_name", "step"])


def cleanup_outputs() -> None:
    for directory in [FIGURES_DIR, TABLES_DIR]:
        if not directory.exists():
            continue
        for path in directory.iterdir():
            if path.is_file():
                path.unlink()


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def display_metric(metric: str) -> str:
    name = metric.removeprefix("train/")
    return name.removeprefix("rewards/").removeprefix("completions/")


def run_label(row: pd.Series) -> str:
    return f"{row['algorithm']} / {row['reward_unit']}"


def available_raw_metrics(metrics: pd.DataFrame) -> list[str]:
    return [metric for metric in RAW_METRICS if metric in metrics.columns]


def smooth(values: pd.Series) -> pd.Series:
    return values.rolling(window=SMOOTHING_WINDOW, min_periods=1).mean()


def figure_name(reward_objective: str, metric: str) -> str:
    metric_name = slugify(display_metric(metric))
    return (
        f"trackio_training_{reward_objective}_objective_{metric_name}"
        "_all_methods_sequence_and_token"
    )


def plot_raw_metric(metrics: pd.DataFrame, reward_objective: str, metric: str) -> None:
    group = metrics[metrics["reward_objective"].eq(reward_objective)].copy()
    if group.empty:
        return
    group["line_label"] = group.apply(run_label, axis=1)
    group["method_order"] = group["algorithm"].map(METHOD_ORDER)
    group["reward_unit_order"] = group["reward_unit"].map(REWARD_UNIT_ORDER)
    group = group.sort_values(["method_order", "reward_unit_order", "step"])

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    for line_label, run_frame in group.groupby("line_label", sort=False):
        series = run_frame[["step", metric]].dropna().sort_values("step")
        if series.empty:
            continue
        ax.plot(series["step"], smooth(series[metric]), linewidth=1.4, label=line_label)

    metric_label = display_metric(metric)
    ax.set_xlabel("Step")
    ax.set_ylabel(metric_label)
    ax.grid(True, alpha=0.3)
    ax.legend(
        fontsize=8,
        loc="center left",
        bbox_to_anchor=LEGEND_ANCHOR,
        borderaxespad=0.0,
    )
    fig.tight_layout(rect=PLOT_RECT)

    name = figure_name(reward_objective, metric)
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_report(metrics: pd.DataFrame, metric_names: list[str]) -> None:
    objectives = (
        metrics[["reward_objective"]]
        .drop_duplicates()
        .sort_values("reward_objective")
    )
    figure_lines = [
        f"- `figures/{figure_name(row.reward_objective, metric)}.png`"
        for row in objectives.itertuples(index=False)
        for metric in metric_names
    ]
    metric_lines = [f"- `{display_metric(metric)}`" for metric in metric_names]

    report = "\n".join(
        [
            "# Raw Trackio reward/completion plots",
            "",
            f"Источник: `{DB_PATH.name}`.",
            "",
            f"Графики построены по исходным Trackio-метрикам из таблицы `metrics`: значения по `step` со сглаживанием rolling mean window={SMOOTHING_WINDOW}.",
            "",
            "Каждый PNG соответствует одной метрике и одному reward objective (`absolute` или `diff`) и содержит 6 линий: все комбинации `algorithm + reward_unit`.",
            "",
            "## Figures",
            "",
            *figure_lines,
            "",
            "## Metrics",
            "",
            *metric_lines,
            "",
        ]
    )
    (OUTPUT_DIR / "trackio_training_analysis_report.md").write_text(report, encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    cleanup_outputs()

    metrics = load_metrics(DB_PATH)
    metric_names = available_raw_metrics(metrics)

    objectives = (
        metrics[["reward_objective"]]
        .drop_duplicates()
        .sort_values("reward_objective")
    )
    for row in objectives.itertuples(index=False):
        for metric in metric_names:
            plot_raw_metric(metrics, row.reward_objective, metric)

    write_report(metrics, metric_names)


if __name__ == "__main__":
    main()
