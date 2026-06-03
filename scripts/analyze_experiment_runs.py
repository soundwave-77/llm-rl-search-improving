from __future__ import annotations

import math
import os
import re
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/retrieval_llm_rl_matplotlib")

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import pandas as pd
from scipy import stats as scipy_stats
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "runs"
OUTPUT_DIR = ROOT / "artifacts" / "experiment_analysis"
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR = OUTPUT_DIR / "figures"

METRICS = ["ndcg", "recall", "average_precision"]
KS = [10, 100, 1000]
KEY_METRICS = ["ndcg@10", "ndcg@100", "ndcg@1000"]
RECALL_METRICS = ["recall@10", "recall@100", "recall@1000"]

METRIC_LABELS = {
    "ndcg": "nDCG",
    "recall": "Recall",
    "average_precision": "Average Precision",
    "ndcg@10": "nDCG@10",
    "ndcg@100": "nDCG@100",
    "ndcg@1000": "nDCG@1000",
    "recall@10": "Recall@10",
    "recall@100": "Recall@100",
    "recall@1000": "Recall@1000",
    "average_precision@10": "AP@10",
    "average_precision@100": "AP@100",
    "average_precision@1000": "AP@1000",
}


def parse_run_name(run: str) -> dict[str, str | int]:
    name = run.removeprefix("esci-")
    objective = name.rsplit("-ndcg-", maxsplit=1)[1]
    before_lora = name.split("-lora-rank-", maxsplit=1)[0]
    reward_unit = before_lora.rsplit("-", maxsplit=1)[1]
    algorithm = before_lora.removesuffix(f"-{reward_unit}")
    rank_match = re.search(r"-lora-rank-(\d+)-", name)
    lora_rank = int(rank_match.group(1)) if rank_match else 0

    return {
        "run": run,
        "algorithm": algorithm.upper(),
        "reward_unit": reward_unit,
        "reward_objective": objective,
        "lora_rank": lora_rank,
        "display_name": f"{algorithm.upper()} / {reward_unit} / {objective}",
    }


def metric_columns() -> list[str]:
    return [f"{metric}@{k}" for metric in METRICS for k in KS]


def load_summary() -> tuple[pd.Series, pd.DataFrame]:
    rows = []
    baseline_rows = []

    for path in sorted(RUNS_DIR.glob("*_summary_by_k.csv")):
        frame = pd.read_csv(path)
        baseline_rows.append(frame[frame["run"] == "baseline"].iloc[0])
        model_row = frame[frame["run"] != "baseline"].iloc[0].to_dict()
        model_row.update(parse_run_name(model_row["run"]))
        rows.append(model_row)

    baseline = pd.DataFrame(baseline_rows).drop(columns=["run"]).mean()
    summary = pd.DataFrame(rows)

    for column in metric_columns():
        summary[f"{column}_baseline"] = baseline[column]
        summary[f"{column}_delta"] = summary[column] - baseline[column]
        summary[f"{column}_relative_pct"] = summary[f"{column}_delta"] / baseline[column] * 100

    return baseline, summary.sort_values("ndcg@100_delta", ascending=False).reset_index(drop=True)


def load_per_example(summary: pd.DataFrame) -> pd.DataFrame:
    frames = []
    metadata = summary.set_index("run")[
        ["algorithm", "reward_unit", "reward_objective", "display_name"]
    ].to_dict("index")

    for path in sorted(RUNS_DIR.glob("*_per_example_by_k.csv")):
        frame = pd.read_csv(path)
        run = frame.loc[frame["run"] != "baseline", "run"].iloc[0]
        baseline = frame[frame["run"] == "baseline"].set_index("example_id")
        model = frame[frame["run"] == run].set_index("example_id")

        deltas = model[metric_columns()] - baseline[metric_columns()]
        deltas = deltas.reset_index()
        deltas.insert(1, "run", run)
        for key, value in metadata[run].items():
            deltas[key] = value
        frames.append(deltas)

    return pd.concat(frames, ignore_index=True)


def build_long_summary(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in summary.iterrows():
        for metric in METRICS:
            for k in KS:
                column = f"{metric}@{k}"
                rows.append(
                    {
                        "run": row["run"],
                        "display_name": row["display_name"],
                        "algorithm": row["algorithm"],
                        "reward_unit": row["reward_unit"],
                        "reward_objective": row["reward_objective"],
                        "metric": metric,
                        "k": k,
                        "value": row[column],
                        "baseline": row[f"{column}_baseline"],
                        "delta": row[f"{column}_delta"],
                        "relative_pct": row[f"{column}_relative_pct"],
                    }
                )
    return pd.DataFrame(rows)


def build_per_example_stats(deltas: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n = deltas["example_id"].nunique()

    for run, group in deltas.groupby("run"):
        metadata = group.iloc[0]
        for column in metric_columns():
            values = group[column]
            std = values.std(ddof=1)
            ci = scipy_stats.t.ppf(0.975, df=n - 1) * scipy_stats.sem(values)
            rows.append(
                {
                    "run": run,
                    "display_name": metadata["display_name"],
                    "algorithm": metadata["algorithm"],
                    "reward_unit": metadata["reward_unit"],
                    "reward_objective": metadata["reward_objective"],
                    "metric": column,
                    "n_examples": n,
                    "mean_delta": values.mean(),
                    "median_delta": values.median(),
                    "std_delta": std,
                    "ci95_low": values.mean() - ci,
                    "ci95_high": values.mean() + ci,
                    "p05": values.quantile(0.05),
                    "p25": values.quantile(0.25),
                    "p75": values.quantile(0.75),
                    "p95": values.quantile(0.95),
                    "improved_share": (values > 1e-12).mean(),
                    "unchanged_share": (values.abs() <= 1e-12).mean(),
                    "degraded_share": (values < -1e-12).mean(),
                }
            )

    return pd.DataFrame(rows)


def build_factor_tables(summary_long: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    key = summary_long[summary_long["metric"].eq("ndcg")].copy()

    factor_means = (
        key.groupby(["metric", "k", "algorithm", "reward_unit", "reward_objective"], as_index=False)
        .agg(delta=("delta", "mean"), relative_pct=("relative_pct", "mean"))
        .sort_values(["k", "delta"], ascending=[True, False])
    )

    unit_rows = []
    for (algorithm, objective, k), group in key.groupby(["algorithm", "reward_objective", "k"]):
        values = group.set_index("reward_unit")["delta"]
        if {"token", "sequence"}.issubset(values.index):
            unit_rows.append(
                {
                    "algorithm": algorithm,
                    "reward_objective": objective,
                    "k": k,
                    "token_minus_sequence_delta": values["token"] - values["sequence"],
                }
            )

    objective_rows = []
    for (algorithm, unit, k), group in key.groupby(["algorithm", "reward_unit", "k"]):
        values = group.set_index("reward_objective")["delta"]
        if {"absolute", "diff"}.issubset(values.index):
            objective_rows.append(
                {
                    "algorithm": algorithm,
                    "reward_unit": unit,
                    "k": k,
                    "diff_minus_absolute_delta": values["diff"] - values["absolute"],
                }
            )

    return factor_means, pd.DataFrame(unit_rows), pd.DataFrame(objective_rows)


def pp(value: float) -> float:
    return value * 100


def pct(value: float) -> float:
    return value * 100


def write_rounded_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.round(4).to_csv(path, index=False, float_format="%.4f")


def cleanup_outputs() -> None:
    for directory in [TABLES_DIR, FIGURES_DIR]:
        if directory.exists():
            for path in directory.iterdir():
                if path.is_file():
                    path.unlink()

    for path in [
        OUTPUT_DIR / "experiment_analysis_report.md",
        OUTPUT_DIR / "experiment_analysis.xlsx",
    ]:
        if path.exists():
            path.unlink()


def build_key_results(summary: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "display_name",
        "algorithm",
        "reward_unit",
        "reward_objective",
        "ndcg@10",
        "ndcg@10_delta",
        "ndcg@100",
        "ndcg@100_delta",
        "ndcg@1000",
        "ndcg@1000_delta",
        "recall@1000",
        "recall@1000_delta",
        "average_precision@1000",
        "average_precision@1000_delta",
    ]
    return summary[columns].sort_values("ndcg@100_delta", ascending=False).reset_index(drop=True)


def metric_with_relative_pct(value: float, relative_pct: float | None, percent_symbol: str = "%") -> str:
    if relative_pct is None:
        return f"{value:.4f} / --"
    return f"{value:.4f} / {relative_pct:+.2f}{percent_symbol}"


def bold_if_best(text: str, value: float, best_value: float, style: str) -> str:
    if not math.isclose(value, best_value, rel_tol=0.0, abs_tol=5e-13):
        return text
    if style == "latex":
        return rf"\textbf{{{text}}}"
    if style == "markdown":
        return f"**{text}**"
    return text


def build_experiment_comparison(baseline: pd.Series, summary: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {
            "Метод": "baseline",
            "Единица оценки награды": "",
            "Тип награды": "",
            "recall@10": metric_with_relative_pct(baseline["recall@10"], None),
            "ndcg@10": metric_with_relative_pct(baseline["ndcg@10"], None),
            "recall@100": metric_with_relative_pct(baseline["recall@100"], None),
            "ndcg@100": metric_with_relative_pct(baseline["ndcg@100"], None),
            "recall@1000": metric_with_relative_pct(baseline["recall@1000"], None),
            "ndcg@1000": metric_with_relative_pct(baseline["ndcg@1000"], None),
        }
    ]

    for _, row in summary.sort_values("ndcg@100_delta", ascending=False).iterrows():
        rows.append(
            {
                "Метод": row["algorithm"],
                "Единица оценки награды": row["reward_unit"],
                "Тип награды": row["reward_objective"],
                "recall@10": metric_with_relative_pct(row["recall@10"], row["recall@10_relative_pct"]),
                "ndcg@10": metric_with_relative_pct(row["ndcg@10"], row["ndcg@10_relative_pct"]),
                "recall@100": metric_with_relative_pct(row["recall@100"], row["recall@100_relative_pct"]),
                "ndcg@100": metric_with_relative_pct(row["ndcg@100"], row["ndcg@100_relative_pct"]),
                "recall@1000": metric_with_relative_pct(row["recall@1000"], row["recall@1000_relative_pct"]),
                "ndcg@1000": metric_with_relative_pct(row["ndcg@1000"], row["ndcg@1000_relative_pct"]),
            }
        )

    return pd.DataFrame(rows)


def latex_escape(value: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in value)


def build_grouped_comparison_latex(baseline: pd.Series, summary: pd.DataFrame) -> str:
    models = summary.copy()
    algorithm_order = ["DAPO", "DR-GRPO", "GRPO"]
    reward_unit_order = ["token", "sequence"]
    objective_order = ["absolute", "diff"]
    models["algorithm_order"] = models["algorithm"].map({value: i for i, value in enumerate(algorithm_order)})
    models["reward_unit_order"] = models["reward_unit"].map({value: i for i, value in enumerate(reward_unit_order)})
    models["objective_order"] = models["reward_objective"].map({value: i for i, value in enumerate(objective_order)})
    models = models.sort_values(["algorithm_order", "reward_unit_order", "objective_order"])
    latex_percent = r"\%"
    best_values = {
        column: max(float(baseline[column]), float(summary[column].max()))
        for column in ["recall@10", "ndcg@10", "recall@100", "ndcg@100", "recall@1000", "ndcg@1000"]
    }

    lines = [
        r"% Requires: \usepackage{booktabs,multirow,graphicx}",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\caption{Сравнение baseline и вариантов RL-обучения}",
        r"\label{tab:experiment-comparison}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lllrrrrrr}",
        r"\toprule",
        (
            r"Метод & Единица оценки награды & Тип награды & "
            r"Recall@10 & nDCG@10 & Recall@100 & nDCG@100 & Recall@1000 & nDCG@1000 \\"
        ),
        r"\midrule",
        (
            r"Baseline & -- & -- & "
            f"{bold_if_best(metric_with_relative_pct(baseline['recall@10'], None, latex_percent), baseline['recall@10'], best_values['recall@10'], 'latex')} & "
            f"{bold_if_best(metric_with_relative_pct(baseline['ndcg@10'], None, latex_percent), baseline['ndcg@10'], best_values['ndcg@10'], 'latex')} & "
            f"{bold_if_best(metric_with_relative_pct(baseline['recall@100'], None, latex_percent), baseline['recall@100'], best_values['recall@100'], 'latex')} & "
            f"{bold_if_best(metric_with_relative_pct(baseline['ndcg@100'], None, latex_percent), baseline['ndcg@100'], best_values['ndcg@100'], 'latex')} & "
            f"{bold_if_best(metric_with_relative_pct(baseline['recall@1000'], None, latex_percent), baseline['recall@1000'], best_values['recall@1000'], 'latex')} & "
            f"{bold_if_best(metric_with_relative_pct(baseline['ndcg@1000'], None, latex_percent), baseline['ndcg@1000'], best_values['ndcg@1000'], 'latex')} \\\\"
        ),
        r"\midrule",
    ]

    for algorithm, algorithm_group in models.groupby("algorithm", sort=False):
        algorithm_rows = len(algorithm_group)
        first_algorithm_row = True

        for reward_unit, unit_group in algorithm_group.groupby("reward_unit", sort=False):
            unit_rows = len(unit_group)
            first_unit_row = True

            for _, row in unit_group.iterrows():
                algorithm_cell = (
                    rf"\multirow{{{algorithm_rows}}}{{*}}{{{latex_escape(algorithm)}}}"
                    if first_algorithm_row
                    else ""
                )
                reward_unit_cell = (
                    rf"\multirow{{{unit_rows}}}{{*}}{{{latex_escape(reward_unit)}}}"
                    if first_unit_row
                    else ""
                )
                lines.append(
                    " & ".join(
                        [
                            algorithm_cell,
                            reward_unit_cell,
                            latex_escape(row["reward_objective"]),
                            bold_if_best(metric_with_relative_pct(row["recall@10"], row["recall@10_relative_pct"], latex_percent), row["recall@10"], best_values["recall@10"], "latex"),
                            bold_if_best(metric_with_relative_pct(row["ndcg@10"], row["ndcg@10_relative_pct"], latex_percent), row["ndcg@10"], best_values["ndcg@10"], "latex"),
                            bold_if_best(metric_with_relative_pct(row["recall@100"], row["recall@100_relative_pct"], latex_percent), row["recall@100"], best_values["recall@100"], "latex"),
                            bold_if_best(metric_with_relative_pct(row["ndcg@100"], row["ndcg@100_relative_pct"], latex_percent), row["ndcg@100"], best_values["ndcg@100"], "latex"),
                            bold_if_best(metric_with_relative_pct(row["recall@1000"], row["recall@1000_relative_pct"], latex_percent), row["recall@1000"], best_values["recall@1000"], "latex"),
                            bold_if_best(metric_with_relative_pct(row["ndcg@1000"], row["ndcg@1000_relative_pct"], latex_percent), row["ndcg@1000"], best_values["ndcg@1000"], "latex"),
                        ]
                    )
                    + r" \\"
                )
                first_algorithm_row = False
                first_unit_row = False

        if algorithm != models["algorithm"].iloc[-1]:
            lines.append(r"\addlinespace")

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def build_stability_table(stats: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "display_name",
        "algorithm",
        "reward_unit",
        "reward_objective",
        "n_examples",
        "mean_delta",
        "ci95_low",
        "ci95_high",
        "improved_share",
        "unchanged_share",
        "degraded_share",
    ]
    return (
        stats[stats["metric"].eq("ndcg@100")][columns]
        .sort_values("mean_delta", ascending=False)
        .reset_index(drop=True)
    )


def build_factor_summary(summary_long: pd.DataFrame) -> pd.DataFrame:
    data = summary_long[summary_long["metric"].eq("ndcg")].copy()
    rows = []

    for factor in ["algorithm", "reward_unit", "reward_objective"]:
        grouped = data.groupby(factor)["delta"].mean().sort_values(ascending=False)
        for value, delta in grouped.items():
            rows.append(
                {
                    "factor": factor,
                    "value": value,
                    "mean_ndcg_delta": delta,
                    "mean_ndcg_delta_pp": pp(delta),
                }
            )

    return pd.DataFrame(rows)


def save_tables(
    baseline: pd.Series,
    summary: pd.DataFrame,
    summary_long: pd.DataFrame,
    stats: pd.DataFrame,
) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    baseline.to_frame("baseline").round(4).to_csv(
        TABLES_DIR / "baseline_metric_values_by_k.csv", float_format="%.4f"
    )
    write_rounded_csv(
        build_experiment_comparison(baseline, summary),
        TABLES_DIR / "all_experiments_vs_baseline_metric_values_and_relative_improvement.csv",
    )
    (TABLES_DIR / "all_experiments_vs_baseline_grouped_by_method_reward_unit_reward_objective.tex").write_text(
        build_grouped_comparison_latex(baseline, summary),
        encoding="utf-8",
    )
    write_rounded_csv(build_key_results(summary), TABLES_DIR / "top_experiment_results_by_metric.csv")
    write_rounded_csv(
        build_stability_table(stats),
        TABLES_DIR / "per_example_delta_stats_for_ndcg_at_100.csv",
    )
    write_rounded_csv(
        build_factor_summary(summary_long),
        TABLES_DIR / "factor_effects_summary_for_ndcg_relative_improvement.csv",
    )


def setup_style() -> None:
    sns.set_theme(
        context="paper",
        style="whitegrid",
        font="DejaVu Sans",
        rc={
            "figure.dpi": 140,
            "savefig.dpi": 240,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
        },
    )


def save_figure(fig: plt.Figure, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def sorted_experiment_stats(stats: pd.DataFrame, metric: str) -> pd.DataFrame:
    algorithm_order = {"DAPO": 0, "DR-GRPO": 1, "GRPO": 2}
    reward_unit_order = {"token": 0, "sequence": 1}
    objective_order = {"absolute": 0, "diff": 1}

    data = stats[stats["metric"].eq(metric)].copy()
    data["algorithm_order"] = data["algorithm"].map(algorithm_order)
    data["reward_unit_order"] = data["reward_unit"].map(reward_unit_order)
    data["objective_order"] = data["reward_objective"].map(objective_order)
    return data.sort_values(["algorithm_order", "reward_unit_order", "objective_order"]).reset_index(drop=True)


def plot_metric_ci(stats: pd.DataFrame, baseline: pd.Series, metric: str, filename: str) -> None:
    data = sorted_experiment_stats(stats, metric)
    baseline_value = baseline[metric]
    y = list(range(len(data)))
    mean = data["mean_delta"] / baseline_value * 100
    low = data["ci95_low"] / baseline_value * 100
    high = data["ci95_high"] / baseline_value * 100

    palette = {
        "DAPO": "#4C78A8",
        "DR-GRPO": "#F58518",
        "GRPO": "#54A24B",
    }

    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    for idx, row in data.iterrows():
        color = palette[row["algorithm"]]
        ax.errorbar(
            mean.iloc[idx],
            y[idx],
            xerr=[[mean.iloc[idx] - low.iloc[idx]], [high.iloc[idx] - mean.iloc[idx]]],
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=1.8,
            capsize=3,
        )

    ax.axvline(0, color="#333333", lw=1)
    ax.set_yticks(list(y), labels=data["display_name"])
    ax.invert_yaxis()
    ax.set_xlabel("Прирост, %")
    ax.set_ylabel("")
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    handles = [
        plt.Line2D([0], [0], marker="o", color=color, linestyle="", label=algorithm)
        for algorithm, color in palette.items()
    ]
    ax.legend(handles=handles, title="", frameon=False, loc="lower right")
    save_figure(fig, filename)


def plot_factor_effect(summary_long: pd.DataFrame, factor: str, filename: str) -> None:
    data = summary_long[
        summary_long["metric"].isin(["ndcg", "recall"]) & summary_long["k"].isin(KS)
    ].copy()

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
    legend_handles = None
    legend_labels = None

    for ax, metric, title in [
        (axes[0], "ndcg", "nDCG"),
        (axes[1], "recall", "Recall"),
    ]:
        metric_data = data[data["metric"].eq(metric)]
        grouped = metric_data.groupby([factor, "k"], as_index=False)["relative_pct"].mean()
        sns.barplot(data=grouped, x="k", y="relative_pct", hue=factor, ax=ax)
        ax.axhline(0, color="#333333", lw=1)
        ax.set_xlabel("Размер выдачи")
        ax.set_ylabel("Средний прирост, %" if ax is axes[0] else "")
        ax.set_title(title)
        handles, labels = ax.get_legend_handles_labels()
        if legend_handles is None:
            legend_handles = handles
            legend_labels = labels
        legend = ax.get_legend()
        if legend is not None:
            legend.remove()
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))

    if legend_handles and legend_labels:
        fig.legend(
            legend_handles,
            legend_labels,
            loc="lower center",
            ncol=len(legend_labels),
            frameon=False,
            bbox_to_anchor=(0.5, -0.02),
        )

    save_figure(fig, filename)


def make_figures(baseline: pd.Series, summary_long: pd.DataFrame, stats: pd.DataFrame) -> None:
    setup_style()
    for filename, metric in [
        ("relative_improvement_confidence_interval_95_recall_at_10_by_experiment", "recall@10"),
        ("relative_improvement_confidence_interval_95_ndcg_at_10_by_experiment", "ndcg@10"),
        ("relative_improvement_confidence_interval_95_recall_at_100_by_experiment", "recall@100"),
        ("relative_improvement_confidence_interval_95_ndcg_at_100_by_experiment", "ndcg@100"),
        ("relative_improvement_confidence_interval_95_recall_at_1000_by_experiment", "recall@1000"),
        ("relative_improvement_confidence_interval_95_ndcg_at_1000_by_experiment", "ndcg@1000"),
    ]:
        plot_metric_ci(stats, baseline, metric, filename)
    for factor, filename in [
        ("algorithm", "factor_effects_by_method_recall_ndcg_relative_improvement"),
        ("reward_unit", "factor_effects_by_reward_unit_recall_ndcg_relative_improvement"),
        ("reward_objective", "factor_effects_by_reward_objective_recall_ndcg_relative_improvement"),
    ]:
        plot_factor_effect(summary_long, factor, filename)


def format_pct(value: float) -> str:
    return f"{pct(value):.4f}%"


def format_pp(value: float) -> str:
    return f"{pp(value):+.4f} п.п."


def top_rows(summary: pd.DataFrame, metric: str, n: int = 3) -> str:
    rows = []
    for _, row in summary.sort_values(f"{metric}_delta", ascending=False).head(n).iterrows():
        rows.append(
            f"| {row['display_name']} | {row[metric]:.4f} | {format_pp(row[f'{metric}_delta'])} | "
            f"{row[f'{metric}_relative_pct']:+.4f}% |"
        )
    return "\n".join(rows)


def comparison_rows_for_markdown(baseline: pd.Series, summary: pd.DataFrame) -> str:
    best_values = {
        column: max(float(baseline[column]), float(summary[column].max()))
        for column in ["recall@10", "ndcg@10", "recall@100", "ndcg@100", "recall@1000", "ndcg@1000"]
    }
    rows = [
        (
            "| baseline | -- | -- | "
            f"{bold_if_best(metric_with_relative_pct(baseline['recall@10'], None), baseline['recall@10'], best_values['recall@10'], 'markdown')} | "
            f"{bold_if_best(metric_with_relative_pct(baseline['ndcg@10'], None), baseline['ndcg@10'], best_values['ndcg@10'], 'markdown')} | "
            f"{bold_if_best(metric_with_relative_pct(baseline['recall@100'], None), baseline['recall@100'], best_values['recall@100'], 'markdown')} | "
            f"{bold_if_best(metric_with_relative_pct(baseline['ndcg@100'], None), baseline['ndcg@100'], best_values['ndcg@100'], 'markdown')} | "
            f"{bold_if_best(metric_with_relative_pct(baseline['recall@1000'], None), baseline['recall@1000'], best_values['recall@1000'], 'markdown')} | "
            f"{bold_if_best(metric_with_relative_pct(baseline['ndcg@1000'], None), baseline['ndcg@1000'], best_values['ndcg@1000'], 'markdown')} |"
        )
    ]

    for _, row in summary.sort_values("ndcg@100_delta", ascending=False).iterrows():
        rows.append(
            f"| {row['algorithm']} | {row['reward_unit']} | {row['reward_objective']} | "
            f"{bold_if_best(metric_with_relative_pct(row['recall@10'], row['recall@10_relative_pct']), row['recall@10'], best_values['recall@10'], 'markdown')} | "
            f"{bold_if_best(metric_with_relative_pct(row['ndcg@10'], row['ndcg@10_relative_pct']), row['ndcg@10'], best_values['ndcg@10'], 'markdown')} | "
            f"{bold_if_best(metric_with_relative_pct(row['recall@100'], row['recall@100_relative_pct']), row['recall@100'], best_values['recall@100'], 'markdown')} | "
            f"{bold_if_best(metric_with_relative_pct(row['ndcg@100'], row['ndcg@100_relative_pct']), row['ndcg@100'], best_values['ndcg@100'], 'markdown')} | "
            f"{bold_if_best(metric_with_relative_pct(row['recall@1000'], row['recall@1000_relative_pct']), row['recall@1000'], best_values['recall@1000'], 'markdown')} | "
            f"{bold_if_best(metric_with_relative_pct(row['ndcg@1000'], row['ndcg@1000_relative_pct']), row['ndcg@1000'], best_values['ndcg@1000'], 'markdown')} |"
        )

    return "\n".join(rows)


def make_markdown_report(
    baseline: pd.Series,
    summary: pd.DataFrame,
    summary_long: pd.DataFrame,
    stats: pd.DataFrame,
    unit_effects: pd.DataFrame,
    objective_effects: pd.DataFrame,
) -> None:
    best_10 = summary.sort_values("ndcg@10_delta", ascending=False).iloc[0]
    best_100 = summary.sort_values("ndcg@100_delta", ascending=False).iloc[0]
    best_1000 = summary.sort_values("ndcg@1000_delta", ascending=False).iloc[0]
    best_ap1000 = summary.sort_values("average_precision@1000_delta", ascending=False).iloc[0]
    best_recall1000 = summary.sort_values("recall@1000_delta", ascending=False).iloc[0]

    stats_100 = stats[stats["metric"].eq("ndcg@100")].set_index("run")
    best_100_stats = stats_100.loc[best_100["run"]]

    avg_by_algorithm = (
        summary_long[summary_long["metric"].eq("ndcg")]
        .groupby("algorithm")["delta"]
        .mean()
        .sort_values(ascending=False)
    )
    avg_by_unit = (
        summary_long[summary_long["metric"].eq("ndcg")]
        .groupby("reward_unit")["delta"]
        .mean()
        .sort_values(ascending=False)
    )
    avg_by_objective = (
        summary_long[summary_long["metric"].eq("ndcg")]
        .groupby("reward_objective")["delta"]
        .mean()
        .sort_values(ascending=False)
    )

    token_effect_100 = unit_effects[unit_effects["k"].eq(100)]["token_minus_sequence_delta"].mean()
    diff_effect_100 = objective_effects[objective_effects["k"].eq(100)]["diff_minus_absolute_delta"].mean()

    lines = [
        "# Анализ результатов экспериментов RL для retrieval",
        "",
        "## 1. Исходные данные и постановка сравнения",
        "",
        "В анализ включены CSV-файлы из каталога `runs/`. Каждый эксперимент содержит две строки в summary-файле: общий baseline и обученный вариант модели. Per-example файлы содержат 5000 запросов baseline и 5000 соответствующих запросов обученного варианта, что позволяет считать paired-разности метрик для каждого запроса.",
        "",
        "Сравнивались 12 вариантов обучения: 3 алгоритма (`GRPO`, `DR-GRPO`, `DAPO`), 2 варианта гранулярности reward (`token`, `sequence`) и 2 формулы reward (`absolute`, `diff`). Все варианты используют LoRA rank 16 и один набор LoRA-модулей `q/k/v/o/gate/up/down`.",
        "",
        "Метрики рассчитаны для размеров выдачи 10, 100 и 1000: `nDCG`, `Recall` и `Average Precision`. В тексте ниже основной акцент сделан на nDCG, так как обучение оптимизировало именно nDCG-oriented reward; Recall и Average Precision используются как дополнительные контрольные метрики.",
        "",
        "## 2. Baseline",
        "",
        "| Метрика | @10 | @100 | @1000 |",
        "|---|---:|---:|---:|",
        f"| nDCG | {baseline['ndcg@10']:.4f} | {baseline['ndcg@100']:.4f} | {baseline['ndcg@1000']:.4f} |",
        f"| Recall | {baseline['recall@10']:.4f} | {baseline['recall@100']:.4f} | {baseline['recall@1000']:.4f} |",
        f"| Average Precision | {baseline['average_precision@10']:.4f} | {baseline['average_precision@100']:.4f} | {baseline['average_precision@1000']:.4f} |",
        "",
        "Baseline уже дает достаточно высокий Recall@1000, поэтому улучшения в верхней части выдачи важнее, чем механическое добирание релевантных документов при большом размере выдачи.",
        "",
        "## 3. Сводная таблица экспериментов",
        "",
        "В таблице ниже baseline приведен как точка отсчета, остальные строки отсортированы по приросту `nDCG@100`.",
        "Для вставки в TeX-документ дополнительно сохранена сгруппированная версия таблицы: `tables/all_experiments_vs_baseline_grouped_by_method_reward_unit_reward_objective.tex`.",
        "",
        "| Метод | Единица оценки награды | Тип награды | Recall@10 | nDCG@10 | Recall@100 | nDCG@100 | Recall@1000 | nDCG@1000 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        comparison_rows_for_markdown(baseline, summary),
        "",
        "## 4. Основные результаты",
        "",
        f"Лучший результат по `nDCG@10` показал **{best_10['display_name']}**: {best_10['ndcg@10']:.4f}, прирост {format_pp(best_10['ndcg@10_delta'])} ({best_10['ndcg@10_relative_pct']:+.4f}%).",
        f"Лучший результат по `nDCG@100` показал **{best_100['display_name']}**: {best_100['ndcg@100']:.4f}, прирост {format_pp(best_100['ndcg@100_delta'])} ({best_100['ndcg@100_relative_pct']:+.4f}%).",
        f"Лучший результат по `nDCG@1000` показал **{best_1000['display_name']}**: {best_1000['ndcg@1000']:.4f}, прирост {format_pp(best_1000['ndcg@1000_delta'])} ({best_1000['ndcg@1000_relative_pct']:+.4f}%).",
        "",
        "Топ-3 по nDCG@100:",
        "",
        "| Вариант | nDCG@100 | Прирост | Относительный прирост |",
        "|---|---:|---:|---:|",
        top_rows(summary, "ndcg@100"),
        "",
        "Топ-3 по nDCG@10:",
        "",
        "| Вариант | nDCG@10 | Прирост | Относительный прирост |",
        "|---|---:|---:|---:|",
        top_rows(summary, "ndcg@10"),
        "",
        "Все обученные варианты улучшают baseline по nDCG для всех трех размеров выдачи. Это важный результат: оптимизация reward не приводит к деградации общего retrieval-качества и дает устойчивый прирост как в верхней части выдачи, так и при размере выдачи 100/1000.",
        "",
        "## 5. Дополнительные метрики",
        "",
        f"Максимальный прирост `Average Precision@1000` дал **{best_ap1000['display_name']}**: {format_pp(best_ap1000['average_precision@1000_delta'])}",
        f"Максимальный прирост `Recall@1000` дал **{best_recall1000['display_name']}**: {format_pp(best_recall1000['recall@1000_delta'])}",
        "",
        "Интерпретация: прирост AP подтверждает, что релевантные документы не просто появляются в выдаче, но в среднем поднимаются выше. Прирост Recall особенно заметен на @1000, но для дипломного вывода его стоит рассматривать как вспомогательный: большой размер выдачи менее чувствителен к порядку релевантных документов.",
        "",
        "## 6. Per-example устойчивость эффекта",
        "",
        f"Для лучшего варианта по nDCG@100 (**{best_100['display_name']}**) средняя paired-разность `nDCG@100` равна {best_100_stats['mean_delta']:.4f}, 95% CI [{best_100_stats['ci95_low']:.4f}; {best_100_stats['ci95_high']:.4f}].",
        f"Доля запросов с улучшением: {format_pct(best_100_stats['improved_share'])}; без изменений: {format_pct(best_100_stats['unchanged_share'])}; с ухудшением: {format_pct(best_100_stats['degraded_share'])}.",
        "Доверительный интервал считается по paired-разностям с использованием `scipy.stats`: стандартная ошибка среднего (`sem`) умножается на квантиль t-распределения Стьюдента для `n - 1` степеней свободы.",
        "",
        "Наличие ухудшений на части запросов ожидаемо для reranking/retrieval-оптимизации: модель меняет порядок документов, поэтому выигрыш на одних запросах может сопровождаться локальными потерями на других. Важный критерий здесь — положительное среднее paired-изменение и доверительный интервал, который не пересекает ноль.",
        "",
        "## 7. Сравнение факторов эксперимента",
        "",
        "Средний прирост nDCG по алгоритмам:",
        "",
        "| Алгоритм | Средний прирост nDCG, п.п. |",
        "|---|---:|",
    ]

    for algorithm, value in avg_by_algorithm.items():
        lines.append(f"| {algorithm} | {pp(value):+.4f} |")

    lines.extend(
        [
            "",
            "Средний прирост nDCG по гранулярности reward:",
            "",
            "| Гранулярность | Средний прирост nDCG, п.п. |",
            "|---|---:|",
        ]
    )
    for unit, value in avg_by_unit.items():
        lines.append(f"| {unit} | {pp(value):+.4f} |")

    lines.extend(
        [
            "",
            "Средний прирост nDCG по формуле reward:",
            "",
            "| Формула | Средний прирост nDCG, п.п. |",
            "|---|---:|",
        ]
    )
    for objective, value in avg_by_objective.items():
        lines.append(f"| {objective} | {pp(value):+.4f} |")

    lines.extend(
        [
            "",
            f"При размере выдачи @100 средний эффект `token` относительно `sequence` составляет {format_pp(token_effect_100)} Средний эффект `diff` относительно `absolute` составляет {format_pp(diff_effect_100)}",
            "",
            "По этим данным token-level reward чаще оказывается сильнее sequence-level reward на верхних позициях, но эффект зависит от алгоритма и формулы reward. Формула `absolute` выглядит особенно сильной для DR-GRPO/token и DAPO/sequence, тогда как `diff` дает лучший результат для GRPO/token и DAPO/token на части метрик.",
            "",
            "## 8. Рекомендуемые графики для диплома",
            "",
            "Для текста диплома оставлен набор CI-графиков по ключевым метрикам и три графика факторов:",
            "",
            "1. `figures/relative_improvement_confidence_interval_95_recall_at_10_by_experiment.png` — средний per-example прирост `Recall@10` с 95% доверительным интервалом.",
            "2. `figures/relative_improvement_confidence_interval_95_ndcg_at_10_by_experiment.png` — средний per-example прирост `nDCG@10` с 95% доверительным интервалом.",
            "3. `figures/relative_improvement_confidence_interval_95_recall_at_100_by_experiment.png` — средний per-example прирост `Recall@100` с 95% доверительным интервалом.",
            "4. `figures/relative_improvement_confidence_interval_95_ndcg_at_100_by_experiment.png` — средний per-example прирост `nDCG@100` с 95% доверительным интервалом.",
            "5. `figures/relative_improvement_confidence_interval_95_recall_at_1000_by_experiment.png` — средний per-example прирост `Recall@1000` с 95% доверительным интервалом.",
            "6. `figures/relative_improvement_confidence_interval_95_ndcg_at_1000_by_experiment.png` — средний per-example прирост `nDCG@1000` с 95% доверительным интервалом.",
            "7. `figures/factor_effects_by_method_recall_ndcg_relative_improvement.png` — средний прирост nDCG и Recall по методам обучения.",
            "8. `figures/factor_effects_by_reward_unit_recall_ndcg_relative_improvement.png` — средний прирост nDCG и Recall по единицам оценки награды.",
            "9. `figures/factor_effects_by_reward_objective_recall_ndcg_relative_improvement.png` — средний прирост nDCG и Recall по типам награды.",
            "",
            "Для вставки в текст диплома используются PNG-версии графиков из этой папки.",
            "",
            "## 9. Итоговый вывод",
            "",
            f"Эксперименты показывают, что RL-оптимизация query rewriting/retrieval-политики стабильно улучшает BM25 baseline на ESCI-подобной задаче. Лучший общий вариант по nDCG@100 — **{best_100['display_name']}** — дает прирост {format_pp(best_100['ndcg@100_delta'])} относительно baseline. Улучшение подтверждается не только агрегированными summary-метриками, но и paired-анализом на 5000 запросах.",
            "",
            "Практически это означает, что обученная политика улучшает порядок релевантных документов в выдаче, а не только случайно выигрывает при одном размере выдачи или на одной метрике. Для основной главы результатов стоит вынести nDCG@10/@100 как главные метрики, AP как подтверждение качества ранжирования, а Recall как дополнительную характеристику полноты выдачи.",
            "",
        ]
    )

    (OUTPUT_DIR / "experiment_analysis_report.md").write_text("\n".join(lines), encoding="utf-8")


def make_excel(baseline: pd.Series, summary: pd.DataFrame, stats: pd.DataFrame) -> None:
    output = OUTPUT_DIR / "experiment_analysis.xlsx"
    comparison = build_experiment_comparison(baseline, summary)
    key_results = build_key_results(summary)
    stability = build_stability_table(stats)
    factor_summary = build_factor_summary(build_long_summary(summary))

    with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
        comparison.to_excel(writer, sheet_name="Experiment comparison", index=False)
        key_results.to_excel(writer, sheet_name="Key results", index=False)
        stability.to_excel(writer, sheet_name="NDCG100 stability", index=False)
        factor_summary.to_excel(writer, sheet_name="Factor summary", index=False)

        workbook = writer.book
        header_format = workbook.add_format(
            {"bold": True, "font_color": "white", "bg_color": "#1F4E78", "border": 1}
        )
        best_cell_format = workbook.add_format({"bold": True})
        percent_format = workbook.add_format({"num_format": "0.0000%"})
        number_format = workbook.add_format({"num_format": "0.0000"})
        delta_format = workbook.add_format({"num_format": "+0.0000;-0.0000;0.0000"})
        relative_pct_format = workbook.add_format({"num_format": "+0.0000;-0.0000;0.0000"})

        for sheet_name, frame in {
            "Experiment comparison": comparison,
            "Key results": key_results,
            "NDCG100 stability": stability,
            "Factor summary": factor_summary,
        }.items():
            worksheet = writer.sheets[sheet_name]
            worksheet.freeze_panes(1, 0)
            worksheet.autofilter(0, 0, len(frame), len(frame.columns) - 1)
            for col_idx, column in enumerate(frame.columns):
                worksheet.write(0, col_idx, column, header_format)
                width = min(max(len(column) + 2, 12), 38)
                if column == "display_name":
                    width = 34
                worksheet.set_column(col_idx, col_idx, width)

                if column.endswith("_share"):
                    worksheet.set_column(col_idx, col_idx, width, percent_format)
                elif column.endswith("_relative_pct"):
                    worksheet.set_column(col_idx, col_idx, width, relative_pct_format)
                elif (
                    column.endswith("_delta")
                    or column.endswith("_delta_pp")
                    or column in {"mean_delta", "median_delta", "std_delta", "ci95_low", "ci95_high"}
                ):
                    worksheet.set_column(col_idx, col_idx, width, delta_format)
                elif column in metric_columns() or column in {"mean_ndcg_delta_pp", "baseline"}:
                    worksheet.set_column(col_idx, col_idx, width, number_format)

        comparison_sheet = writer.sheets["Experiment comparison"]
        comparison_columns = {
            column: idx
            for idx, column in enumerate(comparison.columns)
            if column in {"recall@10", "ndcg@10", "recall@100", "ndcg@100", "recall@1000", "ndcg@1000"}
        }
        for column, col_idx in comparison_columns.items():
            best_value = max(float(baseline[column]), float(summary[column].max()))
            for row_idx, value in enumerate(comparison[column], start=1):
                metric_value = float(str(value).split(" / ", maxsplit=1)[0])
                if math.isclose(metric_value, best_value, rel_tol=0.0, abs_tol=5e-5):
                    comparison_sheet.write(row_idx, col_idx, value, best_cell_format)

        figures = workbook.add_worksheet("Figures")
        writer.sheets["Figures"] = figures
        figures.write("A1", "Ключевые графики")
        row = 2
        for filename in [
            "relative_improvement_confidence_interval_95_recall_at_10_by_experiment.png",
            "relative_improvement_confidence_interval_95_ndcg_at_10_by_experiment.png",
            "relative_improvement_confidence_interval_95_recall_at_100_by_experiment.png",
            "relative_improvement_confidence_interval_95_ndcg_at_100_by_experiment.png",
            "relative_improvement_confidence_interval_95_recall_at_1000_by_experiment.png",
            "relative_improvement_confidence_interval_95_ndcg_at_1000_by_experiment.png",
            "factor_effects_by_method_recall_ndcg_relative_improvement.png",
            "factor_effects_by_reward_unit_recall_ndcg_relative_improvement.png",
            "factor_effects_by_reward_objective_recall_ndcg_relative_improvement.png",
        ]:
            figures.insert_image(row, 0, str(FIGURES_DIR / filename), {"x_scale": 0.62, "y_scale": 0.62})
            row += 24


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cleanup_outputs()
    baseline, summary = load_summary()
    deltas = load_per_example(summary)
    summary_long = build_long_summary(summary)
    stats = build_per_example_stats(deltas)
    _, unit_effects, objective_effects = build_factor_tables(summary_long)

    save_tables(baseline, summary, summary_long, stats)
    make_figures(baseline, summary_long, stats)
    make_markdown_report(baseline, summary, summary_long, stats, unit_effects, objective_effects)
    make_excel(baseline, summary, stats)

    print(f"Report: {OUTPUT_DIR / 'experiment_analysis_report.md'}")
    print(f"Workbook: {OUTPUT_DIR / 'experiment_analysis.xlsx'}")
    print(f"Figures: {FIGURES_DIR}")
    print(f"Tables: {TABLES_DIR}")


if __name__ == "__main__":
    main()
