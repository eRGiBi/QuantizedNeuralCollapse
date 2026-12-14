import json

import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns
from typing import Dict, Any
from pathlib import Path


def plot_metrics(self, save_path: str = "nc_metrics.png"):
    """Plot neural collapse metrics over training."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("Neural Collapse Metrics During Training", fontsize=16)

    metrics_names = ["nc1", "nc2", "nc3", "nc4"]
    titles = [
        "NC1: Within-Class Variability",
        "NC2: Class Means Simplex ETF",
        "NC3: Self-Duality (Means-Weights Alignment)",
        "NC4: Classifier Weights Simplex ETF",
    ]

    for idx, (metric_name, title) in enumerate(zip(metrics_names, titles)):
        ax = axes[idx // 2, idx % 2]
        ax.plot(
            metrics_history["epoch"],
            metrics_history[metric_name],
            marker="o",
        )
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Metric Value (lower is better)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"Metrics plot saved to {save_path}")
    plt.close()



def save_training_image(log_data, metrics, output_path):
    """Generate and save training metrics visualization."""

    df = pd.DataFrame(log_data)

    skip_cols = ["epoch", "timestamp"]
    for col in df.columns:
        if col not in skip_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Set seaborn style
    sns.set_style("whitegrid")
    sns.set_palette("husl")


    # Filter to only metrics that exist in the dataframe
    metrics_to_plot = [m for m in metrics if m in df.columns]

    if not metrics_to_plot:
        print("No metrics found to plot.")
        return

    # Calculate grid size (aim for roughly square layout)
    n_metrics = len(metrics_to_plot)
    n_cols = 4  # 4 columns
    n_rows = (n_metrics + n_cols - 1) // n_cols  # Ceiling division

    # Create figure with subplots
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 5 * n_rows))

    # Flatten axes array for easier iteration
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    axes_flat = axes.flatten()

    # Plot each metric
    for idx, metric in enumerate(metrics_to_plot):
        ax = axes_flat[idx]

        # Get valid (non-NaN) data for this metric
        valid_data = df[["epoch", metric]].dropna()

        if not valid_data.empty:
            sns.lineplot(
                data=valid_data,
                x="epoch",
                y=metric,
                marker="o",
                ax=ax,
                linewidth=2,
                markersize=6,
            )
            ax.set_title(metric, fontsize=12, fontweight="bold")
            ax.set_xlabel("Epoch", fontsize=10)
            ax.set_ylabel("Value", fontsize=10)
        else:
            ax.text(
                0.5,
                0.5,
                f"{metric}\n(No data)",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=10,
                color="gray",
            )
            ax.set_title(metric, fontsize=12, fontweight="bold")

        ax.grid(True, alpha=0.3)

    # Hide any unused subplots
    for idx in range(len(metrics_to_plot), len(axes_flat)):
        axes_flat[idx].set_visible(False)

    plt.tight_layout()

    # Save the figure
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Visualization saved to: {output_path}")

    # Print metric availability summary
    print("\nMetric Availability Summary:")
    print("-" * 50)
    for metric in metrics_to_plot:
        first_valid = df[metric].first_valid_index()
        if first_valid is not None:
            first_epoch = df.loc[first_valid, "epoch"]
            total_valid = df[metric].notna().sum()
            print(
                f"{metric:20s}: First value at epoch {first_epoch}, "
                f"{total_valid}/{len(df)} epochs have data"
            )
        else:
            print(f"{metric:20s}: No valid values")


DEFAULT_COMPARE_METRICS = [
    "train_loss",
    "train_accuracy",
    "val_loss",
    "val_accuracy",
    "nc1_cdnv",
    "nc2_etf_err",
    "nc2g_log",
    "nc3_dual_err",
    "nc4_agree",
]


def _load_log_run(path):
    """Load one experiment log dir (or metrics.csv path) -> (label, DataFrame)."""
    path = Path(path)
    csv_path = path / "metrics.csv" if path.is_dir() else path
    if not csv_path.exists():
        raise FileNotFoundError(f"metrics.csv not found: {csv_path}")

    df = pd.read_csv(csv_path)
    for col in df.columns:
        if col != "timestamp":
            df[col] = pd.to_numeric(df[col], errors="coerce")

    quant = "fp32"
    config_path = csv_path.parent / "config.json"
    if config_path.exists():
        try:
            cfg = json.loads(config_path.read_text())
            bits = cfg.get("quantization_bits")
            method = cfg.get("quantization_method")
            if bits:
                quant = f"{method or 'simple'}-{bits}bit"
            elif method == "awq":
                quant = "awq"
        except Exception:
            pass

    return f"{csv_path.parent.name} ({quant})", df


def compare_logs(log_dirs, metrics=None, output_path="comparison.png", labels=None):
    """Overlay metrics.csv curves from several runs and tabulate final values.

    Args:
        log_dirs: Experiment log dirs (containing metrics.csv) or metrics.csv paths.
        metrics: Columns to plot/compare (default: DEFAULT_COMPARE_METRICS
            restricted to columns present in at least one run).
        output_path: PNG path for the overlay plot; a ``<name>_summary.csv``
            with the final value of every metric per run is written next to it.
        labels: Optional per-run legend labels overriding the auto labels
            (log dir name + quantization from config.json).

    Returns:
        DataFrame with one row per run and the last valid value per metric,
        or None if no valid logs were given.
    """
    runs = []
    for i, path in enumerate(log_dirs):
        try:
            label, df = _load_log_run(path)
        except Exception as e:
            print(f"Skipping {path}: {e}")
            continue
        if labels and i < len(labels):
            label = labels[i]
        runs.append((label, df))

    if not runs:
        print("No valid logs to compare.")
        return None

    available = [m for m in (metrics or DEFAULT_COMPARE_METRICS)
                 if any(m in df.columns for _, df in runs)]
    if not available:
        print("No requested metrics found in any log.")
        return None

    # Final-value summary (last valid value per metric per run)
    rows = {}
    for label, df in runs:
        row = {"epochs": int(df["epoch"].max()) if "epoch" in df.columns else len(df)}
        for metric in available:
            if metric in df.columns:
                valid = df[metric].dropna()
                row[metric] = valid.iloc[-1] if not valid.empty else float("nan")
        rows[label] = row
    summary = pd.DataFrame(rows).T
    print("\nFinal values per run:")
    print(summary.to_string())

    summary_path = str(Path(output_path).with_suffix("")) + "_summary.csv"
    summary.to_csv(summary_path)
    print(f"Summary saved to {summary_path}")

    # Overlay plot, one subplot per metric
    sns.set_style("whitegrid")
    n_cols = 3
    n_rows = (len(available) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 5 * n_rows), squeeze=False)
    axes_flat = axes.flatten()

    for idx, metric in enumerate(available):
        ax = axes_flat[idx]
        for label, df in runs:
            if metric not in df.columns or "epoch" not in df.columns:
                continue
            valid = df[["epoch", metric]].dropna()
            if not valid.empty:
                ax.plot(valid["epoch"], valid[metric], marker="o",
                        markersize=4, linewidth=2, label=label)
        ax.set_title(metric, fontsize=12, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=10)
        ax.set_ylabel("Value", fontsize=10)
        ax.grid(True, alpha=0.3)
        if metric == "nc1_cdnv":
            ax.set_yscale("log")

    for idx in range(len(available), len(axes_flat)):
        axes_flat[idx].set_visible(False)

    handles, legend_labels = axes_flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, legend_labels, loc="upper center",
                   ncol=min(len(handles), 3), fontsize=11)
    fig.suptitle("Experiment comparison", fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Comparison plot saved to {output_path}")

    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Compare experiment logs: overlay metrics.csv curves and "
                    "tabulate final values per run."
    )
    parser.add_argument("log_dirs", nargs="+",
                        help="Log dirs or metrics.csv paths, e.g. "
                             "logs/2026.12.13_23.36.40_exp")
    parser.add_argument("--metrics", nargs="+", default=None,
                        help="Metric columns to plot (default: train/val "
                             "loss+accuracy and NC1/2/3/4 metrics)")
    parser.add_argument("--labels", nargs="+", default=None,
                        help="Legend labels, one per log dir")
    parser.add_argument("--output", default="comparison.png",
                        help="Output PNG path (a *_summary.csv is written next to it)")
    args = parser.parse_args()

    compare_logs(args.log_dirs, metrics=args.metrics,
                 output_path=args.output, labels=args.labels)
