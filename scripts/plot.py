#!/usr/bin/env python3
"""
scripts/plot.py - Training metric visualization for Aurelius.

Reads one or more run CSVs and JSON sidecars emitted by the C++ engine
and outputs static PNG plots in the assets/ directory.

Plots:
  1. Loss curves — train vs. validation, single run (the overfitting picture)
  2. Accuracy curves — train vs. validation, single run
  3. Multi-run overlay — arbitrary N runs on one axis, labeled from the JSON sidecar
     (e.g., He init vs. default showing the convergence-speed delta)

Style:
  Dark background matching the repository aesthetic (#0d1117).
  No chart junk, no gridline soup, no legend boxes with drop shadows.
  "Two lines and an axis."
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Dict, Any

# Ensure UTF-8 output encoding across platforms
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# ==============================================================================
# Visual Style Configuration
# ==============================================================================
STYLE_CONFIG = {
    "bg_dark": "#0d1117",        # GitHub dark canvas background
    "panel_dark": "#0d1117",     # Seamless dark panel
    "text_primary": "#e6edf3",   # Crisp white/light gray
    "text_secondary": "#8b949e", # Muted gray for subtitles/ticks
    "spine_color": "#30363d",    # Subtle border color
    "grid_color": "#21262d",     # Faint grid color
    
    # High-contrast aesthetic line colors
    "color_train": "#58a6ff",    # Electric cyan-blue for training
    "color_val": "#f78166",      # Vibrant coral/salmon for validation
    
    # Curated palette for multi-run overlays
    "palette": [
        "#58a6ff",  # Blue
        "#f78166",  # Coral
        "#3fb950",  # Green
        "#d2a8ff",  # Purple
        "#ffa657",  # Orange
        "#79c0ff",  # Sky Blue
        "#ff7b72",  # Red
        "#56d364",  # Mint
        "#e3b341",  # Amber
        "#a5d6ff",  # Ice
    ],
    
    "line_width": 2.2,
    "dpi": 300,
}


def apply_dark_theme(ax: plt.Axes, fig: plt.Figure) -> None:
    """Applies a clean, minimalist dark theme to a Matplotlib axis."""
    bg = STYLE_CONFIG["bg_dark"]
    text_color = STYLE_CONFIG["text_primary"]
    muted_color = STYLE_CONFIG["text_secondary"]
    grid_color = STYLE_CONFIG["grid_color"]
    spine_color = STYLE_CONFIG["spine_color"]

    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)

    # Minimalist spines: keep left & bottom, remove top & right
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(spine_color)
    ax.spines["bottom"].set_color(spine_color)
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)

    # Ticks & labels
    ax.tick_params(colors=muted_color, labelsize=9.5, length=4, width=0.8)
    ax.xaxis.label.set_color(text_color)
    ax.yaxis.label.set_color(text_color)
    ax.xaxis.label.set_size(11)
    ax.yaxis.label.set_size(11)

    # Grid: faint horizontal lines only, no gridline soup
    ax.yaxis.grid(True, linestyle="--", linewidth=0.7, color=grid_color, alpha=0.6)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)


# ==============================================================================
# Data Structures & Loading
# ==============================================================================
@dataclass
class RunData:
    """Represents a single training run with metrics and JSON configuration."""
    run_id: str
    dir_path: Path
    df: pd.DataFrame
    config: Dict[str, Any]
    label: str = ""

    @property
    def max_epoch(self) -> int:
        if self.df.empty or "epoch" not in self.df.columns:
            return 0
        return int(self.df["epoch"].max())

    @property
    def final_val_acc(self) -> float:
        if self.df.empty or "val_acc" not in self.df.columns:
            return 0.0
        return float(self.df["val_acc"].iloc[-1])

    @property
    def best_val_acc(self) -> float:
        if self.df.empty or "val_acc" not in self.df.columns:
            return 0.0
        return float(self.df["val_acc"].max())

    @property
    def best_val_loss(self) -> float:
        if self.df.empty or "val_loss" not in self.df.columns:
            return float("nan")
        return float(self.df["val_loss"].min())


def load_run(path_input: str | Path) -> Optional[RunData]:
    """Loads metrics.csv and run_config.json from a directory or CSV path."""
    path = Path(path_input)

    if path.is_file():
        metrics_file = path
        run_dir = path.parent
    elif path.is_dir():
        run_dir = path
        metrics_file = run_dir / "metrics.csv"
    else:
        print(f"[!] Warning: Path not found: {path}", file=sys.stderr)
        return None

    if not metrics_file.exists():
        print(f"[!] Warning: No metrics.csv found in {run_dir}", file=sys.stderr)
        return None

    try:
        df = pd.read_csv(metrics_file)
    except Exception as e:
        print(f"[!] Error reading {metrics_file}: {e}", file=sys.stderr)
        return None

    # Load JSON sidecar (checks for run_config.json or config.json)
    config = {}
    config_file = run_dir / "run_config.json"
    if not config_file.exists():
        config_file = run_dir / "config.json"

    if config_file.exists():
        try:
            with open(config_file, "r", encoding="utf-8") as f:
                config = json.load(f)
        except Exception as e:
            print(f"[!] Warning: Could not parse {config_file}: {e}", file=sys.stderr)

    run_id = run_dir.name
    return RunData(run_id=run_id, dir_path=run_dir, df=df, config=config)


def discover_runs(logs_root: str | Path = "logs") -> List[RunData]:
    """Discovers all valid runs in the logs directory, ordered chronologically."""
    root = Path(logs_root)
    if not root.exists() or not root.is_dir():
        return []

    runs = []
    for child in sorted(root.iterdir()):
        if child.is_dir() and (child / "metrics.csv").exists():
            run = load_run(child)
            if run and not run.df.empty:
                runs.append(run)

    return runs


def format_config_summary(config: Dict[str, Any]) -> str:
    """Formats a concise one-line subtitle from run configuration."""
    parts = []
    if "initializer" in config:
        init_name = config["initializer"].replace("Initializer", "")
        parts.append(f"{init_name} init")
    if "activation" in config:
        parts.append(config["activation"])
    if "optimizer" in config:
        opt = config["optimizer"]
        lr = config.get("learning_rate")
        if lr is not None:
            parts.append(f"{opt} (lr={lr})")
        else:
            parts.append(opt)
    if "scheduler" in config and config["scheduler"] != "ConstantLR":
        parts.append(config["scheduler"])
    if config.get("dropout_rate", 0.0) > 0.0:
        parts.append(f"dropout={config['dropout_rate']}")
    if config.get("l2_lambda", 0.0) > 0.0:
        parts.append(f"L2={config['l2_lambda']}")
    return " | ".join(parts) if parts else ""


def derive_run_labels(runs: List[RunData]) -> None:
    """Assigns clean, meaningful labels to runs based on JSON sidecar differences."""
    if not runs:
        return

    # Check which config parameters vary across runs
    all_keys = set()
    for r in runs:
        all_keys.update(r.config.keys())

    varying_keys = []
    for k in all_keys:
        if k in ("random_seed", "max_epochs", "patience"):
            continue
        vals = [str(r.config.get(k)) for r in runs if k in r.config]
        if len(set(vals)) > 1:
            varying_keys.append(k)

    for i, r in enumerate(runs):
        if r.label:
            continue

        if varying_keys:
            label_parts = []
            for k in varying_keys:
                v = r.config.get(k, "N/A")
                if k == "initializer":
                    v = str(v).replace("Initializer", " Init")
                elif k == "learning_rate":
                    label_parts.append(f"lr={v}")
                    continue
                label_parts.append(f"{v}")
            r.label = " ".join(label_parts)
        else:
            init = r.config.get("initializer", "").replace("Initializer", " Init")
            if init:
                r.label = f"{init} (Run {r.run_id[-6:]})"
            else:
                r.label = f"Run {r.run_id}"


# ==============================================================================
# Plot 1: Single Run Loss Curve
# ==============================================================================
def plot_loss_curve(
    run: RunData,
    output_path: Path,
    dpi: int = 300,
) -> Path:
    """
    Plots training vs validation loss for a single run, showing the overfitting curve.
    """
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=dpi)
    apply_dark_theme(ax, fig)

    df = run.df
    epochs = df["epoch"].values
    train_loss = df["train_loss"].values
    val_loss = df["val_loss"].values

    c_train = STYLE_CONFIG["color_train"]
    c_val = STYLE_CONFIG["color_val"]
    lw = STYLE_CONFIG["line_width"]

    # Main curves
    ax.plot(epochs, train_loss, color=c_train, linewidth=lw, label="Train Loss", alpha=0.95)
    ax.plot(epochs, val_loss, color=c_val, linewidth=lw, label="Validation Loss", alpha=0.95)

    # Highlight min validation loss
    min_val_idx = int(np.argmin(val_loss))
    min_val_epoch = epochs[min_val_idx]
    min_val_loss = val_loss[min_val_idx]

    ax.scatter(
        [min_val_epoch], [min_val_loss],
        color=c_val, s=40, zorder=5, edgecolors="#ffffff", linewidth=1.2,
    )
    ax.annotate(
        f"min val loss: {min_val_loss:.4f} (ep {int(min_val_epoch)})",
        xy=(min_val_epoch, min_val_loss),
        xytext=(min_val_epoch + max(1, len(epochs) * 0.05), min_val_loss + (max(val_loss) - min_val_loss) * 0.08),
        color=c_val,
        fontsize=9,
        arrowprops=dict(arrowstyle="->", color=c_val, lw=0.9, shrinkA=4, shrinkB=4),
    )

    # Labels & Title
    ax.set_xlabel("Epoch", labelpad=8)
    ax.set_ylabel("Cross-Entropy Loss", labelpad=8)

    title = "Loss Curves — Train vs. Validation"
    config_sub = format_config_summary(run.config)
    if config_sub:
        fig.suptitle(title, fontsize=12.5, fontweight="bold", color=STYLE_CONFIG["text_primary"], y=0.96)
        ax.set_title(config_sub, fontsize=9.5, color=STYLE_CONFIG["text_secondary"], pad=10)
    else:
        ax.set_title(title, fontsize=12, fontweight="bold", color=STYLE_CONFIG["text_primary"], pad=12)

    # Legend: minimal, frameon=False, no drop shadows
    legend = ax.legend(frameon=False, loc="upper right", fontsize=9.5)
    for text in legend.get_texts():
        text.set_color(STYLE_CONFIG["text_primary"])

    if len(epochs) <= 30:
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", facecolor=fig.get_facecolor(), dpi=dpi)
    plt.close(fig)
    print(f"[+] Saved: {output_path}")
    return output_path


# ==============================================================================
# Plot 2: Single Run Accuracy Curve
# ==============================================================================
def plot_accuracy_curve(
    run: RunData,
    output_path: Path,
    dpi: int = 300,
) -> Path:
    """
    Plots training vs validation accuracy for a single run.
    """
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=dpi)
    apply_dark_theme(ax, fig)

    df = run.df
    epochs = df["epoch"].values
    
    is_fraction = df["train_acc"].max() <= 1.05
    factor = 100.0 if is_fraction else 1.0

    train_acc = df["train_acc"].values * factor
    val_acc = df["val_acc"].values * factor

    c_train = STYLE_CONFIG["color_train"]
    c_val = STYLE_CONFIG["color_val"]
    lw = STYLE_CONFIG["line_width"]

    # Main curves
    ax.plot(epochs, train_acc, color=c_train, linewidth=lw, label="Train Accuracy", alpha=0.95)
    ax.plot(epochs, val_acc, color=c_val, linewidth=lw, label="Validation Accuracy", alpha=0.95)

    # Highlight peak validation accuracy
    max_val_idx = int(np.argmax(val_acc))
    max_val_epoch = epochs[max_val_idx]
    max_val_acc = val_acc[max_val_idx]

    ax.scatter(
        [max_val_epoch], [max_val_acc],
        color=c_val, s=40, zorder=5, edgecolors="#ffffff", linewidth=1.2,
    )
    
    label_text = f"peak val acc: {max_val_acc:.2f}% (ep {int(max_val_epoch)})" if is_fraction else f"peak val: {max_val_acc:.4f}"
    ax.annotate(
        label_text,
        xy=(max_val_epoch, max_val_acc),
        xytext=(max_val_epoch - max(1, len(epochs) * 0.35), max_val_acc - (max_val_acc - min(val_acc)) * 0.18),
        color=c_val,
        fontsize=9,
        arrowprops=dict(arrowstyle="->", color=c_val, lw=0.9, shrinkA=4, shrinkB=4),
    )

    # Labels & Title
    ax.set_xlabel("Epoch", labelpad=8)
    ax.set_ylabel("Accuracy (%)" if is_fraction else "Accuracy", labelpad=8)

    title = "Accuracy Curves — Train vs. Validation"
    config_sub = format_config_summary(run.config)
    if config_sub:
        fig.suptitle(title, fontsize=12.5, fontweight="bold", color=STYLE_CONFIG["text_primary"], y=0.96)
        ax.set_title(config_sub, fontsize=9.5, color=STYLE_CONFIG["text_secondary"], pad=10)
    else:
        ax.set_title(title, fontsize=12, fontweight="bold", color=STYLE_CONFIG["text_primary"], pad=12)

    legend = ax.legend(frameon=False, loc="lower right", fontsize=9.5)
    for text in legend.get_texts():
        text.set_color(STYLE_CONFIG["text_primary"])

    if len(epochs) <= 30:
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", facecolor=fig.get_facecolor(), dpi=dpi)
    plt.close(fig)
    print(f"[+] Saved: {output_path}")
    return output_path


# ==============================================================================
# Plot 3: Multi-run Overlay (Arbitrary N Runs)
# ==============================================================================
def plot_multi_run_overlay(
    runs: List[RunData],
    metric: str,
    output_path: Path,
    title: Optional[str] = None,
    ylabel: Optional[str] = None,
    dpi: int = 300,
) -> Path:
    """
    Plots arbitrary N runs on one axis, labeled from the JSON sidecar.
    Ideal for comparing initializers (e.g., He init vs. default), optimizers, or learning rates.
    """
    if not runs:
        print("[!] No runs to plot for multi-run overlay.", file=sys.stderr)
        return output_path

    derive_run_labels(runs)

    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=dpi)
    apply_dark_theme(ax, fig)

    palette = STYLE_CONFIG["palette"]
    lw = STYLE_CONFIG["line_width"]

    is_accuracy = "acc" in metric
    is_fraction = is_accuracy and any(r.df[metric].max() <= 1.05 for r in runs if metric in r.df)
    factor = 100.0 if (is_accuracy and is_fraction) else 1.0

    max_epoch_seen = 0
    for i, run in enumerate(runs):
        if metric not in run.df.columns:
            continue

        color = palette[i % len(palette)]
        df = run.df
        epochs = df["epoch"].values
        values = df[metric].values * factor

        max_epoch_seen = max(max_epoch_seen, len(epochs))

        label = run.label or f"Run {run.run_id}"
        final_val = values[-1]
        legend_label = f"{label} ({final_val:.3f}" + ("%)" if (is_accuracy and is_fraction) else ")")

        ax.plot(
            epochs,
            values,
            color=color,
            linewidth=lw,
            label=legend_label,
            alpha=0.92,
        )

        ax.scatter([epochs[-1]], [values[-1]], color=color, s=28, zorder=4)

    ax.set_xlabel("Epoch", labelpad=8)

    if ylabel:
        ax.set_ylabel(ylabel, labelpad=8)
    elif is_accuracy:
        ax.set_ylabel("Validation Accuracy (%)" if is_fraction else "Accuracy", labelpad=8)
    else:
        ax.set_ylabel("Validation Loss", labelpad=8)

    if not title:
        if is_accuracy:
            title = "Multi-Run Overlay — Validation Accuracy"
        else:
            title = "Multi-Run Overlay — Convergence Speed Delta"

    ax.set_title(title, fontsize=12.5, fontweight="bold", color=STYLE_CONFIG["text_primary"], pad=12)

    legend_loc = "lower right" if is_accuracy else "upper right"
    legend = ax.legend(frameon=False, loc=legend_loc, fontsize=9.2)
    if legend:
        for text in legend.get_texts():
            text.set_color(STYLE_CONFIG["text_primary"])

    if max_epoch_seen <= 30:
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", facecolor=fig.get_facecolor(), dpi=dpi)
    plt.close(fig)
    print(f"[+] Saved: {output_path}")
    return output_path


# ==============================================================================
# CLI Orchestration
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aurelius metric visualization - emit static dark-themed PNGs to assets/.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/plot.py                       # Auto-detect latest run & multi-run comparison
  python scripts/plot.py logs/20260813_141514  # Plot specific single run
  python scripts/plot.py logs/run1 logs/run2   # Overlay specific runs
        """,
    )

    parser.add_argument(
        "runs",
        nargs="*",
        help="Path(s) to run directories or metrics.csv files. If omitted, auto-discovers all runs in logs/.",
    )
    parser.add_argument(
        "--logs-dir",
        type=str,
        default="logs",
        help="Directory containing log folders (default: 'logs')",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default="assets",
        help="Directory where static PNGs will be saved (default: 'assets')",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Plot resolution DPI (default: 300)",
    )

    args = parser.parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    loaded_runs: List[RunData] = []

    if args.runs:
        for r_path in args.runs:
            run = load_run(r_path)
            if run and not run.df.empty:
                loaded_runs.append(run)
    else:
        loaded_runs = discover_runs(args.logs_dir)

    if not loaded_runs:
        print(f"[!] No runs found in '{args.logs_dir}'. Run Aurelius first to generate metrics.", file=sys.stderr)
        sys.exit(1)

    print(f"[*] Found {len(loaded_runs)} run(s). Generating static PNG plots in '{out_dir}/'...")

    # Pick the most complete run for single-run plots
    single_run = max(loaded_runs, key=lambda r: len(r.df))

    # 1. Single run: Loss curves
    loss_path = out_dir / "loss_curve.png"
    plot_loss_curve(single_run, loss_path, dpi=args.dpi)

    # 2. Single run: Accuracy curves
    acc_path = out_dir / "accuracy_curve.png"
    plot_accuracy_curve(single_run, acc_path, dpi=args.dpi)

    # 3. Multi-run overlay (if 2 or more runs are available)
    if len(loaded_runs) >= 2:
        # Multi-run validation loss overlay
        overlay_loss_path = out_dir / "multi_run_overlay.png"
        plot_multi_run_overlay(
            loaded_runs,
            metric="val_loss",
            output_path=overlay_loss_path,
            title="Multi-Run Overlay — Validation Loss Convergence",
            ylabel="Validation Loss",
            dpi=args.dpi,
        )

        # Multi-run validation accuracy overlay
        overlay_acc_path = out_dir / "multi_run_accuracy.png"
        plot_multi_run_overlay(
            loaded_runs,
            metric="val_acc",
            output_path=overlay_acc_path,
            title="Multi-Run Overlay — Validation Accuracy Comparison",
            ylabel="Validation Accuracy (%)",
            dpi=args.dpi,
        )
    else:
        print("[*] Only 1 run available; skipped multi-run overlay. Pass multiple run dirs to generate overlay.")

    print("[+] Done! All requested plots generated successfully.")


if __name__ == "__main__":
    main()
