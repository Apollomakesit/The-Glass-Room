"""
The Glass Room - Visualization Module
========================================
Generates publication-quality charts for benchmark results:
1. ToM order accuracy gradient (the signature discriminatory chart)
2. Category breakdown radar/bar chart
3. Cognitive profile comparison across models
4. Confidence calibration plot
5. Difficulty curve analysis
"""

from __future__ import annotations
import os
from typing import Optional

try:
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


# Color palette (colorblind-friendly)
COLORS = {
    "primary": "#2563EB",
    "secondary": "#7C3AED",
    "success": "#059669",
    "warning": "#D97706",
    "danger": "#DC2626",
    "gray": "#6B7280",
    "orders": ["#22C55E", "#EAB308", "#F97316", "#EF4444", "#7C3AED"],
    "categories": [
        "#2563EB", "#7C3AED", "#059669", "#D97706", "#DC2626",
        "#0891B2", "#4F46E5", "#65A30D", "#CA8A04", "#BE185D",
    ],
}


def plot_tom_order_gradient(results_dict: dict, 
                             output_path: str = "tom_gradient.png",
                             title: str = "Theory of Mind Order Gradient"):
    """Plot accuracy by ToM order — the key discriminatory chart.
    
    Args:
        results_dict: Output of BenchmarkResults.to_dict()
        output_path: Where to save the chart
        title: Chart title
    """
    if not HAS_MATPLOTLIB:
        print("matplotlib not available; skipping plot")
        return
    
    acc_by_order = results_dict.get("accuracy_by_order", {})
    ci_by_order = results_dict.get("accuracy_ci_by_order", {})
    
    orders = sorted(int(k) for k in acc_by_order.keys())
    accuracies = [acc_by_order[str(o) if str(o) in acc_by_order else o] for o in orders]
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    bars = ax.bar(
        [f"Order {o}" for o in orders], 
        accuracies,
        color=[COLORS["orders"][min(i, len(COLORS["orders"])-1)] for i in range(len(orders))],
        edgecolor="white",
        linewidth=1.5,
    )
    
    # Add CI error bars if available
    if ci_by_order:
        for i, order in enumerate(orders):
            key = str(order) if str(order) in ci_by_order else order
            if key in ci_by_order:
                ci = ci_by_order[key]
                ax.errorbar(
                    i, accuracies[i],
                    yerr=[[accuracies[i] - ci[0]], [ci[1] - accuracies[i]]],
                    fmt="none", color="black", capsize=5, linewidth=1.5,
                )
    
    # Add value labels
    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{acc:.0%}", ha="center", va="bottom", fontweight="bold", fontsize=12)
    
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.axhline(y=0.5, color=COLORS["gray"], linestyle="--", alpha=0.5, label="50% threshold")
    ax.legend(loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    return output_path


def plot_category_breakdown(results_dict: dict,
                             output_path: str = "category_breakdown.png"):
    """Plot accuracy by question category."""
    if not HAS_MATPLOTLIB:
        return
    
    acc_by_cat = results_dict.get("accuracy_by_category", {})
    if not acc_by_cat:
        return
    
    categories = sorted(acc_by_cat.keys())
    accuracies = [acc_by_cat[c] for c in categories]
    
    # Shorten category names for display
    short_names = [c.replace("_", " ").title()[:20] for c in categories]
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    bars = ax.barh(
        short_names, accuracies,
        color=[COLORS["categories"][i % len(COLORS["categories"])] for i in range(len(categories))],
        edgecolor="white",
        linewidth=1,
    )
    
    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{acc:.0%}", ha="left", va="center", fontsize=10)
    
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("Accuracy", fontsize=12)
    ax.set_title("Accuracy by Category", fontsize=14, fontweight="bold")
    ax.axvline(x=0.5, color=COLORS["gray"], linestyle="--", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    return output_path


def plot_calibration(results_dict: dict,
                      question_scores: list[dict],
                      output_path: str = "calibration.png"):
    """Plot confidence vs accuracy calibration diagram.
    
    Args:
        results_dict: Output of BenchmarkResults.to_dict()
        question_scores: List of QuestionScore dicts with 'confidence' and 'is_correct'
        output_path: Where to save
    """
    if not HAS_MATPLOTLIB or not question_scores:
        return
    
    # Bin by confidence level
    bins = {1: [], 2: [], 3: [], 4: [], 5: []}
    for qs in question_scores:
        conf = qs.get("confidence", 3)
        correct = 1.0 if qs.get("is_correct", False) else 0.0
        if conf in bins:
            bins[conf].append(correct)
    
    conf_levels = []
    actual_acc = []
    counts = []
    for level in sorted(bins.keys()):
        if bins[level]:
            conf_levels.append(level)
            actual_acc.append(sum(bins[level]) / len(bins[level]))
            counts.append(len(bins[level]))
    
    if not conf_levels:
        return
    
    fig, ax = plt.subplots(figsize=(6, 6))
    
    # Perfect calibration line
    ax.plot([0, 1], [0, 1], "--", color=COLORS["gray"], alpha=0.7, label="Perfect calibration")
    
    # Normalize confidence to 0-1
    conf_norm = [(c - 1) / 4 for c in conf_levels]
    
    # Plot actual calibration
    scatter = ax.scatter(
        conf_norm, actual_acc,
        s=[max(c * 3, 30) for c in counts],
        c=COLORS["primary"],
        alpha=0.8,
        edgecolors="white",
        linewidth=1.5,
        zorder=5,
    )
    ax.plot(conf_norm, actual_acc, "-", color=COLORS["primary"], alpha=0.5)
    
    ax.set_xlabel("Reported Confidence (normalized)", fontsize=12)
    ax.set_ylabel("Actual Accuracy", fontsize=12)
    ax.set_title("Confidence Calibration", fontsize=14, fontweight="bold")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    return output_path


def plot_model_comparison(results_list: list[dict],
                           output_path: str = "model_comparison.png"):
    """Compare multiple models on ToM order gradient.
    
    Args:
        results_list: List of BenchmarkResults.to_dict() from different models
        output_path: Where to save
    """
    if not HAS_MATPLOTLIB or not results_list:
        return
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Collect all orders
    all_orders = set()
    for r in results_list:
        all_orders.update(int(k) for k in r.get("accuracy_by_order", {}).keys())
    orders = sorted(all_orders)
    
    bar_width = 0.8 / len(results_list)
    
    for i, result in enumerate(results_list):
        model_name = result.get("model_name", f"Model {i+1}")
        acc_by_order = result.get("accuracy_by_order", {})
        accuracies = [acc_by_order.get(str(o), acc_by_order.get(o, 0)) for o in orders]
        
        positions = [j + i * bar_width for j in range(len(orders))]
        color = COLORS["categories"][i % len(COLORS["categories"])]
        
        ax.bar(positions, accuracies, bar_width * 0.9,
               label=model_name, color=color, edgecolor="white")
    
    ax.set_xticks([j + bar_width * (len(results_list) - 1) / 2 for j in range(len(orders))])
    ax.set_xticklabels([f"Order {o}" for o in orders])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Model Comparison: ToM Order Gradient", fontsize=14, fontweight="bold")
    ax.legend(loc="upper right")
    ax.axhline(y=0.5, color=COLORS["gray"], linestyle="--", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    return output_path


def plot_difficulty_curve(question_scores: list[dict],
                           output_path: str = "difficulty_curve.png"):
    """Plot accuracy against difficulty level.
    
    Args:
        question_scores: List of dicts with 'difficulty' and 'is_correct'
        output_path: Where to save
    """
    if not HAS_MATPLOTLIB or not question_scores:
        return
    
    bins = {}
    for qs in question_scores:
        diff = qs.get("difficulty", 1)
        correct = 1.0 if qs.get("is_correct", False) else 0.0
        bins.setdefault(diff, []).append(correct)
    
    difficulties = sorted(bins.keys())
    accs = [sum(bins[d]) / len(bins[d]) for d in difficulties]
    counts = [len(bins[d]) for d in difficulties]
    
    fig, ax1 = plt.subplots(figsize=(8, 5))
    
    ax1.plot(difficulties, accs, "o-", color=COLORS["primary"], linewidth=2,
             markersize=8, label="Accuracy")
    ax1.fill_between(difficulties, accs, alpha=0.1, color=COLORS["primary"])
    ax1.set_xlabel("Difficulty Level", fontsize=12)
    ax1.set_ylabel("Accuracy", fontsize=12, color=COLORS["primary"])
    ax1.set_ylim(0, 1.05)
    
    ax2 = ax1.twinx()
    ax2.bar(difficulties, counts, alpha=0.2, color=COLORS["gray"], label="Item Count")
    ax2.set_ylabel("Item Count", fontsize=12, color=COLORS["gray"])
    
    ax1.set_title("Accuracy by Difficulty Level", fontsize=14, fontweight="bold")
    
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    
    ax1.spines["top"].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    return output_path


def generate_all_plots(results_dict: dict, 
                        question_scores: Optional[list[dict]] = None,
                        output_dir: str = "plots"):
    """Generate all standard plots for a single model evaluation.
    
    Args:
        results_dict: Output of BenchmarkResults.to_dict()
        question_scores: Optional list of per-question score dicts
        output_dir: Directory to save plots
        
    Returns:
        Dictionary of {plot_name: file_path}
    """
    if not HAS_MATPLOTLIB:
        print("matplotlib not installed; run: pip install matplotlib")
        return {}
    
    os.makedirs(output_dir, exist_ok=True)
    
    plots = {}
    
    path = plot_tom_order_gradient(
        results_dict, 
        os.path.join(output_dir, "tom_gradient.png"),
        title=f"{results_dict.get('model_name', 'Model')}: ToM Order Gradient"
    )
    if path:
        plots["tom_gradient"] = path
    
    path = plot_category_breakdown(
        results_dict,
        os.path.join(output_dir, "category_breakdown.png")
    )
    if path:
        plots["category_breakdown"] = path
    
    if question_scores:
        path = plot_calibration(
            results_dict, question_scores,
            os.path.join(output_dir, "calibration.png")
        )
        if path:
            plots["calibration"] = path
        
        path = plot_difficulty_curve(
            question_scores,
            os.path.join(output_dir, "difficulty_curve.png")
        )
        if path:
            plots["difficulty_curve"] = path
    
    return plots
