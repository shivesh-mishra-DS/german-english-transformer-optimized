"""
VISUALIZATION & ANALYSIS SCRIPT

Creates charts and a text summary from ablation_results.json:

- Attention head importance (bar chart)
- Layer importance + head heatmap
- Loss vs Perplexity comparison
- Text summary report

Usage:
    py visualization_analysis.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_ablation_results(filepath="ablation_results.json"):
    with open(filepath, "r") as f:
        return json.load(f)


def plot_head_importance(results):
    full_loss = results["full_model"]["loss"]
    head_results = results["head_ablation"]

    heads = []
    importance = []

    for i in range(1, 9):
        key = f"head_{i}"
        if key in head_results:
            loss = head_results[key]["loss"]
            delta = full_loss - loss  # positive = better than full model
            importance.append(delta * 100.0)  # scaled
            heads.append(f"Head {i}")

    if not heads:
        print("No head ablation data found.")
        return

    # sort by importance
    heads, importance = zip(
        *sorted(zip(heads, importance), key=lambda x: x[1], reverse=True)
    )

    plt.figure(figsize=(10, 5))
    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(heads)))
    bars = plt.bar(heads, importance, color=colors, edgecolor="black", linewidth=1.5)

    for b in bars:
        h = b.get_height()
        plt.text(
            b.get_x() + b.get_width() / 2,
            h,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    plt.ylabel("Loss improvement x100 (full_loss - ablated_loss)")
    plt.title("Attention Head Ablation – Relative Importance")
    plt.grid(axis="y", alpha=0.3, linestyle="--")
    plt.tight_layout()
    plt.savefig("head_ablation_analysis.png", dpi=300)
    plt.close()
    print("✓ Created: head_ablation_analysis.png")


def plot_layer_and_head_heatmap(results):
    full_loss = results["full_model"]["loss"]
    head_results = results["head_ablation"]
    layer_results = results["layer_ablation"]

    # layer importance
    layers = []
    layer_imp = []
    for i in range(1, 7):
        key = f"layer_{i}"
        if key in layer_results:
            loss = layer_results[key]["loss"]
            delta = full_loss - loss
            layers.append(f"Layer {i}")
            layer_imp.append(delta * 100.0)

    # head importance (same as before, but unsorted)
    heads = []
    head_imp = []
    for i in range(1, 9):
        key = f"head_{i}"
        if key in head_results:
            loss = head_results[key]["loss"]
            delta = full_loss - loss
            heads.append(f"H{i}")
            head_imp.append(delta * 100.0)

    if not layers or not heads:
        print("Insufficient data for heatmap.")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # barh for layers
    colors = plt.cm.Blues(np.linspace(0.3, 0.9, len(layers)))
    ax1.barh(layers, layer_imp, color=colors, edgecolor="black", linewidth=1.5)
    for i, v in enumerate(layer_imp):
        ax1.text(v, i, f" {v:.2f}", va="center", fontsize=9, fontweight="bold")
    ax1.set_xlabel("Loss improvement x100")
    ax1.set_title("Decoder Layer Ablation – Relative Importance")
    ax1.grid(axis="x", alpha=0.3, linestyle="--")

    # heatmap for heads (1 row)
    mat = np.array(head_imp).reshape(1, -1)
    im = ax2.imshow(mat, cmap="RdYlGn", aspect="auto")
    ax2.set_xticks(np.arange(len(heads)))
    ax2.set_xticklabels(heads)
    ax2.set_yticks([])
    ax2.set_title("Attention Head Ablation – Heatmap")
    for j, v in enumerate(head_imp):
        ax2.text(
            j,
            0,
            f"{v:.1f}",
            ha="center",
            va="center",
            color="black",
            fontsize=8,
            fontweight="bold",
        )
    plt.colorbar(im, ax=ax2, label="Loss improvement x100")

    plt.tight_layout()
    plt.savefig("layer_ablation_heatmap.png", dpi=300)
    plt.close()
    print("✓ Created: layer_ablation_heatmap.png")


def plot_metric_comparison(results):
    full = results["full_model"]
    head_results = results["head_ablation"]

    heads = []
    losses = []
    ppls = []

    for i in range(1, 9):
        key = f"head_{i}"
        if key in head_results:
            heads.append(f"H{i}")
            losses.append(head_results[key]["loss"])
            ppls.append(head_results[key]["perplexity"])

    if not heads:
        print("No head ablation data for metric comparison.")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # loss
    ax1.bar(heads, losses, color="salmon", edgecolor="black")
    ax1.axhline(full["loss"], color="green", linestyle="--", label="Full model loss")
    ax1.set_title("Loss – Head Ablation")
    ax1.set_ylabel("Loss")
    ax1.set_xlabel("Removed head")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3, linestyle="--")

    # perplexity
    ax2.bar(heads, ppls, color="skyblue", edgecolor="black")
    ax2.axhline(
        full["perplexity"], color="green", linestyle="--", label="Full model perplexity"
    )
    ax2.set_title("Perplexity – Head Ablation")
    ax2.set_ylabel("Perplexity")
    ax2.set_xlabel("Removed head")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3, linestyle="--")

    plt.tight_layout()
    plt.savefig("metric_comparison.png", dpi=300)
    plt.close()
    print("✓ Created: metric_comparison.png")


def write_text_summary(results):
    full = results["full_model"]
    head_res = results["head_ablation"]
    layer_res = results["layer_ablation"]

    with open("ablation_summary_report.txt", "w") as f:
        f.write("=" * 80 + "\n")
        f.write("TRANSFORMER ABLATION SUMMARY (IWSLT14 De–En)\n")
        f.write("=" * 80 + "\n\n")

        f.write("FULL MODEL BASELINE\n")
        f.write("-" * 80 + "\n")
        f.write(f"Loss:       {full['loss']:.4f}\n")
        f.write(f"Perplexity: {full['perplexity']:.4f}\n")
        f.write(f"BLEU-1:     {full['bleu']:.2f}\n\n")

        f.write("HEAD ABLATION (decoder self-attention)\n")
        f.write("-" * 80 + "\n")
        head_impacts = []
        for i in range(1, 9):
            key = f"head_{i}"
            if key in head_res:
                m = head_res[key]
                delta = full["loss"] - m["loss"]
                head_impacts.append((i, m, delta))
        head_impacts.sort(key=lambda x: x[2], reverse=True)

        for rank, (i, m, delta) in enumerate(head_impacts, 1):
            f.write(
                f"{rank:2d}. Head {i} | Loss {m['loss']:.4f} | PPL {m['perplexity']:.1f} | "
                f"BLEU-1 {m['bleu']:.2f} | ΔLoss x100 = {delta*100.0:.2f}\n"
            )
        f.write("\n")

        f.write("LAYER ABLATION (decoder layers)\n")
        f.write("-" * 80 + "\n")
        layer_impacts = []
        for i in range(1, 7):
            key = f"layer_{i}"
            if key in layer_res:
                m = layer_res[key]
                delta = full["loss"] - m["loss"]
                layer_impacts.append((i, m, delta))
        layer_impacts.sort(key=lambda x: x[2], reverse=True)

        for rank, (i, m, delta) in enumerate(layer_impacts, 1):
            f.write(
                f"{rank:2d}. Layer {i} | Loss {m['loss']:.4f} | PPL {m['perplexity']:.1f} | "
                f"BLEU-1 {m['bleu']:.2f} | ΔLoss x100 = {delta*100.0:.2f}\n"
            )

        f.write("\n" + "=" * 80 + "\n")
        f.write("END OF SUMMARY\n")

    print("✓ Created: ablation_summary_report.txt")


def main():
    print("\n" + "=" * 80)
    print("GENERATING ABLATION VISUALIZATIONS")
    print("=" * 80 + "\n")

    if not Path("ablation_results.json").exists():
        print("❌ ablation_results.json not found. Run transformer_ablation_eval.py first.")
        return

    results = load_ablation_results("ablation_results.json")

    plot_head_importance(results)
    plot_layer_and_head_heatmap(results)
    plot_metric_comparison(results)
    write_text_summary(results)

    print("\nAll visualizations and summary created.")


if __name__ == "__main__":
    main()
