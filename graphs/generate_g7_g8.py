"""
Generate required graphs G7 and G8 (Deliverable 5, Section 7.1).

G7 — Retrieval Quality: grouped bar chart of Precision@k and Recall@k for k=5,10,20
G8 — Coverage Distribution: histogram of coverage ratios with target window shaded

Reads:  data/eval_results.json  (produced by scripts/evaluate_rag.py)
Writes: graphs/G7_retrieval_quality.png
        graphs/G8_coverage_distribution.png

Usage
-----
    # Step 1: run evaluation first
    python scripts/evaluate_rag.py

    # Step 2: generate graphs
    python graphs/generate_g7_g8.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def load_eval_results(path: str = "data/eval_results.json") -> dict:
    p = Path(path)
    if not p.exists():
        sys.exit(
            f"[generate_g7_g8] Eval results not found at '{path}'.\n"
            f"  Run first: python scripts/evaluate_rag.py"
        )
    return json.loads(p.read_text())


def generate_g7(data: dict, out_dir: Path) -> None:
    """
    G7 — Retrieval Quality bar chart.
    Groups: k=5, k=10, k=20
    Bars per group: Precision@k, Recall@k
    """
    import matplotlib.pyplot as plt
    import numpy as np

    ks      = data["ks"]
    metrics = data["mean_ir_metrics"]

    precisions = [metrics.get(f"precision@{k}", 0.0) for k in ks]
    recalls    = [metrics.get(f"recall@{k}",    0.0) for k in ks]

    x     = np.arange(len(ks))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars_p = ax.bar(x - width / 2, precisions, width, label="Precision@k",
                    color="#2196F3", edgecolor="white")
    bars_r = ax.bar(x + width / 2, recalls,    width, label="Recall@k",
                    color="#4CAF50", edgecolor="white")

    # Value labels on bars
    for bar in list(bars_p) + list(bars_r):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                f"{h:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xlabel("k (number of retrieved results)", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("G7 — Retrieval Quality: Precision@k and Recall@k",
                 fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"k={k}" for k in ks])
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out_path = out_dir / "G7_retrieval_quality.png"
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    print(f"[G7] Saved to {out_path}")


def generate_g8(data: dict, out_dir: Path) -> None:
    """
    G8 — Coverage Distribution histogram.
    Shows distribution of coverage ratios across all recommended articles,
    with the target window shaded in green.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    ratios = data.get("all_coverage_ratios", [])
    window = data.get("coverage_window", [0.85, 0.97])

    if not ratios:
        print("[G8] No coverage ratios found in eval results — skipping.")
        return

    fig, ax = plt.subplots(figsize=(8, 5))

    n, bins, patches = ax.hist(
        ratios, bins=20, range=(0.0, 1.0),
        color="#9E9E9E", edgecolor="white", alpha=0.8,
        label="Article coverage ratios",
    )

    # Shade the target window
    ax.axvspan(window[0], window[1], alpha=0.25, color="#4CAF50",
               label=f"Target window [{window[0]:.0%}, {window[1]:.0%}]")
    ax.axvline(window[0], color="#4CAF50", linestyle="--", linewidth=1.5)
    ax.axvline(window[1], color="#4CAF50", linestyle="--", linewidth=1.5)

    # Annotate in-window percentage
    in_window = data.get("in_window_count", 0)
    total     = data.get("total_results", len(ratios))
    pct       = (in_window / total * 100) if total else 0.0
    ax.text(
        (window[0] + window[1]) / 2, n.max() * 0.85,
        f"{pct:.1f}%\nin window",
        ha="center", va="center", fontsize=11,
        color="#2E7D32", fontweight="bold",
    )

    ax.set_xlabel("Coverage Ratio (fraction of known words)", fontsize=12)
    ax.set_ylabel("Number of Articles", fontsize=12)
    ax.set_title("G8 — Coverage Ratio Distribution of Recommended Articles",
                 fontsize=13, fontweight="bold")
    ax.set_xlim(0, 1.0)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out_path = out_dir / "G8_coverage_distribution.png"
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    print(f"[G8] Saved to {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Generate G7 and G8 evaluation graphs.")
    p.add_argument("--eval-results", default="data/eval_results.json")
    p.add_argument("--out-dir",      default="graphs")
    args = p.parse_args()

    try:
        import matplotlib
        matplotlib.use("Agg")   # non-interactive backend — works headless on school server
    except ImportError:
        sys.exit("[generate_g7_g8] matplotlib not installed. Run: pip install matplotlib")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_eval_results(args.eval_results)

    generate_g7(data, out_dir)
    generate_g8(data, out_dir)

    print("\nAll graphs saved to graphs/")


if __name__ == "__main__":
    main()
