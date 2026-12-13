
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
TABLE_DIR = PROJECT_DIR / "results" / "tables"
FIGURE_DIR = PROJECT_DIR / "results" / "figures"

baseline = pd.read_csv(
    TABLE_DIR / "baseline_progressive_recall.csv"
)

blocking = pd.read_csv(
    TABLE_DIR / "blocking_progressive_recall.csv"
)

baseline["checkpoint_number"] = (
    baseline["checkpoint"]
    .str.replace("%", "", regex=False)
    .astype(int)
)

blocking["checkpoint_number"] = (
    blocking["checkpoint"]
    .str.replace("%", "", regex=False)
    .astype(int)
)

plt.figure(figsize=(10, 6))

plt.plot(
    baseline["checkpoint_number"],
    baseline["progressive_recall"] * 100,
    marker="o",
    linewidth=2,
    label="Exhaustive baseline"
)

plt.plot(
    blocking["checkpoint_number"],
    blocking["progressive_recall"] * 100,
    marker="s",
    linewidth=2,
    label="Token-based blocking"
)

plt.title("Progressive Recall: Exhaustive Baseline vs Blocking")
plt.xlabel("Percentage of Candidate Pairs Examined")
plt.ylabel("Progressive Recall (%)")

plt.xticks([1, 5, 10, 20, 50, 100])
plt.ylim(0, 105)

plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

output = FIGURE_DIR / "blocking_comparison.png"
plt.savefig(output, dpi=300, bbox_inches="tight")

print("Graph saved to:", output)

plt.show()
