
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]

TABLE_DIR = PROJECT_DIR / "results" / "tables"
FIGURE_DIR = PROJECT_DIR / "results" / "figures"

INPUT_FILE = TABLE_DIR / "preprocessing_comparison.csv"
OUTPUT_FILE = FIGURE_DIR / "preprocessing_comparison.png"

results = pd.read_csv(INPUT_FILE)

results["checkpoint_number"] = (
    results["checkpoint"]
    .str.replace("%", "", regex=False)
    .astype(int)
)

plt.figure(figsize=(10, 6))

for condition in results["condition"].unique():

    subset = results[
        results["condition"] == condition
    ].sort_values("checkpoint_number")

    plt.plot(
        subset["checkpoint_number"],
        subset["progressive_recall"] * 100,
        marker="o",
        linewidth=2,
        label=condition
    )

plt.title("Impact of Text Normalization on Progressive Recall")
plt.xlabel("Percentage of Candidate Pairs Examined")
plt.ylabel("Progressive Recall (%)")

plt.xticks([1, 5, 10, 20, 50, 100])
plt.ylim(0, 105)

plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
plt.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight")

print("Graph saved to:", OUTPUT_FILE)

plt.show()
