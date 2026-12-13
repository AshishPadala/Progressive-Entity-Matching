
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]

TABLE_DIR = PROJECT_DIR / "results" / "tables"
FIGURE_DIR = PROJECT_DIR / "results" / "figures"

INPUT_FILE = TABLE_DIR / "data_quality_comparison.csv"
OUTPUT_FILE = FIGURE_DIR / "data_quality_comparison.png"

results = pd.read_csv(INPUT_FILE)

checkpoint_order = [1, 5, 10, 20, 50, 100]

results["checkpoint_number"] = (
    results["checkpoint"]
    .str.replace("%", "", regex=False)
    .astype(int)
)

plt.figure(figsize=(13, 8))

for condition in results["condition"].unique():

    subset = results[
        results["condition"] == condition
    ].sort_values("checkpoint_number")

    plt.plot(
        subset["checkpoint_number"],
        subset["progressive_recall"] * 100,
        marker="o",
        linewidth=2,
        markersize=5,
        label=condition
    )

plt.title(
    "Impact of Data Quality on Progressive Recall",
    fontsize=16
)

plt.xlabel("Percentage of Candidate Pairs Examined", fontsize=12)
plt.ylabel("Progressive Recall (%)", fontsize=12)

plt.xticks(checkpoint_order, [f"{x}%" for x in checkpoint_order])
plt.ylim(0, 105)

plt.grid(True, linestyle="--", alpha=0.5)
plt.legend(
    title="Data Condition",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

plt.tight_layout()

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
plt.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight")

print("Updated comparison graph saved to:")
print(OUTPUT_FILE)

plt.show()
