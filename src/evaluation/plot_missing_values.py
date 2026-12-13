
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]

RESULTS_DIR = PROJECT_DIR / "results" / "tables"
FIGURES_DIR = PROJECT_DIR / "results" / "figures"


def main():
    original = pd.read_csv(
        RESULTS_DIR / "baseline_progressive_recall.csv"
    )

    missing = pd.read_csv(
        RESULTS_DIR / "missing_values_progressive_recall.csv"
    )

    original["missing_rate"] = 0

    original = original.rename(
        columns={"progressive_recall": "recall"}
    )

    missing = missing.rename(
        columns={"progressive_recall": "recall"}
    )

    combined = pd.concat(
        [original, missing],
        ignore_index=True
    )

    combined["checkpoint"] = (
        combined["checkpoint"]
        .str.rstrip("%")
        .astype(float)
    )

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(9, 6))

    for rate in [0, 10, 20, 30]:
        subset = combined[
            combined["missing_rate"] == rate
        ]

        plt.plot(
            subset["checkpoint"],
            subset["recall"] * 100,
            marker="o",
            label=f"{rate}% missing"
        )

    plt.xlabel("Percentage of ranked pairs examined")
    plt.ylabel("Progressive recall (%)")
    plt.title("Impact of Missing Values on Progressive Recall")
    plt.xticks([1, 5, 10, 20, 50, 100])
    plt.ylim(0, 105)
    plt.grid(True)
    plt.legend()

    plt.tight_layout()

    output_file = (
        FIGURES_DIR / "missing_values_progressive_recall.png"
    )

    plt.savefig(output_file, dpi=300)
    plt.show()

    print("Figure saved to:", output_file)


if __name__ == "__main__":
    main()
