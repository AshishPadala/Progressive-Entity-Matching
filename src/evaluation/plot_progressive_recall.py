
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]

RESULTS_DIR = PROJECT_DIR / "results" / "tables"
FIGURES_DIR = PROJECT_DIR / "results" / "figures"


def main():
    data = pd.read_csv(
        RESULTS_DIR / "baseline_progressive_recall.csv"
    )

    data["checkpoint"] = data["checkpoint"].str.rstrip("%").astype(float)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))

    plt.plot(
        data["checkpoint"],
        data["progressive_recall"] * 100,
        marker="o"
    )

    plt.xlabel("Percentage of ranked pairs examined")
    plt.ylabel("Progressive recall (%)")
    plt.title("Baseline Progressive Recall on Abt-Buy")

    plt.xticks(data["checkpoint"])
    plt.ylim(0, 105)
    plt.grid(True)

    plt.tight_layout()

    output_file = FIGURES_DIR / "baseline_progressive_recall.png"

    plt.savefig(output_file, dpi=300)
    plt.show()

    print("Figure saved to:", output_file)


if __name__ == "__main__":
    main()
