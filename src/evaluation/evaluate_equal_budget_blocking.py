
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
ORIGINAL_DIR = PROJECT_DIR / "datasets" / "original" / "Abt-Buy"
RESULTS_DIR = PROJECT_DIR / "results" / "tables"

CHECKPOINTS = [1, 5, 10, 20, 50, 100]


def load_ground_truth():
    path = ORIGINAL_DIR / "abt_buy_perfectMapping.csv"
    ground_truth = pd.read_csv(path)

    return set(
        zip(ground_truth["idAbt"], ground_truth["idBuy"])
    )


def load_ranked_pairs(filename):
    path = RESULTS_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Required results file not found: {path}"
        )

    return pd.read_csv(path)


def count_true_matches(ranked_pairs, ground_truth, budget):
    top_pairs = ranked_pairs.head(budget)

    found = set(
        zip(top_pairs["idAbt"], top_pairs["idBuy"])
    )

    return len(found.intersection(ground_truth))


def main():
    baseline = load_ranked_pairs(
        "baseline_ranked_pairs.csv"
    )

    blocking = load_ranked_pairs(
        "blocking_ranked_pairs.csv"
    )

    ground_truth = load_ground_truth()

    total_ground_truth = len(ground_truth)
    blocking_candidates = set(
        zip(blocking["idAbt"], blocking["idBuy"])
    )

    retained_matches = len(
        blocking_candidates.intersection(ground_truth)
    )

    candidate_recall = (
        retained_matches / total_ground_truth * 100
    )

    shared_budget = len(blocking)

    print("EQUAL-PAIR-BUDGET COMPARISON")
    print("----------------------------")
    print("Exhaustive pairs available:", len(baseline))
    print("Blocking pairs available:", len(blocking))
    print("Shared maximum budget:", shared_budget)
    print("Ground-truth matches:", total_ground_truth)
    print("Matches retained by blocking:", retained_matches)
    print(f"Blocking candidate recall: {candidate_recall:.2f}%")

    rows = []

    for checkpoint in CHECKPOINTS:
        budget = round(shared_budget * checkpoint / 100)

        baseline_found = count_true_matches(
            baseline, ground_truth, budget
        )

        blocking_found = count_true_matches(
            blocking, ground_truth, budget
        )

        baseline_recall = (
            baseline_found / total_ground_truth * 100
        )

        blocking_recall = (
            blocking_found / total_ground_truth * 100
        )

        rows.append({
            "checkpoint_percent": checkpoint,
            "pairs_examined_by_each_method": budget,
            "exhaustive_true_matches": baseline_found,
            "blocking_true_matches": blocking_found,
            "exhaustive_recall_percent": baseline_recall,
            "blocking_recall_percent": blocking_recall,
            "blocking_minus_exhaustive_pp":
                blocking_recall - baseline_recall
        })

    results = pd.DataFrame(rows)

    print("\nEQUAL-BUDGET PROGRESSIVE RECALL")
    print("--------------------------------")
    print(results.to_string(index=False, float_format="%.2f"))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_file = (
        RESULTS_DIR / "equal_budget_blocking_comparison.csv"
    )

    results.to_csv(output_file, index=False)

    summary = pd.DataFrame([{
        "exhaustive_total_pairs": len(baseline),
        "blocking_candidate_pairs": len(blocking),
        "shared_pair_budget": shared_budget,
        "ground_truth_matches": total_ground_truth,
        "blocking_retained_matches": retained_matches,
        "blocking_excluded_matches":
            total_ground_truth - retained_matches,
        "blocking_candidate_recall_percent": candidate_recall
    }])

    summary_file = (
        RESULTS_DIR / "equal_budget_blocking_summary.csv"
    )

    summary.to_csv(summary_file, index=False)

    print("\nFiles saved:")
    print(output_file)
    print(summary_file)


if __name__ == "__main__":
    main()
