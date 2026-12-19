"""
Creates SIMULATED annotation data for demos and tests (no real or client data).
Each annotator labels every item and is right with a fixed probability.
"""
import argparse
import csv
import random

LABELS = ["positive", "negative", "neutral"]


def generate(path, n_items=200, accuracies=(0.96, 0.93, 0.90), seed=42):
    rng = random.Random(seed)
    rows = []
    for i in range(1, n_items + 1):
        truth = rng.choice(LABELS)
        for idx, acc in enumerate(accuracies, start=1):
            label = truth if rng.random() < acc else rng.choice([l for l in LABELS if l != truth])
            rows.append({"item_id": f"item_{i:04d}", "annotator": f"annotator_{idx}", "label": label})
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["item_id", "annotator", "label"])
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/sample_annotations.csv")
    parser.add_argument("--items", type=int, default=200)
    parser.add_argument("--accuracies", type=float, nargs="+", default=[0.96, 0.93, 0.90])
    parser.add_argument("--seed", type=int, default=42)
    a = parser.parse_args()
    n = generate(a.out, a.items, tuple(a.accuracies), a.seed)
    print(f"Wrote {n} rows to {a.out}")
