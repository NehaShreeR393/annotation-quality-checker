"""
Annotation Quality Checker.

Reads labeled data in "long" CSV format (item_id, annotator, label) and reports:
  * schema problems (missing columns, empty values, duplicate labels)
  * inter-annotator agreement (percent agreement and Cohen's kappa per pair)
  * items where annotators disagree (candidates for review / adjudication)
  * per-annotator label distribution (to spot biased or lazy labeling)

It can act as a quality gate: exit code 1 if mean kappa is below a threshold,
so a CI pipeline fails when label quality drops.
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations

import pandas as pd
from sklearn.metrics import cohen_kappa_score

REQUIRED_COLUMNS = ["item_id", "annotator", "label"]


class AnnotationError(ValueError):
    """Raised when the annotation file is malformed."""


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Check the schema and return a cleaned copy of the data."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise AnnotationError(f"Missing required columns: {missing}")

    df = df[REQUIRED_COLUMNS].copy()
    for col in REQUIRED_COLUMNS:
        df[col] = df[col].astype("string").str.strip()

    if df.isna().any().any() or (df == "").any().any():
        raise AnnotationError("Found empty values in item_id, annotator or label")

    dupes = df.duplicated(["item_id", "annotator"], keep=False)
    if dupes.any():
        examples = df[dupes].head(3).to_dict("records")
        raise AnnotationError(
            f"{int(dupes.sum())} rows label the same item twice by the same annotator, e.g. {examples}"
        )
    return df


def load_annotations(path: str) -> pd.DataFrame:
    return validate(pd.read_csv(path, dtype=str))


def to_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """One row per item, one column per annotator."""
    return df.pivot(index="item_id", columns="annotator", values="label")


def pairwise_agreement(matrix: pd.DataFrame) -> list[dict]:
    """Percent agreement and Cohen's kappa for every pair of annotators."""
    results = []
    for a, b in combinations(matrix.columns, 2):
        shared = matrix[[a, b]].dropna()
        if shared.empty:
            continue
        pct = float((shared[a] == shared[b]).mean())
        kappa = float(cohen_kappa_score(shared[a], shared[b]))
        if pd.isna(kappa):  # both annotators used a single identical label
            kappa = 1.0 if pct == 1.0 else 0.0
        results.append(
            {"annotator_a": a, "annotator_b": b, "shared_items": int(len(shared)),
             "percent_agreement": round(pct, 4), "kappa": round(kappa, 4)}
        )
    return results


def disagreements(matrix: pd.DataFrame) -> pd.DataFrame:
    """Items where annotators gave more than one distinct label."""
    return matrix[matrix.nunique(axis=1) > 1]


def annotator_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Items labeled per annotator and each label's share of their work."""
    counts = df.groupby("annotator").size().rename("items_labeled")
    shares = (
        df.groupby(["annotator", "label"]).size().unstack(fill_value=0)
        .div(counts, axis=0).round(3)
    )
    return pd.concat([counts, shares], axis=1)


def interpret_kappa(k: float) -> str:
    """Landis & Koch (1977) bands."""
    if k < 0:
        return "poor"
    if k <= 0.20:
        return "slight"
    if k <= 0.40:
        return "fair"
    if k <= 0.60:
        return "moderate"
    if k <= 0.80:
        return "substantial"
    return "almost perfect"


def build_report(df: pd.DataFrame) -> dict:
    matrix = to_matrix(df)
    pairs = pairwise_agreement(matrix)
    multi = matrix[matrix.notna().sum(axis=1) >= 2]
    flagged = disagreements(matrix)
    mean_kappa = round(sum(p["kappa"] for p in pairs) / len(pairs), 4) if pairs else None
    mean_pct = round(sum(p["percent_agreement"] for p in pairs) / len(pairs), 4) if pairs else None
    return {
        "n_items": int(matrix.shape[0]),
        "n_annotators": int(matrix.shape[1]),
        "pairs": pairs,
        "mean_kappa": mean_kappa,
        "mean_kappa_label": interpret_kappa(mean_kappa) if mean_kappa is not None else None,
        "mean_percent_agreement": mean_pct,
        "items_with_multiple_labels": int(len(multi)),
        "n_disagreements": int(len(flagged)),
        "disagreement_rate": round(len(flagged) / len(multi), 4) if len(multi) else 0.0,
        "annotator_stats": annotator_stats(df).reset_index().to_dict("records"),
        "flagged_items": flagged.reset_index().fillna("").to_dict("records"),
    }


def render_markdown(report: dict, min_kappa: float, max_flagged: int = 20) -> str:
    gate = "PASS" if report["mean_kappa"] is not None and report["mean_kappa"] >= min_kappa else "FAIL"
    lines = [
        "# Annotation Quality Report", "",
        f"**Quality gate (mean kappa >= {min_kappa}): {gate}**", "",
        f"- Items: {report['n_items']}",
        f"- Annotators: {report['n_annotators']}",
        f"- Mean Cohen's kappa: {report['mean_kappa']} ({report['mean_kappa_label']})",
        f"- Mean percent agreement: {report['mean_percent_agreement']}",
        f"- Items with disagreement: {report['n_disagreements']} "
        f"({report['disagreement_rate']:.1%} of items with 2+ labels)", "",
        "## Agreement by annotator pair", "",
        "| Annotator A | Annotator B | Shared items | % agreement | Kappa |",
        "|---|---|---|---|---|",
    ]
    for p in report["pairs"]:
        lines.append(f"| {p['annotator_a']} | {p['annotator_b']} | {p['shared_items']} | "
                     f"{p['percent_agreement']:.1%} | {p['kappa']} |")
    lines += ["", "## Items to review (first %d)" % max_flagged, ""]
    for row in report["flagged_items"][:max_flagged]:
        labels = ", ".join(f"{k}={v}" for k, v in row.items() if k != "item_id" and v != "")
        lines.append(f"- {row['item_id']}: {labels}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the quality of annotation data.")
    parser.add_argument("path", help="CSV with columns: item_id, annotator, label")
    parser.add_argument("--report", default="qa_report.md", help="Markdown report path")
    parser.add_argument("--json", dest="json_path", help="Optional JSON report path")
    parser.add_argument("--min-kappa", type=float, default=0.6,
                        help="Fail (exit 1) if mean kappa is below this value")
    args = parser.parse_args(argv)

    try:
        df = load_annotations(args.path)
    except (AnnotationError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    report = build_report(df)
    with open(args.report, "w", encoding="utf-8") as fh:
        fh.write(render_markdown(report, args.min_kappa))
    if args.json_path:
        with open(args.json_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)

    print(f"Items: {report['n_items']} | Annotators: {report['n_annotators']}")
    print(f"Mean kappa: {report['mean_kappa']} ({report['mean_kappa_label']})")
    print(f"Items with disagreement: {report['n_disagreements']}")
    print(f"Report written to {args.report}")

    if report["mean_kappa"] is None or report["mean_kappa"] < args.min_kappa:
        print(f"QUALITY GATE FAILED: mean kappa below {args.min_kappa}", file=sys.stderr)
        return 1
    print("QUALITY GATE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
