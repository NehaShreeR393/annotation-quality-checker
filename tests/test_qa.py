import pandas as pd
import pytest

from qa import (AnnotationError, build_report, disagreements, interpret_kappa,
                main, pairwise_agreement, to_matrix, validate)


def make_df(rows):
    return pd.DataFrame(rows, columns=["item_id", "annotator", "label"])


def two_annotators(labels_a, labels_b):
    rows = []
    for i, (a, b) in enumerate(zip(labels_a, labels_b)):
        rows.append((f"i{i}", "A", a))
        rows.append((f"i{i}", "B", b))
    return make_df(rows)


def test_validate_rejects_missing_column():
    with pytest.raises(AnnotationError, match="Missing required columns"):
        validate(pd.DataFrame({"item_id": ["1"], "label": ["x"]}))


def test_validate_rejects_empty_values():
    with pytest.raises(AnnotationError, match="empty values"):
        validate(make_df([("1", "A", "x"), ("2", "A", "")]))


def test_validate_rejects_duplicate_labels():
    with pytest.raises(AnnotationError, match="same item twice"):
        validate(make_df([("1", "A", "x"), ("1", "A", "y")]))


def test_perfect_agreement_gives_kappa_one():
    df = validate(two_annotators(["x", "x", "y", "y"], ["x", "x", "y", "y"]))
    pair = pairwise_agreement(to_matrix(df))[0]
    assert pair["kappa"] == 1.0
    assert pair["percent_agreement"] == 1.0


def test_chance_level_agreement_gives_kappa_zero():
    # 50% agreement with balanced labels is exactly what chance would give
    df = validate(two_annotators(["x", "y", "x", "y"], ["x", "y", "y", "x"]))
    pair = pairwise_agreement(to_matrix(df))[0]
    assert pair["percent_agreement"] == 0.5
    assert pair["kappa"] == pytest.approx(0.0)


def test_disagreements_are_flagged():
    df = validate(two_annotators(["x", "x", "y"], ["x", "y", "y"]))
    flagged = disagreements(to_matrix(df))
    assert list(flagged.index) == ["i1"]


def test_report_counts():
    df = validate(two_annotators(["x", "x", "y", "y"], ["x", "y", "y", "y"]))
    report = build_report(df)
    assert report["n_items"] == 4
    assert report["n_annotators"] == 2
    assert report["n_disagreements"] == 1
    assert report["disagreement_rate"] == 0.25


@pytest.mark.parametrize("kappa,band", [(-0.1, "poor"), (0.1, "slight"), (0.3, "fair"),
                                        (0.5, "moderate"), (0.7, "substantial"), (0.9, "almost perfect")])
def test_interpret_kappa(kappa, band):
    assert interpret_kappa(kappa) == band


def test_cli_passes_quality_gate(tmp_path):
    csv_path = tmp_path / "good.csv"
    two_annotators(["x", "y"] * 10, ["x", "y"] * 10).to_csv(csv_path, index=False)
    report = tmp_path / "report.md"
    assert main([str(csv_path), "--report", str(report), "--min-kappa", "0.6"]) == 0
    assert "PASS" in report.read_text()


def test_cli_fails_quality_gate_on_poor_labels(tmp_path):
    csv_path = tmp_path / "bad.csv"
    two_annotators(["x", "y", "x", "y"] * 5, ["y", "x", "x", "y"] * 5).to_csv(csv_path, index=False)
    report = tmp_path / "report.md"
    assert main([str(csv_path), "--report", str(report), "--min-kappa", "0.6"]) == 1
    assert "FAIL" in report.read_text()


def test_cli_returns_2_for_bad_file(tmp_path):
    assert main([str(tmp_path / "missing.csv")]) == 2
