# Annotation Quality Checker

A small command-line tool that checks the quality of human-labeled data before it is
used to train a model. It validates the file, measures how much annotators agree
(percent agreement and Cohen's kappa), lists the items they disagree on, and can act
as a **quality gate** in CI: the pipeline fails if label quality drops below a threshold.

> **Data note:** the sample data in `data/` is **simulated** by `generate_sample_data.py`.
> No real, client, or employer data is used anywhere in this repository.

## Why this matters
Model quality is capped by label quality. If annotators disagree a lot, the labels are
noisy, and no amount of model tuning fixes that. Catching this early, automatically, is
a data-centric MLOps practice.

## Features
- Schema validation: required columns, empty values, duplicate labels per annotator
- Pairwise **Cohen's kappa** and percent agreement between every pair of annotators
- List of disagreeing items for review or adjudication
- Per-annotator label distribution
- Markdown and optional JSON report
- Exit codes for automation: `0` pass, `1` quality gate failed, `2` bad input file
- 16 unit tests and a GitHub Actions pipeline

## Input format
A CSV in "long" format, one row per label:

```
item_id,annotator,label
item_0001,annotator_1,positive
item_0001,annotator_2,positive
item_0001,annotator_3,neutral
```

## Usage
```bash
pip install -r requirements.txt

# create simulated sample data
python generate_sample_data.py

# run the checker (fails with exit code 1 if mean kappa < 0.6)
python qa.py data/sample_annotations.csv --report qa_report.md --min-kappa 0.6

# run the tests
python -m pytest tests/ -v
```

### Example output (simulated data)
```
Items: 200 | Annotators: 3
Mean kappa: 0.8342 (almost perfect)
Items with disagreement: 32
QUALITY GATE PASSED
```

To see the gate fail, generate noisy data:
```bash
python generate_sample_data.py --out data/noisy.csv --accuracies 0.5 0.45 0.4
python qa.py data/noisy.csv --min-kappa 0.6
```

## Reading kappa
Cohen's kappa measures agreement beyond what chance alone would produce.

| Kappa | Interpretation |
|---|---|
| < 0 | poor |
| 0.00 - 0.20 | slight |
| 0.21 - 0.40 | fair |
| 0.41 - 0.60 | moderate |
| 0.61 - 0.80 | substantial |
| 0.81 - 1.00 | almost perfect |

## CI pipeline
`.github/workflows/ci.yml` runs on every push: install, unit tests, then the quality
gate on the sample data, and uploads the report as a build artifact.

## Project structure
```
├── qa.py                      # validation, agreement metrics, report, CLI
├── generate_sample_data.py    # simulated annotation data
├── data/sample_annotations.csv
├── tests/test_qa.py
├── conftest.py
├── requirements.txt
└── .github/workflows/ci.yml
```

## What I'd add next
- Support for more label types (span or bounding-box overlap instead of exact match)
- Krippendorff's alpha for datasets with missing labels
- Dataset versioning with DVC and a data-quality gate before every retrain
