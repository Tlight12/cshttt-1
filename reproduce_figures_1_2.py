#!/usr/bin/env python3
"""Run the OpenXAI experiments behind arXiv v5 Figures 1 and 2.

Run this file from the root of a cloned OpenXAI repository:
    python reproduce_figures_1_2.py

The script temporarily narrows experiment_config.json, runs the paper pipeline,
restores the original config, and plots subgroup PGU scores. It expects the
original test CSVs under data/{german,adult}/ and their gender fields.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path.cwd()
CONFIG = ROOT / "experiment_config.json"
METHODS = ["control", "grad", "ig", "itg", "sg", "shap", "lime"]
DATASETS = ["german"]


def find_gender_column(frame: pd.DataFrame, requested: str | None, dataset: str) -> str:
    if requested:
        if requested not in frame.columns:
            raise ValueError(f"Column {requested!r} not found. Available columns: {list(frame.columns)}")
        return requested
    candidates = [c for c in frame.columns if c.strip().lower() in {"sex", "gender"}]
    if dataset == "german":
        one_hot = [c for c in frame.columns if c.lower().startswith("personal-status-sex_")]
        if one_hot:
            return "__german_personal_status_sex_one_hot__"
    if len(candidates) != 1:
        raise ValueError(
            f"Could not select the gender column for {dataset}. Found {candidates}; "
            "rerun with --german-gender-column NAME and/or --adult-gender-column NAME."
        )
    return candidates[0]


def get_female_mask(frame: pd.DataFrame, column: str, dataset: str, female_value: str | None) -> np.ndarray:
    if column == "__german_personal_status_sex_one_hot__":
        cols = [c for c in frame.columns if c.lower() in {"personal-status-sex_2", "personal-status-sex_5"}]
        if not cols:
            raise ValueError("German one-hot sex columns 2 and 5 were not found")
        return frame[cols].astype(float).gt(0.5).any(axis=1).to_numpy()
    return female_mask(frame[column], dataset, female_value)

def female_mask(values: pd.Series, dataset: str, female_value: str | None) -> np.ndarray:
    s = values.astype(str).str.strip().str.lower()
    if female_value is not None:
        return s == female_value.strip().lower()
    if s.isin(["female", "f", "woman", "women"]).any():
        return s.isin(["female", "f", "woman", "women"]).to_numpy()
    if s.isin(["male", "m", "man", "men"]).any():
        return s.isin(["female", "f", "woman", "women"]).to_numpy()
    numeric = pd.to_numeric(s, errors="coerce")
    vals = set(numeric.dropna().unique().tolist())
    if dataset == "adult" and vals <= {0, 1}:
        # Adult gender is conventionally encoded Female=1 in this release.
        return (numeric == 1).to_numpy()
    if dataset == "german" and vals <= {0, 1, 2, 3, 4}:
        # German personal-status-and-sex categories A91..A95; A92/A95 are female.
        # The CSV uses zero-based category codes in that ordering.
        return numeric.isin([1, 4]).to_numpy()
    raise ValueError(
        f"Cannot infer female values for {dataset} from {sorted(vals)}. "
        "Pass --adult-female-value / --german-female-value with the value used in the CSV."
    )


def standard_error(x: np.ndarray) -> float:
    return float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--german-gender-column")
    parser.add_argument("--adult-gender-column")
    parser.add_argument("--german-female-value")
    parser.add_argument("--adult-female-value")
    args = parser.parse_args()

    if not CONFIG.exists():
        raise SystemExit("Run this script from the root folder of a cloned OpenXAI repository.")

    original = CONFIG.read_text(encoding="utf-8")
    config = json.loads(original)
    config.update({"model_names": ["lr"], "data_names": DATASETS,
                   "methods": METHODS, "metrics": ["PGU"], "n_test_samples": 1000})
    try:
        CONFIG.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        for script in ("train_models.py", "generate_explanations.py", "evaluate_metrics.py"):
            print(f"\n===== {script} =====", flush=True)
            subprocess.run([sys.executable, script], cwd=ROOT, check=True)
    finally:
        CONFIG.write_text(original, encoding="utf-8")

    output = ROOT / "outputs" / "figures_1_2"
    output.mkdir(parents=True, exist_ok=True)
    for dataset in DATASETS:
        csv = ROOT / "data" / dataset / f"{dataset}-test.csv"
        frame = pd.read_csv(csv)
        col_arg = args.german_gender_column if dataset == "german" else args.adult_gender_column
        val_arg = args.german_female_value if dataset == "german" else args.adult_female_value
        column = find_gender_column(frame, col_arg, dataset)
        female = get_female_mask(frame, column, dataset, val_arg)
        if len(female) < 1000:
            raise ValueError(f"{csv} has only {len(female)} rows; expected at least 1000 test rows.")
        female = female[:1000]
        groups = [("Male", ~female), ("Female", female)]

        means = np.zeros((len(METHODS), 2))
        errors = np.zeros_like(means)
        for i, method in enumerate(METHODS):
            files = sorted((ROOT / "metric_evals" / f"lr_{dataset}").glob(f"PGU_{method}_1000*.npy"))
            if len(files) != 1:
                raise FileNotFoundError(f"Expected one PGU result for {method}/{dataset}; found {files}")
            scores = np.load(files[0]).reshape(-1)[:1000]
            for j, (_, mask) in enumerate(groups):
                vals = scores[mask]
                means[i, j] = vals.mean()
                errors[i, j] = standard_error(vals)

        x = np.arange(len(METHODS))
        width = 0.36
        fig, ax = plt.subplots(figsize=(10, 5.5))
        ax.bar(x - width / 2, means[:, 0], width, yerr=errors[:, 0], capsize=3, label="Majority (male)")
        ax.bar(x + width / 2, means[:, 1], width, yerr=errors[:, 1], capsize=3, label="Minority (female)")
        ax.set_xticks(x, METHODS)
        ax.set_ylabel("PGU (lower is better)")
        ax.set_title(f"PGU fairness: {dataset.title()} Credit/Income (LR)")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        path = output / f"figure_{1 if dataset == 'german' else 2}_{dataset}.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
