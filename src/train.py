
"""Train and evaluate initial NFL play prediction models."""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss


DATA_DIR = Path(__file__).resolve().parent.parent / "data"

NUMERIC_FEATURES = [
    "down",
    "ydstogo",
    "yardline_100",
    "qtr",
    "game_seconds_remaining",
    "score_differential",
    "posteam_timeouts_remaining",
    "defteam_timeouts_remaining",
]


def load_seasons(start, end):
    """Load and combine seasons from the cached CSV files."""
    frames = []

    for season in range(start, end + 1):
        path = DATA_DIR / f"pbp_{season}.csv"

        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Run explore.py first."
            )

        frames.append(pd.read_csv(path, low_memory=False))

    df = pd.concat(frames, ignore_index=True)

    # Keep regular-season run and pass plays.
    df = df[
        (df["season_type"] == "REG")
        & (df["play_type"].isin(["run", "pass"]))
        & (df["posteam"].notna())
    ].copy()

    # Pass = 1, Run = 0.
    df["target"] = (df["play_type"] == "pass").astype(int)

    return df


def make_model(use_team=False):
    """Create a logistic regression pipeline."""

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    transformers = [
        ("numeric", numeric_pipeline, NUMERIC_FEATURES)
    ]

    if use_team:
        team_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])

        transformers.append(
            ("team", team_pipeline, ["posteam"])
        )

    preprocessing = ColumnTransformer(transformers)

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])

    return model


def evaluate(name, model, X, y, baseline_probability):
    """Print accuracy and log loss."""

    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    accuracy = accuracy_score(y, predictions)
    loss = log_loss(y, probabilities, labels=[0, 1])

    print(
        f"{name:25s} "
        f"Accuracy: {accuracy:.4f} "
        f"Log Loss: {loss:.4f}"
    )

    return {
        "Model": name,
        "Accuracy": accuracy,
        "Log Loss": loss,
    }


def main():

    print("Loading training data...")
    train = load_seasons(2016, 2022)

    print("Loading validation data...")
    valid = load_seasons(2023, 2023)

    print(f"\nTraining plays: {len(train):,}")
    print(f"Validation plays: {len(valid):,}")

    # Situation-only features.
    X_train = train[NUMERIC_FEATURES]
    X_valid = valid[NUMERIC_FEATURES]

    y_train = train["target"]
    y_valid = valid["target"]

    # Baseline: always predict the most common training class.
    pass_rate = y_train.mean()

    baseline_prediction = int(pass_rate >= 0.5)
    baseline_accuracy = accuracy_score(
        y_valid,
        np.full(len(y_valid), baseline_prediction)
    )

    baseline_loss = log_loss(
        y_valid,
        np.full(len(y_valid), pass_rate),
        labels=[0, 1]
    )

    print("\nBaseline:")
    print(f"Training pass rate: {pass_rate:.4f}")
    print(f"Baseline accuracy: {baseline_accuracy:.4f}")
    print(f"Baseline log loss: {baseline_loss:.4f}")

    results = [{
        "Model": "Majority baseline",
        "Accuracy": baseline_accuracy,
        "Log Loss": baseline_loss,
    }]

    # MODEL A: Situation only.
    print("\nTraining situation-only logistic regression...")

    model_a = make_model(use_team=False)
    model_a.fit(X_train, y_train)

    results.append(evaluate(
        "Situation only",
        model_a,
        X_valid,
        y_valid,
        pass_rate
    ))

    # MODEL B: Situation + offensive team.
    print("\nTraining team-aware logistic regression...")

    model_b = make_model(use_team=True)

    model_b.fit(
        train[NUMERIC_FEATURES + ["posteam"]],
        y_train
    )

    results.append(evaluate(
        "Situation + team",
        model_b,
        valid[NUMERIC_FEATURES + ["posteam"]],
        y_valid,
        pass_rate
    ))

    # Save results.
    results_df = pd.DataFrame(results)

    output_path = DATA_DIR / "initial_results.csv"
    results_df.to_csv(output_path, index=False)

    print("\nFinal comparison:")
    print(results_df.to_string(index=False))

    # Plot validation log loss.
    plt.figure(figsize=(8, 5))
    plt.bar(results_df["Model"], results_df["Log Loss"])

    plt.title("NFL Play Prediction: Validation Log Loss (2023)")
    plt.ylabel("Log Loss (Lower is Better)")
    plt.xticks(rotation=15)
    plt.tight_layout()

    figure_path = DATA_DIR / "model_comparison.png"
    plt.savefig(figure_path, dpi=300)
    plt.show()

    print(f"\nResults saved to: {output_path}")
    print(f"Figure saved to: {figure_path}")


if __name__ == "__main__":
    main()
