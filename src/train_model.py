from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_poisson_deviance


INPUT_PATH = Path("data/processed/training_dataset.csv")
MODEL_OUTPUT_PATH = Path("models/poisson_model.pkl")
METRICS_OUTPUT_PATH = Path("data/outputs/model_metrics.csv")
FEATURES_OUTPUT_PATH = Path("models/feature_columns.json")


FEATURE_COLUMNS = [
    "team_elo",
    "opponent_elo",
    "elo_diff",

    "team_avg_goals_for_last_5",
    "team_avg_goals_against_last_5",
    "team_avg_goal_diff_last_5",
    "team_win_rate_last_5",
    "team_draw_rate_last_5",

    "team_avg_goals_for_last_10",
    "team_avg_goals_against_last_10",
    "team_avg_goal_diff_last_10",
    "team_win_rate_last_10",
    "team_draw_rate_last_10",

    "opponent_avg_goals_for_last_5",
    "opponent_avg_goals_against_last_5",
    "opponent_avg_goal_diff_last_5",
    "opponent_win_rate_last_5",
    "opponent_draw_rate_last_5",

    "opponent_avg_goals_for_last_10",
    "opponent_avg_goals_against_last_10",
    "opponent_avg_goal_diff_last_10",
    "opponent_win_rate_last_10",
    "opponent_draw_rate_last_10",

    "neutral",
    "team_home_advantage",
    "opponent_home_advantage",
]


TARGET_COLUMN = "goals_for"
SAMPLE_WEIGHT_COLUMN = "sample_weight"

VALIDATION_START_DATE = "2024-01-01"


def load_training_data() -> pd.DataFrame:
    """
    Load the filtered training dataset.
    """
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Could not find training dataset: {INPUT_PATH}")

    df = pd.read_csv(INPUT_PATH)
    df["date"] = pd.to_datetime(df["date"])

    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN, SAMPLE_WEIGHT_COLUMN, "date"]
    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    df = df.sort_values("date").reset_index(drop=True)

    return df


def split_train_validation(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Use a time-based split.

    Train: before VALIDATION_START_DATE
    Validation: from VALIDATION_START_DATE onwards
    """
    validation_start = pd.to_datetime(VALIDATION_START_DATE)

    train_df = df[df["date"] < validation_start].copy()
    val_df = df[df["date"] >= validation_start].copy()

    if train_df.empty:
        raise ValueError("Training split is empty. Check VALIDATION_START_DATE.")

    if val_df.empty:
        raise ValueError("Validation split is empty. Check VALIDATION_START_DATE.")

    return train_df, val_df


def create_model(alpha: float) -> Pipeline:
    """
    Create a Poisson regression pipeline.

    StandardScaler helps keep feature scales comparable.
    PoissonRegressor is suitable because goals are count data.
    """
    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("poisson", PoissonRegressor(alpha=alpha, max_iter=1000)),
        ]
    )

    return model


def evaluate_model(model: Pipeline, val_df: pd.DataFrame) -> dict:
    """
    Evaluate model on validation data.
    """
    X_val = val_df[FEATURE_COLUMNS]
    y_val = val_df[TARGET_COLUMN]

    preds = model.predict(X_val)

    mae = mean_absolute_error(y_val, preds)
    rmse = np.sqrt(mean_squared_error(y_val, preds))
    poisson_deviance = mean_poisson_deviance(y_val, preds)

    return {
        "mae": mae,
        "rmse": rmse,
        "poisson_deviance": poisson_deviance,
        "avg_actual_goals": y_val.mean(),
        "avg_predicted_goals": preds.mean(),
    }


def tune_alpha(train_df: pd.DataFrame, val_df: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    """
    Try a few alpha values and choose the one with the lowest Poisson deviance.
    """
    alpha_values = [0.001, 0.01, 0.1, 1.0, 5.0, 10.0]

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN]
    sample_weights = train_df[SAMPLE_WEIGHT_COLUMN]

    results = []

    for alpha in alpha_values:
        model = create_model(alpha)

        model.fit(
            X_train,
            y_train,
            poisson__sample_weight=sample_weights,
        )

        metrics = evaluate_model(model, val_df)
        metrics["alpha"] = alpha

        results.append(metrics)

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values("poisson_deviance").reset_index(drop=True)

    best_alpha = results_df.loc[0, "alpha"]

    return best_alpha, results_df


def train_final_model(df: pd.DataFrame, alpha: float) -> Pipeline:
    """
    Retrain the final model using all available training data.
    """
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    sample_weights = df[SAMPLE_WEIGHT_COLUMN]

    model = create_model(alpha)

    model.fit(
        X,
        y,
        poisson__sample_weight=sample_weights,
    )

    return model


def save_outputs(model: Pipeline, metrics_df: pd.DataFrame) -> None:
    """
    Save model, metrics, and feature column list.
    """
    MODEL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_OUTPUT_PATH)
    metrics_df.to_csv(METRICS_OUTPUT_PATH, index=False)

    with open(FEATURES_OUTPUT_PATH, "w") as f:
        json.dump(FEATURE_COLUMNS, f, indent=4)

    print(f"Saved model to: {MODEL_OUTPUT_PATH}")
    print(f"Saved metrics to: {METRICS_OUTPUT_PATH}")
    print(f"Saved feature columns to: {FEATURES_OUTPUT_PATH}")


def train_poisson_model() -> Pipeline:
    """
    Main model training pipeline.
    """
    df = load_training_data()

    train_df, val_df = split_train_validation(df)

    print(f"Total rows: {len(df)}")
    print(f"Training rows: {len(train_df)}")
    print(f"Validation rows: {len(val_df)}")
    print(f"Validation start date: {VALIDATION_START_DATE}")

    best_alpha, metrics_df = tune_alpha(train_df, val_df)

    print("\nAlpha tuning results:")
    print(metrics_df.to_string(index=False))

    print(f"\nBest alpha: {best_alpha}")

    final_model = train_final_model(df, best_alpha)

    save_outputs(final_model, metrics_df)

    return final_model


if __name__ == "__main__":
    train_poisson_model()