from pathlib import Path
import pandas as pd
import numpy as np


INPUT_PATH = Path("data/processed/matches_with_elo.csv")
OUTPUT_LONG_PATH = Path("data/processed/team_match_long.csv")
OUTPUT_MODEL_PATH = Path("data/processed/model_dataset.csv")
OUTPUT_TRAINING_PATH = Path("data/processed/training_dataset.csv")


TRAINING_START_DATE = "2018-01-01"
MIN_PRIOR_MATCHES = 5



def calculate_sample_weight(row) -> float:
    """
    Sample weight controls how much each match matters during model training.

    This is NOT a model feature. It will be passed separately into model.fit().
    """
    tournament = str(row["tournament"]).lower()
    weight = 1.0

    if "friendly" in tournament:
        weight *= 0.5

    elif "world cup" in tournament and (
        "qualification" in tournament or "qualifier" in tournament
    ):
        weight *= 1.5

    elif "world cup" in tournament:
        weight *= 2.5

    elif any(
        keyword in tournament
        for keyword in [
            "euro",
            "copa",
            "africa cup",
            "african cup",
            "asian cup",
            "gold cup",
            "nations league",
            "concacaf",
            "afc",
            "uefa",
            "conmebol",
            "caf",
            "cup"
        ]
    ):
        weight *= 2.0

    if row.get("is_current_world_cup", 0) == 1:
        weight *= 4.0

    return weight


def load_matches() -> pd.DataFrame:
    """Load matches with Elo ratings."""
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Could not find input file: {INPUT_PATH}")

    df = pd.read_csv(INPUT_PATH)
    df["date"] = pd.to_datetime(df["date"])

    required_columns = [
        "date",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
        "tournament",
        "country",
        "neutral",
        "home_elo_before",
        "away_elo_before",
    ]

    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    df = df.sort_values("date").reset_index(drop=True)

    return df


def create_team_match_long(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert each match into two rows:
    one from the home team's perspective and one from the away team's perspective.
    """
    rows = []

    for match_id, row in df.reset_index(drop=True).iterrows():
        neutral = int(row["neutral"])
        has_home_advantage = 1 if neutral == 0 else 0

        base_info = {
            "match_id": match_id,
            "date": row["date"],
            "tournament": row["tournament"],
            "country": row["country"],
            "neutral": neutral,
            "is_current_world_cup": row.get("is_current_world_cup", 0),
            "sample_weight": calculate_sample_weight(row),
        }

        # Home team perspective
        rows.append(
            {
                **base_info,
                "team": row["home_team"],
                "opponent": row["away_team"],
                "is_home_side": 1,
                "team_home_advantage": has_home_advantage,
                "opponent_home_advantage": 0,
                "goals_for": row["home_score"],
                "goals_against": row["away_score"],
                "team_elo": row["home_elo_before"],
                "opponent_elo": row["away_elo_before"],
                "elo_diff": row["home_elo_before"] - row["away_elo_before"],
            }
        )

        # Away team perspective
        rows.append(
            {
                **base_info,
                "team": row["away_team"],
                "opponent": row["home_team"],
                "is_home_side": 0,
                "team_home_advantage": 0,
                "opponent_home_advantage": has_home_advantage,
                "goals_for": row["away_score"],
                "goals_against": row["home_score"],
                "team_elo": row["away_elo_before"],
                "opponent_elo": row["home_elo_before"],
                "elo_diff": row["away_elo_before"] - row["home_elo_before"],
            }
        )

    long_df = pd.DataFrame(rows)

    long_df["goals_for"] = long_df["goals_for"].astype(int)
    long_df["goals_against"] = long_df["goals_against"].astype(int)

    long_df["goal_diff"] = long_df["goals_for"] - long_df["goals_against"]
    long_df["win"] = (long_df["goals_for"] > long_df["goals_against"]).astype(int)
    long_df["draw"] = (long_df["goals_for"] == long_df["goals_against"]).astype(int)
    long_df["loss"] = (long_df["goals_for"] < long_df["goals_against"]).astype(int)

    return long_df


def add_rolling_features(long_df: pd.DataFrame) -> pd.DataFrame:
    """
    Add rolling form features for each team.

    Important:
    We use shift(1), so the current match is NOT included in the rolling average.
    This avoids data leakage.
    """
    long_df = long_df.sort_values(["team", "date", "match_id"]).reset_index(drop=True)

    grouped = long_df.groupby("team", group_keys=False)

    # Number of previous matches before the current match
    long_df["team_prior_matches"] = grouped.cumcount()

    for window in [5, 10]:
        long_df[f"team_avg_goals_for_last_{window}"] = grouped["goals_for"].transform(
            lambda s: s.shift(1).rolling(window, min_periods=1).mean()
        )

        long_df[f"team_avg_goals_against_last_{window}"] = grouped[
            "goals_against"
        ].transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())

        long_df[f"team_avg_goal_diff_last_{window}"] = grouped["goal_diff"].transform(
            lambda s: s.shift(1).rolling(window, min_periods=1).mean()
        )

        long_df[f"team_win_rate_last_{window}"] = grouped["win"].transform(
            lambda s: s.shift(1).rolling(window, min_periods=1).mean()
        )

        long_df[f"team_draw_rate_last_{window}"] = grouped["draw"].transform(
            lambda s: s.shift(1).rolling(window, min_periods=1).mean()
        )

    long_df["previous_match_date"] = grouped["date"].shift(1)
    long_df["days_since_last_match"] = (
        long_df["date"] - long_df["previous_match_date"]
    ).dt.days

    return long_df

def merge_opponent_features(long_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each row, attach the opponent's rolling features before the same match.
    """
    team_feature_cols = [
        "team_prior_matches",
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
        "days_since_last_match",
    ]

    opponent_lookup = long_df[["match_id", "team"] + team_feature_cols].copy()

    rename_map = {"team": "opponent"}

    for col in team_feature_cols:
        if col == "team_prior_matches":
            rename_map[col] = "opponent_prior_matches"
        elif col == "days_since_last_match":
            rename_map[col] = "opponent_days_since_last_match"
        else:
            rename_map[col] = col.replace("team_", "opponent_")

    opponent_lookup = opponent_lookup.rename(columns=rename_map)

    model_df = long_df.merge(
        opponent_lookup,
        on=["match_id", "opponent"],
        how="left",
    )

    return model_df


def fill_missing_feature_values(model_df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing rolling values for teams with little or no prior match history.

    Since we use 2010 as Elo warm up and train from 2018 onwards,
    most training rows should already have enough history.
    """
    model_df = model_df.copy()

    goals_for_default = model_df["goals_for"].mean()
    goals_against_default = model_df["goals_against"].mean()

    fill_values = {
        "team_avg_goals_for_last_5": goals_for_default,
        "team_avg_goals_against_last_5": goals_against_default,
        "team_avg_goal_diff_last_5": 0.0,
        "team_win_rate_last_5": 0.33,
        "team_draw_rate_last_5": 0.25,
        "team_avg_goals_for_last_10": goals_for_default,
        "team_avg_goals_against_last_10": goals_against_default,
        "team_avg_goal_diff_last_10": 0.0,
        "team_win_rate_last_10": 0.33,
        "team_draw_rate_last_10": 0.25,
        "days_since_last_match": 30,
        "opponent_avg_goals_for_last_5": goals_for_default,
        "opponent_avg_goals_against_last_5": goals_against_default,
        "opponent_avg_goal_diff_last_5": 0.0,
        "opponent_win_rate_last_5": 0.33,
        "opponent_draw_rate_last_5": 0.25,
        "opponent_avg_goals_for_last_10": goals_for_default,
        "opponent_avg_goals_against_last_10": goals_against_default,
        "opponent_avg_goal_diff_last_10": 0.0,
        "opponent_win_rate_last_10": 0.33,
        "opponent_draw_rate_last_10": 0.25,
        "opponent_days_since_last_match": 30,
    }

    model_df = model_df.fillna(fill_values)

    return model_df


def finalise_model_dataset(model_df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep clean modelling columns and add training period flag.
    """
    model_df = model_df.copy()

    model_df["use_for_training"] = (
        (model_df["date"] >= pd.to_datetime(TRAINING_START_DATE))
        & (model_df["team_prior_matches"] >= MIN_PRIOR_MATCHES)
        & (model_df["opponent_prior_matches"] >= MIN_PRIOR_MATCHES)
    ).astype(int)

    columns_to_keep = [
        "match_id",
        "date",
        "team",
        "opponent",
        "tournament",
        "country",
        "neutral",
        "is_home_side",
        "team_home_advantage",
        "opponent_home_advantage",
        "is_current_world_cup",
        "team_elo",
        "opponent_elo",
        "elo_diff",
        "team_prior_matches",
        "opponent_prior_matches",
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
        "days_since_last_match",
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
        "opponent_days_since_last_match",
        "sample_weight",
        "goals_for",
        "goals_against",
        "goal_diff",
        "win",
        "draw",
        "loss",
        "use_for_training",
    ]

    model_df = model_df[columns_to_keep]

    model_df = model_df.sort_values(["date", "match_id", "team"]).reset_index(drop=True)

    return model_df


def build_model_dataset() -> pd.DataFrame:
    """
    Main feature engineering pipeline.
    """
    matches_df = load_matches()

    long_df = create_team_match_long(matches_df)
    long_df = add_rolling_features(long_df)

    model_df = merge_opponent_features(long_df)
    model_df = fill_missing_feature_values(model_df)
    model_df = finalise_model_dataset(model_df)
    training_df = model_df[model_df["use_for_training"] == 1].copy()

    OUTPUT_LONG_PATH.parent.mkdir(parents=True, exist_ok=True)

    long_df.to_csv(OUTPUT_LONG_PATH, index=False)
    model_df.to_csv(OUTPUT_MODEL_PATH, index=False)
    training_df.to_csv(OUTPUT_TRAINING_PATH, index=False)

    print(f"Saved team-level match data to: {OUTPUT_LONG_PATH}")
    print(f"Saved model dataset to: {OUTPUT_MODEL_PATH}")
    print(f"Number of team-match rows: {len(model_df)}")
    print(f"Rows usable for training from {TRAINING_START_DATE}: {model_df['use_for_training'].sum()}")

    print("\nModel dataset preview:")
    print(
        model_df[
            [
                "date",
                "team",
                "opponent",
                "goals_for",
                "team_elo",
                "opponent_elo",
                "elo_diff",
                "team_avg_goals_for_last_5",
                "opponent_avg_goals_against_last_5",
            ]
        ]
        .head(10)
        .to_string(index=False)
    )

    return model_df


if __name__ == "__main__":
    build_model_dataset()