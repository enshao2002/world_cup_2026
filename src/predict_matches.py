from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

try:
    from src.probabilities import full_match_probabilities
except ModuleNotFoundError:
    from probabilities import full_match_probabilities


FIXTURES_PATH = Path("data/raw/group_fixtures_2026.csv")
FIFA_RANKINGS_PATH = Path("data/raw/fifa_rankings_2026.csv")

TEAM_MATCH_LONG_PATH = Path("data/processed/team_match_long.csv")
LATEST_ELO_PATH = Path("data/processed/latest_team_elos.csv")

MODEL_PATH = Path("models/poisson_model.pkl")
FEATURE_COLUMNS_PATH = Path("models/feature_columns.json")

PREDICTION_FEATURES_OUTPUT_PATH = Path("data/processed/prediction_features_2026.csv")
TEAM_STRENGTH_OUTPUT_PATH = Path("data/processed/team_strength_2026.csv")
MATCH_PREDICTIONS_OUTPUT_PATH = Path("data/outputs/match_predictions.csv")


HOST_TEAMS = ["United States", "Mexico", "Canada"]

CUSTOM_ELO_WEIGHT = 0.85
FIFA_ELO_WEIGHT = 0.15


TEAM_NAME_MAP = {
    "USA": "United States",
    "United States of America": "United States",
    "Korea Republic": "South Korea",
    "IR Iran": "Iran",
    "Côte d'Ivoire": "Ivory Coast",
    "Turkiye": "Turkey",
    "Türkiye": "Turkey",
    "Curaçao": "Curacao",
}


def standardise_team_name(name: str) -> str:
    """
    Standardise one team name.
    """
    if pd.isna(name):
        return name

    name = str(name).strip()
    return TEAM_NAME_MAP.get(name, name)


def load_feature_columns() -> list[str]:
    """
    Load the feature columns used during model training.

    This ensures prediction uses the exact same columns as the trained model.
    """
    if not FEATURE_COLUMNS_PATH.exists():
        raise FileNotFoundError(f"Could not find feature columns file: {FEATURE_COLUMNS_PATH}")

    with open(FEATURE_COLUMNS_PATH, "r") as f:
        feature_columns = json.load(f)

    return feature_columns


def load_model():
    """
    Load the trained Poisson regression model.
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Could not find trained model: {MODEL_PATH}")

    return joblib.load(MODEL_PATH)


def load_fixtures() -> pd.DataFrame:
    """
    Load World Cup group fixtures.

    Required final columns:
    - match_id
    - group
    - team_a
    - team_b

    This function is flexible with common alternatives:
    - match_no -> match_id
    - group_name -> group
    - home_team -> team_a
    - away_team -> team_b
    """
    if not FIXTURES_PATH.exists():
        raise FileNotFoundError(f"Could not find fixtures file: {FIXTURES_PATH}")

    fixtures = pd.read_csv(FIXTURES_PATH)

    rename_map = {}

    if "match_no" in fixtures.columns and "match_id" not in fixtures.columns:
        rename_map["match_no"] = "match_id"

    if "match_number" in fixtures.columns and "match_id" not in fixtures.columns:
        rename_map["match_number"] = "match_id"

    if "group_name" in fixtures.columns and "group" not in fixtures.columns:
        rename_map["group_name"] = "group"

    if "home_team" in fixtures.columns and "team_a" not in fixtures.columns:
        rename_map["home_team"] = "team_a"

    if "away_team" in fixtures.columns and "team_b" not in fixtures.columns:
        rename_map["away_team"] = "team_b"

    fixtures = fixtures.rename(columns=rename_map)

    required_columns = ["match_id", "group", "team_a", "team_b"]
    missing_columns = [col for col in required_columns if col not in fixtures.columns]

    if missing_columns:
        raise ValueError(
            f"group_fixtures_2026.csv is missing columns: {missing_columns}. "
            f"Current columns are: {list(fixtures.columns)}"
        )

    fixtures["team_a"] = fixtures["team_a"].apply(standardise_team_name)
    fixtures["team_b"] = fixtures["team_b"].apply(standardise_team_name)

    if "date" in fixtures.columns:
        fixtures["date"] = pd.to_datetime(fixtures["date"], errors="coerce")
    elif "local_date" in fixtures.columns:
        fixtures["date"] = pd.to_datetime(fixtures["local_date"], errors="coerce")
    else:
        fixtures["date"] = pd.NaT

    return fixtures


def load_latest_elos() -> pd.DataFrame:
    """
    Load latest custom Elo ratings created by elo.py.
    """
    if not LATEST_ELO_PATH.exists():
        raise FileNotFoundError(f"Could not find latest Elo file: {LATEST_ELO_PATH}")

    elos = pd.read_csv(LATEST_ELO_PATH)

    required_columns = ["team", "latest_elo"]
    missing_columns = [col for col in required_columns if col not in elos.columns]

    if missing_columns:
        raise ValueError(f"latest_team_elos.csv is missing columns: {missing_columns}")

    elos["team"] = elos["team"].apply(standardise_team_name)
    elos["latest_elo"] = pd.to_numeric(elos["latest_elo"], errors="coerce")

    return elos


def load_fifa_rankings() -> pd.DataFrame:
    """
    Load FIFA ranking points.

    Expected useful columns:
    - team
    - fifa_points

    This function is flexible in case your file uses:
    - country instead of team
    - points instead of fifa_points
    - rank instead of fifa_rank
    """
    if not FIFA_RANKINGS_PATH.exists():
        raise FileNotFoundError(f"Could not find FIFA rankings file: {FIFA_RANKINGS_PATH}")

    rankings = pd.read_csv(FIFA_RANKINGS_PATH)

    rename_map = {}

    if "country" in rankings.columns and "team" not in rankings.columns:
        rename_map["country"] = "team"

    if "points" in rankings.columns and "fifa_points" not in rankings.columns:
        rename_map["points"] = "fifa_points"

    if "rank" in rankings.columns and "fifa_rank" not in rankings.columns:
        rename_map["rank"] = "fifa_rank"

    rankings = rankings.rename(columns=rename_map)

    required_columns = ["team", "fifa_points"]
    missing_columns = [col for col in required_columns if col not in rankings.columns]

    if missing_columns:
        raise ValueError(f"fifa_rankings_2026.csv is missing columns: {missing_columns}")

    rankings["team"] = rankings["team"].apply(standardise_team_name)

    rankings["fifa_points"] = (
        rankings["fifa_points"]
        .astype(str)
        .str.replace(",", "", regex=False)
    )

    rankings["fifa_points"] = pd.to_numeric(rankings["fifa_points"], errors="coerce")

    return rankings


def create_fifa_elo_like(rankings: pd.DataFrame) -> pd.DataFrame:
    """
    Convert FIFA points into an Elo-like scale.

    We do this because FIFA points and custom Elo are not necessarily on the same scale.

    After conversion:
    - average World Cup team is around 1500
    - stronger teams are above 1500
    - weaker teams are below 1500
    """
    rankings = rankings.copy()

    mean_points = rankings["fifa_points"].mean()
    std_points = rankings["fifa_points"].std()

    if std_points == 0 or np.isnan(std_points):
        rankings["fifa_elo_like"] = 1500
    else:
        rankings["fifa_elo_like"] = (
            1500 + ((rankings["fifa_points"] - mean_points) / std_points) * 100
        )

    return rankings


def load_team_match_long() -> pd.DataFrame:
    """
    Load team-level historical match data.
    """
    if not TEAM_MATCH_LONG_PATH.exists():
        raise FileNotFoundError(f"Could not find team match long file: {TEAM_MATCH_LONG_PATH}")

    long_df = pd.read_csv(TEAM_MATCH_LONG_PATH)
    long_df["date"] = pd.to_datetime(long_df["date"])
    long_df["team"] = long_df["team"].apply(standardise_team_name)

    required_columns = [
        "team",
        "date",
        "goals_for",
        "goals_against",
        "goal_diff",
        "win",
        "draw",
    ]

    missing_columns = [col for col in required_columns if col not in long_df.columns]

    if missing_columns:
        raise ValueError(f"team_match_long.csv is missing columns: {missing_columns}")

    return long_df


def build_current_form_features() -> pd.DataFrame:
    """
    Build each team's current form using all available historical matches.

    For prediction, we want the team's latest form before the World Cup.
    So we take the latest 5 and latest 10 matches for each team.
    """
    long_df = load_team_match_long()

    rows = []

    for team, group in long_df.sort_values("date").groupby("team"):
        group = group.sort_values("date")

        last_5 = group.tail(5)
        last_10 = group.tail(10)

        rows.append(
            {
                "team": team,
                "team_prior_matches": len(group),
                "last_match_date": group["date"].max(),

                "avg_goals_for_last_5": last_5["goals_for"].mean(),
                "avg_goals_against_last_5": last_5["goals_against"].mean(),
                "avg_goal_diff_last_5": last_5["goal_diff"].mean(),
                "win_rate_last_5": last_5["win"].mean(),
                "draw_rate_last_5": last_5["draw"].mean(),

                "avg_goals_for_last_10": last_10["goals_for"].mean(),
                "avg_goals_against_last_10": last_10["goals_against"].mean(),
                "avg_goal_diff_last_10": last_10["goal_diff"].mean(),
                "win_rate_last_10": last_10["win"].mean(),
                "draw_rate_last_10": last_10["draw"].mean(),
            }
        )

    form_df = pd.DataFrame(rows)

    return form_df


def fill_missing_team_strength_values(team_table: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing form values in case a team has limited history.

    Ideally this should rarely happen for World Cup teams, but it makes the code safer.
    """
    team_table = team_table.copy()

    form_columns = [
        "avg_goals_for_last_5",
        "avg_goals_against_last_5",
        "avg_goal_diff_last_5",
        "win_rate_last_5",
        "draw_rate_last_5",
        "avg_goals_for_last_10",
        "avg_goals_against_last_10",
        "avg_goal_diff_last_10",
        "win_rate_last_10",
        "draw_rate_last_10",
    ]

    fill_values = {
        "avg_goals_for_last_5": team_table["avg_goals_for_last_5"].mean(),
        "avg_goals_against_last_5": team_table["avg_goals_against_last_5"].mean(),
        "avg_goal_diff_last_5": 0.0,
        "win_rate_last_5": 0.33,
        "draw_rate_last_5": 0.25,
        "avg_goals_for_last_10": team_table["avg_goals_for_last_10"].mean(),
        "avg_goals_against_last_10": team_table["avg_goals_against_last_10"].mean(),
        "avg_goal_diff_last_10": 0.0,
        "win_rate_last_10": 0.33,
        "draw_rate_last_10": 0.25,
    }

    for col in form_columns:
        if col in team_table.columns:
            team_table[col] = team_table[col].fillna(fill_values[col])

    team_table["team_prior_matches"] = team_table["team_prior_matches"].fillna(0)

    return team_table


def build_team_strength_table() -> pd.DataFrame:
    """
    Combine:
    - latest custom Elo
    - FIFA ranking points
    - current rolling form

    Also creates adjusted Elo for World Cup prediction.
    """
    latest_elos = load_latest_elos()
    fifa_rankings = load_fifa_rankings()
    fifa_rankings = create_fifa_elo_like(fifa_rankings)
    current_form = build_current_form_features()

    team_table = latest_elos.merge(
        fifa_rankings[["team", "fifa_points", "fifa_elo_like"]],
        on="team",
        how="left",
    )

    team_table = team_table.merge(
        current_form,
        on="team",
        how="left",
    )

    team_table = fill_missing_team_strength_values(team_table)

    team_table["adjusted_elo"] = np.where(
        team_table["fifa_elo_like"].notna(),
        CUSTOM_ELO_WEIGHT * team_table["latest_elo"]
        + FIFA_ELO_WEIGHT * team_table["fifa_elo_like"],
        team_table["latest_elo"],
    )

    team_table = team_table.sort_values("adjusted_elo", ascending=False).reset_index(drop=True)

    TEAM_STRENGTH_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    team_table.to_csv(TEAM_STRENGTH_OUTPUT_PATH, index=False)

    return team_table


def get_team_row(team_table: pd.DataFrame, team: str) -> pd.Series:
    """
    Retrieve one team's latest strength and form row.
    """
    team = standardise_team_name(team)

    matches = team_table[team_table["team"] == team]

    if matches.empty:
        available_teams = sorted(team_table["team"].dropna().unique())[:20]
        raise ValueError(
            f"Could not find team '{team}' in team strength table. "
            f"Check team names across fixtures, rankings, and historical data. "
            f"Example available teams: {available_teams}"
        )

    return matches.iloc[0]


def infer_host_context(fixture_row: pd.Series, team: str, opponent: str) -> tuple[int, int, int]:
    """
    Infer neutral, team_home_advantage, and opponent_home_advantage.

    Host team only gets advantage if match is played in team's country
    
    """
    host_country = None

    for col in ["host_country", "country", "venue_country"]:
        if col in fixture_row.index and pd.notna(fixture_row[col]):
            host_country = standardise_team_name(fixture_row[col])
            break

    if host_country is not None:
        team_home_advantage = int(team == host_country)
        opponent_home_advantage = int(opponent == host_country)
    else:
        team_home_advantage = 0
        opponent_home_advantage = 0

    neutral = 0 if (team_home_advantage == 1 or opponent_home_advantage == 1) else 1

    return neutral, team_home_advantage, opponent_home_advantage


def create_prediction_row(
    fixture_row: pd.Series,
    team_table: pd.DataFrame,
    team: str,
    opponent: str,
    is_home_side: int,
) -> dict:
    """
    Create one model-ready prediction row for one team in one fixture.

    Example fixture:
    Brazil vs Japan

    We create:
    Brazil attacking against Japan
    Japan attacking against Brazil
    """
    team = standardise_team_name(team)
    opponent = standardise_team_name(opponent)

    team_info = get_team_row(team_table, team)
    opponent_info = get_team_row(team_table, opponent)

    neutral, team_home_advantage, opponent_home_advantage = infer_host_context(
        fixture_row=fixture_row,
        team=team,
        opponent=opponent,
    )

    team_elo = team_info["adjusted_elo"]
    opponent_elo = opponent_info["adjusted_elo"]

    row = {
        "match_id": fixture_row["match_id"],
        "date": fixture_row["date"],
        "group": fixture_row["group"],
        "team": team,
        "opponent": opponent,

        "team_elo": team_elo,
        "opponent_elo": opponent_elo,
        "elo_diff": team_elo - opponent_elo,

        "team_avg_goals_for_last_5": team_info["avg_goals_for_last_5"],
        "team_avg_goals_against_last_5": team_info["avg_goals_against_last_5"],
        "team_avg_goal_diff_last_5": team_info["avg_goal_diff_last_5"],
        "team_win_rate_last_5": team_info["win_rate_last_5"],
        "team_draw_rate_last_5": team_info["draw_rate_last_5"],

        "team_avg_goals_for_last_10": team_info["avg_goals_for_last_10"],
        "team_avg_goals_against_last_10": team_info["avg_goals_against_last_10"],
        "team_avg_goal_diff_last_10": team_info["avg_goal_diff_last_10"],
        "team_win_rate_last_10": team_info["win_rate_last_10"],
        "team_draw_rate_last_10": team_info["draw_rate_last_10"],

        "opponent_avg_goals_for_last_5": opponent_info["avg_goals_for_last_5"],
        "opponent_avg_goals_against_last_5": opponent_info["avg_goals_against_last_5"],
        "opponent_avg_goal_diff_last_5": opponent_info["avg_goal_diff_last_5"],
        "opponent_win_rate_last_5": opponent_info["win_rate_last_5"],
        "opponent_draw_rate_last_5": opponent_info["draw_rate_last_5"],

        "opponent_avg_goals_for_last_10": opponent_info["avg_goals_for_last_10"],
        "opponent_avg_goals_against_last_10": opponent_info["avg_goals_against_last_10"],
        "opponent_avg_goal_diff_last_10": opponent_info["avg_goal_diff_last_10"],
        "opponent_win_rate_last_10": opponent_info["win_rate_last_10"],
        "opponent_draw_rate_last_10": opponent_info["draw_rate_last_10"],

        "neutral": neutral,
        "is_home_side": is_home_side,
        "team_home_advantage": team_home_advantage,
        "opponent_home_advantage": opponent_home_advantage,
    }

    return row


def build_prediction_features() -> pd.DataFrame:
    """
    Build two prediction rows per World Cup fixture.
    """
    fixtures = load_fixtures()
    team_table = build_team_strength_table()

    rows = []

    for _, fixture in fixtures.iterrows():
        team_a = fixture["team_a"]
        team_b = fixture["team_b"]

        rows.append(
            create_prediction_row(
                fixture_row=fixture,
                team_table=team_table,
                team=team_a,
                opponent=team_b,
                is_home_side=1,
            )
        )

        rows.append(
            create_prediction_row(
                fixture_row=fixture,
                team_table=team_table,
                team=team_b,
                opponent=team_a,
                is_home_side=0,
            )
        )

    prediction_features = pd.DataFrame(rows)

    return prediction_features


def format_top_scorelines(top_scorelines_df: pd.DataFrame) -> str:
    """
    Convert top scorelines dataframe into a compact string for CSV output.

    Example:
    1-1:0.1123; 1-0:0.1044; 2-1:0.0881
    """
    parts = []

    for _, row in top_scorelines_df.iterrows():
        parts.append(f"{row['scoreline']}:{row['probability']:.4f}")

    return "; ".join(parts)


def predict_world_cup_matches() -> pd.DataFrame:
    """
    Main prediction pipeline.

    It:
    1. Loads trained model
    2. Builds World Cup fixture features
    3. Predicts expected goals
    4. Converts expected goals into probabilities
    5. Saves match_predictions.csv
    """
    model = load_model()
    feature_columns = load_feature_columns()

    prediction_features = build_prediction_features()

    missing_features = [
        col for col in feature_columns if col not in prediction_features.columns
    ]

    if missing_features:
        raise ValueError(f"Prediction features are missing columns: {missing_features}")

    X_pred = prediction_features[feature_columns]

    prediction_features["predicted_goals"] = model.predict(X_pred)

    PREDICTION_FEATURES_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    MATCH_PREDICTIONS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    prediction_features.to_csv(PREDICTION_FEATURES_OUTPUT_PATH, index=False)

    match_rows = []

    for match_id, match_group in prediction_features.groupby("match_id"):
        if len(match_group) != 2:
            raise ValueError(f"Match ID {match_id} does not have exactly 2 prediction rows.")

        match_group = match_group.sort_values("is_home_side", ascending=False)

        team_a_row = match_group.iloc[0]
        team_b_row = match_group.iloc[1]

        lambda_a = float(team_a_row["predicted_goals"])
        lambda_b = float(team_b_row["predicted_goals"])

        probabilities = full_match_probabilities(
            lambda_a=lambda_a,
            lambda_b=lambda_b,
            max_goals=10,
            top_n=5,
        )

        match_rows.append(
            {
                "match_id": match_id,
                "date": team_a_row["date"],
                "group": team_a_row["group"],
                "team_a": team_a_row["team"],
                "team_b": team_b_row["team"],

                "lambda_a": lambda_a,
                "lambda_b": lambda_b,
                "expected_total_goals": probabilities["expected_total_goals"],

                "p_team_a_win": probabilities["p_team_a_win"],
                "p_draw": probabilities["p_draw"],
                "p_team_b_win": probabilities["p_team_b_win"],

                "p_over_2_5": probabilities["p_over_2_5"],
                "p_under_2_5": probabilities["p_under_2_5"],
                "p_both_teams_score": probabilities["p_both_teams_score"],

                "most_likely_score": probabilities["most_likely_score"],
                "top_5_scorelines": format_top_scorelines(probabilities["top_scorelines"]),
            }
        )

    match_predictions = pd.DataFrame(match_rows)
    match_predictions = match_predictions.sort_values(["date", "match_id"]).reset_index(drop=True)

    match_predictions.to_csv(MATCH_PREDICTIONS_OUTPUT_PATH, index=False)

    print(f"Saved team strength table to: {TEAM_STRENGTH_OUTPUT_PATH}")
    print(f"Saved prediction features to: {PREDICTION_FEATURES_OUTPUT_PATH}")
    print(f"Saved match predictions to: {MATCH_PREDICTIONS_OUTPUT_PATH}")

    print("\nPrediction preview:")
    print(
        match_predictions[
            [
                "match_id",
                "group",
                "team_a",
                "team_b",
                "lambda_a",
                "lambda_b",
                "p_team_a_win",
                "p_draw",
                "p_team_b_win",
                "most_likely_score",
            ]
        ]
        .head(10)
        .to_string(index=False)
    )

    return match_predictions


if __name__ == "__main__":
    predict_world_cup_matches()