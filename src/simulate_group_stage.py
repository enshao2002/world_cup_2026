from pathlib import Path
import re

import numpy as np
import pandas as pd

try:
    from src.probabilities import score_probability_matrix
except ModuleNotFoundError:
    from probabilities import score_probability_matrix


MATCH_PREDICTIONS_PATH = Path("data/outputs/match_predictions.csv")

SAMPLE_MATCH_RESULTS_OUTPUT_PATH = Path("data/outputs/sample_group_match_results.csv")
SAMPLE_GROUP_TABLES_OUTPUT_PATH = Path("data/outputs/sample_group_tables.csv")
SAMPLE_QUALIFIERS_OUTPUT_PATH = Path("data/outputs/sample_qualifiers.csv")

MAX_GOALS = 10
RANDOM_SEED = 42


def normalise_group_code(group_value) -> str:
    """
    Convert group labels into simple group codes.

    Examples:
    'Group A' -> 'A'
    'A' -> 'A'
    'group b' -> 'B'
    """
    group_str = str(group_value).strip()

    match = re.search(r"([A-L])$", group_str.upper())

    if match:
        return match.group(1)

    return group_str.upper()


def load_match_predictions() -> pd.DataFrame:
    """
    Load match predictions created by predict_matches.py.

    Required columns:
    - match_id
    - group
    - team_a
    - team_b
    - lambda_a
    - lambda_b
    """
    if not MATCH_PREDICTIONS_PATH.exists():
        raise FileNotFoundError(
            f"Could not find match predictions file: {MATCH_PREDICTIONS_PATH}"
        )

    df = pd.read_csv(MATCH_PREDICTIONS_PATH)

    required_columns = [
        "match_id",
        "group",
        "team_a",
        "team_b",
        "lambda_a",
        "lambda_b",
    ]

    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        raise ValueError(f"match_predictions.csv is missing columns: {missing_columns}")

    df["group_code"] = df["group"].apply(normalise_group_code)

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.sort_values(["date", "match_id"]).reset_index(drop=True)
    else:
        df = df.sort_values(["group_code", "match_id"]).reset_index(drop=True)

    return df


def sample_scoreline_from_lambdas(
    lambda_a: float,
    lambda_b: float,
    rng: np.random.Generator,
    max_goals: int = MAX_GOALS,
) -> tuple[int, int]:
    """
    Sample one scoreline using the full score probability matrix.

    This does not only use the most likely scoreline.
    Every scoreline from 0-0 to max_goals-max_goals has a chance.
    """
    matrix = score_probability_matrix(
        lambda_a=lambda_a,
        lambda_b=lambda_b,
        max_goals=max_goals,
    )

    values = matrix.values
    flat_probabilities = values.flatten()

    chosen_index = rng.choice(
        len(flat_probabilities),
        p=flat_probabilities,
    )

    num_columns = values.shape[1]

    goals_a = chosen_index // num_columns
    goals_b = chosen_index % num_columns

    return int(goals_a), int(goals_b)


def create_empty_team_record(team: str, group_code: str) -> dict:
    """
    Create an empty group table record for one team.
    """
    return {
        "group": group_code,
        "team": team,
        "played": 0,
        "wins": 0,
        "draws": 0,
        "losses": 0,
        "points": 0,
        "goals_for": 0,
        "goals_against": 0,
        "goal_difference": 0,
    }


def initialise_group_tables(match_predictions: pd.DataFrame) -> dict:
    """
    Create empty group tables for all groups using the fixture teams.
    """
    group_tables = {}

    for group_code, group_matches in match_predictions.groupby("group_code"):
        teams = sorted(
            set(group_matches["team_a"].dropna())
            | set(group_matches["team_b"].dropna())
        )

        group_tables[group_code] = {
            team: create_empty_team_record(team, group_code)
            for team in teams
        }

    return group_tables


def update_group_table(
    group_table: dict,
    team_a: str,
    team_b: str,
    goals_a: int,
    goals_b: int,
) -> None:
    """
    Update group table after one simulated match.

    Win = 3 points
    Draw = 1 point each
    Loss = 0 points
    """
    group_table[team_a]["played"] += 1
    group_table[team_b]["played"] += 1

    group_table[team_a]["goals_for"] += goals_a
    group_table[team_a]["goals_against"] += goals_b

    group_table[team_b]["goals_for"] += goals_b
    group_table[team_b]["goals_against"] += goals_a

    if goals_a > goals_b:
        group_table[team_a]["wins"] += 1
        group_table[team_b]["losses"] += 1
        group_table[team_a]["points"] += 3

    elif goals_b > goals_a:
        group_table[team_b]["wins"] += 1
        group_table[team_a]["losses"] += 1
        group_table[team_b]["points"] += 3

    else:
        group_table[team_a]["draws"] += 1
        group_table[team_b]["draws"] += 1
        group_table[team_a]["points"] += 1
        group_table[team_b]["points"] += 1

    group_table[team_a]["goal_difference"] = (
        group_table[team_a]["goals_for"]
        - group_table[team_a]["goals_against"]
    )

    group_table[team_b]["goal_difference"] = (
        group_table[team_b]["goals_for"]
        - group_table[team_b]["goals_against"]
    )


def rank_single_group(group_table: dict, rng: np.random.Generator) -> pd.DataFrame:
    """
    Rank one group table.

    Version 1 tiebreakers:
    1. Points
    2. Goal difference
    3. Goals scored
    4. Random tiebreaker

    Later, you can add official FIFA tiebreakers.
    """
    table_df = pd.DataFrame(group_table.values())

    table_df["random_tiebreaker"] = rng.random(len(table_df))

    table_df = table_df.sort_values(
        [
            "points",
            "goal_difference",
            "goals_for",
            "random_tiebreaker",
        ],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)

    table_df["position"] = table_df.index + 1

    return table_df


def rank_all_groups(
    group_tables: dict,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Rank all groups and combine them into one dataframe.
    """
    ranked_tables = []

    for group_code in sorted(group_tables.keys()):
        ranked_group = rank_single_group(group_tables[group_code], rng)
        ranked_tables.append(ranked_group)

    all_tables = pd.concat(ranked_tables, ignore_index=True)

    columns_order = [
        "group",
        "position",
        "team",
        "played",
        "wins",
        "draws",
        "losses",
        "points",
        "goals_for",
        "goals_against",
        "goal_difference",
        "random_tiebreaker",
    ]

    return all_tables[columns_order]


def build_slot_map(group_tables_df: pd.DataFrame) -> dict:
    """
    Create slot map from ranked group tables.

    Example:
    1A -> Group A winner
    2A -> Group A runner up
    3A -> Group A third placed team
    """
    slot_map = {}

    for _, row in group_tables_df.iterrows():
        group_code = row["group"]
        position = int(row["position"])

        slot = f"{position}{group_code}"
        slot_map[slot] = row["team"]

    return slot_map


def select_best_third_placed_teams(
    group_tables_df: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Select the best eight third placed teams.

    Version 1 tiebreakers:
    1. Points
    2. Goal difference
    3. Goals scored
    4. Random tiebreaker
    """
    third_placed = group_tables_df[group_tables_df["position"] == 3].copy()

    third_placed["third_place_random_tiebreaker"] = rng.random(len(third_placed))

    third_placed = third_placed.sort_values(
        [
            "points",
            "goal_difference",
            "goals_for",
            "third_place_random_tiebreaker",
        ],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)

    third_placed["third_place_rank"] = third_placed.index + 1
    third_placed["qualified_as_third"] = third_placed["third_place_rank"] <= 8
    third_placed["slot"] = "3" + third_placed["group"]

    return third_placed


def build_qualifiers_table(
    group_tables_df: pd.DataFrame,
    best_third_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build a table of teams qualified for the knockout stage.

    Includes:
    - all group winners
    - all group runners up
    - best eight third placed teams
    """
    top_two = group_tables_df[group_tables_df["position"].isin([1, 2])].copy()

    top_two["qualification_type"] = top_two["position"].map(
        {
            1: "group_winner",
            2: "group_runner_up",
        }
    )

    qualified_thirds = best_third_df[best_third_df["qualified_as_third"]].copy()
    qualified_thirds["qualification_type"] = "best_third"

    qualifiers = pd.concat(
        [top_two, qualified_thirds],
        ignore_index=True,
    )

    qualifiers["slot"] = qualifiers["position"].astype(str) + qualifiers["group"]

    qualifiers = qualifiers[
        [
            "slot",
            "group",
            "position",
            "team",
            "qualification_type",
            "points",
            "goals_for",
            "goals_against",
            "goal_difference",
        ]
    ]

    qualifiers = qualifiers.sort_values(["group", "position"]).reset_index(drop=True)

    return qualifiers


def simulate_group_stage_once(
    match_predictions: pd.DataFrame,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """
    Simulate the full group stage once.

    Returns:
    - simulated match results
    - ranked group tables
    - qualifiers
    - slot_map
    """
    group_tables = initialise_group_tables(match_predictions)

    match_results = []

    for _, match in match_predictions.iterrows():
        group_code = match["group_code"]
        team_a = match["team_a"]
        team_b = match["team_b"]

        goals_a, goals_b = sample_scoreline_from_lambdas(
            lambda_a=match["lambda_a"],
            lambda_b=match["lambda_b"],
            rng=rng,
            max_goals=MAX_GOALS,
        )

        update_group_table(
            group_table=group_tables[group_code],
            team_a=team_a,
            team_b=team_b,
            goals_a=goals_a,
            goals_b=goals_b,
        )

        match_results.append(
            {
                "match_id": match["match_id"],
                "date": match.get("date", pd.NaT),
                "group": group_code,
                "team_a": team_a,
                "team_b": team_b,
                "goals_a": goals_a,
                "goals_b": goals_b,
                "scoreline": f"{goals_a}-{goals_b}",
            }
        )

    match_results_df = pd.DataFrame(match_results)

    group_tables_df = rank_all_groups(group_tables, rng)
    slot_map = build_slot_map(group_tables_df)

    best_third_df = select_best_third_placed_teams(group_tables_df, rng)
    qualifiers_df = build_qualifiers_table(group_tables_df, best_third_df)

    return match_results_df, group_tables_df, qualifiers_df, slot_map


def run_group_stage_test(seed: int = RANDOM_SEED) -> None:
    """
    Run one group stage simulation and save outputs for checking.
    """
    rng = np.random.default_rng(seed)

    match_predictions = load_match_predictions()

    match_results_df, group_tables_df, qualifiers_df, slot_map = simulate_group_stage_once(
        match_predictions=match_predictions,
        rng=rng,
    )

    SAMPLE_MATCH_RESULTS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    match_results_df.to_csv(SAMPLE_MATCH_RESULTS_OUTPUT_PATH, index=False)
    group_tables_df.to_csv(SAMPLE_GROUP_TABLES_OUTPUT_PATH, index=False)
    qualifiers_df.to_csv(SAMPLE_QUALIFIERS_OUTPUT_PATH, index=False)

    print(f"Saved sample match results to: {SAMPLE_MATCH_RESULTS_OUTPUT_PATH}")
    print(f"Saved sample group tables to: {SAMPLE_GROUP_TABLES_OUTPUT_PATH}")
    print(f"Saved sample qualifiers to: {SAMPLE_QUALIFIERS_OUTPUT_PATH}")

    print("\nSample group tables:")
    print(group_tables_df.head(20).to_string(index=False))

    print("\nSample qualifiers:")
    print(qualifiers_df.head(40).to_string(index=False))

    print("\nExample slot map:")
    for key in sorted(list(slot_map.keys()))[:12]:
        print(f"{key}: {slot_map[key]}")


if __name__ == "__main__":
    run_group_stage_test()