from pathlib import Path
import pandas as pd


INPUT_PATH = Path("data/processed/matches_clean.csv")
OUTPUT_MATCHES_PATH = Path("data/processed/matches_with_elo.csv")
OUTPUT_LATEST_ELO_PATH = Path("data/processed/latest_team_elos.csv")

INITIAL_ELO = 1500


def get_k_factor(tournament: str, is_current_world_cup: int = 0) -> int:
    """
    K factor controls how much a match changes Elo.

    Higher K = result affects Elo more.
    Lower K = result affects Elo less.
    """

    if is_current_world_cup == 1:
        return 60

    tournament = str(tournament).lower()

    if "friendly" in tournament:
        return 10

    if "world cup" in tournament and (
        "qualification" in tournament or "qualifier" in tournament
    ):
        return 25

    if "world cup" in tournament:
        return 40

    major_tournament_keywords = [
        "euro",
        "copa",
        "africa",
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

    if any(keyword in tournament for keyword in major_tournament_keywords):
        return 35

    return 10


def expected_score(team_elo: float, opponent_elo: float) -> float:
    """
    Calculate expected result for a team against an opponent.

    Output is between 0 and 1.

    Example:
    0.75 means the team is expected to get 75% of the result.
    """
    return 1 / (1 + 10 ** ((opponent_elo - team_elo) / 400))


def get_actual_home_score(home_score: int, away_score: int) -> float:
    """
    Convert match result into Elo score from home team's perspective.

    Home win = 1
    Draw = 0.5
    Home loss = 0
    """
    if home_score > away_score:
        return 1.0

    if home_score == away_score:
        return 0.5

    return 0.0


def build_elo_ratings() -> pd.DataFrame:
    """
    Build Elo ratings from cleaned historical results.

    Input:
    data/processed/matches_clean.csv

    Output:
    data/processed/matches_with_elo.csv
    data/processed/latest_team_elos.csv
    """

    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Could not find input file: {INPUT_PATH}")

    df = pd.read_csv(INPUT_PATH)

    required_columns = [
        "date",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
        "tournament",
    ]

    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if "is_current_world_cup" not in df.columns:
        df["is_current_world_cup"] = 0

    ratings = {}
    last_match_dates = {}
    match_counts = {}

    rows = []

    for _, row in df.iterrows():
        home_team = row["home_team"]
        away_team = row["away_team"]

        match_counts[home_team] = match_counts.get(home_team, 0) + 1
        match_counts[away_team] = match_counts.get(away_team, 0) + 1

        home_elo_before = ratings.get(home_team, INITIAL_ELO)
        away_elo_before = ratings.get(away_team, INITIAL_ELO)

        expected_home = expected_score(home_elo_before, away_elo_before)
        actual_home = get_actual_home_score(row["home_score"], row["away_score"])

        k_factor = get_k_factor(
            tournament=row["tournament"],
            is_current_world_cup=row["is_current_world_cup"],
        )

        elo_change = k_factor * (actual_home - expected_home)

        home_elo_after = home_elo_before + elo_change
        away_elo_after = away_elo_before - elo_change

        ratings[home_team] = home_elo_after
        ratings[away_team] = away_elo_after

        last_match_dates[home_team] = row["date"]
        last_match_dates[away_team] = row["date"]

        new_row = row.to_dict()

        new_row["home_elo_before"] = round(home_elo_before, 2)
        new_row["away_elo_before"] = round(away_elo_before, 2)
        new_row["elo_diff"] = round(home_elo_before - away_elo_before, 2)

        new_row["expected_home_result"] = round(expected_home, 4)
        new_row["actual_home_result"] = actual_home
        new_row["k_factor"] = k_factor
        new_row["elo_change"] = round(elo_change, 2)

        new_row["home_elo_after"] = round(home_elo_after, 2)
        new_row["away_elo_after"] = round(away_elo_after, 2)

        rows.append(new_row)

    elo_df = pd.DataFrame(rows)

    latest_elo_df = pd.DataFrame(
        [
            {
                "team": team,
                "latest_elo": round(elo, 2),
                "last_match_date": last_match_dates[team],
                "matches_played": match_counts[team],
            }
            for team, elo in ratings.items()
        ]
    )

    latest_elo_df = latest_elo_df.sort_values(
        "latest_elo",
        ascending=False,
    ).reset_index(drop=True)

    OUTPUT_MATCHES_PATH.parent.mkdir(parents=True, exist_ok=True)

    elo_df.to_csv(OUTPUT_MATCHES_PATH, index=False)
    latest_elo_df.to_csv(OUTPUT_LATEST_ELO_PATH, index=False)

    print(f"Saved matches with Elo to: {OUTPUT_MATCHES_PATH}")
    print(f"Saved latest team Elo to: {OUTPUT_LATEST_ELO_PATH}")
    print(f"Number of matches processed: {len(elo_df)}")
    print(f"Number of teams rated: {len(latest_elo_df)}")

    print("\nTop 15 teams by latest Elo:")
    print(latest_elo_df.head(15).to_string(index=False))

    return elo_df


if __name__ == "__main__":
    build_elo_ratings()