from pathlib import Path
import pandas as pd


RAW_DATA_PATH = Path("data/raw/all_matches.csv")
LIVE_RESULTS_PATH = Path("data/raw/live_results.csv")
PROCESSED_OUTPUT_PATH = Path("data/processed/matches_clean.csv")

START_YEAR = 2010


TEAM_NAME_MAP = {
    "USA": "United States",
    "United States of America": "United States",
    "Korea Republic": "South Korea",
    "IR Iran": "Iran",
    "Côte d'Ivoire": "Ivory Coast",
    "Ivory Coast": "Ivory Coast",
}


REQUIRED_COLUMNS = [
    "date",
    "home_team",
    "away_team",
    "home_score",
    "away_score",
    "tournament",
    "country",
    "neutral",
]


def load_raw_matches(path: Path) -> pd.DataFrame:
    """Load raw historical match results."""
    if not path.exists():
        raise FileNotFoundError(f"Could not find raw data file: {path}")

    df = pd.read_csv(path)

    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    return df


def standardise_team_names(df: pd.DataFrame) -> pd.DataFrame:
    """Standardise team names across home_team and away_team columns."""
    df = df.copy()

    df["home_team"] = df["home_team"].replace(TEAM_NAME_MAP)
    df["away_team"] = df["away_team"].replace(TEAM_NAME_MAP)

    return df


def clean_neutral_column(df: pd.DataFrame) -> pd.DataFrame:
    """Convert neutral column from True/False strings or booleans into 1/0."""
    df = df.copy()

    if df["neutral"].dtype == bool:
        df["neutral"] = df["neutral"].astype(int)
    else:
        df["neutral"] = (
            df["neutral"]
            .astype(str)
            .str.strip()
            .str.lower()
            .map({
                "true": 1,
                "false": 0,
                "1": 1,
                "0": 0,
                "yes": 1,
                "no": 0,
            })
        )

    if df["neutral"].isna().any():
        bad_values = df.loc[df["neutral"].isna(), "neutral"].unique()
        raise ValueError(f"Unrecognised values in neutral column: {bad_values}")

    df["neutral"] = df["neutral"].astype(int)

    return df


def clean_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure score columns are numeric and remove rows without completed scores."""
    df = df.copy()

    df["home_score"] = pd.to_numeric(df["home_score"], errors="coerce")
    df["away_score"] = pd.to_numeric(df["away_score"], errors="coerce")

    df = df.dropna(subset=["home_score", "away_score"])

    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)

    return df


def add_basic_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add basic useful columns for later modelling."""
    df = df.copy()

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])

    df["year"] = df["date"].dt.year
    df = df[df["year"] >= START_YEAR]

    df["home_goal_diff"] = df["home_score"] - df["away_score"]
    df["away_goal_diff"] = df["away_score"] - df["home_score"]
    df["total_goals"] = df["home_score"] + df["away_score"]

    df["result"] = df.apply(
        lambda row: "home_win"
        if row["home_score"] > row["away_score"]
        else "away_win"
        if row["away_score"] > row["home_score"]
        else "draw",
        axis=1,
    )

    df["is_current_world_cup"] = 0

    return df


def append_live_results(df: pd.DataFrame, live_results_path: Path) -> pd.DataFrame:
    """
    Append live World Cup results if live_results.csv exists.

    This is for future use during the actual World Cup.
    """
    if not live_results_path.exists():
        return df

    live_df = pd.read_csv(live_results_path)

    if live_df.empty:
        return df

    missing_columns = [col for col in REQUIRED_COLUMNS if col not in live_df.columns]
    if missing_columns:
        raise ValueError(f"live_results.csv is missing columns: {missing_columns}")

    live_df = standardise_team_names(live_df)
    live_df = clean_neutral_column(live_df)
    live_df = clean_scores(live_df)

    live_df["date"] = pd.to_datetime(live_df["date"], errors="coerce")
    live_df = live_df.dropna(subset=["date"])

    live_df["year"] = live_df["date"].dt.year
    live_df["home_goal_diff"] = live_df["home_score"] - live_df["away_score"]
    live_df["away_goal_diff"] = live_df["away_score"] - live_df["home_score"]
    live_df["total_goals"] = live_df["home_score"] + live_df["away_score"]

    live_df["result"] = live_df.apply(
        lambda row: "home_win"
        if row["home_score"] > row["away_score"]
        else "away_win"
        if row["away_score"] > row["home_score"]
        else "draw",
        axis=1,
    )

    live_df["is_current_world_cup"] = 1

    combined = pd.concat([df, live_df], ignore_index=True)
    combined = combined.drop_duplicates(
        subset=["date", "home_team", "away_team", "home_score", "away_score"],
        keep="last",
    )

    return combined


def clean_match_data() -> pd.DataFrame:
    """Main cleaning pipeline."""
    df = load_raw_matches(RAW_DATA_PATH)

    df = standardise_team_names(df)
    df = clean_neutral_column(df)
    df = clean_scores(df)
    df = add_basic_columns(df)
    df = append_live_results(df, LIVE_RESULTS_PATH)

    df = df.sort_values("date").reset_index(drop=True)

    PROCESSED_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_OUTPUT_PATH, index=False)

    print(f"Cleaned match data saved to {PROCESSED_OUTPUT_PATH}")
    print(f"Number of matches: {len(df)}")
    print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")

    return df


if __name__ == "__main__":
    clean_match_data()