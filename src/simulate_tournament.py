from pathlib import Path
from collections import defaultdict
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from src.simulate_group_stage import (
        load_match_predictions,
        simulate_group_stage_once,
    )
    from src.simulate_knockout import (
        simulate_knockout_stage_once,
    )
    from src.predict_matches import (
        load_model,
        load_feature_columns,
        build_team_strength_table,
    )
except ModuleNotFoundError:
    from simulate_group_stage import (
        load_match_predictions,
        simulate_group_stage_once,
    )
    from simulate_knockout import (
        simulate_knockout_stage_once,
    )
    from predict_matches import (
        load_model,
        load_feature_columns,
        build_team_strength_table,
    )


N_SIMULATIONS = 5000
RANDOM_SEED = 42

SIMULATION_RESULTS_OUTPUT_PATH = Path("data/outputs/simulation_results.csv")
ADVANCEMENT_PROBABILITIES_OUTPUT_PATH = Path("data/outputs/advancement_probabilities.csv")
CHAMPION_PROBABILITIES_OUTPUT_PATH = Path("data/outputs/champion_probabilities.csv")
GROUP_FINISH_PROBABILITIES_OUTPUT_PATH = Path("data/outputs/group_finish_probabilities.csv")
CHAMPION_CHART_OUTPUT_PATH = Path("data/outputs/champion_probabilities.png")
TOP_KNOCKOUT_PATHS_OUTPUT_PATH = Path("data/outputs/top_knockout_paths.csv")
MOST_COMMON_KNOCKOUT_PATH_OUTPUT_PATH = Path("data/outputs/most_common_knockout_path.csv")
prediction_cache = {}

KNOCKOUT_PATH_SIGNATURE_COLUMNS = [
    "round",
    "match_id",
    "team_a",
    "team_b",
    "winner",
]

KNOCKOUT_PATH_ENRICHMENT_COLUMNS = [
    "scoreline",
    "decided_by",
    "lambda_a",
    "lambda_b",
    "p_team_a_win",
    "p_draw",
    "p_team_b_win",
]

def normalise_round_name(round_name: str) -> str:
    """
    Standardise knockout round names for easier checking.
    """
    return str(round_name).strip().upper()


def get_knockout_round_order(round_name: str) -> int:
    """
    Convert a knockout round name into a stable sorting value.

    This is intentionally local to the tournament summary output so signatures
    are consistent even if round labels vary slightly between templates.
    """
    cleaned = normalise_round_name(round_name)

    if "32" in cleaned:
        return 1

    if "16" in cleaned:
        return 2

    if "QUARTER" in cleaned or cleaned == "QF":
        return 3

    if "SEMI" in cleaned or cleaned == "SF":
        return 4

    if "THIRD" in cleaned or "BRONZE" in cleaned or "3RD" in cleaned:
        return 5

    if cleaned == "FINAL":
        return 6

    return 99


def sort_knockout_results(knockout_results_df: pd.DataFrame) -> pd.DataFrame:
    """
    Sort knockout results consistently for signatures and readable outputs.
    """
    missing_columns = [
        col for col in ["round", "match_id"] if col not in knockout_results_df.columns
    ]

    if missing_columns:
        raise ValueError(f"Knockout results are missing columns: {missing_columns}")

    sorted_df = knockout_results_df.copy()
    sorted_df["_round_order"] = sorted_df["round"].apply(get_knockout_round_order)
    sorted_df = sorted_df.sort_values(["_round_order", "match_id"]).reset_index(drop=True)

    return sorted_df.drop(columns=["_round_order"])


def create_knockout_path_signature(knockout_results_df: pd.DataFrame) -> str:
    """
    Create a unique string representing one exact simulated knockout path.

    The signature includes:
    - round
    - match_id
    - team_a
    - team_b
    - winner

    Scorelines are intentionally excluded from the signature so paths with the
    same teams and winners are grouped together even if sampled scores differ.
    """
    missing_columns = [
        col
        for col in KNOCKOUT_PATH_SIGNATURE_COLUMNS
        if col not in knockout_results_df.columns
    ]

    if missing_columns:
        raise ValueError(f"Knockout results are missing columns: {missing_columns}")

    sorted_df = sort_knockout_results(knockout_results_df)
    signature_records = (
        sorted_df[KNOCKOUT_PATH_SIGNATURE_COLUMNS]
        .astype(str)
        .to_dict(orient="records")
    )

    return json.dumps(signature_records, separators=(",", ":"), ensure_ascii=False)


def parse_knockout_path_signature(signature: str) -> pd.DataFrame:
    """
    Convert a knockout path signature back into a readable dataframe.
    """
    records = json.loads(signature)
    path_df = pd.DataFrame(records, columns=KNOCKOUT_PATH_SIGNATURE_COLUMNS)

    if "match_id" in path_df.columns:
        numeric_match_ids = pd.to_numeric(path_df["match_id"], errors="coerce")

        if numeric_match_ids.notna().all():
            path_df["match_id"] = numeric_match_ids.astype(int)

    return path_df


def create_readable_knockout_path(knockout_results_df: pd.DataFrame) -> pd.DataFrame:
    """
    Create the readable knockout path output, including optional enrichments.
    """
    sorted_df = sort_knockout_results(knockout_results_df)

    output_columns = KNOCKOUT_PATH_SIGNATURE_COLUMNS.copy()
    output_columns.extend(
        col for col in KNOCKOUT_PATH_ENRICHMENT_COLUMNS if col in sorted_df.columns
    )

    return sorted_df[output_columns].copy()


def create_top_knockout_paths(
    simulation_results_df: pd.DataFrame,
    n_simulations: int,
) -> pd.DataFrame:
    """
    Count the most common exact knockout paths across simulations.
    """
    if "knockout_path_signature" not in simulation_results_df.columns:
        raise ValueError("simulation_results_df is missing knockout_path_signature.")

    path_counts = (
        simulation_results_df["knockout_path_signature"]
        .value_counts()
        .reset_index()
    )

    path_counts.columns = ["knockout_path_signature", "count"]
    path_counts["probability"] = path_counts["count"] / n_simulations
    path_counts.insert(0, "rank", range(1, len(path_counts) + 1))

    return path_counts


def get_all_teams(match_predictions: pd.DataFrame) -> list[str]:
    """
    Get all teams from the group stage fixture predictions.
    """
    teams = sorted(
        set(match_predictions["team_a"].dropna())
        | set(match_predictions["team_b"].dropna())
    )

    return teams


def update_group_finish_counts(
    group_tables_df: pd.DataFrame,
    group_finish_counts: dict,
) -> None:
    """
    Count how often each team finishes 1st, 2nd, 3rd, or 4th in its group.
    """
    for _, row in group_tables_df.iterrows():
        team = row["team"]
        position = int(row["position"])

        group_finish_counts[team][position] += 1


def initialise_advancement_counts(teams: list[str]) -> dict:
    """
    Create a nested dictionary to track how far each team goes.
    """
    stages = [
        "group_winner",
        "group_runner_up",
        "best_third",
        "r32",
        "r16",
        "qf",
        "sf",
        "final",
        "champion",
    ]

    advancement_counts = {
        team: {stage: 0 for stage in stages}
        for team in teams
    }

    return advancement_counts


def update_group_qualification_counts(
    qualifiers_df: pd.DataFrame,
    advancement_counts: dict,
) -> None:
    """
    Update counts for teams that qualified from the group stage.
    """
    for _, row in qualifiers_df.iterrows():
        team = row["team"]
        qualification_type = row["qualification_type"]

        advancement_counts[team]["r32"] += 1

        if qualification_type == "group_winner":
            advancement_counts[team]["group_winner"] += 1

        elif qualification_type == "group_runner_up":
            advancement_counts[team]["group_runner_up"] += 1

        elif qualification_type == "best_third":
            advancement_counts[team]["best_third"] += 1


def update_knockout_advancement_counts(
    knockout_results_df: pd.DataFrame,
    advancement_counts: dict,
) -> None:
    """
    Update advancement counts based on knockout winners.

    Interpretation:
    - Winner of R32 reached R16
    - Winner of R16 reached QF
    - Winner of QF reached SF
    - Winner of SF reached Final
    - Winner of Final became Champion
    """
    for _, row in knockout_results_df.iterrows():
        round_name = normalise_round_name(row["round"])
        winner = row["winner"]

        if "32" in round_name:
            advancement_counts[winner]["r16"] += 1

        elif "16" in round_name:
            advancement_counts[winner]["qf"] += 1

        elif "QUARTER" in round_name or round_name == "QF":
            advancement_counts[winner]["sf"] += 1

        elif "SEMI" in round_name or round_name == "SF":
            advancement_counts[winner]["final"] += 1

        elif round_name == "FINAL":
            advancement_counts[winner]["champion"] += 1


def create_advancement_probabilities(
    advancement_counts: dict,
    n_simulations: int,
) -> pd.DataFrame:
    """
    Convert raw advancement counts into probabilities.
    """
    rows = []

    for team, counts in advancement_counts.items():
        row = {"team": team}

        for stage, count in counts.items():
            row[stage] = count / n_simulations

        rows.append(row)

    probabilities_df = pd.DataFrame(rows)

    probabilities_df = probabilities_df.sort_values(
        "champion",
        ascending=False,
    ).reset_index(drop=True)

    return probabilities_df


def create_champion_probabilities(
    simulation_results_df: pd.DataFrame,
    n_simulations: int,
) -> pd.DataFrame:
    """
    Calculate champion probabilities from the simulation results.
    """
    champion_counts = (
        simulation_results_df["champion"]
        .value_counts()
        .reset_index()
    )

    champion_counts.columns = ["team", "champion_count"]
    champion_counts["champion_probability"] = (
        champion_counts["champion_count"] / n_simulations
    )

    champion_counts = champion_counts.sort_values(
        "champion_probability",
        ascending=False,
    ).reset_index(drop=True)

    return champion_counts


def create_group_finish_probabilities(
    group_finish_counts: dict,
    n_simulations: int,
) -> pd.DataFrame:
    """
    Convert group finish counts into probabilities.
    """
    rows = []

    for team, position_counts in group_finish_counts.items():
        rows.append(
            {
                "team": team,
                "finish_1st": position_counts[1] / n_simulations,
                "finish_2nd": position_counts[2] / n_simulations,
                "finish_3rd": position_counts[3] / n_simulations,
                "finish_4th": position_counts[4] / n_simulations,
            }
        )

    group_finish_df = pd.DataFrame(rows)

    group_finish_df = group_finish_df.sort_values(
        "finish_1st",
        ascending=False,
    ).reset_index(drop=True)

    return group_finish_df


def plot_champion_probabilities(
    champion_probabilities_df: pd.DataFrame,
    top_n: int = 15,
) -> None:
    """
    Create a simple bar chart of top champion probabilities.
    """
    plot_df = champion_probabilities_df.head(top_n).copy()

    plt.figure(figsize=(10, 6))
    plt.barh(
        plot_df["team"][::-1],
        plot_df["champion_probability"][::-1] * 100,
    )

    plt.xlabel("Champion probability (%)")
    plt.title(f"Top {top_n} World Cup champion probabilities")
    plt.tight_layout()

    CHAMPION_CHART_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(CHAMPION_CHART_OUTPUT_PATH, dpi=200)
    plt.close()


def run_monte_carlo_simulation(
    n_simulations: int = N_SIMULATIONS,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Run the full static Monte Carlo tournament simulation.

    Static means:
    - Match probabilities are based on pre tournament team strength
    - Elo and form are not updated inside each simulation run

    But tournament state does update:
    - group tables
    - qualifiers
    - knockout path
    - champion
    """
    rng = np.random.default_rng(seed)

    match_predictions = load_match_predictions()
    teams = get_all_teams(match_predictions)

    model = load_model()
    feature_columns = load_feature_columns()
    team_table = build_team_strength_table()
    prediction_cache = {}

    advancement_counts = initialise_advancement_counts(teams)
    group_finish_counts = defaultdict(lambda: defaultdict(int))

    simulation_results = []
    knockout_path_examples = {}

    for simulation_id in range(1, n_simulations + 1):
        match_results_df, group_tables_df, qualifiers_df, slot_map = simulate_group_stage_once(
            match_predictions=match_predictions,
            rng=rng,
        )

        knockout_results_df, tournament_summary = simulate_knockout_stage_once(
            qualifiers_df=qualifiers_df,
            slot_map=slot_map,
            rng=rng,
            model=model,
            feature_columns=feature_columns,
            team_table=team_table,
            prediction_cache = prediction_cache,
        )

        update_group_finish_counts(
            group_tables_df=group_tables_df,
            group_finish_counts=group_finish_counts,
        )

        update_group_qualification_counts(
            qualifiers_df=qualifiers_df,
            advancement_counts=advancement_counts,
        )

        update_knockout_advancement_counts(
            knockout_results_df=knockout_results_df,
            advancement_counts=advancement_counts,
        )

        knockout_path_signature = create_knockout_path_signature(knockout_results_df)

        if knockout_path_signature not in knockout_path_examples:
            knockout_path_examples[knockout_path_signature] = create_readable_knockout_path(
                knockout_results_df
            )

        simulation_results.append(
            {
                "simulation_id": simulation_id,
                "champion": tournament_summary["champion"],
                "runner_up": tournament_summary["runner_up"],
                "used_third_groups": ",".join(tournament_summary["used_third_groups"]),
                "knockout_path_signature": knockout_path_signature,
            }
        )

        if simulation_id % 1000 == 0:
            print(f"Completed {simulation_id:,} simulations...")

    simulation_results_df = pd.DataFrame(simulation_results)

    advancement_probabilities_df = create_advancement_probabilities(
        advancement_counts=advancement_counts,
        n_simulations=n_simulations,
    )

    champion_probabilities_df = create_champion_probabilities(
        simulation_results_df=simulation_results_df,
        n_simulations=n_simulations,
    )

    group_finish_probabilities_df = create_group_finish_probabilities(
        group_finish_counts=group_finish_counts,
        n_simulations=n_simulations,
    )

    top_knockout_paths_df = create_top_knockout_paths(
        simulation_results_df=simulation_results_df,
        n_simulations=n_simulations,
    )

    most_common_path_signature = top_knockout_paths_df.loc[
        0,
        "knockout_path_signature",
    ]
    most_common_path_count = int(top_knockout_paths_df.loc[0, "count"])
    most_common_path_probability = float(top_knockout_paths_df.loc[0, "probability"])

    most_common_knockout_path_df = knockout_path_examples.get(
        most_common_path_signature,
        parse_knockout_path_signature(most_common_path_signature),
    )

    SIMULATION_RESULTS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    simulation_results_df.to_csv(SIMULATION_RESULTS_OUTPUT_PATH, index=False)
    advancement_probabilities_df.to_csv(ADVANCEMENT_PROBABILITIES_OUTPUT_PATH, index=False)
    champion_probabilities_df.to_csv(CHAMPION_PROBABILITIES_OUTPUT_PATH, index=False)
    group_finish_probabilities_df.to_csv(GROUP_FINISH_PROBABILITIES_OUTPUT_PATH, index=False)
    top_knockout_paths_df.to_csv(TOP_KNOCKOUT_PATHS_OUTPUT_PATH, index=False)
    most_common_knockout_path_df.to_csv(MOST_COMMON_KNOCKOUT_PATH_OUTPUT_PATH, index=False)

    plot_champion_probabilities(champion_probabilities_df)
    
    print(f"\nCached knockout matchups: {len(prediction_cache)}")
    print(f"Most common knockout path count: {most_common_path_count}")
    print(f"Most common knockout path probability: {most_common_path_probability:.2%}")
    print("\nSaved outputs:")
    print(f"Simulation results: {SIMULATION_RESULTS_OUTPUT_PATH}")
    print(f"Advancement probabilities: {ADVANCEMENT_PROBABILITIES_OUTPUT_PATH}")
    print(f"Champion probabilities: {CHAMPION_PROBABILITIES_OUTPUT_PATH}")
    print(f"Group finish probabilities: {GROUP_FINISH_PROBABILITIES_OUTPUT_PATH}")
    print(f"Champion chart: {CHAMPION_CHART_OUTPUT_PATH}")
    print(f"Top knockout paths: {TOP_KNOCKOUT_PATHS_OUTPUT_PATH}")
    print(f"Most common knockout path: {MOST_COMMON_KNOCKOUT_PATH_OUTPUT_PATH}")

    print("\nTop champion probabilities:")
    print(
        champion_probabilities_df
        .head(15)
        .to_string(index=False)
    )

    print("\nTop advancement probabilities:")
    print(
        advancement_probabilities_df[
            [
                "team",
                "r32",
                "r16",
                "qf",
                "sf",
                "final",
                "champion",
            ]
        ]
        .head(15)
        .to_string(index=False)
    )

    return (
        simulation_results_df,
        advancement_probabilities_df,
        champion_probabilities_df,
    )


if __name__ == "__main__":
    run_monte_carlo_simulation()
