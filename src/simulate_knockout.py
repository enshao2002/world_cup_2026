from pathlib import Path
from functools import lru_cache
import re


import numpy as np
import pandas as pd

try:
    from src.probabilities import full_match_probabilities
    from src.predict_matches import (
        load_model,
        load_feature_columns,
        build_team_strength_table,
        create_prediction_row,
    )
    from src.simulate_group_stage import (
        load_match_predictions,
        simulate_group_stage_once,
    )
except ModuleNotFoundError:
    from probabilities import full_match_probabilities
    from predict_matches import (
        load_model,
        load_feature_columns,
        build_team_strength_table,
        create_prediction_row,
    )
    from simulate_group_stage import (
        load_match_predictions,
        simulate_group_stage_once,
    )


KNOCKOUT_TEMPLATE_PATH = Path("data/raw/knockout_template_2026.csv")

SAMPLE_KNOCKOUT_RESULTS_OUTPUT_PATH = Path("data/outputs/sample_knockout_results.csv")
SAMPLE_TOURNAMENT_SUMMARY_OUTPUT_PATH = Path("data/outputs/sample_tournament_summary.csv")

MAX_GOALS = 10
RANDOM_SEED = 42


ROUND_ORDER = {
    "R32": 1,
    "ROUND OF 32": 1,
    "R16": 2,
    "ROUND OF 16": 2,
    "QF": 3,
    "QUARTER FINAL": 3,
    "QUARTER-FINAL": 3,
    "QUARTER FINALS": 3,
    "QUARTER-FINALS": 3,
    "SF": 4,
    "SEMI FINAL": 4,
    "SEMI-FINAL": 4,
    "SEMI FINALS": 4,
    "SEMI-FINALS": 4,

    "THIRD PLACE": 5,
    "THIRD-PLACE": 5,
    "3RD PLACE": 5,
    "BRONZE FINAL": 5,

    "FINAL": 6,
}


def normalise_round_name(round_name: str) -> str:
    """
    Normalise round names so sorting works reliably.
    """
    return str(round_name).strip().upper()


def get_round_order(round_name: str) -> int:
    """
    Convert a round name into a sorting number.

    R32 = 1
    R16 = 2
    QF = 3
    SF = 4
    Final = 5
    """
    cleaned = normalise_round_name(round_name)

    if cleaned in ROUND_ORDER:
        return ROUND_ORDER[cleaned]

    if "32" in cleaned:
        return 1

    if "16" in cleaned:
        return 2

    if "QUARTER" in cleaned:
        return 3

    if "SEMI" in cleaned:
        return 4
    
    if "THIRD" in cleaned or "BRONZE" in cleaned:
        return 5

    if cleaned == "FINAL":
        return 6

    raise ValueError(f"Unknown knockout round name: {round_name}")

@lru_cache(maxsize=1)
def load_knockout_template() -> pd.DataFrame:
    """
    Load knockout template.

    Required columns:
    - match_id
    - round
    - slot_a
    - slot_b
    - winner_slot
    """
    if not KNOCKOUT_TEMPLATE_PATH.exists():
        raise FileNotFoundError(f"Could not find knockout template: {KNOCKOUT_TEMPLATE_PATH}")

    template = pd.read_csv(KNOCKOUT_TEMPLATE_PATH)

    rename_map = {}

    if "match_no" in template.columns and "match_id" not in template.columns:
        rename_map["match_no"] = "match_id"

    if "stage" in template.columns and "round" not in template.columns:
        rename_map["stage"] = "round"

    template = template.rename(columns=rename_map)

    required_columns = ["match_id", "round", "slot_a", "slot_b"]
    missing_columns = [col for col in required_columns if col not in template.columns]

    if missing_columns:
        raise ValueError(
            f"knockout_template_2026.csv is missing columns: {missing_columns}. "
            f"Current columns are: {list(template.columns)}"
        )
    
    if "winner_slot" not in template.columns:
        template["winner_slot"] = "W" + template["match_id"].astype(str)

    template["round_order"] = template["round"].apply(get_round_order)

    template = template.sort_values(["round_order", "match_id"]).reset_index(drop=True)

    return template


def is_third_place_pool(slot: str) -> bool:
    """
    Check whether a slot is a third-place pool.

    Examples:
    3CDEF -> True
    3ABCDEF -> True
    3A -> False
    1A -> False
    W73 -> False
    """
    slot = str(slot).strip().upper()

    return slot.startswith("3") and len(slot) > 2


def resolve_normal_slot(slot: str, slot_map: dict) -> tuple[str, str]:
    """
    Resolve a normal slot into a team.

    Examples:
    1A -> group winner of A
    2B -> runner-up of B
    W73 -> winner of match 73
    """
    slot = str(slot).strip().upper()

    if slot not in slot_map:
        raise ValueError(
            f"Could not resolve slot '{slot}'. "
            f"Available slots include: {sorted(list(slot_map.keys()))[:20]}"
        )

    return slot_map[slot], slot


def get_allowed_third_groups(slot: str) -> list[str]:
    """
    Convert third-place pool string into allowed groups.

    Example:
    3CDEF -> ['C', 'D', 'E', 'F']
    """
    slot = str(slot).strip().upper()

    if not is_third_place_pool(slot):
        raise ValueError(f"Slot is not a third-place pool: {slot}")

    return list(slot[1:])


def resolve_third_place_pool(
    slot: str,
    slot_map: dict,
    qualifiers_df: pd.DataFrame,
    used_third_groups: set,
) -> tuple[str, str]:
    """
    Resolve a third-place pool placeholder.

    This is a simplified method:
    - Look at qualified third placed teams
    - Keep only teams from allowed groups
    - Exclude third placed groups already used in the bracket
    - Pick the best available third placed team by points, GD, goals scored

    Later, replace this with the official FIFA third-place mapping table.
    """
    allowed_groups = get_allowed_third_groups(slot)

    third_qualifiers = qualifiers_df[
        qualifiers_df["qualification_type"] == "best_third"
    ].copy()

    third_qualifiers = third_qualifiers[
        third_qualifiers["group"].isin(allowed_groups)
        & ~third_qualifiers["group"].isin(used_third_groups)
    ].copy()

    if third_qualifiers.empty:
        # Fallback: any unused qualified third placed team
        third_qualifiers = qualifiers_df[
            (qualifiers_df["qualification_type"] == "best_third")
            & ~qualifiers_df["group"].isin(used_third_groups)
        ].copy()

    if third_qualifiers.empty:
        raise ValueError(
            f"Could not resolve third-place pool {slot}. "
            f"Used third groups: {used_third_groups}"
        )

    third_qualifiers = third_qualifiers.sort_values(
        ["points", "goal_difference", "goals_for"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    selected = third_qualifiers.iloc[0]
    selected_group = selected["group"]
    actual_slot = f"3{selected_group}"

    used_third_groups.add(selected_group)

    if actual_slot not in slot_map:
        raise ValueError(f"Actual third-place slot {actual_slot} not found in slot map.")

    return slot_map[actual_slot], actual_slot


def resolve_slot(
    slot: str,
    slot_map: dict,
    qualifiers_df: pd.DataFrame,
    used_third_groups: set,
) -> tuple[str, str]:
    """
    Resolve any bracket slot into a team.

    Handles:
    - Normal group slots: 1A, 2B, 3C
    - Winner slots: W73
    - Third-place pools: 3CDEF
    """
    slot = str(slot).strip().upper()

    if is_third_place_pool(slot):
        return resolve_third_place_pool(
            slot=slot,
            slot_map=slot_map,
            qualifiers_df=qualifiers_df,
            used_third_groups=used_third_groups,
        )

    return resolve_normal_slot(slot, slot_map)


def sample_scoreline_from_matrix(score_matrix: pd.DataFrame, rng: np.random.Generator) -> tuple[int, int]:
    """
    Sample one scoreline from a score probability matrix.
    """
    matrix = score_matrix.values
    flat_probabilities = matrix.flatten()

    chosen_index = rng.choice(
        len(flat_probabilities),
        p=flat_probabilities,
    )

    num_columns = matrix.shape[1]

    goals_a = chosen_index // num_columns
    goals_b = chosen_index % num_columns

    return int(goals_a), int(goals_b)


def build_knockout_prediction_rows(
    match_id,
    round_name: str,
    team_a: str,
    team_b: str,
    team_table: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build two prediction rows for a possible knockout match.

    Since this is static simulation, team features come from the fixed
    pre-tournament team strength table.
    """
    fixture_row = pd.Series(
        {
            "match_id": match_id,
            "date": pd.NaT,
            "group": round_name,
            "team_a": team_a,
            "team_b": team_b,
        }
    )

    row_a = create_prediction_row(
        fixture_row=fixture_row,
        team_table=team_table,
        team=team_a,
        opponent=team_b,
        is_home_side=1,
    )

    row_b = create_prediction_row(
        fixture_row=fixture_row,
        team_table=team_table,
        team=team_b,
        opponent=team_a,
        is_home_side=0,
    )

    return pd.DataFrame([row_a, row_b])


def predict_knockout_match(
    match_id,
    round_name: str,
    team_a: str,
    team_b: str,
    model,
    feature_columns: list[str],
    team_table: pd.DataFrame,
    prediction_cache: dict | None = None,
) -> dict:
    """
    Predict expected goals and probabilities for a possible knockout match.

    Uses an optional in-memory cache so repeated matchups do not need to be
    predicted again.
    """
    if prediction_cache is None:
        prediction_cache = {}

    cache_key = (team_a, team_b)

    if cache_key in prediction_cache:
        return prediction_cache[cache_key]

    prediction_rows = build_knockout_prediction_rows(
        match_id=match_id,
        round_name=round_name,
        team_a=team_a,
        team_b=team_b,
        team_table=team_table,
    )

    missing_features = [
        col for col in feature_columns
        if col not in prediction_rows.columns
    ]

    if missing_features:
        raise ValueError(f"Knockout prediction rows missing features: {missing_features}")

    prediction_rows["predicted_goals"] = model.predict(prediction_rows[feature_columns])

    prediction_rows = prediction_rows.sort_values("is_home_side", ascending=False)

    lambda_a = float(prediction_rows.iloc[0]["predicted_goals"])
    lambda_b = float(prediction_rows.iloc[1]["predicted_goals"])

    probabilities = full_match_probabilities(
        lambda_a=lambda_a,
        lambda_b=lambda_b,
        max_goals=MAX_GOALS,
        top_n=5,
    )

    prediction_result = {
        "lambda_a": lambda_a,
        "lambda_b": lambda_b,
        "probabilities": probabilities,
    }

    prediction_cache[cache_key] = prediction_result

    return prediction_result


def resolve_draw_winner(
    team_a: str,
    team_b: str,
    p_team_a_win: float,
    p_team_b_win: float,
    rng: np.random.Generator,
) -> str:
    """
    Resolve a knockout draw.

    Since knockout matches cannot finish as draws, we approximate extra time
    and penalties using the non-draw win probabilities.

    If Team A has stronger win probability, it is more likely to win the tie.
    """
    total_non_draw = p_team_a_win + p_team_b_win

    if total_non_draw <= 0:
        p_a_advances = 0.5
    else:
        p_a_advances = p_team_a_win / total_non_draw

    return rng.choice(
        [team_a, team_b],
        p=[p_a_advances, 1 - p_a_advances],
    )


def simulate_knockout_match(
    match_id,
    round_name: str,
    team_a: str,
    team_b: str,
    model,
    feature_columns: list[str],
    team_table: pd.DataFrame,
    rng: np.random.Generator,
    prediction_cache: dict | None = None,
) -> dict:
    """
    Simulate one knockout match.

    Uses:
    - model to get expected goals
    - score matrix to sample 90 minute score
    - draw resolver if match is tied
    """
    prediction = predict_knockout_match(
        match_id=match_id,
        round_name=round_name,
        team_a=team_a,
        team_b=team_b,
        model=model,
        feature_columns=feature_columns,
        team_table=team_table,
        prediction_cache = prediction_cache,
    )

    probabilities = prediction["probabilities"]
    score_matrix = probabilities["score_matrix"]

    goals_a, goals_b = sample_scoreline_from_matrix(score_matrix, rng)

    if goals_a > goals_b:
        winner = team_a
        loser = team_b
        decided_by = "normal_time"

    elif goals_b > goals_a:
        winner = team_b
        loser = team_a
        decided_by = "normal_time"

    else:
        winner = resolve_draw_winner(
            team_a=team_a,
            team_b=team_b,
            p_team_a_win=probabilities["p_team_a_win"],
            p_team_b_win=probabilities["p_team_b_win"],
            rng=rng,
        )

        loser = team_b if winner == team_a else team_a
        decided_by = "extra_time_or_penalties"

    return {
        "match_id": match_id,
        "round": round_name,
        "team_a": team_a,
        "team_b": team_b,
        "goals_a": goals_a,
        "goals_b": goals_b,
        "scoreline": f"{goals_a}-{goals_b}",
        "winner": winner,
        "loser": loser,
        "decided_by": decided_by,
        "lambda_a": prediction["lambda_a"],
        "lambda_b": prediction["lambda_b"],
        "p_team_a_win": probabilities["p_team_a_win"],
        "p_draw": probabilities["p_draw"],
        "p_team_b_win": probabilities["p_team_b_win"],
        "most_likely_score": probabilities["most_likely_score"],
    }


def simulate_knockout_stage_once(
    qualifiers_df: pd.DataFrame,
    slot_map: dict,
    rng: np.random.Generator,
    model=None,
    feature_columns: list[str] | None = None,
    team_table: pd.DataFrame | None = None,
    prediction_cache: dict | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Simulate the full knockout stage once.

    Input:
    - qualifiers_df from simulate_group_stage_once()
    - slot_map from simulate_group_stage_once()

    Output:
    - knockout_results_df
    - tournament_summary
    """
    template = load_knockout_template()

    if model is None:
        model = load_model()

    if feature_columns is None:
        feature_columns = load_feature_columns()

    if team_table is None:
        team_table = build_team_strength_table()

    if prediction_cache is None:
        prediction_cache = {}

    knockout_slot_map = slot_map.copy()
    used_third_groups = set()

    knockout_results = []

    for _, match in template.iterrows():
        match_id = match["match_id"]
        round_name = match["round"]

        slot_a = str(match["slot_a"]).strip().upper()
        slot_b = str(match["slot_b"]).strip().upper()

        team_a, actual_slot_a = resolve_slot(
            slot=slot_a,
            slot_map=knockout_slot_map,
            qualifiers_df=qualifiers_df,
            used_third_groups=used_third_groups,
        )

        team_b, actual_slot_b = resolve_slot(
            slot=slot_b,
            slot_map=knockout_slot_map,
            qualifiers_df=qualifiers_df,
            used_third_groups=used_third_groups,
        )

        result = simulate_knockout_match(
            match_id=match_id,
            round_name=round_name,
            team_a=team_a,
            team_b=team_b,
            model=model,
            feature_columns=feature_columns,
            team_table=team_table,
            rng=rng,
            prediction_cache=prediction_cache,
        )

        winner_slot = str(match["winner_slot"]).strip().upper()

        knockout_slot_map[winner_slot] = result["winner"]
        knockout_slot_map[f"W{match_id}"] = result["winner"]
        knockout_slot_map[f"L{match_id}"] = result["loser"]

        result["slot_a"] = slot_a
        result["slot_b"] = slot_b
        result["actual_slot_a"] = actual_slot_a
        result["actual_slot_b"] = actual_slot_b
        result["winner_slot"] = winner_slot

        knockout_results.append(result)

    knockout_results_df = pd.DataFrame(knockout_results)

    final_match = knockout_results_df[
        knockout_results_df["round"].astype(str).str.upper().str.strip()=="FINAL"
    ].tail(1)

    if final_match.empty:
        champion = knockout_results_df.iloc[-1]["winner"]
        runner_up = knockout_results_df.iloc[-1]["loser"]
    else:
        champion = final_match.iloc[0]["winner"]
        runner_up = final_match.iloc[0]["loser"]

    tournament_summary = {
        "champion": champion,
        "runner_up": runner_up,
        "used_third_groups": sorted(list(used_third_groups)),
    }

    return knockout_results_df, tournament_summary


def run_knockout_test(seed: int = RANDOM_SEED) -> None:
    """
    Run one full tournament sample:
    group stage once + knockout stage once.

    This is still not the full Monte Carlo loop.
    """
    rng = np.random.default_rng(seed)

    match_predictions = load_match_predictions()

    prediction_cache = {}

    _, group_tables_df, qualifiers_df, slot_map = simulate_group_stage_once(
        match_predictions=match_predictions,
        rng=rng,
    )

    model = load_model()
    feature_columns = load_feature_columns()
    team_table = build_team_strength_table()

    knockout_results_df, tournament_summary = simulate_knockout_stage_once(
        qualifiers_df=qualifiers_df,
        slot_map=slot_map,
        rng=rng,
        model=model,
        feature_columns=feature_columns,
        team_table=team_table,
        prediction_cache=prediction_cache,
    )

    SAMPLE_KNOCKOUT_RESULTS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    knockout_results_df.to_csv(SAMPLE_KNOCKOUT_RESULTS_OUTPUT_PATH, index=False)
    pd.DataFrame([tournament_summary]).to_csv(
        SAMPLE_TOURNAMENT_SUMMARY_OUTPUT_PATH,
        index=False,
    )

    print(f"Saved sample knockout results to: {SAMPLE_KNOCKOUT_RESULTS_OUTPUT_PATH}")
    print(f"Saved sample tournament summary to: {SAMPLE_TOURNAMENT_SUMMARY_OUTPUT_PATH}")

    print("\nSample knockout results:")
    print(
        knockout_results_df[
            [
                "match_id",
                "round",
                "team_a",
                "team_b",
                "scoreline",
                "winner",
                "decided_by",
            ]
        ].to_string(index=False)
    )

    print("\nTournament summary:")
    print(tournament_summary)


if __name__ == "__main__":
    run_knockout_test()