from __future__ import annotations

from html import escape
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


OUTPUTS_DIR = Path("data/outputs")

MOST_COMMON_KNOCKOUT_PATH = OUTPUTS_DIR / "most_common_knockout_path.csv"
TOP_KNOCKOUT_PATHS = OUTPUTS_DIR / "top_knockout_paths.csv"
MATCH_PREDICTIONS = OUTPUTS_DIR / "match_predictions.csv"
GROUP_FINISH_PROBABILITIES = OUTPUTS_DIR / "group_finish_probabilities.csv"
ADVANCEMENT_PROBABILITIES = OUTPUTS_DIR / "advancement_probabilities.csv"
CHAMPION_PROBABILITIES = OUTPUTS_DIR / "champion_probabilities.csv"

REQUIRED_FILES = [
    MOST_COMMON_KNOCKOUT_PATH,
    TOP_KNOCKOUT_PATHS,
    MATCH_PREDICTIONS,
    GROUP_FINISH_PROBABILITIES,
    ADVANCEMENT_PROBABILITIES,
    CHAMPION_PROBABILITIES,
]

ROUND_ORDER = {
    "ROUND OF 32": 1,
    "R32": 1,
    "ROUND OF 16": 2,
    "R16": 2,
    "QUARTER FINALS": 3,
    "QUARTER-FINALS": 3,
    "QUARTER FINAL": 3,
    "QUARTER-FINAL": 3,
    "QF": 3,
    "SEMI FINALS": 4,
    "SEMI-FINALS": 4,
    "SEMI FINAL": 4,
    "SEMI-FINAL": 4,
    "SF": 4,
    "THIRD PLACE": 5,
    "THIRD-PLACE": 5,
    "3RD PLACE": 5,
    "BRONZE FINAL": 5,
    "FINAL": 6,
}

ROUND_LABELS = {
    1: "Round of 32",
    2: "Round of 16",
    3: "Quarter Finals",
    4: "Semi Finals",
    5: "Third Place",
    6: "Final",
}

GROUP_FINISH_COLUMNS = [
    "finish_1st",
    "finish_2nd",
    "finish_3rd",
    "finish_4th",
]


st.set_page_config(
    page_title="World Cup 2026 Simulator",
    layout="wide",
)


@st.cache_data
def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data
def load_data() -> dict[str, pd.DataFrame]:
    missing_files = [path for path in REQUIRED_FILES if not path.exists()]

    if missing_files:
        missing_text = "\n".join(f"- `{path}`" for path in missing_files)
        st.error(
            "Required precomputed output files are missing.\n\n"
            f"{missing_text}\n\n"
            "Generate them by running one of:\n\n"
            "`python src/simulate_tournament.py`\n\n"
            "or\n\n"
            "`python run_pipeline.py`"
        )
        st.stop()

    return {
        "knockout": load_csv(MOST_COMMON_KNOCKOUT_PATH),
        "top_paths": load_csv(TOP_KNOCKOUT_PATHS),
        "matches": load_csv(MATCH_PREDICTIONS),
        "group_finish": load_csv(GROUP_FINISH_PROBABILITIES),
        "advancement": load_csv(ADVANCEMENT_PROBABILITIES),
        "champions": load_csv(CHAMPION_PROBABILITIES),
    }


def render_css() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at 18% 8%, rgba(215, 181, 109, 0.20), transparent 28rem),
                linear-gradient(145deg, #fbf8ef 0%, #f5ecdc 42%, #edf5ef 100%);
        }
        .block-container {
            max-width: 1440px;
            padding-top: 1.4rem;
            padding-bottom: 2rem;
        }
        .hero {
            border-radius: 12px;
            padding: 1.2rem 1.35rem;
            margin-bottom: 1rem;
            color: white;
            background:
                linear-gradient(135deg, rgba(122, 18, 50, 0.98), rgba(48, 8, 24, 0.94)),
                repeating-linear-gradient(45deg, transparent 0 18px, rgba(255,255,255,0.05) 18px 19px);
            border: 1px solid rgba(215, 181, 109, 0.45);
            box-shadow: 0 16px 36px rgba(48, 8, 24, 0.18);
        }
        .hero h1 {
            margin: 0;
            font-size: 2rem;
            line-height: 2.35rem;
        }
        .hero p {
            margin: 0.35rem 0 0;
            color: rgba(255, 255, 255, 0.82);
        }
        div[data-testid="stMetric"] {
            background: rgba(255, 255, 255, 0.78);
            border: 1px solid #e0d4b8;
            border-radius: 10px;
            padding: 0.85rem;
        }
        .round-label {
            color: #7a1232;
            font-weight: 800;
            font-size: 1.05rem;
            margin: 0.45rem 0 0.7rem;
        }
        .match-card {
            background: rgba(255, 255, 255, 0.92);
            border: 1px solid #e0d4b8;
            border-left: 4px solid #7a1232;
            border-radius: 8px;
            padding: 0.72rem;
            margin-bottom: 0.65rem;
            box-shadow: 0 8px 18px rgba(48, 8, 24, 0.06);
        }
        .match-card strong {
            color: #11653f;
        }
        .small-note {
            color: #725c3a;
            font-size: 0.82rem;
            margin-top: 0.25rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    st.markdown(
        """
        <div class="hero">
            <h1>World Cup 2026 Prediction Dashboard</h1>
            <p>Portfolio frontend for precomputed Monte Carlo simulation outputs. No model training or simulation is run from this app.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def round_sort_value(round_name: str) -> int:
    cleaned = str(round_name).strip().upper()
    return ROUND_ORDER.get(cleaned, 99)


def group_sort_key(group: str) -> tuple[int, str]:
    value = str(group).strip().upper().replace("GROUP ", "")
    if len(value) == 1 and value.isalpha():
        return (ord(value) - ord("A"), value)
    return (999, value)


def clean_decision_label(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).replace("_", " ").strip()


def get_final_match(knockout: pd.DataFrame) -> pd.Series | None:
    final_matches = knockout[
        knockout["round"].astype(str).str.upper().str.strip().eq("FINAL")
    ]
    if final_matches.empty:
        return None
    return final_matches.sort_values("match_id").iloc[-1]


def get_third_place_match(knockout: pd.DataFrame) -> pd.Series | None:
    round_names = knockout["round"].astype(str).str.upper().str.strip()
    third_place_matches = knockout[
        round_names.str.contains("THIRD")
        | round_names.str.contains("3RD")
        | round_names.str.contains("BRONZE")
    ]
    if third_place_matches.empty:
        return None
    return third_place_matches.sort_values("match_id").iloc[-1]


def get_champion_and_runner_up(knockout: pd.DataFrame) -> tuple[str, str]:
    final_match = get_final_match(knockout)
    if final_match is None:
        return "Unknown", "Unknown"

    champion = str(final_match["winner"])
    teams = [str(final_match["team_a"]), str(final_match["team_b"])]
    runner_up = next((team for team in teams if team != champion), "Unknown")
    return champion, runner_up


def get_podium(knockout: pd.DataFrame) -> tuple[str, str, str]:
    champion, runner_up = get_champion_and_runner_up(knockout)
    third_place_match = get_third_place_match(knockout)
    third_place = "Unknown" if third_place_match is None else str(third_place_match["winner"])
    return champion, runner_up, third_place


def get_match_scoreline(match: pd.Series) -> str:
    if "scoreline" in match and pd.notna(match["scoreline"]):
        return str(match["scoreline"])
    return "Scoreline unavailable"


def render_match_card(match: pd.Series) -> None:
    team_a = str(match["team_a"])
    team_b = str(match["team_b"])
    winner = str(match["winner"])
    scoreline = get_match_scoreline(match)
    decided_by = clean_decision_label(match.get("decided_by", ""))

    team_a_text = f"<strong>{escape(team_a)}</strong>" if team_a == winner else escape(team_a)
    team_b_text = f"<strong>{escape(team_b)}</strong>" if team_b == winner else escape(team_b)

    note_parts = [f"Winner: <strong>{escape(winner)}</strong>"]
    if scoreline:
        note_parts.append(f"Scoreline: <code>{escape(scoreline)}</code>")
    if decided_by:
        note_parts.append(f"Decided by: {escape(decided_by)}")

    st.markdown(
        f"""
        <div class="match-card">
            <div>{team_a_text} vs {team_b_text}</div>
            <div class="small-note">{" · ".join(note_parts)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_knockout_tab(data: dict[str, pd.DataFrame]) -> None:
    knockout = data["knockout"].copy()
    top_paths = data["top_paths"].copy()

    knockout["round_order"] = knockout["round"].apply(round_sort_value)
    knockout = knockout.sort_values(["round_order", "match_id"]).reset_index(drop=True)

    top_path = top_paths.sort_values("rank").iloc[0]
    champion, runner_up = get_champion_and_runner_up(knockout)

    st.subheader("Most Likely Knockout Path")
    st.write(
        "This bracket shows the most common exact knockout path observed across the Monte Carlo simulations. "
        "Because there are many possible tournament paths, this exact path may still occur only a small percentage of the time."
    )

    metric_a, metric_b, metric_c, metric_d = st.columns(4)
    metric_a.metric("Most common path probability", percent(float(top_path["probability"])))
    metric_b.metric("Most common path count", f"{int(top_path['count']):,}")
    metric_c.metric("Champion from this path", champion)
    metric_d.metric("Runner up from this path", runner_up)

    st.divider()

    ordered_rounds = [
        (1, "Round of 32"),
        (2, "Round of 16"),
        (3, "Quarter Finals"),
        (4, "Semi Finals"),
        (5, "Third Place"),
        (6, "Final"),
    ]
    available_rounds = [
        (round_order, label)
        for round_order, label in ordered_rounds
        if round_order in set(knockout["round_order"])
    ]

    columns = st.columns(len(available_rounds))
    for column, (round_order, label) in zip(columns, available_rounds):
        round_matches = knockout[knockout["round_order"] == round_order]
        with column:
            st.markdown(f"<div class='round-label'>{label}</div>", unsafe_allow_html=True)
            for _, match in round_matches.iterrows():
                render_match_card(match)

    with st.expander("Top exact knockout paths"):
        top_paths_display = top_paths[["rank", "count", "probability"]].copy()
        top_paths_display["probability"] = top_paths_display["probability"].map(percent)
        st.dataframe(top_paths_display.head(25), use_container_width=True, hide_index=True)


def render_podium_tab(data: dict[str, pd.DataFrame]) -> None:
    knockout = data["knockout"].copy()
    champion, runner_up, third_place = get_podium(knockout)

    st.subheader("Most Likely Podium")
    st.write(
        "This podium comes from the most common exact knockout path saved from the Monte Carlo simulation."
    )

    first_col, second_col, third_col = st.columns(3)
    first_col.metric("Winner", champion)
    second_col.metric("Runner up", runner_up)
    third_col.metric("Third place", third_place)

    final_match = get_final_match(knockout)
    third_place_match = get_third_place_match(knockout)

    detail_rows = []
    if final_match is not None:
        detail_rows.append(
            {
                "match": "Final",
                "team_a": final_match["team_a"],
                "team_b": final_match["team_b"],
                "winner": final_match["winner"],
                "scoreline": final_match.get("scoreline", ""),
                "decided_by": clean_decision_label(final_match.get("decided_by", "")),
            }
        )
    if third_place_match is not None:
        detail_rows.append(
            {
                "match": "Third Place",
                "team_a": third_place_match["team_a"],
                "team_b": third_place_match["team_b"],
                "winner": third_place_match["winner"],
                "scoreline": third_place_match.get("scoreline", ""),
                "decided_by": clean_decision_label(third_place_match.get("decided_by", "")),
            }
        )

    if detail_rows:
        st.dataframe(pd.DataFrame(detail_rows), use_container_width=True, hide_index=True)


def infer_group_membership(matches: pd.DataFrame) -> pd.DataFrame:
    team_a = matches[["group", "team_a"]].rename(columns={"team_a": "team"})
    team_b = matches[["group", "team_b"]].rename(columns={"team_b": "team"})
    return (
        pd.concat([team_a, team_b], ignore_index=True)
        .drop_duplicates()
        .sort_values(["group", "team"])
        .reset_index(drop=True)
    )


def add_group_labels_to_finish_probabilities(
    group_finish: pd.DataFrame,
    matches: pd.DataFrame,
) -> pd.DataFrame:
    if "group" in group_finish.columns:
        return group_finish.copy()

    team_groups = infer_group_membership(matches)
    return group_finish.merge(team_groups, on="team", how="left")


def make_match_probability_chart(group_matches: pd.DataFrame) -> go.Figure:
    labels = (
        group_matches["match_id"].astype(str)
        + ": "
        + group_matches["team_a"]
        + " vs "
        + group_matches["team_b"]
    )

    fig = go.Figure()
    traces = [
        ("Team A win", "p_team_a_win", "#11653f"),
        ("Draw", "p_draw", "#d7b56d"),
        ("Team B win", "p_team_b_win", "#7a1232"),
    ]

    customdata = group_matches[
        [
            "team_a",
            "team_b",
            "lambda_a",
            "lambda_b",
            "expected_total_goals",
            "p_over_2_5",
            "p_both_teams_score",
            "top_5_scorelines",
        ]
    ].to_numpy()

    for name, column, color in traces:
        fig.add_trace(
            go.Bar(
                name=name,
                y=labels,
                x=group_matches[column] * 100,
                orientation="h",
                marker_color=color,
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[0]} vs %{customdata[1]}</b><br>"
                    f"{name}: %{{x:.1f}}%<br>"
                    "Team A expected goals: %{customdata[2]:.2f}<br>"
                    "Team B expected goals: %{customdata[3]:.2f}<br>"
                    "Expected total goals: %{customdata[4]:.2f}<br>"
                    "Over 2.5 goals: %{customdata[5]:.1%}<br>"
                    "Both teams score: %{customdata[6]:.1%}<br>"
                    "Top scorelines: %{customdata[7]}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        barmode="stack",
        height=max(380, 78 * len(group_matches)),
        xaxis_title="Probability (%)",
        yaxis_title="",
        legend_title="Outcome",
        margin=dict(l=20, r=20, t=20, b=20),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(range=[0, 100], ticksuffix="%")
    fig.update_yaxes(autorange="reversed")

    return fig


def make_group_finish_chart(group_finish: pd.DataFrame) -> go.Figure:
    chart_df = group_finish.melt(
        id_vars=["team"],
        value_vars=GROUP_FINISH_COLUMNS,
        var_name="finish",
        value_name="probability",
    )
    chart_df["finish"] = (
        chart_df["finish"]
        .str.replace("finish_", "", regex=False)
        .str.replace("_", " ", regex=False)
    )
    chart_df["probability_pct"] = chart_df["probability"] * 100

    fig = px.bar(
        chart_df,
        x="team",
        y="probability_pct",
        color="finish",
        barmode="group",
        labels={"team": "Team", "probability_pct": "Probability (%)", "finish": "Finish"},
        color_discrete_sequence=["#11653f", "#6b8f71", "#d7b56d", "#7a1232"],
    )
    fig.update_layout(
        height=420,
        margin=dict(l=20, r=20, t=20, b=20),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_yaxes(ticksuffix="%")

    return fig


def render_group_predictions_tab(data: dict[str, pd.DataFrame]) -> None:
    matches = data["matches"].copy()
    group_finish = add_group_labels_to_finish_probabilities(
        data["group_finish"],
        matches,
    )

    st.subheader("Group Predictions")
    st.write(
        "Explore precomputed group-stage match predictions and group finish probabilities. "
        "Hover over the probability bars for expected goals, over/under, both-teams-to-score, and top scoreline details."
    )

    groups = sorted(matches["group"].dropna().unique(), key=group_sort_key)
    selected_group = st.selectbox("Select group", groups)

    group_matches = (
        matches[matches["group"] == selected_group]
        .sort_values(["date", "match_id"])
        .reset_index(drop=True)
    )
    selected_group_finish = (
        group_finish[group_finish["group"] == selected_group]
        .sort_values("finish_1st", ascending=False)
        .reset_index(drop=True)
    )

    st.markdown("### Match probabilities")
    st.plotly_chart(make_match_probability_chart(group_matches), use_container_width=True)

    match_table = group_matches.copy()
    match_table["team_a_win"] = match_table["p_team_a_win"].map(percent)
    match_table["draw"] = match_table["p_draw"].map(percent)
    match_table["team_b_win"] = match_table["p_team_b_win"].map(percent)
    match_table["team_a_expected_goals"] = match_table["lambda_a"].map(lambda value: f"{value:.2f}")
    match_table["team_b_expected_goals"] = match_table["lambda_b"].map(lambda value: f"{value:.2f}")
    match_table["expected_total_goals"] = match_table["expected_total_goals"].map(lambda value: f"{value:.2f}")

    match_display = match_table[
        [
            "match_id",
            "date",
            "team_a",
            "team_b",
            "team_a_expected_goals",
            "team_b_expected_goals",
            "expected_total_goals",
            "team_a_win",
            "draw",
            "team_b_win",
            "most_likely_score",
            "top_5_scorelines",
        ]
    ].rename(
        columns={
            "match_id": "Match ID",
            "date": "Date",
            "team_a": "Team A",
            "team_b": "Team B",
            "team_a_expected_goals": "Team A expected goals",
            "team_b_expected_goals": "Team B expected goals",
            "expected_total_goals": "Expected total goals",
            "team_a_win": "Team A win probability",
            "draw": "Draw probability",
            "team_b_win": "Team B win probability",
            "most_likely_score": "Most likely score",
            "top_5_scorelines": "Top 5 scorelines",
        }
    )

    st.dataframe(
        match_display,
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("### Group finish probabilities")
    st.plotly_chart(make_group_finish_chart(selected_group_finish), use_container_width=True)

    finish_table = selected_group_finish.copy()
    for column in GROUP_FINISH_COLUMNS:
        finish_table[column] = finish_table[column].map(percent)
    st.dataframe(
        finish_table[["team", *GROUP_FINISH_COLUMNS]],
        use_container_width=True,
        hide_index=True,
    )


def main() -> None:
    render_css()
    render_header()
    data = load_data()

    knockout_tab, podium_tab, group_tab = st.tabs(
        ["Most Likely Knockout Path", "Podium", "Group Predictions"]
    )

    with knockout_tab:
        render_knockout_tab(data)

    with podium_tab:
        render_podium_tab(data)

    with group_tab:
        render_group_predictions_tab(data)


if __name__ == "__main__":
    main()
