import numpy as np
import pandas as pd
from scipy.stats import poisson


def score_probability_matrix(lambda_a: float, lambda_b: float, max_goals: int = 10) -> pd.DataFrame:
    """
    Create a score probability matrix using two expected goals values.

    Rows represent Team A goals.
    Columns represent Team B goals.

    Example:
    matrix.loc[2, 1] = probability that Team A wins 2 to 1.
    """

    if lambda_a < 0 or lambda_b < 0:
        raise ValueError("Expected goals must be non negative.")

    goals = range(max_goals + 1)

    matrix = np.zeros((max_goals + 1, max_goals + 1))

    for goals_a in goals:
        for goals_b in goals:
            matrix[goals_a, goals_b] = (
                poisson.pmf(goals_a, lambda_a)
                * poisson.pmf(goals_b, lambda_b)
            )

    # Normalise because we cut off at max_goals
    matrix = matrix / matrix.sum()

    matrix_df = pd.DataFrame(
        matrix,
        index=goals,
        columns=goals,
    )

    return matrix_df


def match_result_probabilities(score_matrix: pd.DataFrame) -> dict:
    """
    Calculate Team A win, draw, and Team B win probabilities
    from the score probability matrix.
    """

    matrix = score_matrix.values

    team_a_win = np.tril(matrix, -1).sum()
    draw = np.trace(matrix)
    team_b_win = np.triu(matrix, 1).sum()

    return {
        "p_team_a_win": team_a_win,
        "p_draw": draw,
        "p_team_b_win": team_b_win,
    }


def top_scorelines(score_matrix: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """
    Return the top n most likely scorelines.

    Output columns:
    team_a_goals
    team_b_goals
    scoreline
    probability
    """

    rows = []

    for goals_a in score_matrix.index:
        for goals_b in score_matrix.columns:
            probability = score_matrix.loc[goals_a, goals_b]

            rows.append(
                {
                    "team_a_goals": int(goals_a),
                    "team_b_goals": int(goals_b),
                    "scoreline": f"{int(goals_a)}-{int(goals_b)}",
                    "probability": probability,
                }
            )

    scorelines_df = pd.DataFrame(rows)

    scorelines_df = scorelines_df.sort_values(
        "probability",
        ascending=False,
    ).head(n).reset_index(drop=True)

    return scorelines_df


def over_under_probability(score_matrix: pd.DataFrame, line: float = 2.5) -> dict:
    """
    Calculate over and under total goals probability.

    Example:
    line = 2.5
    Over 2.5 means total goals >= 3.
    Under 2.5 means total goals <= 2.
    """

    over_probability = 0.0
    under_probability = 0.0

    for goals_a in score_matrix.index:
        for goals_b in score_matrix.columns:
            total_goals = goals_a + goals_b
            probability = score_matrix.loc[goals_a, goals_b]

            if total_goals > line:
                over_probability += probability
            else:
                under_probability += probability

    return {
        f"p_over_{str(line).replace('.', '_')}": over_probability,
        f"p_under_{str(line).replace('.', '_')}": under_probability,
    }


def both_teams_to_score_probability(score_matrix: pd.DataFrame) -> dict:
    """
    Calculate probability that both teams score at least one goal.
    """

    probability = 0.0

    for goals_a in score_matrix.index:
        for goals_b in score_matrix.columns:
            if goals_a > 0 and goals_b > 0:
                probability += score_matrix.loc[goals_a, goals_b]

    return {
        "p_both_teams_score": probability,
    }


def expected_total_goals(lambda_a: float, lambda_b: float) -> float:
    """
    Calculate expected total goals.
    """

    return lambda_a + lambda_b


def most_likely_score(score_matrix: pd.DataFrame) -> str:
    """
    Return the single most likely scoreline.
    """

    top = top_scorelines(score_matrix, n=1)

    return top.loc[0, "scoreline"]


def sample_scoreline(score_matrix: pd.DataFrame, random_state: int | None = None) -> tuple[int, int]:
    """
    Sample one scoreline from the score probability matrix.

    This is useful for Monte Carlo simulation.

    Returns:
    team_a_goals, team_b_goals
    """

    rng = np.random.default_rng(random_state)

    matrix = score_matrix.values
    flat_probabilities = matrix.flatten()

    chosen_index = rng.choice(
        len(flat_probabilities),
        p=flat_probabilities,
    )

    num_columns = matrix.shape[1]

    team_a_goals = chosen_index // num_columns
    team_b_goals = chosen_index % num_columns

    return int(team_a_goals), int(team_b_goals)


def full_match_probabilities(
    lambda_a: float,
    lambda_b: float,
    max_goals: int = 10,
    top_n: int = 5,
) -> dict:
    """
    Main helper function.

    Takes expected goals for Team A and Team B, then returns
    all useful match probabilities.
    """

    matrix = score_probability_matrix(
        lambda_a=lambda_a,
        lambda_b=lambda_b,
        max_goals=max_goals,
    )

    result_probs = match_result_probabilities(matrix)
    over_under_probs = over_under_probability(matrix, line=2.5)
    btts_prob = both_teams_to_score_probability(matrix)

    top_scores = top_scorelines(matrix, n=top_n)

    output = {
        "lambda_a": lambda_a,
        "lambda_b": lambda_b,
        "expected_total_goals": expected_total_goals(lambda_a, lambda_b),
        "most_likely_score": most_likely_score(matrix),
        **result_probs,
        **over_under_probs,
        **btts_prob,
        "top_scorelines": top_scores,
        "score_matrix": matrix,
    }

    return output


if __name__ == "__main__":
    # Simple test example
    lambda_a = 1.6
    lambda_b = 1.1

    probabilities = full_match_probabilities(lambda_a, lambda_b)

    print("Match probabilities")
    print(f"Team A win: {probabilities['p_team_a_win']:.2%}")
    print(f"Draw: {probabilities['p_draw']:.2%}")
    print(f"Team B win: {probabilities['p_team_b_win']:.2%}")

    print("\nMost likely score:")
    print(probabilities["most_likely_score"])

    print("\nTop scorelines:")
    print(probabilities["top_scorelines"].to_string(index=False))

    print("\nSampled scoreline:")
    print(sample_scoreline(probabilities["score_matrix"]))