# World Cup 2026 Prediction and Monte Carlo Simulator

This project predicts 2026 FIFA World Cup match outcomes and simulates the tournament using historical international results, custom Elo ratings, FIFA ranking points, recent form features, a Poisson regression model, and a static Monte Carlo simulation.

The main public outputs are precomputed CSV and PNG files in `data/outputs/`. Readers can inspect those results directly without rerunning the full modelling and simulation pipeline.

## Motivation

World Cup forecasts are easiest to understand when the modelling steps are transparent. This project keeps the pipeline explicit: clean historical matches, build team strength features, train a goal model, convert expected goals into match probabilities, and simulate the tournament many times to estimate advancement and champion probabilities.

The output is probabilistic. It is meant for analysis and learning, not betting advice.

## Project Structure

```text
.
|-- data/
|   |-- raw/          # Required source CSV files
|   |-- processed/    # Generated intermediate CSV files, ignored by Git
|   `-- outputs/      # Public precomputed results
|-- models/           # Generated model artifacts
|-- src/              # Pipeline modules
|-- run_pipeline.py   # Optional reproducibility runner
|-- requirements.txt
`-- README.md
```

## Frontend Dashboard

A simple Streamlit dashboard is available at `app/streamlit_app.py`. It reads the precomputed files in `data/outputs/` and has two tabs:

- `Most Likely Knockout`: renders the saved knockout bracket from `sample_knockout_results.csv`.
- `Group Tables`: shows the saved predicted group tables; selecting a group reveals predicted match scores, with hover cards for result and goal probabilities.

Run it locally with:

```bash
streamlit run app/streamlit_app.py
```

## Pipeline

```text
Raw match data and 2026 inputs
        |
        v
Clean historical results and live results
        |
        v
Build custom Elo ratings
        |
        v
Create team form and model features
        |
        v
Train Poisson regression goal model
        |
        v
Predict 2026 group-stage match probabilities
        |
        v
Run static Monte Carlo tournament simulation
        |
        v
CSV and PNG outputs in data/outputs/
```

The same flow can be reproduced with:

```bash
python run_pipeline.py
```

For a faster test run:

```bash
python run_pipeline.py --simulations 100
```

## Data

Expected raw files live in `data/raw/`:

| File | Purpose |
| --- | --- |
| `all_matches.csv` | Historical international match results used for cleaning, Elo, form, and model training |
| `group_fixtures_2026.csv` | 2026 group-stage fixtures |
| `groups_2026.csv` | 2026 group assignments |
| `fifa_rankings_2026.csv` | FIFA ranking points used as a strength adjustment |
| `knockout_template_2026.csv` | Knockout bracket slot template |
| `third_place_mapping_2026.csv` | Third-place mapping reference, if available |
| `third_place_slot_pools_2026.csv` | Slot pool reference for third-place qualification |
| `live_results.csv` | Optional future file for adding live World Cup results |

The historical dataset in `all_matches.csv` may have licensing or redistribution constraints depending on its source. If you clone this project and the file is absent, place a compatible historical international match results dataset at `data/raw/all_matches.csv` with the required columns used by `src/clean_data.py`.

## Feature Engineering

The model uses team-level features built from historical international results:

- Custom Elo ratings, with match importance controlled by tournament type.
- Recent form from rolling goals, goal difference, win rate, and draw rate over the last 5 and 10 matches.
- FIFA ranking points converted onto an Elo-like scale and blended with the custom Elo rating.
- Host advantage flags for the United States, Mexico, and Canada where fixture country context supports it.

The generated intermediate files are written to `data/processed/` and are ignored by Git because they can be recreated from the pipeline.

## Model

The model is a Poisson regression that predicts expected goals for each team in a match. Each fixture is represented twice, once from each team's attacking perspective.

Predicted expected goals are converted into a scoreline probability matrix using independent Poisson distributions. From that matrix, the project derives:

- Team A win probability
- Draw probability
- Team B win probability
- Most likely score
- Top scorelines
- Over/under 2.5 goals
- Both teams to score

## Monte Carlo Simulation

The tournament simulation is static:

- Match probabilities are generated before the simulation.
- Elo ratings and form do not update inside individual simulation runs.
- Group-stage draws are allowed.
- The top two teams in each group qualify.
- The best eight third-placed teams also qualify.
- Knockout matches are resolved with win probabilities derived from scoreline probabilities, including an extra-time and penalties approximation for draws.

The current knockout third-place slot resolution supports simplified pool-based mapping. If the official FIFA Annex C mapping is fully implemented later, that should replace the simplified fallback.

## Public Outputs

Final outputs are stored in `data/outputs/`:

| File | Meaning |
| --- | --- |
| `match_predictions.csv` | Predicted expected goals, result probabilities, and scoreline summaries for group-stage fixtures |
| `champion_probabilities.csv` | Estimated tournament winner probabilities |
| `advancement_probabilities.csv` | Estimated probabilities for reaching each tournament stage |
| `group_finish_probabilities.csv` | Estimated probabilities of finishing 1st, 2nd, 3rd, or 4th in the group |
| `champion_probabilities.png` | Bar chart of top champion probabilities |
| `simulation_results.csv` | Per-simulation champion, runner-up, and third-place group usage |
| `model_metrics.csv` | Validation metrics from Poisson regression tuning |

Sample/debug outputs may also appear in `data/outputs/` when individual simulation scripts are run.

## Reproducing Results

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the full pipeline:

```bash
python run_pipeline.py --simulations 1000
```

Increase `--simulations` for more stable probabilities. Larger runs take longer but reduce Monte Carlo noise.

## Limitations

- Probabilities are static within each simulation and do not update after simulated match results.
- Third-place knockout mapping is simplified if the official FIFA Annex C mapping is not fully implemented.
- The model does not use player-level injuries, squads, tactical matchups, travel, rest, or team-sheet information.
- Historical performance and rankings cannot fully capture tournament-specific uncertainty.
- Results are probabilistic estimates and are not betting advice.

## Future Improvements

- Implement the official third-place mapping once the final FIFA bracket rules are available.
- Dynamically update Elo ratings during live World Cup runs.
- Add a frontend dashboard for browsing match and tournament probabilities.
- Cache knockout matchup predictions more explicitly.
- Test more advanced models, including hierarchical, Dixon-Coles, gradient boosting, or Bayesian approaches.
