import argparse

from src.build_features import build_model_dataset
from src.clean_data import clean_match_data
from src.elo import build_elo_ratings
from src.predict_matches import predict_world_cup_matches
from src.simulate_tournament import run_monte_carlo_simulation
from src.train_model import train_poisson_model


DEFAULT_SIMULATIONS = 1000
DEFAULT_SEED = 42


def run_pipeline(n_simulations: int = DEFAULT_SIMULATIONS, seed: int = DEFAULT_SEED) -> None:
    """
    Run the full reproducibility pipeline from raw data to public outputs.

    This is optional for normal readers of the project. The repository should
    include precomputed files in data/outputs/ so users can inspect results
    without rerunning the Monte Carlo simulation.
    """
    print("World Cup 2026 prediction pipeline")
    print(f"Monte Carlo simulations: {n_simulations:,}")
    print(f"Random seed: {seed}")

    print("\n[1/6] Cleaning historical match data...")
    clean_match_data()

    print("\n[2/6] Building custom Elo ratings...")
    build_elo_ratings()

    print("\n[3/6] Building modelling features...")
    build_model_dataset()

    print("\n[4/6] Training Poisson regression model...")
    train_poisson_model()

    print("\n[5/6] Predicting World Cup group-stage matches...")
    predict_world_cup_matches()

    print("\n[6/6] Running static Monte Carlo tournament simulation...")
    run_monte_carlo_simulation(n_simulations=n_simulations, seed=seed)

    print("\nPipeline complete. Public outputs are in data/outputs/.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce the World Cup 2026 prediction and simulation outputs.",
    )
    parser.add_argument(
        "--simulations",
        type=int,
        default=DEFAULT_SIMULATIONS,
        help=f"Number of Monte Carlo tournament simulations to run. Default: {DEFAULT_SIMULATIONS}.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed used by the Monte Carlo simulation. Default: {DEFAULT_SEED}.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(n_simulations=args.simulations, seed=args.seed)

