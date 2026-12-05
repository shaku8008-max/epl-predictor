"""Backfill neural network and linear goals predictions for matches already played.

These are made AFTER the matches, so they are not a live record. They go to their own
table (backfill_predictions) and never into the prediction history tables.

Each match day is predicted from matches played before that day only, and both models
were trained on seasons before LIVE_SEASON.

Run from ~/epl_webapp/epl-predictor:
    python src/backfill.py            writes data/predictions/backfill_predictions.csv
    python src/backfill.py --upload   also uploads it to Supabase
Run sql/backfill_predictions.sql in Supabase once before the first upload.
"""
import argparse
import contextlib
import io
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import download_data
from goals_linear import LinearGoalsModel
from nn_features import MATCHES_FILE, build_pairs
from nn_infer import GoalsPredictor
from train_final import LIVE_SEASON
from upload import OUT_DIR, Database, load_settings, read_rows

START_DATE = pd.Timestamp("2026-10-12")      # first fixture the Lean model predicted
GOALS_FILE = Path("models/goals_linear_v1.json")
OUT_NAME = "backfill_predictions.csv"
OUTCOMES = np.array(["H", "D", "A"])


def backfill(matches: pd.DataFrame) -> pd.DataFrame:
    """One row per model per match played on or after START_DATE."""
    nn = GoalsPredictor()
    linear = LinearGoalsModel.load(GOALS_FILE)
    models = {
        "nn": ("v1", nn.columns, nn.predict_probs),
        "goals": ("v1", linear.columns,
                  lambda inputs: linear.predict_probs(inputs[linear.columns].to_numpy(dtype=float))),
    }

    season = matches[matches["season"] == LIVE_SEASON]
    teams = sorted(set(season["home"]) | set(season["away"]))
    if len(teams) != 20:
        raise SystemExit(f"expected 20 teams this season, found {len(teams)}: {teams}")
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    frames = []
    for day, today in season[season["date"] >= START_DATE].groupby("date"):
        history = matches[matches["date"] < day]      # nothing from this day or later
        today = today.reset_index(drop=True)
        for key, (version, columns, predict) in models.items():
            inputs = build_pairs(history, today[["home", "away", "date"]], columns, teams)
            probs = predict(inputs)
            actual = today["result"].map({"H": 0, "D": 1, "A": 2}).to_numpy()

            out = today[["home", "away"]].copy()
            out.insert(0, "model_key", key)
            out["fixture_date"] = day.strftime("%Y-%m-%d")
            out["model_version"] = version
            out[["p_home", "p_draw", "p_away"]] = probs.round(4)
            out["home_goals"] = today["home_goals"].astype(int)
            out["away_goals"] = today["away_goals"].astype(int)
            out["result"] = today["result"]
            out["predicted_result"] = OUTCOMES[probs.argmax(axis=1)]
            out["correct"] = out["predicted_result"] == out["result"]
            out["log_loss"] = -np.log(np.clip(probs[np.arange(len(today)), actual], 1e-15, 1)).round(6)
            out["predicted_at"] = now                 # the real time, after the match
            frames.append(out)

    if not frames:
        raise SystemExit(f"no matches played since {START_DATE.date()}")
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upload", action="store_true", help="also upload to Supabase")
    parser.add_argument("--no-download", action="store_true", help="use the saved results file")
    args = parser.parse_args()

    if not args.no_download:
        with contextlib.redirect_stdout(io.StringIO()):
            download_data.main(2005, MATCHES_FILE)
    matches = pd.read_csv(MATCHES_FILE, parse_dates=["date"])
    matches = matches.sort_values("date", kind="stable").reset_index(drop=True)

    rows = backfill(matches)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows.to_csv(OUT_DIR / OUT_NAME, index=False)

    print(f"Matches {rows['fixture_date'].min()} to {rows['fixture_date'].max()}")
    summary = rows.groupby("model_key").agg(
        matches=("correct", "size"), correct=("correct", "sum"), log_loss=("log_loss", "mean"))
    print(summary.round(4).to_string())

    if args.upload:
        upload_rows = read_rows(OUT_NAME)
        Database(*load_settings()).upsert(
            "backfill_predictions", upload_rows, "model_key,home,away,fixture_date")
        print(f"Uploaded {len(upload_rows)} rows to backfill_predictions")


if __name__ == "__main__":
    main()
