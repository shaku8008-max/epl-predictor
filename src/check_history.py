import pandas as pd

hist = pd.read_csv("data/processed/matches_2005.csv", parse_dates=["date"])
feat = pd.read_csv("data/processed/features.csv", parse_dates=["date"])

print("history columns:", hist.columns.tolist())
print("history rows:", len(hist), "| dates:", hist["date"].min().date(), "to", hist["date"].max().date())
print(hist.head(3).to_string())

hist_teams = set(hist["home"]) | set(hist["away"])
feat_teams = set(feat["home"]) | set(feat["away"])
print("\nteams in features.csv but missing from history:", sorted(feat_teams - hist_teams))
print("teams only in history (old clubs, fine):", len(hist_teams - feat_teams))

overlap = hist[hist["date"] >= feat["date"].min()]
print("\nhistory rows from", feat["date"].min().date(), "on:", len(overlap), "| features.csv rows:", len(feat))