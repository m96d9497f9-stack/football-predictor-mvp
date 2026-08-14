import argparse
import joblib
import pandas as pd
from src.featurize import load_matches_json, compute_team_rolling_features


def predict(home, away, matches_json, model_path):
    model = joblib.load(model_path)
    df_matches = load_matches_json(matches_json)
    feats = compute_team_rolling_features(df_matches, n=5)
    # find the row matching home/away with no target (future fixture)
    candidate = feats[(feats['homeTeam']==home) & (feats['awayTeam']==away) & (feats['y'].isna())]
    if candidate.empty:
        # try any date
        candidate = feats[(feats['homeTeam']==home) & (feats['awayTeam']==away)].tail(1)
        if candidate.empty:
            raise SystemExit('Fixture not found in matches data')
    X = candidate[['home_last_pts','home_last_gd','home_last_matches','away_last_pts','away_last_gd','away_last_matches','home_is_favored_by_form']]
    probs = model.predict_proba(X)[0]
    return probs

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--home', required=True)
    parser.add_argument('--away', required=True)
    parser.add_argument('--matches', required=True)
    parser.add_argument('--model', required=True)
    args = parser.parse_args()
    probs = predict(args.home, args.away, args.matches, args.model)
    print('Probabilities (home, draw, away):', probs)
