import argparse
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss
import pandas as pd
from src.featurize import load_matches_json, compute_team_rolling_features


def train(matches_json, model_out):
    df_matches = load_matches_json(matches_json)
    feats = compute_team_rolling_features(df_matches, n=5)
    # drop rows without target
    train_df = feats[feats['y'].notna()].copy()
    X = train_df[['home_last_pts','home_last_gd','home_last_matches','away_last_pts','away_last_gd','away_last_matches','home_is_favored_by_form']]
    y = train_df['y'].astype(int)
    # time-based split: sort by date
    train_df = train_df.sort_values('date')
    split_idx = int(len(train_df) * 0.7)
    X_train = X.iloc[:split_idx]
    y_train = y.iloc[:split_idx]
    X_test = X.iloc[split_idx:]
    y_test = y.iloc[split_idx:]

    base = LogisticRegression(multi_class='multinomial', max_iter=300)
    clf = CalibratedClassifierCV(base, method='isotonic', cv=3)
    clf.fit(X_train, y_train)
    preds = clf.predict_proba(X_test)
    ll = log_loss(y_test, preds)
    print('Log loss on test set:', ll)
    joblib.dump(clf, model_out)
    print('Saved model to', model_out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--matches', required=True)
    parser.add_argument('--model', required=True)
    args = parser.parse_args()
    train(args.matches, args.model)
