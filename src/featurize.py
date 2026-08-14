import pandas as pd
import numpy as np
from datetime import datetime


def load_matches_json(path):
    import json
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    # football-data.org v4 returns {'matches': [ ... ]}
    matches = data.get('matches', data)
    rows = []
    for m in matches:
        row = {
            'utcDate': m.get('utcDate'),
            'date': m.get('utcDate'),
            'competition': m.get('competition', {}).get('code') if isinstance(m.get('competition'), dict) else m.get('competition'),
            'homeTeam': m.get('homeTeam', {}).get('name') if isinstance(m.get('homeTeam'), dict) else m.get('homeTeam'),
            'awayTeam': m.get('awayTeam', {}).get('name') if isinstance(m.get('awayTeam'), dict) else m.get('awayTeam'),
            'homeScore': m.get('score', {}).get('fullTime', {}).get('home'),
            'awayScore': m.get('score', {}).get('fullTime', {}).get('away'),
            'status': m.get('status')
        }
        rows.append(row)
    df = pd.DataFrame(rows)
    df['date'] = pd.to_datetime(df['date'])
    return df.sort_values('date')


def points_from_score(home_goals, away_goals):
    if pd.isna(home_goals) or pd.isna(away_goals):
        return None, None
    if home_goals > away_goals:
        return 3, 0
    if home_goals < away_goals:
        return 0, 3
    return 1, 1


def compute_team_rolling_features(df, n=5):
    # For each match, compute last-n form stats for home and away team using past matches
    teams = pd.unique(df[['homeTeam', 'awayTeam']].values.ravel('K'))
    df = df.copy()
    df['home_points'] = df.apply(lambda r: points_from_score(r['homeScore'], r['awayScore'])[0], axis=1)
    df['away_points'] = df.apply(lambda r: points_from_score(r['homeScore'], r['awayScore'])[1], axis=1)

    # Build per-team history
    team_matches = {}
    for team in teams:
        team_df = df[(df['homeTeam'] == team) | (df['awayTeam'] == team)].copy()
        # create team perspective
        team_df['team'] = team
        # from team's perspective, goals for/against and points
        def gf(row):
            if row['homeTeam'] == team:
                return row['homeScore']
            return row['awayScore']
        def ga(row):
            if row['homeTeam'] == team:
                return row['awayScore']
            return row['homeScore']
        def pts(row):
            if row['homeTeam'] == team:
                return row['home_points']
            return row['away_points']
        team_df['gf'] = team_df.apply(gf, axis=1)
        team_df['ga'] = team_df.apply(ga, axis=1)
        team_df['pts'] = team_df.apply(pts, axis=1)
        team_matches[team] = team_df.sort_values('date')

    # Now compute features for each match using previous data
    feat_rows = []
    for idx, match in df.iterrows():
        match_date = match['date']
        home = match['homeTeam']
        away = match['awayTeam']
        def last_stats(team):
            hist = team_matches.get(team)
            if hist is None:
                return {'last_pts_sum': 0, 'last_gd_sum': 0, 'last_matches': 0}
            prev = hist[hist['date'] < match_date].tail(n)
            if prev.empty:
                return {'last_pts_sum': 0, 'last_gd_sum': 0, 'last_matches': 0}
            return {
                'last_pts_sum': int(prev['pts'].sum()),
                'last_gd_sum': int((prev['gf'] - prev['ga']).sum()),
                'last_matches': int(len(prev))
            }
        h = last_stats(home)
        a = last_stats(away)
        feat = {
            'date': match_date,
            'homeTeam': home,
            'awayTeam': away,
            'home_last_pts': h['last_pts_sum'],
            'home_last_gd': h['last_gd_sum'],
            'home_last_matches': h['last_matches'],
            'away_last_pts': a['last_pts_sum'],
            'away_last_gd': a['last_gd_sum'],
            'away_last_matches': a['last_matches'],
            'home_is_favored_by_form': int(h['last_pts_sum'] > a['last_pts_sum'])
        }
        # target
        if match['status'] == 'FINISHED' and not pd.isna(match['homeScore']):
            if match['homeScore'] > match['awayScore']:
                y = 0
            elif match['homeScore'] == match['awayScore']:
                y = 1
            else:
                y = 2
            feat['y'] = y
        else:
            feat['y'] = None
        feat_rows.append(feat)
    feats_df = pd.DataFrame(feat_rows)
    return feats_df


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--matches', required=True, help='Matches JSON from football-data.org')
    parser.add_argument('--out', required=True, help='Output CSV for features')
    args = parser.parse_args()

    df_matches = load_matches_json(args.matches)
    feats = compute_team_rolling_features(df_matches, n=5)
    feats.to_csv(args.out, index=False)
    print('Wrote features to', args.out)
