import os
import requests
import json
import argparse

API_URL = "https://api.football-data.org/v4/competitions/{code}/matches"


def fetch_matches(competition_code, api_key, season=None):
    headers = {"X-Auth-Token": api_key}
    params = {}
    if season:
        params['season'] = season
    url = API_URL.format(code=competition_code)
    r = requests.get(url, headers=headers, params=params, timeout=30)
    r.raise_for_status()
    return r.json()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--competition', required=True, help='Competition code (e.g., PL, BL1, PD)')
    parser.add_argument('--season', required=False, help='Season year (e.g., 2024)')
    parser.add_argument('--output', required=True, help='Output JSON file')
    args = parser.parse_args()

    api_key = os.getenv('FOOTBALL_DATA_API_KEY')
    if not api_key:
        raise SystemExit('Set FOOTBALL_DATA_API_KEY environment variable')

    data = fetch_matches(args.competition, api_key, args.season)
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f'Wrote matches to {args.output}')
