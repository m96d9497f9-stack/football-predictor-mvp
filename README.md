# Football Predictor MVP

This repository contains a minimal MVP to predict pre-match probabilities for football matches using free data sources (football-data.org) and a simple baseline model.

Quick start

1. Set your football-data.org API key in the environment:

   export FOOTBALL_DATA_API_KEY="YOUR_KEY_HERE"

2. Install dependencies:

   pip install -r requirements.txt

3. Collect data (example: matches for one competition code):

   python src/collect.py --competition PL --output data/matches_PL.json

4. Create features and train model:

   python src/train.py --matches data/matches_PL.json --model models/model.joblib

5. Predict for a fixture (example):

   python src/predict.py --home "Arsenal" --away "Chelsea" --matches data/matches_PL.json --model models/model.joblib

Docker

A Dockerfile is included. To build and run interactively:

   docker build -t football-predictor-mvp .
   docker run --env FOOTBALL_DATA_API_KEY=$FOOTBALL_DATA_API_KEY -it football-predictor-mvp

Notes & warnings

- This MVP uses only free data and simple features. It is intended as a starting point.
- Respect terms of service for any scraped sources. football-data.org has usage limits and terms.
- Do not commit API keys to the repo. Use environment variables or GitHub Secrets.
