# Dunking with Data

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/bradyrpeterson/ds2023-dunking-with-data/HEAD?urlpath=voila%2Frender%2Fdunking-with-data.ipynb)

DS 2023 final project: an interactive dashboard on how NBA players and the game have changed since the 1996–97 season.

**Live dashboard:** https://mybinder.org/v2/gh/bradyrpeterson/ds2023-dunking-with-data/HEAD?urlpath=voila%2Frender%2Fdunking-with-data.ipynb
(The first launch after a push can take several minutes while Binder builds.)

## Questions

1. How has the role of the center changed?
2. At what age do players peak?
3. Which players have the most impact?
4. How has the style of winning teams changed?

## Files

| File | Purpose |
|---|---|
| `dunking-with-data.ipynb` | The dashboard notebook, served by Voilà |
| `data/processed/player_seasons.csv` | One row per player per season (built by `prep_data.py`) |
| `data/processed/team_seasons.csv` | One row per team per season (built by `prep_data.py`) |
| `prep_data.py` | Rebuilds the processed CSVs from the raw Kaggle files |
| `assets/fonts/` | Inter typeface (SIL Open Font License) used in the charts |
| `requirements.txt`, `runtime.txt` | The environment Binder builds |

## Data

["NBA Dataset: Box Scores and Stats (1947–Today)"](https://www.kaggle.com/datasets/eoinamoore/historical-nba-data-and-player-box-scores) by Eoin Moore on Kaggle. The raw files (about 1.8 GB) are not in this repo. To rebuild the processed data, download the dataset into `data/raw/` and run:

```
python prep_data.py
```

## Run locally

```
voila dunking-with-data.ipynb --show_tracebacks=True
```
