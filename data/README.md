# Data placement

The public code does not redistribute ShuttleSet or any processed match file. Obtain the dataset from its authors under the applicable terms and place the authorized processed file at:

```text
data/dataset.csv
```

The loader expects one row per stroke. Required fields include:

- `match_id`, `rally_id`, `set`, `ball_round`;
- `player`, `type`;
- `landing_x`, `landing_y`;
- `roundscore_A`, `roundscore_B`;
- `player_location_x`, `player_location_y`;
- `opponent_location_x`, `opponent_location_y`.

The preprocessing code performs factorization, training-only normalization and the within-match temporal 80/20 split. Do not commit `dataset.csv` or any other raw/processed data file to Git.
