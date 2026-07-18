# ARI-ShuttleNet

ARI-ShuttleNet is an architecture-level extension of ShuttleNet for next-stroke forecasting in badminton singles. It has two research components:

1. an alternating actor--reactor interaction backbone that exchanges roles after every stroke;
2. multimodal landing heads, implemented as a mixture density network (MDN) and court-grid classification with a within-cell offset.

The public code release contains only the model, training, evaluation and reproducibility utilities. Manuscripts, checkpoints, logs, processed data and paper figures are intentionally excluded.

## Repository contents

- `ShuttleNet/`: baseline encoder, decoder and training losses;
- `InteractionShuttleNet/`: alternating-role interaction backbone;
- `train.py`: model training entry point;
- `eval_teacher_forced.py`: deterministic one-step evaluation;
- `gradient_diagnostics.py`: shared-trunk gradient diagnostics;
- `grid_utils.py`, `mdn_utils.py`, `prob_utils.py`: landing heads and matched-cell probability evaluation;
- `badmintoncleaner.py`, `badmintondataset.py`: data loading and within-match temporal splitting;
- `run_paper_experiments.sh`: reproducibility commands for the main and control experiments;
- `data/README.md`: data placement and schema notes.

## Installation

Python 3.10 or newer is recommended. Install PyTorch for the target CPU/GPU environment first, then install the remaining dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch
pip install -r requirements.txt
```

The repository also provides `environment.yml` for Conda users.

## Data

The original ShuttleSet data are not redistributed in this repository. Follow `data/README.md` to place an authorized, processed copy at `data/dataset.csv`. The loader expects the stroke-level columns listed there, including rally identifiers, shot type, landing coordinates and player-position fields.

## Quick start

Train a baseline Grid+offset model:

```bash
python train.py \
  --output_folder_name model/example/ \
  --model_type ShuttleNet \
  --encode_length 4 --max_ball_round 35 \
  --shot_dim 32 --area_dim 32 --player_dim 32 --encode_dim 32 \
  --area_head gridoff --grid_x 8 --grid_y 6 \
  --area_loss_weight 1 --seed_value 42 --epochs 150 --num_workers 0
```

Train ARI-ShuttleNet with the MDN landing head:

```bash
python train.py \
  --output_folder_name model/interaction_mdn/ \
  --model_type InteractionShuttleNet \
  --encode_length 4 --max_ball_round 35 \
  --shot_dim 32 --area_dim 32 --player_dim 32 --encode_dim 32 \
  --area_head mdn --mdn_k 3 --use_pos 1 \
  --area_loss_weight 0.5 --seed_value 42 --epochs 150 --num_workers 0
```

Evaluate a trained model with matched $8\times6$ court-cell probabilities:

```bash
python eval_teacher_forced.py model/interaction_mdn/ \
  --grid-x 8 --grid-y 6 --decode expected \
  --num-workers 0 --output-json result.json
```

## Reproduce the controlled experiments

The following commands write checkpoints, metrics and logs to the ignored `paper_results/` directory:

```bash
bash run_paper_experiments.sh architecture
bash run_paper_experiments.sh architecture_controls
bash run_paper_experiments.sh collect
```

The default experiment uses five seeds (`42 1 2 3 4`). Override them when needed, for example:

```bash
SEEDS="42" WORKERS=0 bash run_paper_experiments.sh architecture
```

The evaluation is teacher-forced and reports Shot CE, Area MAE, Region Log Loss and Region Top-3. Continuous NLL is reported for Gaussian and MDN heads. See `--help` in each script for the available options.

## Citation and acknowledgement

This implementation builds on the ShuttleNet task and baseline. Please cite the ShuttleNet and ShuttleSet papers listed in the manuscript when using this code. The ARI-ShuttleNet citation record is provided in `CITATION.cff`.

## License

This repository is released under the MIT License; see `LICENSE`. The `ShuttleNet/` directory contains components derived from the CoachAI-Projects ShuttleNet implementation and retains the upstream attribution to Wei-Yao Wang. See `THIRD_PARTY_NOTICE.md` for the corresponding paper and license information.
