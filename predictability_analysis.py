"""Out-of-sample discrete baselines and empirical landing multimodality."""
import argparse
import json
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

import grid_utils


p = argparse.ArgumentParser()
p.add_argument('--data', default='data/dataset.csv')
p.add_argument('--grid-x', type=int, default=8)
p.add_argument('--grid-y', type=int, default=6)
p.add_argument('--min-target-index', type=int, default=5,
               help='zero-based target stroke index used by the current decoder protocol')
p.add_argument('--max-target-index', type=int, default=35,
               help='maximum zero-based target index after rally truncation')
p.add_argument('--min-context-count', type=int, default=30)
p.add_argument('--output-json', default='paper_results/predictability.json')
args = p.parse_args()

df = pd.read_csv(args.data)
shot_codes, shot_names = pd.factorize(df['type'])
df['shot_code'] = shot_codes
player_codes, _ = pd.factorize(df['player'])
df['player_code'] = player_codes
cfg = {'grid_x': args.grid_x, 'grid_y': args.grid_y}

ix = np.floor((df['landing_x'] - grid_utils.XMIN) /
              (grid_utils.XMAX - grid_utils.XMIN) * args.grid_x).clip(0, args.grid_x - 1).astype(int)
iy = np.floor((df['landing_y'] - grid_utils.YMIN) /
              (grid_utils.YMAX - grid_utils.YMIN) * args.grid_y).clip(0, args.grid_y - 1).astype(int)
df['cell'] = iy * args.grid_x + ix

train_ids, test_ids = [], []
for match_id in df['match_id'].unique():
    rallies = df.loc[df.match_id == match_id, 'rally_id'].unique()
    threshold = int(len(rallies) * .8)
    train_ids.extend(rallies[:threshold]); test_ids.extend(rallies[threshold:])


def examples(rally_ids, min_index):
    out = []
    for rid, r in df[df.rally_id.isin(rally_ids)].groupby('rally_id', sort=False):
        r = r.sort_values('ball_round')
        shots = r.shot_code.to_numpy(); players = r.player_code.to_numpy(); cells = r.cell.to_numpy()
        stop = min(len(r), args.max_target_index + 1)
        for j in range(max(1, min_index), stop):
            out.append({'rally_id': int(rid), 'target': int(shots[j]), 'landing': int(cells[j]),
                        'prev': int(shots[j - 1]),
                        'prev2': (int(shots[j - 2]), int(shots[j - 1])) if j >= 2 else (-1, int(shots[j - 1])),
                        'striker': int(players[j]), 'prev_cell': int(cells[j - 1])})
    return out


train = examples(train_ids, 1)
test = examples(test_ids, args.min_target_index)
C = len(shot_names)
global_counts = Counter(x['target'] for x in train)


def context(x, name):
    if name == 'majority': return ()
    if name == 'markov1': return (x['prev'],)
    if name == 'markov2': return x['prev2']
    if name == 'markov2_striker': return x['prev2'] + (x['striker'],)
    if name == 'markov2_zone': return x['prev2'] + (x['prev_cell'],)
    raise KeyError(name)


def evaluate(name):
    table = defaultdict(Counter)
    for x in train:
        table[context(x, name)][x['target']] += 1
    top1 = top3 = 0
    logloss = 0.0
    alpha = 1.0
    for x in test:
        counts = table.get(context(x, name), global_counts)
        arr = np.array([counts.get(i, 0) for i in range(C)], dtype=float)
        prob = (arr + alpha) / (arr.sum() + alpha * C)
        order = np.argsort(prob)[::-1]
        top1 += int(x['target'] == order[0]); top3 += int(x['target'] in order[:3])
        logloss -= np.log(prob[x['target']])
    n = len(test)
    return {'n': n, 'top1': top1 / n, 'top3': top3 / n, 'logloss': logloss / n}


baselines = {name: evaluate(name) for name in
             ['majority', 'markov1', 'markov2', 'markov2_striker', 'markov2_zone']}

# Landing distributions for observable contexts only. A context is called
# separated multimodal when its two most common cells each carry >=15% mass
# and their Manhattan distance is at least two cells.
landing_table = defaultdict(Counter)
for x in train:
    key = (x['prev'], x['striker'], x['prev_cell'])
    landing_table[key][x['landing']] += 1

eligible = multimodal = covered = multimodal_covered = 0
examples_out = []
for key, counts in landing_table.items():
    total = sum(counts.values())
    if total < args.min_context_count or len(counts) < 2:
        continue
    eligible += 1; covered += total
    top = counts.most_common(2)
    (a, ca), (b, cb) = top
    ax, ay = a % args.grid_x, a // args.grid_x
    bx, by = b % args.grid_x, b // args.grid_x
    separated = (ca / total >= .15 and cb / total >= .15 and
                 abs(ax - bx) + abs(ay - by) >= 2)
    if separated:
        multimodal += 1; multimodal_covered += total
        examples_out.append({'context': list(key), 'count': total,
                             'top_cells': [[a, ca / total], [b, cb / total]]})

result = {
    'data': {'matches': int(df.match_id.nunique()), 'rallies': int(df.rally_id.nunique()),
             'strokes': int(len(df)), 'test_targets': len(test),
             'minimum_target_index': args.min_target_index,
             'maximum_target_index': args.max_target_index},
    'shot_baselines': baselines,
    'empirical_landing_multimodality': {
        'definition': 'top two cells >=15% each and Manhattan separation >=2',
        'minimum_context_count': args.min_context_count,
        'eligible_contexts': eligible, 'multimodal_contexts': multimodal,
        'fraction_contexts': multimodal / eligible if eligible else 0,
        'training_targets_in_eligible_contexts': covered,
        'fraction_eligible_targets_in_multimodal_contexts': multimodal_covered / covered if covered else 0,
        'examples': sorted(examples_out, key=lambda x: -x['count'])[:20],
    }}
print(json.dumps(result, indent=2, ensure_ascii=False))
with open(args.output_json, 'w') as f:
    json.dump(result, f, indent=2, ensure_ascii=False)
