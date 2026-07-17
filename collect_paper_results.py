"""Aggregate JSON evaluations and paired rally-bootstrap differences."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats


p = argparse.ArgumentParser()
p.add_argument('json_files', nargs='+')
p.add_argument('--bootstrap', type=int, default=10000)
p.add_argument('--seed', type=int, default=2026)
p.add_argument('--pairs', nargs='*', default=[],
               help='optional label pairs such as gaussian:grid; omit to skip bootstrap')
p.add_argument('--output-json')
args = p.parse_args()

records = []
for name in args.json_files:
    d = json.load(open(name))
    cfg = d['config']
    records.append({'file': name, 'label': cfg.get('experiment_label', Path(name).stem),
                    'seed': cfg.get('seed_value'), 'summary': d['summary'], 'rallies': d['rallies']})

metrics = ['shot_ce', 'shot_acc', 'shot_top3', 'area_mae', 'area_rmse',
           'region_logloss', 'region_brier', 'region_top1', 'region_top3']
groups = {}
for r in records:
    groups.setdefault(r['label'], []).append(r)

aggregate = {}
for label, rows in sorted(groups.items()):
    aggregate[label] = {'seeds': [r['seed'] for r in rows], 'n_seeds': len(rows), 'metrics': {}}
    for metric in metrics:
        x = np.array([r['summary'][metric] for r in rows], dtype=float)
        aggregate[label]['metrics'][metric] = {
            'mean': float(x.mean()), 'std': float(x.std(ddof=0)),
            'sem': float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else None}

# Paired rally bootstrap is computed for labels sharing a seed and rally IDs.
rng = np.random.default_rng(args.seed)
comparisons = []
seed_paired = []
requested_pairs = [tuple(x.split(':', 1)) for x in args.pairs]
for left, right in requested_pairs:
    if left not in groups or right not in groups:
        continue
    common_seeds = sorted(set(r['seed'] for r in groups[left]) & set(r['seed'] for r in groups[right]))
    seed_comp = {'left': left, 'right': right, 'n_seeds': len(common_seeds), 'metrics': {}}
    for metric in metrics:
        diffs = np.array([
            next(r for r in groups[left] if r['seed'] == seed)['summary'][metric]
            - next(r for r in groups[right] if r['seed'] == seed)['summary'][metric]
            for seed in common_seeds], dtype=float)
        if len(diffs) > 1:
            sem = stats.sem(diffs)
            half = stats.t.ppf(.975, len(diffs) - 1) * sem
            ci = [float(diffs.mean() - half), float(diffs.mean() + half)]
            pvalue = float(stats.ttest_rel(
                [next(r for r in groups[left] if r['seed'] == seed)['summary'][metric] for seed in common_seeds],
                [next(r for r in groups[right] if r['seed'] == seed)['summary'][metric] for seed in common_seeds]
            ).pvalue)
        else:
            ci, pvalue = None, None
        seed_comp['metrics'][metric] = {'left_minus_right': float(diffs.mean()),
                                        'ci95': ci, 'paired_t_pvalue': pvalue}
    seed_paired.append(seed_comp)
    for seed in common_seeds:
        a = next(r for r in groups[left] if r['seed'] == seed)
        b = next(r for r in groups[right] if r['seed'] == seed)
        ar = {x['rally_id']: x for x in a['rallies']}
        br = {x['rally_id']: x for x in b['rallies']}
        ids = sorted(set(ar) & set(br))
        if not ids:
            continue
        comp = {'left': left, 'right': right, 'seed': seed, 'n_rallies': len(ids), 'metrics': {}}
        for metric in ['shot_ce', 'shot_correct', 'shot_top3', 'abs_err', 'sq_err',
                       'region_logloss', 'region_brier', 'region_top1', 'region_top3']:
            av = np.array([ar[x][metric] for x in ids])
            bv = np.array([br[x][metric] for x in ids])
            counts = np.array([ar[x]['count'] for x in ids])
            samples = rng.integers(0, len(ids), size=(args.bootstrap, len(ids)))
            diff = ((av[samples] - bv[samples]).sum(1) / counts[samples].sum(1))
            point = float((av.sum() - bv.sum()) / counts.sum())
            comp['metrics'][metric] = {'left_minus_right': point,
                                       'ci95': [float(np.quantile(diff, .025)),
                                                float(np.quantile(diff, .975))]}
        comparisons.append(comp)

result = {'aggregate': aggregate, 'paired_seed_tests': seed_paired,
          'paired_bootstrap': comparisons}
print(json.dumps(result, indent=2, ensure_ascii=False))
if args.output_json:
    with open(args.output_json, 'w') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
