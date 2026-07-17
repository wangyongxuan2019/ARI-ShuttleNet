"""Deterministic one-step (teacher-forced) evaluation.

Continuous heads are integrated over a matched evaluation grid. The reported
region log loss is therefore a categorical proper score conditional on an
in-court landing, rather than a centre-density approximation.
"""
import argparse
import ast
import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from badmintoncleaner import prepare_dataset
from model_factory import shuttle_model_classes
import grid_utils
import mdn_utils
import prob_utils


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument('model_path')
    p.add_argument('--grid-x', type=int, default=int(os.environ.get('GRID_EVAL_X', 8)))
    p.add_argument('--grid-y', type=int, default=int(os.environ.get('GRID_EVAL_Y', 6)))
    p.add_argument('--decode', choices=['argmax', 'expected'],
                   default=os.environ.get('GRID_DECODE', 'expected'))
    p.add_argument('--quadrature', type=int, default=5)
    p.add_argument('--output-json')
    p.add_argument('--num-workers', type=int, default=int(os.environ.get('NUM_WORKERS', 0)))
    return p.parse_args()


args = arguments()
model_path = args.model_path.rstrip('/') + '/'
config = ast.literal_eval(open(model_path + '1/config').readline())
config['num_workers'] = args.num_workers
torch.manual_seed(config['seed_value'])
matches, _, _, total_test, config = prepare_dataset(config)
device = torch.device(f"cuda:{config['gpu_num']}" if torch.cuda.is_available() else 'cpu')

EL = config['encode_length']
head = config.get('area_head', 'gaussian')
use_ctx = config.get('use_context', 0)
use_pos = config.get('use_pos', 0)
if head in ('gaussian', 'mdn'):
    config['grid_x'], config['grid_y'] = args.grid_x, args.grid_y
K = config['grid_x'] * config['grid_y']

ShotGenEncoder, ShotGenPredictor = shuttle_model_classes(config)
enc, dec = ShotGenEncoder(config).to(device), ShotGenPredictor(config).to(device)
enc.load_state_dict(torch.load(model_path + '1/encoder', map_location=device))
dec.load_state_dict(torch.load(model_path + '1/decoder', map_location=device))
enc.eval(); dec.eval()
ce = nn.CrossEntropyLoss(ignore_index=0, reduction='none')


def point_and_dist(out):
    if head == 'gaussian':
        return out[:, :2], prob_utils.continuous_cell_log_probs(
            out, config, head, order=args.quadrature)
    if head == 'mdn':
        return mdn_utils.mdn_mean(out, config), prob_utils.continuous_cell_log_probs(
            out, config, head, order=args.quadrature)
    logits = out[:, :K]
    prob = F.softmax(logits, dim=-1)
    if args.decode == 'expected':
        idx = torch.arange(K, device=out.device)
        cx, cy = grid_utils.cell_to_xy(idx, config)
        base = torch.stack([(prob * cx).sum(-1), (prob * cy).sum(-1)], dim=-1)
    else:
        cx, cy = grid_utils.cell_to_xy(prob.argmax(-1), config)
        base = torch.stack([cx, cy], dim=-1)
    if head == 'gridoff':
        base = base + out[:, K:K + 2]
    return base, F.log_softmax(logits, dim=-1)


totals = {k: 0.0 for k in ['shot_ce', 'shot_correct', 'shot_top3', 'abs_err', 'sq_err',
                            'region_logloss', 'region_brier', 'region_top1', 'region_top3',
                            'continuous_nll', 'count']}
rally_records = []
rally_ids = total_test[0].dataset.rally_ids
rally_cursor = 0

with torch.no_grad():
    for item in total_test[0]:
        bshot, bx, by, bpl = [item[i].to(device) for i in range(4)]
        tshot, tx, ty, tpl = [item[i].to(device) for i in range(4, 8)]
        ctx = item[10].to(device) if use_ctx else None
        pos = item[11].to(device) if use_pos else None

        elo, ega, egb = enc(bshot[:, :EL], bx[:, :EL], by[:, :EL], bpl[:, :EL],
                            input_context=ctx,
                            input_pos=(pos[:, :EL] if pos is not None else None))
        out_xy, out_shot = dec(bshot[:, EL:], bx[:, EL:], by[:, EL:], bpl[:, EL:],
                               elo, ega, egb, tpl[:, EL:], input_context=ctx,
                               input_pos=(pos[:, EL:] if pos is not None else None))

        for row in range(bshot.shape[0]):
            mask = bshot[row, EL:] != 0
            oxy, osh = out_xy[row, mask], out_shot[row, mask]
            gx, gy = tx[row, EL:][mask], ty[row, EL:][mask]
            ts = tshot[row, EL:][mask]
            pxy, logp = point_and_dist(oxy)
            prob = logp.exp()
            gold = torch.stack([gx, gy], dim=-1).float()
            truecell = grid_utils.xy_to_cell(gx, gy, config)
            ar = torch.arange(ts.shape[0], device=device)
            onehot = F.one_hot(truecell, K).to(prob.dtype)

            rec = {
                'rally_id': int(rally_ids[rally_cursor]),
                'count': int(ts.numel()),
                'shot_ce': float(ce(osh, ts).sum().item()),
                'shot_correct': float((osh.argmax(-1) == ts).sum().item()),
                'shot_top3': float((osh.topk(3, dim=-1).indices == ts[:, None]).any(-1).sum().item()),
                'abs_err': float((pxy - gold).abs().sum().item()),
                'sq_err': float((pxy - gold).square().sum().item()),
                'region_logloss': float((-logp[ar, truecell]).sum().item()),
                'region_brier': float((prob - onehot).square().sum(-1).sum().item()),
                'region_top1': float((logp.argmax(-1) == truecell).sum().item()),
                'region_top3': float((logp.topk(3, dim=-1).indices == truecell[:, None]).any(-1).sum().item()),
                'continuous_nll': None,
            }
            if head in ('gaussian', 'mdn'):
                rec['continuous_nll'] = float(prob_utils.continuous_point_nll(
                    oxy, gx, gy, config, head).sum().item())
            for key in totals:
                if key == 'continuous_nll':
                    if rec[key] is not None:
                        totals[key] += rec[key]
                elif key in rec:
                    totals[key] += rec[key]
            rally_records.append(rec)
            rally_cursor += 1

n = totals['count']
summary = {
    'n': int(n),
    'shot_ce': totals['shot_ce'] / n,
    'shot_acc': totals['shot_correct'] / n,
    'shot_top3': totals['shot_top3'] / n,
    'area_mae': totals['abs_err'] / n,
    'area_rmse': math.sqrt(totals['sq_err'] / n),
    'region_logloss': totals['region_logloss'] / n,
    'region_brier': totals['region_brier'] / n,
    'region_top1': totals['region_top1'] / n,
    'region_top3': totals['region_top3'] / n,
    'continuous_nll': totals['continuous_nll'] / n if head in ('gaussian', 'mdn') else None,
}
tag = f"{head}/{args.decode}" if head != 'gaussian' else 'gaussian'
gxy = f"{config['grid_x']}x{config['grid_y']}"
print(f"{tag:16s} {gxy:6s} n={n:.0f} ShotCE={summary['shot_ce']:.4f} "
      f"ShotAcc={summary['shot_acc']:.4f} ShotTop3={summary['shot_top3']:.4f} "
      f"AreaMAE={summary['area_mae']:.4f} AreaRMSE={summary['area_rmse']:.4f} | "
      f"regLogLoss={summary['region_logloss']:.4f} Brier={summary['region_brier']:.4f} "
      f"top1={summary['region_top1']:.4f} top3={summary['region_top3']:.4f} "
      f"contNLL={summary['continuous_nll'] if summary['continuous_nll'] is not None else 'NA'}")

if args.output_json:
    payload = {
        'model_path': model_path,
        'config': config,
        'evaluation': {'grid_x': config['grid_x'], 'grid_y': config['grid_y'],
                       'decode': args.decode, 'quadrature': args.quadrature,
                       'region_probability': 'Gauss-Legendre cell integration, conditioned in-court'},
        'summary': summary,
        'rallies': rally_records,
    }
    with open(args.output_json, 'w') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
