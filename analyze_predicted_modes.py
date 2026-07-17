"""Quantify whether learned landing heads actually emit separated modes."""
import argparse
import ast
import json
import math

import torch
import torch.nn.functional as F

from badmintoncleaner import prepare_dataset
from ShuttleNet.ShuttleNet import ShotGenEncoder, ShotGenPredictor
import mdn_utils
import grid_utils


p = argparse.ArgumentParser()
p.add_argument('model_path')
p.add_argument('--num-workers', type=int, default=0)
p.add_argument('--output-json')
args = p.parse_args()

path = args.model_path.rstrip('/') + '/'
config = ast.literal_eval(open(path + '1/config').readline())
config['num_workers'] = args.num_workers
torch.manual_seed(config['seed_value'])
_, _, _, total_test, config = prepare_dataset(config)
device = torch.device(f"cuda:{config['gpu_num']}" if torch.cuda.is_available() else 'cpu')
head = config.get('area_head', 'gaussian')
if head not in ('grid', 'gridoff', 'mdn'):
    raise SystemExit('mode analysis is defined for grid/gridoff/mdn heads')

enc, dec = ShotGenEncoder(config).to(device), ShotGenPredictor(config).to(device)
enc.load_state_dict(torch.load(path + '1/encoder', map_location=device))
dec.load_state_dict(torch.load(path + '1/decoder', map_location=device))
enc.eval(); dec.eval()
EL = config['encode_length']
effective = []
second_mass = []
separated = 0
n = 0

with torch.no_grad():
    for item in total_test[0]:
        bshot, bx, by, bpl = [item[i].to(device) for i in range(4)]
        tpl = item[7].to(device)
        ctx = item[10].to(device) if config.get('use_context', 0) else None
        pos = item[11].to(device) if config.get('use_pos', 0) else None
        elo, ega, egb = enc(bshot[:, :EL], bx[:, :EL], by[:, :EL], bpl[:, :EL],
                            input_context=ctx, input_pos=(pos[:, :EL] if pos is not None else None))
        out, _ = dec(bshot[:, EL:], bx[:, EL:], by[:, EL:], bpl[:, EL:], elo, ega, egb,
                     tpl[:, EL:], input_context=ctx,
                     input_pos=(pos[:, EL:] if pos is not None else None))
        out = out[bshot[:, EL:] != 0]
        if head == 'mdn':
            pi, mux, muy, _, _, _ = mdn_utils._split(out, config['mdn_k'])
            prob = F.softmax(pi, dim=-1)
            topv, topi = prob.topk(min(2, config['mdn_k']), dim=-1)
            ar = torch.arange(out.shape[0], device=device)
            dx = (mux[ar, topi[:, 0]] - mux[ar, topi[:, 1]]).abs()
            dy = (muy[ar, topi[:, 0]] - muy[ar, topi[:, 1]]).abs()
            cell_dx = (grid_utils.XMAX - grid_utils.XMIN) / 8
            cell_dy = (grid_utils.YMAX - grid_utils.YMIN) / 6
            sep = dx / cell_dx + dy / cell_dy
            separated += ((topv[:, 1] >= .10) & (sep >= 2)).sum().item()
        else:
            K = config['grid_x'] * config['grid_y']
            prob = F.softmax(out[:, :K], dim=-1)
            topv, topi = prob.topk(2, dim=-1)
            ax, ay = topi[:, 0] % config['grid_x'], topi[:, 0] // config['grid_x']
            bx_, by_ = topi[:, 1] % config['grid_x'], topi[:, 1] // config['grid_x']
            sep = (ax - bx_).abs() + (ay - by_).abs()
            separated += ((topv[:, 1] >= .05) & (sep >= 2)).sum().item()
        effective.extend(torch.exp(-(prob * torch.log(prob.clamp_min(1e-12))).sum(-1)).cpu().tolist())
        second_mass.extend(topv[:, 1].cpu().tolist())
        n += out.shape[0]

result = {'head': head, 'n': n, 'mean_effective_modes': sum(effective) / n,
          'median_effective_modes': float(torch.tensor(effective).median()),
          'mean_second_mode_mass': sum(second_mass) / n,
          'separated_mode_definition': ('second mixture weight >=0.10 and scaled Manhattan separation >=2'
                                        if head == 'mdn' else
                                        'second cell probability >=0.05 and Manhattan separation >=2'),
          'fraction_separated_multimodal': separated / n}
print(json.dumps(result, indent=2))
if args.output_json:
    with open(args.output_json, 'w') as f:
        json.dump(result, f, indent=2)
