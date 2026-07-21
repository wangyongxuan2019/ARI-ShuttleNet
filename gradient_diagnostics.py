"""Measure interaction between shot and landing gradients on the shared trunk."""
import argparse
import ast
import json
import math

import torch
import torch.nn as nn

# cuDNN's fused RNN backward raises `RuntimeError: unordered_map::at` when we take
# torch.autograd.grad w.r.t. only a subset of parameters with retain_graph=True
# (as we do below to split shot vs. landing gradients). The native RNN kernel has
# no such restriction and yields identical gradients, so disable cuDNN here. This
# only affects RNN-based backbones (e.g. GenericShuttleNet's GRU); it is a no-op
# for the attention-based ShuttleNet family. Cost is negligible (5 batches).
torch.backends.cudnn.enabled = False

from badmintoncleaner import prepare_dataset
from model_factory import shuttle_model_classes
from ShuttleNet.ShuttleNet_runner import Gaussian2D_loss
from grid_utils import grid_loss, hybrid_loss
from mdn_utils import mdn_loss


def area_loss(out, x, y, config):
    head = config.get('area_head', 'gaussian')
    if head == 'grid':
        return grid_loss(out, x, y, config)
    if head == 'gridoff':
        return hybrid_loss(out, x, y, config, config.get('grid_lambda', 1.0))
    if head == 'mdn':
        return mdn_loss(out, x, y, config)
    return Gaussian2D_loss(out, torch.stack([x, y], dim=-1).float())


def grad_vector(loss, params, retain_graph):
    grads = torch.autograd.grad(loss, params, retain_graph=retain_graph, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1)
                      for p, g in zip(params, grads)])


p = argparse.ArgumentParser()
p.add_argument('model_path')
p.add_argument('--batches', type=int, default=5)
p.add_argument('--output-json')
p.add_argument('--num-workers', type=int, default=0)
args = p.parse_args()

path = args.model_path.rstrip('/') + '/'
config = ast.literal_eval(open(path + '1/config').readline())
config['num_workers'] = args.num_workers
torch.manual_seed(config['seed_value'])
_, total_train, _, _, config = prepare_dataset(config)
device = torch.device(f"cuda:{config['gpu_num']}" if torch.cuda.is_available() else 'cpu')
ShotGenEncoder, ShotGenPredictor = shuttle_model_classes(config)
enc, dec = ShotGenEncoder(config).to(device), ShotGenPredictor(config).to(device)
enc.load_state_dict(torch.load(path + '1/encoder', map_location=device))
dec.load_state_dict(torch.load(path + '1/decoder', map_location=device))
enc.train(); dec.train()
criterion = nn.CrossEntropyLoss(ignore_index=0, reduction='sum')
EL = config['encode_length']

# Exclude the task-specific linear heads. Tied embeddings are represented once.
shared = []
seen = set()
for module in [enc, dec.shotgen_decoder, dec.player_embedding]:
    for param in module.parameters():
        if param.requires_grad and id(param) not in seen:
            seen.add(id(param)); shared.append(param)

records = []
for batch_idx, item in enumerate(total_train[0]):
    if batch_idx >= args.batches:
        break
    bshot, bx, by, bpl = [item[i].to(device) for i in range(4)]
    tshot, tx, ty, tpl = [item[i].to(device) for i in range(4, 8)]
    ctx = item[10].to(device) if config.get('use_context', 0) else None
    pos = item[11].to(device) if config.get('use_pos', 0) else None
    elo, ega, egb = enc(bshot[:, :EL], bx[:, :EL], by[:, :EL], bpl[:, :EL],
                        input_context=ctx, input_pos=(pos[:, :EL] if pos is not None else None))
    oxy, osh = dec(bshot[:, EL:], bx[:, EL:], by[:, EL:], bpl[:, EL:], elo, ega, egb,
                   tpl[:, EL:], input_context=ctx,
                   input_pos=(pos[:, EL:] if pos is not None else None))
    mask = bshot[:, EL:] != 0
    oxy, osh = oxy[mask], osh[mask]
    gx, gy, ts = tx[:, EL:][mask], ty[:, EL:][mask], tshot[:, EL:][mask]
    count = max(int(ts.numel()), 1)
    lshot = criterion(osh, ts) / count
    larea = area_loss(oxy, gx, gy, config) / count
    gshot = grad_vector(lshot, shared, retain_graph=True)
    garea = grad_vector(config.get('area_loss_weight', 1.0) * larea, shared, retain_graph=False)
    ns, na = gshot.norm(), garea.norm()
    cosine = float(torch.dot(gshot, garea) / (ns * na + 1e-12)) if na > 0 else None
    records.append({'batch': batch_idx, 'count': count, 'shot_loss': float(lshot.item()),
                    'area_loss': float(larea.item()), 'shot_grad_norm': float(ns.item()),
                    'area_grad_norm': float(na.item()), 'grad_norm_ratio': float((na / (ns + 1e-12)).item()),
                    'cosine': cosine})


def mean(key):
    vals = [r[key] for r in records if r[key] is not None]
    return sum(vals) / len(vals) if vals else None


summary = {k: mean(k) for k in ['shot_loss', 'area_loss', 'shot_grad_norm', 'area_grad_norm',
                                 'grad_norm_ratio', 'cosine']}
summary.update({'head': config.get('area_head', 'gaussian'),
                'area_loss_weight': config.get('area_loss_weight', 1.0),
                'detach_area_trunk': config.get('detach_area_trunk', 0),
                'batches': len(records)})
print(json.dumps(summary, ensure_ascii=False))
if args.output_json:
    with open(args.output_json, 'w') as f:
        json.dump({'model_path': path, 'config': config, 'summary': summary, 'batches': records},
                  f, indent=2, ensure_ascii=False)
