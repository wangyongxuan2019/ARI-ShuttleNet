"""Probability utilities for matched-grid evaluation.

Continuous Gaussian and MDN heads are integrated over every court cell with
Gauss--Legendre quadrature, then normalized conditional on an in-court landing.
This avoids treating a density evaluated at the cell centre as a cell mass.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

import grid_utils
import mdn_utils


def _quadrature_nodes(config, device, dtype, order=5):
    gx, gy = config['grid_x'], config['grid_y']
    roots, weights = np.polynomial.legendre.leggauss(order)
    roots = torch.as_tensor(roots, device=device, dtype=dtype)
    weights = torch.as_tensor(weights, device=device, dtype=dtype)

    dx = (grid_utils.XMAX - grid_utils.XMIN) / gx
    dy = (grid_utils.YMAX - grid_utils.YMIN) / gy
    idx = torch.arange(gx * gy, device=device)
    cx, cy = grid_utils.cell_to_xy(idx, config)
    cx, cy = cx.to(dtype), cy.to(dtype)

    qx = cx[:, None, None] + 0.5 * dx * roots[None, :, None]
    qy = cy[:, None, None] + 0.5 * dy * roots[None, None, :]
    qx = qx.expand(-1, order, order).reshape(-1)
    qy = qy.expand(-1, order, order).reshape(-1)
    logw = (torch.log(weights)[:, None] + torch.log(weights)[None, :]).reshape(-1)
    logw = logw.repeat(gx * gy) + math.log(dx * dy / 4.0)
    return qx, qy, logw, gx * gy, order * order


def gaussian_log_density(out, x, y):
    """Bivariate Gaussian log density at shared query points."""
    mux, muy = out[:, 0:1], out[:, 1:2]
    sx, sy = torch.exp(out[:, 2:3]), torch.exp(out[:, 3:4])
    corr = torch.tanh(out[:, 4:5])
    dx = (x[None, :] - mux) / sx
    dy = (y[None, :] - muy) / sy
    neg = torch.clamp(1.0 - corr.square(), min=1e-6)
    z = dx.square() + dy.square() - 2.0 * corr * dx * dy
    return (-math.log(2.0 * math.pi) - torch.log(sx) - torch.log(sy)
            - 0.5 * torch.log(neg) - z / (2.0 * neg))


def continuous_cell_log_probs(out, config, head, order=5):
    """Return log P(cell | landing is inside the evaluation court)."""
    qx, qy, logw, cells, qpc = _quadrature_nodes(
        config, out.device, out.dtype, order=order)
    if head == 'gaussian':
        logdens = gaussian_log_density(out, qx, qy)
    elif head == 'mdn':
        logdens = mdn_utils.mdn_cell_logits(out, config, qx, qy)
    else:
        raise ValueError(f'continuous integration is undefined for head={head}')
    logmass = torch.logsumexp(
        logdens.reshape(out.shape[0], cells, qpc)
        + logw.reshape(1, cells, qpc), dim=-1)
    return logmass - torch.logsumexp(logmass, dim=-1, keepdim=True)


def continuous_point_nll(out, x, y, config, head):
    if head == 'gaussian':
        return -gaussian_log_density(out, x, y).diagonal()
    if head == 'mdn':
        pi, mux, muy, lsx, lsy, corr = mdn_utils._split(out, config['mdn_k'])
        logpi = F.log_softmax(pi, dim=-1)
        logcomp = mdn_utils._log_comp(x, y, mux, muy, lsx, lsy, corr)
        return -torch.logsumexp(logpi + logcomp, dim=-1)
    raise ValueError(f'continuous NLL is undefined for head={head}')

