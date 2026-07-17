"""
MDN(混合密度网络)落点头:K 分量混合二维高斯。头输出 6K 维 = [K 个混合权重 logits, K*(mux,muy,log_sx,log_sy,raw_corr)]。
- 损失:混合 NLL(log-sum-exp,reduction='sum',与其它头量纲一致)
- 点估计:混合均值 Σ_k π_k μ_k(最小化 MAE 的 MMSE 估计)
- 区域概率:在评测网格各格心处算混合密度 -> 归一化成类别分布(与高斯头同法,可比 region NLL/top-k)
"""
import math
import torch
import torch.nn.functional as F
import torch.distributions.multivariate_normal as torchdist


def _split(out, K):
    """out (..., 6K) -> pi(...,K), mux, muy, log_sx, log_sy, raw_corr (每个 ...,K)"""
    pi = out[..., :K]
    rest = out[..., K:].reshape(*out.shape[:-1], K, 5)
    mux, muy, lsx, lsy, rc = rest.unbind(-1)
    return pi, mux, muy, lsx, lsy, rc


def _log_comp(x, y, mux, muy, lsx, lsy, rc):
    """逐分量二维高斯对数密度。x,y: (...); mu..: (...,K) -> (...,K)"""
    sx, sy, corr = torch.exp(lsx), torch.exp(lsy), torch.tanh(rc)
    dx = (x.unsqueeze(-1) - mux) / sx
    dy = (y.unsqueeze(-1) - muy) / sy
    z = dx ** 2 + dy ** 2 - 2 * corr * dx * dy
    neg = torch.clamp(1 - corr ** 2, min=1e-6)
    return -math.log(2 * math.pi) - lsx - lsy - 0.5 * torch.log(neg) - z / (2 * neg)


def mdn_loss(out, gold_x, gold_y, config):
    K = config['mdn_k']
    pi, mux, muy, lsx, lsy, rc = _split(out, K)
    logpi = F.log_softmax(pi, dim=-1)
    logN = _log_comp(gold_x, gold_y, mux, muy, lsx, lsy, rc)         # (N,K)
    logp = torch.logsumexp(logpi + logN, dim=-1)                     # (N,)
    return -logp.sum()


def mdn_mean(out, config):
    """混合均值点估计 (N,2)。"""
    K = config['mdn_k']
    pi, mux, muy, lsx, lsy, rc = _split(out, K)
    w = F.softmax(pi, dim=-1)
    return torch.stack([(w * mux).sum(-1), (w * muy).sum(-1)], dim=-1)


def mdn_sample_xy(out, config):
    """按混合分布采样一个坐标 (1,2)(自回归 eval 用)。"""
    K = config['mdn_k']
    pi, mux, muy, lsx, lsy, rc = _split(out, K)                       # (1,K)
    k = F.softmax(pi, dim=-1).multinomial(1).squeeze(-1)              # (1,)
    ar = torch.arange(out.shape[0], device=out.device)
    mx, my = mux[ar, k], muy[ar, k]
    sx, sy, corr = torch.exp(lsx[ar, k]), torch.exp(lsy[ar, k]), torch.tanh(rc[ar, k])
    cov = torch.zeros(2, 2, device=out.device)
    cov[0, 0] = sx * sx; cov[0, 1] = corr * sx * sy; cov[1, 0] = corr * sx * sy; cov[1, 1] = sy * sy
    return torchdist.MultivariateNormal(torch.stack([mx, my], dim=-1), cov).sample()


def mdn_cell_logits(out, config, cx, cy):
    """各评测格心处的混合对数密度 (N, Kc)。cx,cy: (Kc,)"""
    K = config['mdn_k']
    pi, mux, muy, lsx, lsy, rc = _split(out, K)                       # (N,K)
    logpi = F.log_softmax(pi, dim=-1).unsqueeze(1)                    # (N,1,K)
    sx, sy, corr = torch.exp(lsx).unsqueeze(1), torch.exp(lsy).unsqueeze(1), torch.tanh(rc).unsqueeze(1)
    dx = (cx.view(1, -1, 1) - mux.unsqueeze(1)) / sx                  # (N,Kc,K)
    dy = (cy.view(1, -1, 1) - muy.unsqueeze(1)) / sy
    z = dx ** 2 + dy ** 2 - 2 * corr * dx * dy
    neg = torch.clamp(1 - corr ** 2, min=1e-6)
    logN = -math.log(2 * math.pi) - lsx.unsqueeze(1) - lsy.unsqueeze(1) - 0.5 * torch.log(neg) - z / (2 * neg)
    return torch.logsumexp(logpi + logN, dim=-1)                     # (N,Kc)
