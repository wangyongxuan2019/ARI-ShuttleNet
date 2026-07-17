"""
网格落点头工具:把连续落点 (标准化 landing_x/y) 离散成 grid_x * grid_y 个格子,
预测格子概率 (分类),推理时取"格心"还原成坐标 -> 可与高斯头在同一 MAE 指标上比较。
坐标是标准化后的 (cleaner 里 x=(px-175)/82, y=(py-467)/192),下面的边界覆盖了实测范围。
"""
import os
import torch
import torch.nn.functional as F

# 标准化坐标下的球场边界 (实测 x∈[-3.31,3.21], y∈[-1.96,1.99],留一点余量;界外 clamp 到边缘格)
XMIN, XMAX = -3.4, 3.4
YMIN, YMAX = -2.1, 2.1


def xy_to_cell(x, y, config):
    """连续坐标 -> 格子索引 (long)。x,y 同形状张量,返回同形状。"""
    gx, gy = config['grid_x'], config['grid_y']
    ix = ((x - XMIN) / (XMAX - XMIN) * gx).floor().clamp(0, gx - 1).long()
    iy = ((y - YMIN) / (YMAX - YMIN) * gy).floor().clamp(0, gy - 1).long()
    return iy * gx + ix


def cell_to_xy(idx, config):
    """格子索引 -> 格心坐标 (x, y)。"""
    gx, gy = config['grid_x'], config['grid_y']
    ix = (idx % gx).float()
    iy = torch.div(idx, gx, rounding_mode='floor').float()
    x = XMIN + (ix + 0.5) * (XMAX - XMIN) / gx
    y = YMIN + (iy + 0.5) * (YMAX - YMIN) / gy
    return x, y


def grid_loss(logits, gold_x, gold_y, config):
    """分类损失:logits (N, K) 对真值格子做交叉熵 (reduction='sum',与高斯损失量纲一致)。"""
    cell = xy_to_cell(gold_x, gold_y, config)
    return F.cross_entropy(logits, cell, reduction='sum')


def grid_sample_xy(logits, config, do_sample=True):
    """logits (1, K) -> 预测坐标 (1, 2)。
    解码方式由 config['grid_decode'] 或环境变量 GRID_DECODE 决定(默认 argmax):
      argmax   - 概率最大格子的格心(众数,MAE 最稳)
      expected - 概率加权期望坐标 Σ p·格心(最小化 MSE,多峰时可能落在峰之间)
      sample   - 按 softmax 采样一个格子(多峰生成用,MAE 偏高)
    """
    mode = os.environ.get('GRID_DECODE', config.get('grid_decode', 'argmax'))
    prob = F.softmax(logits, dim=-1)
    if mode == 'sample':
        idx = prob.multinomial(num_samples=1).squeeze(-1)
        x, y = cell_to_xy(idx, config)
        return torch.stack([x, y], dim=-1)
    elif mode == 'expected':
        allidx = torch.arange(logits.shape[-1], device=logits.device)
        cx, cy = cell_to_xy(allidx, config)
        ex = (prob * cx).sum(dim=-1)
        ey = (prob * cy).sum(dim=-1)
        return torch.stack([ex, ey], dim=-1)
    else:  # argmax
        idx = prob.argmax(dim=-1)
        x, y = cell_to_xy(idx, config)
        return torch.stack([x, y], dim=-1)


# ===== A: 混合头 (分类 + 区内偏移回归) =====
# 头输出 = [K 个格子 logits , 2 维偏移];偏移预测"真值相对所选格心的残差",补回离散化丢的精度。

def hybrid_loss(out, gold_x, gold_y, config, lam=1.0):
    """out (N, K+2)。损失 = 格子分类 CE + lam * 偏移 L1(相对真值格心的残差)。"""
    K = config['grid_x'] * config['grid_y']
    logits, offset = out[:, :K], out[:, K:K + 2]
    cell = xy_to_cell(gold_x, gold_y, config)
    ce = F.cross_entropy(logits, cell, reduction='sum')
    cx, cy = cell_to_xy(cell, config)                       # 真值格心 (N,)
    residual = torch.stack([gold_x - cx, gold_y - cy], dim=-1)   # (N, 2)
    l1 = F.l1_loss(offset, residual, reduction='sum')
    return ce + lam * l1


def hybrid_predict_xy(out, config):
    """out (1, K+2) -> 预测坐标 (1, 2) = 所选格心 + 偏移。argmax/expected 由 GRID_DECODE 控制。"""
    mode = os.environ.get('GRID_DECODE', config.get('grid_decode', 'argmax'))
    K = config['grid_x'] * config['grid_y']
    logits, offset = out[:, :K], out[:, K:K + 2]
    prob = F.softmax(logits, dim=-1)
    if mode == 'expected':
        allidx = torch.arange(K, device=out.device)
        cx, cy = cell_to_xy(allidx, config)                 # (K,)
        base = torch.stack([(prob * cx).sum(-1), (prob * cy).sum(-1)], dim=-1)
    else:  # argmax
        idx = prob.argmax(dim=-1)
        cx, cy = cell_to_xy(idx, config)
        base = torch.stack([cx, cy], dim=-1)
    return base + offset
