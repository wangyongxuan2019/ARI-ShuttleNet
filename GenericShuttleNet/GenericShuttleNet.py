"""实验 B —— ARI 的"同规模通用模块"对照(Generic-module control)。

目的:以与 ARI **完全相同的方式**把一个模块加到 ShuttleNet 之上(相同插入位置、
相同的残差+门控+LayerNorm 融合、编码端相同的奇偶回注、解码端同样在 PGFN 融合之后),
但把内部的"交替角色交互单元"换成一个**通用因果序列模块(普通 GRU)**:
    · 没有 行动者/响应者 两个角色记忆槽;
    · 没有 关系式球场几何 g_t;
    · 没有 响应者 -> 行动者 的消息;
    · 没有 角色随奇偶交替。
其参数量与 ARI 尽量对齐(见 count_params 脚本打印)。若在**参数量相当**的前提下 ARI
仍胜过本对照,则提升可归因于"角色交替机制"本身,而非"多了参数/容量"。

接口(ShotGenEncoder/ShotGenPredictor)与 ShuttleNet、InteractionShuttleNet 保持一致,
可直接复用现有 trainer、落点头与评测流程。检索标签: EXPERIMENT-B / GENERIC-CONTROL
"""

import torch
import torch.nn as nn

from ShuttleNet.ShuttleNet import (
    ShotGenDecoder as ShuttleNetDecoder,
    ShotGenEncoder as ShuttleNetEncoder,
    ShotGenPredictor as ShuttleNetPredictor,
)


class GenericSequenceInteraction(nn.Module):
    """参数对齐的通用对照:一层/多层普通因果 GRU 在击球序列上做混合。

    外层接线与 ARI 的 AlternatingRoleInteraction 完全一致(残差 + 门控 + LayerNorm +
    padding 掩码),但内部只是标准序列模型,没有角色槽/几何/消息/角色交替。
    forward 的签名与 AlternatingRoleInteraction 相同,故可直接替换。
    """

    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        # 普通因果 GRU(单向 -> 位置 t 只看 <= t,无未来泄露),无任何角色/几何结构。
        self.rnn = nn.GRU(d_model, d_model, num_layers=2, batch_first=True, dropout=dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model), nn.ReLU(), nn.Dropout(dropout),
        )
        self.gate = nn.Linear(2 * d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, states, shot, landing_xy=None, positions=None, role_offset=0):
        # landing_xy / positions / role_offset 仅为保持签名兼容而接收,这里**有意不使用**:
        # 本对照没有关系几何,也没有角色结构。
        seq, _ = self.rnn(states)                       # (B, L, d) 因果 GRU 序列混合
        seq = seq + self.ffn(seq)
        gate = torch.sigmoid(self.gate(torch.cat((states, seq), dim=-1)))
        fused = self.norm(states + gate * seq)          # 与 ARI 相同的残差+门控+LayerNorm
        valid = shot.ne(0).unsqueeze(-1)                # padding 拍(shot==0)不更新、不覆盖
        return torch.where(valid, fused, states)


class ShotGenEncoder(ShuttleNetEncoder):
    """与 InteractionShuttleNet 的编码器接线相同,只把 ARI 换成通用序列模块。"""

    def __init__(self, config):
        super().__init__(config)
        d_model = config['encode_dim']
        self.role_interaction = GenericSequenceInteraction(
            d_model, dropout=float(config.get('interaction_dropout', 0.1))
        )
        self.global_norm_A = nn.LayerNorm(d_model)
        self.global_norm_B = nn.LayerNorm(d_model)

    def forward(self, input_shot, input_x, input_y, input_player,
                input_context=None, input_pos=None, src_mask=None,
                return_attns=False):
        base = super().forward(
            input_shot, input_x, input_y, input_player,
            input_context=input_context, input_pos=input_pos,
            src_mask=src_mask, return_attns=return_attns,
        )
        if return_attns:
            local, global_a, global_b, attns = base
        else:
            local, global_a, global_b = base

        landing = torch.stack((input_x, input_y), dim=-1).float()
        # [EXPERIMENT-B] 与编码端 ARI 相同的插入位置与奇偶回注,但模块内部是通用 GRU(不用 landing/pos)。
        local = self.role_interaction(local, input_shot, landing, input_pos)
        global_a = self.global_norm_A(global_a + local[:, ::2, :global_a.shape[-1]])
        global_b = self.global_norm_B(global_b + local[:, 1::2, :global_b.shape[-1]])
        if return_attns:
            return local, global_a, global_b, attns
        return local, global_a, global_b


class GenericShotGenDecoder(ShuttleNetDecoder):
    """与 InteractionShuttleNet 的解码器接线相同,只把 ARI 换成通用序列模块。"""

    def __init__(self, config):
        super().__init__(config)
        self.role_offset = int(config.get('encode_length', 0))
        self.role_interaction = GenericSequenceInteraction(
            config['encode_dim'],
            dropout=float(config.get('interaction_dropout', 0.1)),
        )

    def forward(self, input_shot, input_x, input_y, input_player,
                encode_local_output, encode_global_A, encode_global_B,
                input_context=None, input_pos=None, trg_mask=None,
                return_attns=False):
        base = super().forward(
            input_shot, input_x, input_y, input_player,
            encode_local_output, encode_global_A, encode_global_B,
            input_context=input_context, input_pos=input_pos,
            trg_mask=trg_mask, return_attns=return_attns,
        )
        if return_attns:
            states, self_attn, enc_attn, weights = base
        else:
            states = base
        landing = torch.stack((input_x, input_y), dim=-1).float()
        # [EXPERIMENT-B] 与解码端 ARI 相同:在三路解码 + 复制对齐 + PGFN 融合之后运行,但内部是通用 GRU。
        states = self.role_interaction(
            states, input_shot, landing, input_pos, role_offset=self.role_offset
        )
        if return_attns:
            return states, self_attn, enc_attn, weights
        return states


class ShotGenPredictor(ShuttleNetPredictor):
    """与 ShuttleNet 相同的预测器与可配置落点头,仅替换为通用序列解码器。"""

    def __init__(self, config):
        super().__init__(config)
        self.shotgen_decoder = GenericShotGenDecoder(config)
