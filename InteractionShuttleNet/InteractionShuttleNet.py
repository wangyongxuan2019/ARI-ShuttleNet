"""Interaction-aware extension of ShuttleNet.

The original ShuttleNet separates the rally into local and per-player paths.  This
module keeps those paths, but adds a causal role-interaction state that is updated
at every stroke.  The update is conditioned on badminton-specific court geometry:
the hitter/opponent locations, their relative displacement, the shuttle landing
relative to the opponent, and the movement of both players since the previous
stroke.

The public encoder/predictor interface intentionally matches ShuttleNet so that
all Gaussian, MDN, grid, and grid+offset landing heads and the existing trainer
remain usable.
"""

import torch
import torch.nn as nn

from ShuttleNet.ShuttleNet import (
    ShotGenDecoder as ShuttleNetDecoder,
    ShotGenEncoder as ShuttleNetEncoder,
    ShotGenPredictor as ShuttleNetPredictor,
)


class CourtGeometryEncoder(nn.Module):
    """Encode relational court geometry instead of treating positions independently."""

    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        # hitter xy, opponent xy, hitter-opponent, landing-opponent,
        # hitter motion, opponent motion = 12 scalar features.
        self.network = nn.Sequential(
            nn.Linear(12, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def forward(self, landing_xy, positions):
        if positions is None:
            positions = landing_xy.new_zeros(*landing_xy.shape[:-1], 4)
        positions = positions.to(dtype=landing_xy.dtype)
        hitter = positions[..., :2]
        opponent = positions[..., 2:4]
        relative_players = hitter - opponent
        landing_to_opponent = landing_xy - opponent

        previous = torch.cat((positions[:, :1], positions[:, :-1]), dim=1)
        hitter_motion = hitter - previous[..., :2]
        opponent_motion = opponent - previous[..., 2:4]
        geometry = torch.cat(
            (hitter, opponent, relative_players, landing_to_opponent,
             hitter_motion, opponent_motion), dim=-1
        )
        return self.network(geometry)


class AlternatingRoleInteraction(nn.Module):
    """Causally update alternating actor/reactor memories along a rally.

    Slot identity is role-based rather than athlete-ID-based.  At each stroke the
    actor observes the other role's state, then the two roles exchange actor/reactor
    status on the following stroke.  This encodes the compulsory alternation of a
    badminton singles rally directly in the backbone.
    """

    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.geometry = CourtGeometryEncoder(d_model, dropout)
        self.message = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.update = nn.GRUCell(2 * d_model, d_model)
        self.gate = nn.Linear(3 * d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, states, shot, landing_xy, positions=None, role_offset=0):
        batch, length, dim = states.shape
        geometry = self.geometry(landing_xy, positions)
        role_memory = [states.new_zeros(batch, dim), states.new_zeros(batch, dim)]
        outputs = []

        for t in range(length):
            actor_slot = (t + role_offset) % 2
            reactor_slot = 1 - actor_slot
            event = states[:, t]
            geom = geometry[:, t]
            actor = role_memory[actor_slot]
            reactor = role_memory[reactor_slot]
            interaction = self.message(torch.cat((reactor, geom), dim=-1))
            proposal = self.update(torch.cat((event, interaction), dim=-1), actor)
            valid = shot[:, t].ne(0).unsqueeze(-1)
            updated_actor = torch.where(valid, proposal, actor)
            role_memory[actor_slot] = updated_actor

            fusion_gate = torch.sigmoid(
                self.gate(torch.cat((event, updated_actor, reactor), dim=-1))
            )
            fused = self.norm(event + fusion_gate * (updated_actor + interaction))
            outputs.append(torch.where(valid, fused, event))

        return torch.stack(outputs, dim=1)


class ShotGenEncoder(ShuttleNetEncoder):
    """ShuttleNet encoder augmented with geometry-conditioned role interaction."""

    def __init__(self, config):
        super().__init__(config)
        d_model = config['encode_dim']
        self.role_interaction = AlternatingRoleInteraction(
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
        local = self.role_interaction(local, input_shot, landing, input_pos)
        # Feed the interaction state into both original player-specific paths.
        global_a = self.global_norm_A(global_a + local[:, ::2, :global_a.shape[-1]])
        global_b = self.global_norm_B(global_b + local[:, 1::2, :global_b.shape[-1]])
        if return_attns:
            return local, global_a, global_b, attns
        return local, global_a, global_b


class InteractionShotGenDecoder(ShuttleNetDecoder):
    """Causal ShuttleNet decoder with an additional alternating interaction state."""

    def __init__(self, config):
        super().__init__(config)
        self.role_offset = int(config.get('encode_length', 0))
        self.role_interaction = AlternatingRoleInteraction(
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
        states = self.role_interaction(
            states, input_shot, landing, input_pos, role_offset=self.role_offset
        )
        if return_attns:
            return states, self_attn, enc_attn, weights
        return states


class ShotGenPredictor(ShuttleNetPredictor):
    """Interaction-aware predictor with the same configurable landing heads."""

    def __init__(self, config):
        super().__init__(config)
        self.shotgen_decoder = InteractionShotGenDecoder(config)
