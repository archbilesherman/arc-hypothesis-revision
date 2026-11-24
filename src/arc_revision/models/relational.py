"""Candidate-conditioned attention over spatial input-output evidence.

This module NEVER executes candidate programs. The query is a learned
embedding of the ordered DSL program; keys and values come from a CNN's
spatial feature map. It is reusable for standalone compatibility learning
and sequential candidate belief updates.
"""

import math

import torch
from torch import Tensor, nn


class RelationalEvidenceEncoder(nn.Module):
    """Learn per-demonstration evidence for each program.

    Args:
        spatial_features: [B,T,C,H,W] features from a joint CNN
        demonstrations:   [B,T,D_demo] global demo representations
        programs:         [B,K,D_program] ordered DSL representations
        demo_mask:        [B,T] bool, prefix, optional
        candidate_mask:   [B,K] bool, optional

    Returns:
        [B,T,K,D_evidence] features; padding is zero.
    """

    def __init__(
        self,
        spatial_channels: int,
        demonstration_dim: int,
        program_dim: int,
        evidence_dim: int = 64,
        attention_dim: int = 64,
        num_heads: int = 4,
        grid_size: int = 5,
    ) -> None:
        super().__init__()
        for name, size in (
            ("spatial_channels", spatial_channels),
            ("demonstration_dim", demonstration_dim),
            ("program_dim", program_dim),
            ("evidence_dim", evidence_dim),
            ("attention_dim", attention_dim),
            ("num_heads", num_heads),
            ("grid_size", grid_size),
        ):
            if type(size) is not int or size <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if attention_dim % num_heads:
            raise ValueError("attention_dim must be divisible by num_heads")

        self.attention_dim = attention_dim
        self.num_heads = num_heads
        self.grid_size = grid_size
        self.query = nn.Linear(program_dim, attention_dim)
        self.key = nn.Linear(spatial_channels, attention_dim)
        self.value = nn.Linear(spatial_channels, attention_dim)
        self.position = nn.Parameter(
            torch.randn(grid_size * grid_size, attention_dim) * 0.02
        )
        self.demo_projection = nn.Linear(demonstration_dim, attention_dim)
        self.program_projection = nn.Linear(program_dim, attention_dim)
        self.norm = nn.LayerNorm(4 * attention_dim)
        self.fusion = nn.Sequential(
            nn.Linear(4 * attention_dim, attention_dim),
            nn.ReLU(),
            nn.Linear(attention_dim, evidence_dim),
        )

    def forward(
        self,
        spatial_features: Tensor,
        demonstrations: Tensor,
        programs: Tensor,
        demo_mask: Tensor | None = None,
        candidate_mask: Tensor | None = None,
    ) -> Tensor:
        if spatial_features.ndim != 5:
            raise ValueError("spatial_features must be [B,T,C,H,W]")
        b, t, c, h, w = spatial_features.shape
        if (h, w) != (self.grid_size, self.grid_size):
            raise ValueError("Invalid spatial grid size")
        if c != self.key.in_features:
            raise ValueError("Invalid spatial channel count")
        if demonstrations.shape != (b, t, self.demo_projection.in_features):
            raise ValueError("Invalid demonstration embedding shape")
        if programs.ndim != 3 or programs.shape[0] != b or programs.shape[-1] != self.query.in_features:
            raise ValueError("Invalid program embedding shape")
        k = programs.shape[1]
        if k == 0:
            raise ValueError("At least one candidate is required")
        if demo_mask is not None and (demo_mask.shape != (b,t) or demo_mask.dtype != torch.bool):
            raise ValueError("demo_mask must be boolean [B,T]")
        if candidate_mask is not None and (candidate_mask.shape != (b,k) or candidate_mask.dtype != torch.bool):
            raise ValueError("candidate_mask must be boolean [B,K]")

        s = h * w
        d = self.attention_dim
        heads = self.num_heads
        dh = d // heads
        # Keep local spatial positions; do NOT pool before conditioning.
        tokens = spatial_features.flatten(3).transpose(-1, -2)  # [B,T,S,C]
        keys = self.key(tokens) + self.position.view(1,1,s,d)
        values = self.value(tokens)
        queries = self.query(programs)  # [B,K,D]
        # [B,T,heads,K,dh] x [B,T,heads,dh,S]
        q = queries.reshape(b, k, heads, dh).permute(0,2,1,3)
        kh = keys.reshape(b,t,s,heads,dh).permute(0,1,3,4,2)
        vh = values.reshape(b,t,s,heads,dh).permute(0,1,3,2,4)
        attention_logits = torch.einsum('bhkd,bthds->bthks', q, kh) / math.sqrt(dh)
        attention = torch.softmax(attention_logits, dim=-1)
        attended = torch.einsum('bthks,bthsd->bthkd', attention, vh)
        attended = attended.permute(0,1,3,2,4).reshape(b,t,k,d)

        global_demo = self.demo_projection(demonstrations)[:, :, None, :]
        program = self.program_projection(programs)[:, None, :, :]
        global_demo = global_demo.expand(-1, -1, k, -1)
        program = program.expand(-1, t, -1, -1)
        interaction = attended * program
        combined = torch.cat((attended, global_demo, program, interaction), dim=-1)
        evidence = self.fusion(self.norm(combined))
        if demo_mask is not None:
            evidence = evidence.masked_fill(~demo_mask[:, :, None, None], 0)
        if candidate_mask is not None:
            evidence = evidence.masked_fill(~candidate_mask[:, None, :, None], 0)
        return evidence