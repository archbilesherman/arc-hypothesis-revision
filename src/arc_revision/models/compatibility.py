"""Single-demonstration compatibility probe for relational evidence encoding."""

import torch
from torch import Tensor, nn

from arc_revision.data.encoding import PARAM_CAPACITY, operation_masks
from arc_revision.models.encoder import JointCNNGridEncoder
from arc_revision.models.program_encoder import ProgramEncoder
from arc_revision.models.relational import RelationalEvidenceEncoder
from arc_revision.models.evidence import (
    CrossGridEvidence,
    FactorizedEvidence,
)


class RelationalCompatibilityClassifier(nn.Module):
    """Does this ordered DSL program explain this input-output pair?

    This learned model never calls apply_hypothesis or exact consistency.
    Candidate semantics are inferred from the trainable ProgramEncoder.
    """

    def __init__(
        self,
        embedding_dim: int = 128,
        hidden_dim: int = 128,  # Retain matched diagnostic config interface.
        relational_dim: int = 64,
        attention_dim: int = 64,
        attention_heads: int = 4,
        encoder_type: str = "joint",
    ) -> None:
        super().__init__()
        if encoder_type != "joint":
            raise ValueError("Relational compatibility currently requires joint CNN")
        if type(embedding_dim) is not int or embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive integer")
        if type(hidden_dim) is not int or hidden_dim <= 0:
            raise ValueError("hidden_dim must be a positive integer")
        self.demonstration_encoder = JointCNNGridEncoder(embedding_dim=embedding_dim)
        self.program_encoder = ProgramEncoder(embedding_dim=embedding_dim)
        self.relational_evidence = RelationalEvidenceEncoder(
            spatial_channels=self.demonstration_encoder.spatial_channels,
            demonstration_dim=embedding_dim,
            program_dim=embedding_dim,
            evidence_dim=relational_dim,
            attention_dim=attention_dim,
            num_heads=attention_heads,
        )
        self.compatibility_classifier = nn.Linear(relational_dim, 1)

    def forward(self, pairs: Tensor, op_ids: Tensor, op_params: Tensor) -> Tensor:
        if pairs.ndim != 4 or tuple(pairs.shape[1:]) != (2, 5, 5):
            raise ValueError("pairs must be [B,2,5,5]")
        b = pairs.shape[0]
        if op_ids.ndim != 2 or op_ids.shape[0] != b:
            raise ValueError("op_ids must be [B,L]")
        if op_params.shape != (*op_ids.shape, PARAM_CAPACITY):
            raise ValueError("op_params shape does not match op_ids")

        demo, spatial = self.demonstration_encoder.forward_with_spatial(
            pairs[:, None]
        )
        op_ids = op_ids[:, None, :]
        op_params = op_params[:, None, :, :]
        op_mask, param_mask = operation_masks(op_ids)
        candidates = torch.ones(b, 1, dtype=torch.bool, device=pairs.device)
        programs = self.program_encoder(
            op_ids, op_params, op_mask, param_mask, candidates
        )
        evidence = self.relational_evidence(
            spatial, demo, programs, candidate_mask=candidates
        )
        return self.compatibility_classifier(evidence[:, 0, 0]).squeeze(-1)

class CrossGridCompatibilityClassifier(nn.Module):
    """Predict compatibility for one demonstration and program.

    Reuses the same evidence mechanism as the sequential model,
    without introducing recurrent belief updates.
    """

    def __init__(
        self,
        embedding_dim: int = 128,
        hidden_dim: int = 128,
        relational_dim: int = 64,
        attention_dim: int = 64,
        attention_heads: int = 4,
        encoder_type: str = "joint",
    ) -> None:
        super().__init__()

        self.program_encoder = ProgramEncoder(
            embedding_dim=embedding_dim,
        )

        self.evidence_encoder = CrossGridEvidence(
            program_dim=embedding_dim,
            evidence_dim=relational_dim,
            attention_dim=attention_dim,
            num_heads=attention_heads,
        )

        self.classifier = nn.Linear(
            relational_dim,
            1,
        )

    def forward(
        self,
        pairs: Tensor,
        op_ids: Tensor,
        op_params: Tensor,
    ) -> Tensor:
        b = pairs.shape[0]

        op_ids = op_ids[:, None, :]
        op_params = op_params[:, None, :, :]

        op_mask, param_mask = operation_masks(
            op_ids
        )

        candidate_mask = torch.ones(
            b, 1,
            dtype=torch.bool,
            device=pairs.device,
        )

        demo_mask = torch.ones(
            b, 1,
            dtype=torch.bool,
            device=pairs.device,
        )

        programs = self.program_encoder(
            op_ids,
            op_params,
            op_mask,
            param_mask,
            candidate_mask,
        )

        evidence = self.evidence_encoder(
            demonstrations=pairs[:, None],
            programs=programs,
            op_ids=op_ids,
            op_params=op_params,
            demo_mask=demo_mask,
            candidate_mask=candidate_mask,
        )

        return self.classifier(
            evidence[:, 0, 0]
        ).squeeze(-1)

class FactorizedCompatibilityClassifier(nn.Module):
    """Evaluate factorized compatibility without task recurrence."""

    def __init__(
        self,
        embedding_dim: int = 128,
        hidden_dim: int = 128,
        relational_dim: int = 64,
        attention_dim: int = 64,
        attention_heads: int = 4,
        encoder_type: str = "joint",
    ) -> None:
        super().__init__()

        self.evidence_encoder = FactorizedEvidence(
            program_dim=embedding_dim,
            evidence_dim=relational_dim,
        )

        self.classifier = nn.Linear(
            relational_dim,
            1,
        )

    def forward(
        self,
        pairs: Tensor,
        op_ids: Tensor,
        op_params: Tensor,
    ) -> Tensor:
        b = pairs.shape[0]

        candidate_mask = torch.ones(
            b, 1,
            dtype=torch.bool,
            device=pairs.device,
        )

        demo_mask = torch.ones(
            b, 1,
            dtype=torch.bool,
            device=pairs.device,
        )

        evidence = self.evidence_encoder(
            demonstrations=pairs[:, None],
            programs=None,
            op_ids=op_ids[:, None],
            op_params=op_params[:, None],
            demo_mask=demo_mask,
            candidate_mask=candidate_mask,
        )

        return self.classifier(
            evidence[:, 0, 0]
        ).squeeze(-1)