"""Sequential GRU hypothesis classifier with selectable demonstration encoder."""

import math

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence,
)

from arc_revision.models.encoder import (
    JointCNNGridEncoder,
    SharedCNNGridEncoder,
)
from arc_revision.models.program_encoder import ProgramEncoder
from arc_revision.models.relational import RelationalEvidenceEncoder
from arc_revision.models.evidence import (
    CrossGridEvidence,
    FactorizedEvidence,
    SymbolicEvidence,
)


class CandidateBeliefHead(nn.Module):
    """Maintain a persistent recurrent state for each candidate program."""

    def __init__(
        self,
        demo_dim: int,
        task_dim: int,
        program_dim: int,
        belief_dim: int = 128,
        evidence_dim: int = 0,
        belief_mode: str = "persistent",
    ) -> None:
        super().__init__()

        if type(evidence_dim) is not int or evidence_dim < 0:
            raise ValueError(
                "evidence_dim must be a nonnegative integer"
            )

        self.evidence_dim = evidence_dim

        # Inference-time memory ablation.
        self.reset_each_step = False

        if belief_mode not in (
            "persistent",
            "stateless",
            "additive",
        ):
            raise ValueError("Invalid belief_mode")

        self.belief_mode = belief_mode

        self.initial_state = nn.Linear(
            program_dim,
            belief_dim,
        )

        # When evidence_dim=0, this is identical to the original GRUCell.
        self.cell = nn.GRUCell(
            demo_dim + task_dim + program_dim + evidence_dim,
            belief_dim,
        )

        self.classifier = nn.Linear(belief_dim, 1)

    def forward(
        self,
        demo_embeddings: Tensor,
        task_states: Tensor,
        program_embeddings: Tensor,
        demo_mask: Tensor,
        candidate_mask: Tensor,
        relational_evidence: Tensor | None = None,
    ) -> Tensor:
        """Return candidate logits with shape [B, T, K]."""

        batch_size, num_steps, _ = demo_embeddings.shape
        num_candidates = program_embeddings.size(1)

        # Validate optional candidate-specific relational evidence.
        if self.evidence_dim:
            expected_shape = (
                batch_size,
                num_steps,
                num_candidates,
                self.evidence_dim,
            )

            if (
                relational_evidence is None
                or relational_evidence.shape != expected_shape
            ):
                raise ValueError(
                    "relational_evidence has incorrect shape"
                )

        elif relational_evidence is not None:
            raise ValueError(
                "relational_evidence requires evidence_dim > 0"
            )

        # Each candidate starts with its own program-conditioned state.
        # All candidates share the same GRUCell parameters.
        initial_belief = torch.tanh(
            self.initial_state(program_embeddings)
        )

        belief = initial_belief

        scores = []

        for step in range(num_steps):
            # Global demonstration evidence and accumulated task state.
            context = torch.cat(
                (
                    demo_embeddings[:, step],
                    task_states[:, step],
                ),
                dim=-1,
            )

            context = context.unsqueeze(1).expand(
                -1,
                num_candidates,
                -1,
            )

            # Original inputs: demonstration, task state, program.
            ingredients = (
                context,
                program_embeddings,
            )

            # Optional new input: candidate-conditioned spatial evidence.
            if relational_evidence is not None:
                ingredients += (
                    relational_evidence[:, step],
                )

            cell_input = torch.cat(
                ingredients,
                dim=-1,
            )
            # Stateless and additive mechanisms score each
            # demonstration independently of previous beliefs.
            reset_belief = (
                self.reset_each_step
                or self.belief_mode != "persistent"
            )

            previous_belief = (
                initial_belief
                if reset_belief
                else belief
            )
            updated = self.cell(
                cell_input.reshape(
                    batch_size * num_candidates,
                    -1,
                ),
                previous_belief.reshape(
                    batch_size * num_candidates,
                    -1,
                ),
            )

            updated = updated.reshape(
                batch_size,
                num_candidates,
                -1,
            )

            # Padded demonstrations cannot change candidate beliefs.
            belief = torch.where(
                demo_mask[:, step, None, None],
                updated,
                belief,
            )

            logits = self.classifier(
                belief
            ).squeeze(-1)

            logits = logits.masked_fill(
                ~candidate_mask,
                float("-inf"),
            )

            scores.append(logits)

        scores = torch.stack(scores, dim=1)

        if self.belief_mode == "additive":
            # Remove padded scores before accumulation.
            # Otherwise, negative infinity could propagate
            # through cumulative sums.
            active = (
                demo_mask[:, :, None]
                & candidate_mask[:, None, :]
            )

            local_scores = scores.masked_fill(
                ~active,
                0.0,
            )

            # Accumulate independent compatibility scores.
            scores = torch.cumsum(
                local_scores,
                dim=1,
            )

            scores = scores.masked_fill(
                ~candidate_mask[:, None, :],
                float("-inf"),
            )

        return scores


class SequentialGRUHypothesisClassifier(nn.Module):
    """Sequential GRU hypothesis classifier with selectable evidence mechanisms."""

    def __init__(
        self,
        demonstration_dim: int = 128,
        hidden_dim: int = 128,
        program_dim: int = 128,
        num_gru_layers: int = 1,
        scoring_head: str = "dot_product",
        belief_dim: int = 128,
        encoder_type: str = "shared",
        compatibility_type: str = "none",
        relational_dim: int = 64,
        attention_dim: int = 64,
        attention_heads: int = 4,
        evidence_mode: str = "full",
        belief_mode: str = "persistent",
    ) -> None:
        super().__init__()

        if type(num_gru_layers) is not int or num_gru_layers < 1:
            raise ValueError(
                "num_gru_layers must be a positive integer"
            )

        if scoring_head not in (
            "dot_product",
            "candidate_gru",
        ):
            raise ValueError(
                "scoring_head must be 'dot_product' or 'candidate_gru'"
            )

        if encoder_type not in ("shared", "joint"):
            raise ValueError(
                "encoder_type must be 'shared' or 'joint'"
            )

        if compatibility_type not in (
            "none",
            "relational_attention",
            "symbolic",
            "cross_grid",
            "factorized",
        ):
            raise ValueError(
                "Invalid compatibility_type"
            )

        if (
            compatibility_type != "none"
            and scoring_head != "candidate_gru"
        ):
            raise ValueError(
                "Candidate-specific evidence requires candidate_gru"
            )

        # Relational attention currently requires spatial maps from the joint CNN and candidate-specific GRU belief updates.
        if compatibility_type == "relational_attention":
            if (
                encoder_type != "joint"
                or scoring_head != "candidate_gru"
            ):
                raise ValueError(
                    "relational_attention requires encoder_type=joint "
                    "and scoring_head=candidate_gru"
                )

        self.compatibility_type = compatibility_type
        self.encoder_type = encoder_type
        self.scoring_head = scoring_head

        # Inference-time task memory ablation
        self.reset_task_state = False

        if evidence_mode not in (
            "full",
            "geometry_only",
            "color_only",
        ):
            raise ValueError("Invalid evidence_mode")

        if (
            evidence_mode != "full"
            and compatibility_type != "factorized"
        ):
            raise ValueError(
                "Evidence ablations require factorized compatibility"
            )

        self.evidence_mode = evidence_mode
        if belief_mode not in (
            "persistent",
            "stateless",
            "additive",
        ):
            raise ValueError("Invalid belief_mode")

        if (
            belief_mode != "persistent"
            and scoring_head != "candidate_gru"
        ):
            raise ValueError(
                "Alternative belief modes require candidate_gru"
            )

        self.belief_mode = belief_mode
                
        # Select the demonstration encoder without changing the original checkpoint parameter prefix
        encoder_class = (
            SharedCNNGridEncoder
            if encoder_type == "shared"
            else JointCNNGridEncoder
        )

        self.demonstration_encoder = encoder_class(
            embedding_dim=demonstration_dim
        )

        # Original task-level GRU.
        self.recurrent = nn.GRU(
            input_size=demonstration_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=False,
            num_layers=num_gru_layers,
        )

        # Original ordered DSL program encoder
        self.program_encoder = ProgramEncoder(
            embedding_dim=program_dim
        )

        if scoring_head == "dot_product":
            # Original scoring path
            self.task_projection = nn.Linear(
                hidden_dim,
                program_dim,
            )
            self.program_dim = program_dim

        else:
            # New evidence is optional; zero preserves the legacy head
            evidence_dim = (
                relational_dim
                if compatibility_type != "none"
                else 0
            )

            self.belief_head = CandidateBeliefHead(
                demo_dim=demonstration_dim,
                task_dim=hidden_dim,
                program_dim=program_dim,
                belief_dim=belief_dim,
                evidence_dim=evidence_dim,
                belief_mode=belief_mode,
            )

            # Create extra parameters only when relational attention
            # is explicitly enabled.
            if compatibility_type == "relational_attention":
                self.relational_evidence = RelationalEvidenceEncoder(
                    spatial_channels=(
                        self.demonstration_encoder.spatial_channels
                    ),
                    demonstration_dim=demonstration_dim,
                    program_dim=program_dim,
                    evidence_dim=relational_dim,
                    attention_dim=attention_dim,
                    num_heads=attention_heads,
                    grid_size=self.demonstration_encoder.grid_size,
                )
            elif compatibility_type == "symbolic":
                self.alternative_evidence = SymbolicEvidence(
                    evidence_dim=relational_dim,
                )
            elif compatibility_type == "cross_grid":
                self.alternative_evidence = CrossGridEvidence(
                    program_dim=program_dim,
                    evidence_dim=relational_dim,
                    attention_dim=attention_dim,
                    num_heads=attention_heads,
                    grid_size=self.demonstration_encoder.grid_size,
                )
            elif compatibility_type == "factorized":
                self.alternative_evidence = FactorizedEvidence(
                    program_dim=program_dim,
                    evidence_dim=relational_dim,
                    grid_size=self.demonstration_encoder.grid_size,
                    evidence_mode=evidence_mode,
                )

    def forward(
        self,
        demonstrations: Tensor,
        demo_mask: Tensor,
        op_ids: Tensor,
        op_params: Tensor,
        op_mask: Tensor,
        param_mask: Tensor,
        candidate_mask: Tensor,
    ) -> Tensor:
        """Return candidate scores after each demonstration.

        Returns:
            logits: [B, T, K]
        """

        if demonstrations.ndim != 5:
            raise ValueError(
                "demonstrations must have shape [B, T, 2, H, W]"
            )

        batch, steps = demonstrations.shape[:2]

        if (
            demo_mask.shape != (batch, steps)
            or demo_mask.dtype != torch.bool
        ):
            raise ValueError(
                "demo_mask must be boolean [B, T]"
            )

        if not demo_mask.any(dim=1).all():
            raise ValueError(
                "Each episode needs at least one demonstration"
            )

        if (demo_mask[:, 1:] & ~demo_mask[:, :-1]).any():
            raise ValueError(
                "demo_mask must be a prefix mask"
            )

        if (
            candidate_mask.ndim != 2
            or candidate_mask.shape != (batch, op_ids.shape[1])
            or candidate_mask.dtype != torch.bool
            or not candidate_mask.any(dim=1).all()
        ):
            raise ValueError(
                "candidate_mask must be boolean [B, K] "
                "with at least one candidate per episode"
            )

        # Encode demonstrations.
        #
        # Legacy pathway: global embeddings only.
        # Relational pathway: global embeddings + spatial feature maps.
        if self.compatibility_type == "relational_attention":
            (
                demo_vectors,
                spatial_features,
            ) = self.demonstration_encoder.forward_with_spatial(
                demonstrations,
                demo_mask,
            )

        else:
            demo_vectors = self.demonstration_encoder(
                demonstrations,
                demo_mask,
            )

        # Process demonstrations with or without persistent task memory.
        if (self.reset_task_state or self.belief_mode != "persistent"):
            # Treat each demonstration as an independent sequence of length one, using the same learned GRU parameters.
            independent = demo_vectors.reshape(
                batch * steps,
                1,
                -1,
            )

            states, _ = self.recurrent(independent)

            states = states.reshape(
                batch,
                steps,
                -1,
            )

            states = states.masked_fill(
                ~demo_mask.unsqueeze(-1),
                0.0,
            )

        else:
            packed = pack_padded_sequence(
                demo_vectors,
                demo_mask.sum(dim=1).cpu(),
                batch_first=True,
                enforce_sorted=False,
            )

            packed_states, _ = self.recurrent(packed)

            states, _ = pad_packed_sequence(
                packed_states,
                batch_first=True,
                total_length=steps,
            )

        # Encode every candidate program in the episode.
        program_vectors = self.program_encoder(
            op_ids,
            op_params,
            op_mask,
            param_mask,
            candidate_mask,
        )

        if self.scoring_head == "dot_product":
            # Original dot-product scoring.
            task_vectors = self.task_projection(states)

            logits = torch.bmm(
                task_vectors,
                program_vectors.transpose(1, 2),
            ) / math.sqrt(self.program_dim)

            logits = logits.masked_fill(
                ~candidate_mask[:, None, :],
                float("-inf"),
            )

        else:
            relational_evidence = None

            # Produce candidate-conditioned evidence for every
            # demonstration and candidate program.
            if self.compatibility_type == "relational_attention":
                relational_evidence = self.relational_evidence(
                    spatial_features=spatial_features,
                    demonstrations=demo_vectors,
                    programs=program_vectors,
                    demo_mask=demo_mask,
                    candidate_mask=candidate_mask,
                )
            elif self.compatibility_type in (
                "symbolic",
                "cross_grid",
                "factorized",
            ):
                relational_evidence = self.alternative_evidence(
                    demonstrations=demonstrations,
                    programs=program_vectors,
                    op_ids=op_ids,
                    op_params=op_params,
                    demo_mask=demo_mask,
                    candidate_mask=candidate_mask,
                )

            # Maintain persistent, candidate-specific belief states.
            logits = self.belief_head(
                demo_embeddings=demo_vectors,
                task_states=states,
                program_embeddings=program_vectors,
                demo_mask=demo_mask,
                candidate_mask=candidate_mask,
                relational_evidence=relational_evidence,
            )

        # Padded time steps are not predictions.
        # Training losses must ignore these positions.
        return logits.masked_fill(
            ~demo_mask[:, :, None],
            0.0,
        )