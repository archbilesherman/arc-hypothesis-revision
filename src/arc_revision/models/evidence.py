"""Candidate-specific evidence for sequential hypothesis revision."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from arc_revision.data.encoding import OP_IDS
from arc_revision.data.transforms import TRANSFORMS
from arc_revision.data.encoding import operation_masks
from arc_revision.models.program_encoder import ProgramEncoder


def mask_evidence(
    evidence: Tensor,
    demo_mask: Tensor,
    candidate_mask: Tensor,
) -> Tensor:
    """Zero evidence for padded demonstrations and candidates."""
    valid = (
        demo_mask[:, :, None]
        & candidate_mask[:, None, :]
    )

    return evidence.masked_fill(
        ~valid.unsqueeze(-1),
        0,
    )


@torch.no_grad()
def execute_candidates(
    demonstrations: Tensor,
    op_ids: Tensor,
    op_params: Tensor,
    demo_mask: Tensor,
    candidate_mask: Tensor,
) -> Tensor:
    """Execute candidate programs against demonstration inputs.

    Returns:
        Predicted grids with shape [B, T, K, H, W].

    Supports the current DSL's D4 geometric transformations
    and global color operations.
    """
    b, t, _, h, w = demonstrations.shape
    k, length = op_ids.shape[1:]
    device = demonstrations.device
    cells = h * w

    if h != w:
        raise ValueError("Expected square grids")

    # Spatial permutations for all eight D4 transformations.
    coordinates = torch.arange(
        cells, device=device
    ).reshape(h, w)

    spatial_transforms = torch.stack([
        transform(coordinates).flatten()
        for transform in TRANSFORMS
    ])

    # Every candidate initially represents identity.
    positions = torch.arange(
        cells, device=device
    ).expand(b, k, cells).clone()

    color_values = torch.arange(10, device=device)

    colors = color_values.expand(
        b, k, 10
    ).clone()

    for step in range(length):
        ids = op_ids[:, :, step].masked_fill(
            ~candidate_mask, 0
        )

        params = op_params[:, :, step]

        # Determine the canonical geometric transformation.
        transform_ids = torch.zeros_like(ids)

        transform_ids = torch.where(
            ids == OP_IDS["rotate"],
            params[..., 0],
            transform_ids,
        )

        for name, index in (
            ("reflect_horizontal", 4),
            ("reflect_vertical", 5),
            ("reflect_main_diagonal", 6),
            ("reflect_anti_diagonal", 7),
        ):
            transform_ids = torch.where(
                ids == OP_IDS[name],
                index,
                transform_ids,
            )

        # Compose the spatial mappings.
        positions = positions.gather(
            -1,
            spatial_transforms[transform_ids],
        )

        # Construct the current operation's color mapping.
        color_map = color_values.expand(
            b, k, 10
        )

        source = params[..., 0, None]
        target = params[..., 1, None]

        replacement = torch.where(
            color_map == source,
            target,
            color_map,
        )

        swapped = torch.where(
            color_map == source,
            target,
            torch.where(
                color_map == target,
                source,
                color_map,
            ),
        )

        color_map = torch.where(
            (ids == OP_IDS["replace_color"])[..., None],
            replacement,
            color_map,
        )

        color_map = torch.where(
            (ids == OP_IDS["swap_colors"])[..., None],
            swapped,
            color_map,
        )

        color_map = torch.where(
            (ids == OP_IDS["permute_colors"])[..., None],
            params[..., :10],
            color_map,
        )

        # Compose color mappings in program order.
        colors = color_map.gather(-1, colors)

    inputs = demonstrations[:, :, 0].masked_fill(
        ~demo_mask[:, :, None, None],
        0,
    )

    inputs = inputs.flatten(-2)

    # Apply the spatial mapping to every demonstration.
    aligned = inputs[:, :, None, :].expand(
        b, t, k, cells
    ).gather(
        -1,
        positions[:, None].expand(b, t, k, cells),
    )

    # Apply the candidate-specific color mapping.
    predictions = colors[:, None].expand(
        b, t, k, 10
    ).gather(
        -1,
        aligned,
    )

    predictions = predictions.reshape(b, t, k, h, w)

    valid = demo_mask[:, :, None] & candidate_mask[:, None, :]

    return predictions.masked_fill(
        ~valid[..., None, None],
        0,
    )


class SymbolicEvidence(nn.Module):
    """Extract evidence through exact candidate execution.

    Symbolic execution is deterministic and non-differentiable.
    The projection from compatibility features to the recurrent
    evidence representation is learned.
    """

    FEATURE_DIM = 23

    def __init__(self, evidence_dim: int = 64) -> None:
        super().__init__()

        self.project = nn.Sequential(
            nn.Linear(self.FEATURE_DIM, evidence_dim),
            nn.ReLU(),
            nn.Linear(evidence_dim, evidence_dim),
        )

    @staticmethod
    @torch.no_grad()
    def features(
        demonstrations: Tensor,
        op_ids: Tensor,
        op_params: Tensor,
        demo_mask: Tensor,
        candidate_mask: Tensor,
    ) -> Tensor:
        """Return raw compatibility features [B, T, K, 23]."""
        predictions = execute_candidates(
            demonstrations,
            op_ids,
            op_params,
            demo_mask,
            candidate_mask,
        )

        targets = demonstrations[:, :, 1].masked_fill(
            ~demo_mask[:, :, None, None],
            0,
        )

        targets = targets[:, :, None].expand_as(
            predictions
        )

        matches = predictions == targets

        agreement = matches.float().mean(
            dim=(-1, -2)
        )

        exact = matches.flatten(-2).all(
            dim=-1
        ).float()

        disagreement = 1.0 - agreement

        predicted_colors = F.one_hot(
            predictions, num_classes=10
        ).bool()

        target_colors = F.one_hot(
            targets, num_classes=10
        ).bool()

        intersection = (
            predicted_colors & target_colors
        ).sum(dim=(-3, -2)).float()

        union = (
            predicted_colors | target_colors
        ).sum(dim=(-3, -2)).float()

        color_iou = intersection / union.clamp_min(1)

        color_presence = (union > 0).float()

        evidence = torch.cat(
            (
                agreement.unsqueeze(-1),
                exact.unsqueeze(-1),
                disagreement.unsqueeze(-1),
                color_iou,
                color_presence,
            ),
            dim=-1,
        )

        return mask_evidence(
            evidence,
            demo_mask,
            candidate_mask,
        )

    def forward(
        self,
        demonstrations: Tensor,
        programs: Tensor,
        op_ids: Tensor,
        op_params: Tensor,
        demo_mask: Tensor,
        candidate_mask: Tensor,
    ) -> Tensor:
        raw = self.features(
            demonstrations,
            op_ids,
            op_params,
            demo_mask,
            candidate_mask,
        )

        evidence = self.project(raw)

        return mask_evidence(
            evidence,
            demo_mask,
            candidate_mask,
        )


@torch.no_grad()
def symbolic_version_space(
    demonstrations: Tensor,
    op_ids: Tensor,
    op_params: Tensor,
    demo_mask: Tensor,
    candidate_mask: Tensor,
) -> Tensor:
    """Exact cumulative candidate consistency [B, T, K].

    Provides a non-neural reference against which learned
    hypothesis revision can be evaluated.
    """
    features = SymbolicEvidence.features(
        demonstrations,
        op_ids,
        op_params,
        demo_mask,
        candidate_mask,
    )

    consistent = features[..., 1].bool()

    # Padded demonstrations must not eliminate hypotheses.
    consistent = consistent | ~demo_mask[:, :, None]

    surviving = consistent.long().cumprod(dim=1).bool()

    return (
        surviving
        & candidate_mask[:, None, :]
        & demo_mask[:, :, None]
    )

class CrossGridEvidence(nn.Module):
    """Learn candidate-conditioned input-output cell relationships.

    Every input cell is paired with every output cell.
    Candidate embeddings attend over these relationships.

    No candidate programs are executed.
    """

    PAIR_FEATURE_DIM = 27

    def __init__(
        self,
        program_dim: int = 128,
        evidence_dim: int = 64,
        attention_dim: int = 64,
        num_heads: int = 4,
        grid_size: int = 5,
    ) -> None:
        super().__init__()

        if min(
            program_dim,
            evidence_dim,
            attention_dim,
            num_heads,
            grid_size,
        ) <= 0:
            raise ValueError(
                "All dimensions must be positive"
            )

        if attention_dim % num_heads:
            raise ValueError(
                "attention_dim must be divisible by num_heads"
            )

        self.grid_size = grid_size
        self.attention_dim = attention_dim
        self.num_heads = num_heads
        self.head_dim = attention_dim // num_heads

        # Shared encoder for every input-output cell pair.
        self.pair_encoder = nn.Sequential(
            nn.Linear(
                self.PAIR_FEATURE_DIM,
                attention_dim,
            ),
            nn.ReLU(),
            nn.Linear(
                attention_dim,
                attention_dim,
            ),
            nn.LayerNorm(attention_dim),
        )

        # Candidate programs provide the attention queries.
        self.query = nn.Linear(
            program_dim,
            attention_dim,
        )

        self.key = nn.Linear(
            attention_dim,
            attention_dim,
        )

        self.value = nn.Linear(
            attention_dim,
            attention_dim,
        )

        self.program_projection = nn.Linear(
            program_dim,
            attention_dim,
        )

        self.fusion = nn.Sequential(
            nn.LayerNorm(3 * attention_dim),
            nn.Linear(
                3 * attention_dim,
                attention_dim,
            ),
            nn.ReLU(),
            nn.Linear(
                attention_dim,
                evidence_dim,
            ),
        )

        # Fixed, normalized spatial coordinates.
        axis = torch.linspace(-1, 1, grid_size)

        rows, cols = torch.meshgrid(
            axis,
            axis,
            indexing="ij",
        )

        positions = torch.stack(
            (rows, cols),
            dim=-1,
        ).reshape(-1, 2)

        cells = grid_size * grid_size

        source_positions = positions[:, None].expand(
            cells, cells, 2
        )

        target_positions = positions[None, :].expand(
            cells, cells, 2
        )

        spatial_features = torch.cat(
            (
                source_positions,
                target_positions,
                target_positions - source_positions,
            ),
            dim=-1,
        )

        self.register_buffer(
            "spatial_features",
            spatial_features,
            persistent=False,
        )

    def build_pairs(
        self,
        demonstrations: Tensor,
        demo_mask: Tensor,
    ) -> Tensor:
        """Construct all cell-pair features.

        Returns:
            [B, T, H*W*H*W, 27]
        """
        b, t, pair_count, h, w = demonstrations.shape

        if pair_count != 2:
            raise ValueError(
                "Expected input-output grid pairs"
            )

        if (h, w) != (
            self.grid_size,
            self.grid_size,
        ):
            raise ValueError("Unexpected grid size")

        cells = h * w

        safe = demonstrations.masked_fill(
            ~demo_mask[:, :, None, None, None],
            0,
        )

        inputs = safe[:, :, 0].reshape(
            b, t, cells
        )

        outputs = safe[:, :, 1].reshape(
            b, t, cells
        )

        input_colors = F.one_hot(
            inputs.long(),
            num_classes=10,
        ).to(self.spatial_features.dtype)

        output_colors = F.one_hot(
            outputs.long(),
            num_classes=10,
        ).to(self.spatial_features.dtype)

        input_features = input_colors[
            :, :, :, None, :
        ].expand(
            b, t, cells, cells, 10
        )

        output_features = output_colors[
            :, :, None, :, :
        ].expand(
            b, t, cells, cells, 10
        )

        positions = self.spatial_features[
            None, None
        ].expand(
            b, t, cells, cells, 6
        )

        same_color = (
            inputs[:, :, :, None]
            == outputs[:, :, None, :]
        ).unsqueeze(-1).to(
            self.spatial_features.dtype
        )

        features = torch.cat(
            (
                input_features,
                output_features,
                positions,
                same_color,
            ),
            dim=-1,
        )

        return features.reshape(
            b,
            t,
            cells * cells,
            self.PAIR_FEATURE_DIM,
        )

    def forward(
        self,
        demonstrations: Tensor,
        programs: Tensor,
        op_ids: Tensor,
        op_params: Tensor,
        demo_mask: Tensor,
        candidate_mask: Tensor,
    ) -> Tensor:
        """Return evidence with shape [B, T, K, D]."""
        b, t = demonstrations.shape[:2]
        k = programs.shape[1]

        heads = self.num_heads
        dh = self.head_dim
        d = self.attention_dim

        # Encode candidate-independent cell relationships.
        pairs = self.build_pairs(
            demonstrations,
            demo_mask,
        )

        tokens = self.pair_encoder(pairs)
        n = tokens.shape[2]

        # Keys and values: [B*T, heads, N, head_dim].
        keys = self.key(tokens).reshape(
            b * t, n, heads, dh
        ).transpose(1, 2)

        values = self.value(tokens).reshape(
            b * t, n, heads, dh
        ).transpose(1, 2)

        # One query per candidate and attention head.
        queries = self.query(programs).reshape(
            b, k, heads, dh
        ).transpose(1, 2)

        queries = queries[:, None].expand(
            b, t, heads, k, dh
        ).reshape(
            b * t, heads, k, dh
        )

        # PyTorch can use optimized attention kernels
        # on supported GPU configurations.
        attended = F.scaled_dot_product_attention(
            queries,
            keys,
            values,
            dropout_p=0.0,
        )

        attended = attended.transpose(
            1, 2
        ).reshape(
            b, t, k, d
        )

        program_features = self.program_projection(
            programs
        )[:, None].expand(
            b, t, k, d
        )

        # Preserve candidate identity and explicitly model
        # its interaction with the attended relationships.
        combined = torch.cat(
            (
                attended,
                program_features,
                attended * program_features,
            ),
            dim=-1,
        )

        evidence = self.fusion(combined)

        return mask_evidence(
            evidence,
            demo_mask,
            candidate_mask,
        )

class FactorizedEvidence(nn.Module):
    """Separate geometric and color compatibility.

    Constructs candidate-independent D4 alignment statistics
    and learns compatibility using separate evidence branches.

    Candidate color operations are encoded, not executed.
    """

    NUM_GEOMETRIES = 8
    NUM_COLORS = 10
    GEOMETRY_FEATURE_DIM = 4

    def __init__(
        self,
        program_dim: int = 128,
        evidence_dim: int = 64,
        grid_size: int = 5,
        evidence_mode: str = "full",
    ) -> None:
        super().__init__()
        
        if evidence_mode not in (
            "full",
            "geometry_only",
            "color_only",
        ):
            raise ValueError("Invalid factorized evidence_mode")

        self.evidence_mode = evidence_mode
        if min(program_dim, evidence_dim, grid_size) <= 0:
            raise ValueError("Dimensions must be positive")

        self.grid_size = grid_size

        coordinates = torch.arange(
            grid_size * grid_size
        ).reshape(grid_size, grid_size)

        spatial_indices = torch.stack([
            transform(coordinates).flatten()
            for transform in TRANSFORMS
        ])

        self.register_buffer(
            "spatial_indices",
            spatial_indices,
            persistent=False,
        )

        # All eight alignment statistics, selected alignment
        # statistics, and candidate geometry identity.
        geometry_input_dim = (
            self.NUM_GEOMETRIES * self.GEOMETRY_FEATURE_DIM
            + self.GEOMETRY_FEATURE_DIM
            + self.NUM_GEOMETRIES
        )

        self.geometry_encoder = nn.Sequential(
            nn.Linear(geometry_input_dim, evidence_dim),
            nn.ReLU(),
            nn.Linear(evidence_dim, evidence_dim),
        )

        # Encode only the color instructions in the program.
        self.color_program_encoder = ProgramEncoder(
            embedding_dim=program_dim,
        )

        # Global and row-normalized correspondence matrices.
        color_input_dim = (
            2 * self.NUM_COLORS ** 2
            + program_dim
        )

        self.color_encoder = nn.Sequential(
            nn.Linear(color_input_dim, evidence_dim),
            nn.ReLU(),
            nn.Linear(evidence_dim, evidence_dim),
        )

        self.fusion = nn.Sequential(
            nn.LayerNorm(3 * evidence_dim),
            nn.Linear(3 * evidence_dim, evidence_dim),
            nn.ReLU(),
            nn.Linear(evidence_dim, evidence_dim),
        )

    def build_histograms(
        self,
        demonstrations: Tensor,
        demo_mask: Tensor,
    ) -> Tensor:
        """Build color correspondence matrices for all D4 alignments.

        Returns:
            [B, T, 8, 10, 10]
        """
        b, t, pair_count, h, w = demonstrations.shape

        if pair_count != 2:
            raise ValueError("Expected input-output pairs")

        if (h, w) != (self.grid_size, self.grid_size):
            raise ValueError("Unexpected grid size")

        safe = demonstrations.masked_fill(
            ~demo_mask[:, :, None, None, None],
            0,
        )

        inputs = safe[:, :, 0].flatten(-2)
        outputs = safe[:, :, 1].flatten(-2)

        # [B, T, 8, H*W]
        aligned = inputs[:, :, self.spatial_indices]

        # Encode each observed input-output color pair
        # as one of 100 possible correspondence indices.
        pair_ids = (
            aligned * self.NUM_COLORS
            + outputs[:, :, None, :]
        )

        histograms = torch.zeros(
            b,
            t,
            self.NUM_GEOMETRIES,
            self.NUM_COLORS ** 2,
            dtype=torch.long,
            device=demonstrations.device,
        )

        histograms.scatter_add_(
            -1,
            pair_ids,
            torch.ones_like(pair_ids),
        )

        histograms = histograms.reshape(
            b,
            t,
            self.NUM_GEOMETRIES,
            self.NUM_COLORS,
            self.NUM_COLORS,
        ).float()

        return histograms.masked_fill(
            ~demo_mask[:, :, None, None, None],
            0,
        )

    @staticmethod
    def geometry_statistics(
        histograms: Tensor,
    ) -> Tensor:
        """Measure consistency of color mappings under alignment.

        Returns four statistics per alignment:
            Forward purity
            Reverse purity
            Forward pairwise conflict
            Reverse pairwise conflict
        """
        rows = histograms.sum(dim=-1)
        cols = histograms.sum(dim=-2)

        total = rows.sum(dim=-1).clamp_min(1)

        # Can each input color explain a consistent output color?
        forward_purity = (
            histograms.max(dim=-1).values.sum(dim=-1)
            / total
        )

        reverse_purity = (
            histograms.max(dim=-2).values.sum(dim=-1)
            / total
        )

        # Count ordered cell pairs sharing input or output colors.
        input_pairs = (
            rows * (rows - 1)
        ).sum(dim=-1)

        output_pairs = (
            cols * (cols - 1)
        ).sum(dim=-1)

        consistent_pairs = (
            histograms * (histograms - 1)
        ).sum(dim=(-1, -2))

        forward_conflict = (
            (input_pairs - consistent_pairs)
            / input_pairs.clamp_min(1)
        )

        reverse_conflict = (
            (output_pairs - consistent_pairs)
            / output_pairs.clamp_min(1)
        )

        return torch.stack(
            (
                forward_purity,
                reverse_purity,
                forward_conflict,
                reverse_conflict,
            ),
            dim=-1,
        )

    @staticmethod
    def geometry_ids(
        op_ids: Tensor,
        op_params: Tensor,
        candidate_mask: Tensor,
    ) -> Tensor:
        """Extract canonical D4 geometry IDs from candidates.

        The current synthetic generator uses at most one
        geometric operation per candidate. Identity is zero.
        """
        geometric = (
            (op_ids >= OP_IDS["rotate"])
            & (op_ids <= OP_IDS["reflect_anti_diagonal"])
            & candidate_mask.unsqueeze(-1)
        )

        if (geometric.sum(dim=-1) > 1).any():
            raise ValueError(
                "Factorized evidence supports at most "
                "one geometric operation per candidate"
            )

        geometry = torch.zeros_like(op_ids)

        geometry = torch.where(
            op_ids == OP_IDS["rotate"],
            op_params[..., 0],
            geometry,
        )

        for name, index in (
            ("reflect_horizontal", 4),
            ("reflect_vertical", 5),
            ("reflect_main_diagonal", 6),
            ("reflect_anti_diagonal", 7),
        ):
            geometry = torch.where(
                op_ids == OP_IDS[name],
                index,
                geometry,
            )

        return geometry.masked_fill(
            ~geometric,
            0,
        ).sum(dim=-1)

    def encode_colors(
        self,
        op_ids: Tensor,
        op_params: Tensor,
        candidate_mask: Tensor,
    ) -> Tensor:
        """Extract and encode color operations in program order."""
        color_mask = (
            (
                (op_ids == OP_IDS["replace_color"])
                | (op_ids == OP_IDS["swap_colors"])
                | (op_ids == OP_IDS["permute_colors"])
            )
            & candidate_mask.unsqueeze(-1)
        )

        # Move color operations to the beginning while
        # preserving their relative execution order.
        order = (~color_mask).long().argsort(
            dim=-1,
            stable=True,
        )

        compact_mask = color_mask.gather(
            -1,
            order,
        )

        color_ids = op_ids.gather(
            -1,
            order,
        ).masked_fill(
            ~compact_mask,
            0,
        )

        color_params = op_params.gather(
            -2,
            order.unsqueeze(-1).expand_as(op_params),
        ).masked_fill(
            ~compact_mask.unsqueeze(-1),
            0,
        )

        op_mask, param_mask = operation_masks(color_ids)

        return self.color_program_encoder(
            color_ids,
            color_params,
            op_mask,
            param_mask,
            candidate_mask,
        )

    def forward(
        self,
        demonstrations: Tensor,
        programs: Tensor | None,
        op_ids: Tensor,
        op_params: Tensor,
        demo_mask: Tensor,
        candidate_mask: Tensor,
    ) -> Tensor:
        """Return factorized evidence [B, T, K, D]."""
        b, t = demonstrations.shape[:2]
        k = op_ids.shape[1]

        histograms = self.build_histograms(
            demonstrations,
            demo_mask,
        )

        geometry_stats = self.geometry_statistics(
            histograms
        )

        geometry_ids = self.geometry_ids(
            op_ids,
            op_params,
            candidate_mask,
        )

        # Select each candidate's geometric alignment.
        selected_histograms = histograms.gather(
            2,
            geometry_ids[:, None, :, None, None].expand(
                b, t, k, 10, 10
            ),
        )

        selected_stats = geometry_stats.gather(
            2,
            geometry_ids[:, None, :, None].expand(
                b, t, k, self.GEOMETRY_FEATURE_DIM
            ),
        )

        all_stats = geometry_stats.flatten(
            -2
        )[:, :, None, :].expand(
            b, t, k, -1
        )

        geometry_identity = F.one_hot(
            geometry_ids,
            num_classes=self.NUM_GEOMETRIES,
        ).float()

        geometry_identity = geometry_identity[
            :, None
        ].expand(b, t, k, -1)

        geometry_features = torch.cat(
            (
                all_stats,
                selected_stats,
                geometry_identity,
            ),
            dim=-1,
        ).to(self.geometry_encoder[0].weight.dtype)

        geometry_evidence = self.geometry_encoder(
            geometry_features
        )

        # Normalize counts globally and conditionally
        # on each input color.
        global_mapping = selected_histograms / (
            self.grid_size ** 2
        )

        row_mapping = selected_histograms / (
            selected_histograms.sum(
                dim=-1,
                keepdim=True,
            ).clamp_min(1)
        )

        color_programs = self.encode_colors(
            op_ids,
            op_params,
            candidate_mask,
        )

        color_programs = color_programs[
            :, None
        ].expand(b, t, k, -1)

        color_features = torch.cat(
            (
                global_mapping.flatten(-2),
                row_mapping.flatten(-2),
                color_programs,
            ),
            dim=-1,
        ).to(self.color_encoder[0].weight.dtype)

        color_evidence = self.color_encoder(
            color_features
        )

        # Controlled representation ablations.
        # Preserve the fusion dimensions and architecture.
        if self.evidence_mode == "geometry_only":
            color_evidence = torch.zeros_like(
                color_evidence
            )

        elif self.evidence_mode == "color_only":
            geometry_evidence = torch.zeros_like(
                geometry_evidence
            )

        combined = torch.cat(
            (
                geometry_evidence,
                color_evidence,
                geometry_evidence * color_evidence,
            ),
            dim=-1,
        )

        evidence = self.fusion(combined)

        return mask_evidence(
            evidence,
            demo_mask,
            candidate_mask,
        )