"""CNN encoders for ARC input-output demonstration sequences."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class SharedCNNGridEncoder(nn.Module):
    """Map integer ARC demonstration pairs to fixed-size embeddings.

    Input:  demonstrations [B, T, 2, H, W] with colors in [0, 9]
    Mask:   demonstration_mask [B, T] (True for valid demonstrations)
    Output: embeddings [B, T, D], zeroed at padded positions
    """

    def __init__(
        self,
        embedding_dim: int = 128,
        grid_embedding_dim: int = 64,
        hidden_channels: int = 32,
        grid_size: int = 5,
    ) -> None:
        super().__init__()

        if min(
            embedding_dim,
            grid_embedding_dim,
            hidden_channels,
            grid_size,
        ) <= 0:
            raise ValueError("All encoder dimensions must be positive")

        self.grid_size = grid_size
        self.grid_embedding_dim = grid_embedding_dim

        self.grid_encoder = nn.Sequential(
            nn.Conv2d(
                10,
                hidden_channels,
                kernel_size=3,
                padding=1,
            ),
            nn.ReLU(),
            nn.Conv2d(
                hidden_channels,
                2 * hidden_channels,
                kernel_size=3,
                padding=1,
            ),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(
                2 * hidden_channels * grid_size * grid_size,
                grid_embedding_dim,
            ),
            nn.ReLU(),
        )

        self.pair_projection = nn.Linear(
            2 * grid_embedding_dim,
            embedding_dim,
        )

    def forward(
        self,
        demonstrations: Tensor,
        demonstration_mask: Tensor | None = None,
    ) -> Tensor:
        if demonstrations.ndim != 5 or demonstrations.shape[2] != 2:
            raise ValueError(
                "Expected demonstrations with shape [B, T, 2, H, W]"
            )

        batch_size, steps, _, height, width = demonstrations.shape

        if (height, width) != (self.grid_size, self.grid_size):
            raise ValueError(
                f"Expected {self.grid_size}x{self.grid_size} grids"
            )

        if demonstrations.dtype not in (
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        ):
            raise TypeError("ARC grids must contain integer color IDs")

        if demonstration_mask is not None:
            if demonstration_mask.shape != (batch_size, steps):
                raise ValueError(
                    "Expected demonstration_mask with shape [B, T]"
                )

            if demonstration_mask.dtype != torch.bool:
                raise TypeError(
                    "demonstration_mask must be a boolean tensor"
                )

            # Mask before one-hot encoding so padded values are safe.
            demonstrations = demonstrations.masked_fill(
                ~demonstration_mask[:, :, None, None, None],
                0,
            )

        if torch.any((demonstrations < 0) | (demonstrations > 9)):
            raise ValueError(
                "Unmasked ARC colors must be in the range 0..9"
            )

        # Flatten batch, time, and input/output dimensions.
        grids = demonstrations.reshape(
            batch_size * steps * 2,
            height,
            width,
        )

        # Integer colors -> one-hot CNN channels.
        colors = F.one_hot(grids.long(), num_classes=10)
        colors = colors.permute(0, 3, 1, 2).to(
            dtype=self.grid_encoder[0].weight.dtype
        )

        # Both grids pass through the same learned CNN.
        grid_embeddings = self.grid_encoder(colors)

        # Concatenate input and output representations.
        pairs = grid_embeddings.reshape(
            batch_size,
            steps,
            2 * self.grid_embedding_dim,
        )

        embeddings = self.pair_projection(pairs)

        if demonstration_mask is not None:
            embeddings = embeddings.masked_fill(
                ~demonstration_mask.unsqueeze(-1),
                0,
            )

        return embeddings


class JointCNNGridEncoder(nn.Module):
    """Encode input-output grids jointly using a shared spatial frame.

    The input and output grids are stacked as 20 one-hot channels
    before entering the CNN.

    forward() returns the original [B, T, D] embeddings.

    forward_with_spatial() additionally returns intermediate spatial
    feature maps [B, T, C, H, W] for relational attention.

    The original joint_encoder layers and state_dict parameter names
    are preserved for backward compatibility with existing checkpoints.
    """

    def __init__(
        self,
        embedding_dim: int = 128,
        grid_embedding_dim: int = 64,
        hidden_channels: int = 32,
        grid_size: int = 5,
    ) -> None:
        super().__init__()

        if min(
            embedding_dim,
            grid_embedding_dim,
            hidden_channels,
            grid_size,
        ) <= 0:
            raise ValueError("All encoder dimensions must be positive")

        self.grid_size = grid_size
        self.spatial_channels = 2 * hidden_channels

        # Preserve the original layer ordering and parameter names.
        self.joint_encoder = nn.Sequential(
            nn.Conv2d(
                20,
                hidden_channels,
                kernel_size=3,
                padding=1,
            ),
            nn.ReLU(),
            nn.Conv2d(
                hidden_channels,
                2 * hidden_channels,
                kernel_size=3,
                padding=1,
            ),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(
                2 * hidden_channels * grid_size * grid_size,
                grid_embedding_dim,
            ),
            nn.ReLU(),
            nn.Linear(
                grid_embedding_dim,
                embedding_dim,
            ),
        )

    def _prepare_channels(
        self,
        demonstrations: Tensor,
        demonstration_mask: Tensor | None,
    ) -> tuple[Tensor, int, int]:
        """Validate demonstrations and construct joint CNN inputs."""

        if demonstrations.ndim != 5 or demonstrations.shape[2] != 2:
            raise ValueError(
                "Expected demonstrations with shape [B, T, 2, H, W]"
            )

        batch_size, steps, _, height, width = demonstrations.shape

        if (height, width) != (self.grid_size, self.grid_size):
            raise ValueError(
                f"Expected {self.grid_size}x{self.grid_size} grids"
            )

        if demonstrations.dtype not in (
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        ):
            raise TypeError("ARC grids must contain integer color IDs")

        if demonstration_mask is not None:
            if demonstration_mask.shape != (batch_size, steps):
                raise ValueError(
                    "Expected demonstration_mask with shape [B, T]"
                )

            if demonstration_mask.dtype != torch.bool:
                raise TypeError(
                    "demonstration_mask must be a boolean tensor"
                )

            # Mask padding before one-hot encoding.
            demonstrations = demonstrations.masked_fill(
                ~demonstration_mask[:, :, None, None, None],
                0,
            )

        if torch.any((demonstrations < 0) | (demonstrations > 9)):
            raise ValueError(
                "Unmasked ARC colors must be in the range 0..9"
            )

        # Keep the two grids together for joint feature extraction.
        grids = demonstrations.reshape(
            batch_size * steps,
            2,
            height,
            width,
        )

        # Each grid has 10 one-hot color channels.
        # Concatenating both grids yields 20 CNN input channels.
        one_hot = F.one_hot(
            grids.long(),
            num_classes=10,
        )

        paired_channels = one_hot.permute(
            0, 1, 4, 2, 3
        ).reshape(
            batch_size * steps,
            20,
            height,
            width,
        )

        paired_channels = paired_channels.to(
            dtype=self.joint_encoder[0].weight.dtype
        )

        return paired_channels, batch_size, steps

    def forward_with_spatial(
        self,
        demonstrations: Tensor,
        demonstration_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return global embeddings and intermediate spatial features.

        Returns:
            embeddings: [B, T, D]
            spatial:    [B, T, C, H, W]

        Padded positions are zeroed in both outputs.
        """

        channels, batch_size, steps = self._prepare_channels(
            demonstrations,
            demonstration_mask,
        )

        # The first four layers are the original convolutional stack:
        # Conv2d -> ReLU -> Conv2d -> ReLU.
        #
        # Preserve the resulting spatial feature maps before flattening.
        spatial = self.joint_encoder[:4](channels)

        # The remaining layers compute the original global embedding:
        # Flatten -> Linear -> ReLU -> Linear.
        embeddings = self.joint_encoder[4:](spatial)

        spatial = spatial.reshape(
            batch_size,
            steps,
            self.spatial_channels,
            self.grid_size,
            self.grid_size,
        )

        embeddings = embeddings.reshape(
            batch_size,
            steps,
            -1,
        )

        # Padded demonstrations must not contribute evidence.
        if demonstration_mask is not None:
            spatial = spatial.masked_fill(
                ~demonstration_mask[:, :, None, None, None],
                0,
            )

            embeddings = embeddings.masked_fill(
                ~demonstration_mask.unsqueeze(-1),
                0,
            )

        return embeddings, spatial

    def forward(
        self,
        demonstrations: Tensor,
        demonstration_mask: Tensor | None = None,
    ) -> Tensor:
        """Preserve the original global-embedding interface."""

        embeddings, _ = self.forward_with_spatial(
            demonstrations,
            demonstration_mask,
        )

        return embeddings