
import torch
import torch.nn as nn


class PatchTST(nn.Module):
    """Patch-based Transformer for univariate 24-hour carbon forecasting."""

    def __init__(
        self,
        context_length=168,
        patch_length=24,
        patch_stride=12,
        forecast_horizon=24,
        d_model=64,
        n_heads=4,
        num_layers=3,
        dropout=0.1,
    ):
        super().__init__()

        if context_length < patch_length:
            raise ValueError("context_length must be >= patch_length")

        self.context_length = context_length
        self.patch_length = patch_length
        self.patch_stride = patch_stride
        self.forecast_horizon = forecast_horizon

        self.num_patches = (
            (context_length - patch_length) // patch_stride
        ) + 1

        self.patch_embedding = nn.Linear(patch_length, d_model)
        self.position_embedding = nn.Parameter(
            torch.zeros(1, self.num_patches, d_model)
        )

        nn.init.trunc_normal_(self.position_embedding, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
        )

        self.head = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(self.num_patches * d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, forecast_horizon),
        )

    def forward(self, x):
        """
        x: [batch, context_length]
        returns: [batch, forecast_horizon]
        """
        if x.ndim != 2:
            raise ValueError("Expected input shape [batch, context_length]")

        if x.shape[1] != self.context_length:
            raise ValueError(
                f"Expected {self.context_length} input points, "
                f"received {x.shape[1]}"
            )

        # Instance normalization, calculated independently per sample.
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-5)
        normalized = (x - mean) / std

        # Divide the time series into overlapping temporal patches.
        patches = normalized.unfold(
            dimension=1,
            size=self.patch_length,
            step=self.patch_stride,
        )

        # [batch, patches, patch_length] -> [batch, patches, d_model]
        encoded = self.patch_embedding(patches)
        encoded = encoded + self.position_embedding

        encoded = self.encoder(encoded)
        forecast = self.head(encoded)

        # Return predictions in original carbon-intensity units.
        return forecast * std + mean
