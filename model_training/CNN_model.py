import torch.nn as nn


class DilatedCAN1DCNN(nn.Module):
    """
    Basic 1D CNN baseline for CAN window classification.

    Input:
        x shape: (batch_size, 82, 64)

    Output:
        logits shape: (batch_size,)
    """

    def __init__(
        self,
        in_channels: int = 82,
        hidden_channels: int = 64,
        dropout: float = 0.3
    ):
        super().__init__()

        self.feature_extractor = nn.Sequential(
            nn.Conv1d(
                in_channels=in_channels,
                out_channels=hidden_channels,
                kernel_size=3,
                padding=1,
                dilation=1
            ),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Conv1d(
                in_channels=hidden_channels,
                out_channels=hidden_channels * 2,
                kernel_size=3,
                padding=2,
                dilation=2
            ),
            nn.BatchNorm1d(hidden_channels * 2),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Conv1d(
                in_channels=hidden_channels * 2,
                out_channels=hidden_channels * 2,
                kernel_size=3,
                padding=4,
                dilation=4
            ),
            nn.BatchNorm1d(hidden_channels * 2),
            nn.ReLU(),
        )

        self.pool = nn.AdaptiveMaxPool1d(1)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        # x: (batch, 73, 64)
        features = self.feature_extractor(x)    # (batch, 128, 64)
        pooled = self.pool(features)            # (batch, 128, 1)
        pooled = pooled.squeeze(-1)             # (batch, 128)
        logits = self.classifier(pooled)        # (batch, 1)
        logits = logits.squeeze(-1)             # (batch,)
        return logits