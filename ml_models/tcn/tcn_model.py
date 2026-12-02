
import torch
import torch.nn as nn


class TCNHealthModel(nn.Module):

    def __init__(self, num_metrics=2):
        super().__init__()

        self.conv1 = nn.Conv1d(
            in_channels=num_metrics,
            out_channels=16,
            kernel_size=3,
            padding=1
        )

        self.conv2 = nn.Conv1d(
            in_channels=16,
            out_channels=32,
            kernel_size=3,
            padding=1
        )

        self.relu = nn.ReLU()
        self.output_layer = nn.Linear(32, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = x.mean(dim=2)
        x = self.output_layer(x)
        return self.sigmoid(x).squeeze(-1)


if __name__ == "__main__":
    model = TCNHealthModel()
    sample = torch.rand(1, 2, 12)

    score = model(sample)

    print("TCN model created successfully!")
    print("Input shape:", sample.shape)
    print("Output shape:", score.shape)
    print("Predicted health score:", round(score.item(), 4))
