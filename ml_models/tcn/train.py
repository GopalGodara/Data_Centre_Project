
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from model import TCNHealthModel


def main():
    # Load the synthetic dataset
    data = np.load("data/dummy_metrics.npz")

    X = torch.tensor(data["X"], dtype=torch.float32)
    y = torch.tensor(data["y"], dtype=torch.float32)

    print("Dataset loaded successfully!")
    print("Input shape:", X.shape)
    print("Target shape:", y.shape)

    # Create batches
    dataset = TensorDataset(X, y)
    loader = DataLoader(dataset, batch_size=16, shuffle=True)

    # Create model, loss function and optimizer
    model = TCNHealthModel(num_metrics=2)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # Train model
    epochs = 50

    for epoch in range(epochs):
        total_loss = 0.0

        for batch_X, batch_y in loader:
            optimizer.zero_grad()

            predictions = model(batch_X)
            loss = criterion(predictions, batch_y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            average_loss = total_loss / len(loader)
            print(
                f"Epoch {epoch + 1}/{epochs}, "
                f"Loss: {average_loss:.4f}"
            )

    # Save model weights
    from pathlib import Path
    _out = Path(__file__).resolve().parent.parent.parent / "Artifacts" / "tcn_health_model.pth"
    _out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), str(_out))
    print("\nTraining completed!")
    print("Saved model:", _out)


if __name__ == "__main__":
    main()
