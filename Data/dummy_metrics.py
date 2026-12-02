
import numpy as np

# Make results reproducible
np.random.seed(42)

# Dataset settings
num_samples = 300
num_metrics = 2
sequence_length = 12

X = []
y = []

for i in range(num_samples):

    # First half: normal behavior
    # Second half: overloaded behavior
    abnormal = i >= num_samples // 2

    if abnormal:
        cpu = np.random.normal(0.80, 0.08, sequence_length)
        ram = np.random.normal(0.78, 0.08, sequence_length)
    else:
        cpu = np.random.normal(0.25, 0.08, sequence_length)
        ram = np.random.normal(0.40, 0.07, sequence_length)

    # Keep normalized metrics between 0 and 1
    cpu = np.clip(cpu, 0, 1)
    ram = np.clip(ram, 0, 1)

    # Shape: metrics x time steps
    sequence = np.array(
        [cpu, ram],
        dtype=np.float32
    )

    X.append(sequence)

    # Synthetic health target:
    # Higher CPU/RAM utilization means lower health
    health = 1.0 - (
        0.55 * np.mean(cpu) +
        0.45 * np.mean(ram)
    )

    y.append(np.clip(health, 0, 1))

# Convert to NumPy arrays
X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.float32)

# Save the dataset in the project data folder
np.savez("data/dummy_metrics.npz", X=X, y=y)

print("Dummy dataset created successfully!")
print("Input shape:", X.shape)
print("Health labels shape:", y.shape)
print("First sample shape:", X[0].shape)
print("Normal sample health:", round(float(y[0]), 3))
print("Overloaded sample health:", round(float(y[-1]), 3))
