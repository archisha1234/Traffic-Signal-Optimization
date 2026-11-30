import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.data import Data, Batch
from torch_geometric.nn import GATConv


# ============================================================
# 1. Load dataset
# ============================================================

DATA_FILE = "max_pressure_dataset.csv"

df = pd.read_csv(DATA_FILE)

print("Dataset shape:", df.shape)


# ============================================================
# 2. Extract features and labels
# ============================================================

feature_columns = [
    col for col in df.columns
    if not col.startswith("action_") and col != "step"
]

action_columns = [
    "action_J16",
    "action_J15",
    "action_J19",
    "action_J20"
]

X = df[feature_columns].values
Y = df[action_columns].values

# Phase 0 -> class 0
# Phase 2 -> class 1
Y = (Y == 2).astype(int)


# ============================================================
# 3. Time-based train/test split
# ============================================================

split_index = int(0.8 * len(X))

X_train = X[:split_index]
X_test = X[split_index:]

Y_train = Y[:split_index]
Y_test = Y[split_index:]

print("Training samples:", len(X_train))
print("Test samples:", len(X_test))


# ============================================================
# 4. Convert to tensors and normalize
# ============================================================

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

Y_train = torch.tensor(Y_train, dtype=torch.long)
Y_test = torch.tensor(Y_test, dtype=torch.long)

# Calculate normalization ONLY from training data
mean = X_train.mean(dim=0)
std = X_train.std(dim=0)

std[std == 0] = 1.0

X_train = (X_train - mean) / std
X_test = (X_test - mean) / std


# Save normalization parameters for inference
torch.save(
    {
        "mean": mean,
        "std": std
    },
    "gat_normalization.pth"
)


# ============================================================
# 5. Graph structure
# ============================================================

edge_index = torch.tensor(
    [
        [0, 1, 0, 2, 1, 3, 2, 3],
        [1, 0, 2, 0, 3, 1, 3, 2]
    ],
    dtype=torch.long
)


# ============================================================
# 6. GAT model
# ============================================================

class TrafficGAT(nn.Module):

    def __init__(self, in_channels=12, hidden_channels=32):

        super().__init__()

        self.gat1 = GATConv(
            in_channels,
            hidden_channels,
            heads=4,
            concat=True
        )

        self.gat2 = GATConv(
            hidden_channels * 4,
            hidden_channels,
            heads=1,
            concat=False
        )

        self.classifier = nn.Linear(
            hidden_channels,
            2
        )

    def forward(self, x, edge_index):

        x = self.gat1(x, edge_index)
        x = F.elu(x)

        x = self.gat2(x, edge_index)
        x = F.elu(x)

        x = self.classifier(x)

        return x


# ============================================================
# 7. Create training graphs
# ============================================================

train_graphs = []

for i in range(len(X_train)):

    node_features = X_train[i].reshape(4, 12)

    labels = Y_train[i]

    graph = Data(
        x=node_features,
        edge_index=edge_index,
        y=labels
    )

    train_graphs.append(graph)


train_dataset = Batch.from_data_list(train_graphs)

print("Training graphs:", len(train_graphs))
print("Training nodes:", train_dataset.x.shape)


# ============================================================
# 8. Create test graphs
# ============================================================

test_graphs = []

for i in range(len(X_test)):

    node_features = X_test[i].reshape(4, 12)

    labels = Y_test[i]

    graph = Data(
        x=node_features,
        edge_index=edge_index,
        y=labels
    )

    test_graphs.append(graph)


test_dataset = Batch.from_data_list(test_graphs)

print("Test graphs:", len(test_graphs))
print("Test nodes:", test_dataset.x.shape)


# ============================================================
# 9. Model and optimizer
# ============================================================

model = TrafficGAT()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=1e-4
)

loss_function = nn.CrossEntropyLoss()


# ============================================================
# 10. Training
# ============================================================

epochs = 100

print("\nStarting GAT training...\n")


for epoch in range(epochs):

    model.train()

    optimizer.zero_grad()

    output = model(
        train_dataset.x,
        train_dataset.edge_index
    )

    loss = loss_function(
        output,
        train_dataset.y
    )

    loss.backward()

    optimizer.step()

    predictions = output.argmax(dim=1)

    accuracy = (
        predictions == train_dataset.y
    ).float().mean().item()

    if (epoch + 1) % 10 == 0:

        print(
            f"Epoch {epoch + 1:3d} | "
            f"Loss: {loss.item():.4f} | "
            f"Train Accuracy: {accuracy:.4f}"
        )


# ============================================================
# 11. Evaluate on unseen test portion
# ============================================================

model.eval()

with torch.no_grad():

    test_output = model(
        test_dataset.x,
        test_dataset.edge_index
    )

    test_predictions = test_output.argmax(dim=1)

    test_accuracy = (
        test_predictions == test_dataset.y
    ).float().mean().item()


print("\nTest Accuracy:", f"{test_accuracy:.4f}")


# ============================================================
# 12. Save model
# ============================================================

torch.save(
    model.state_dict(),
    "traffic_gat.pth"
)

print("\nTraining complete.")
print("Model saved to: src/traffic_gat.pth")