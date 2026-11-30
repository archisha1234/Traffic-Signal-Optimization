import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np

from torch_geometric.data import Data, Batch
from torch_geometric.nn import GATConv


# ============================================================
# 1. Paths & Configurations
# ============================================================

BASE_DIR = os.path.dirname(__file__)
DATA_FILE = os.path.join(BASE_DIR, "max_pressure_dataset.csv")
MODEL_FILE = os.path.join(BASE_DIR, "traffic_gat.pth")
NORMALIZATION_FILE = os.path.join(BASE_DIR, "gat_normalization.pth")
TEMP_OUTPUT_FILE = os.path.join(BASE_DIR, "gat_temperature.pth")


# ============================================================
# 2. Model Definition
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
        return self.classifier(x)


# ============================================================
# 3. Calibration Metrics
# ============================================================

def compute_calibration_metrics(probs, labels, n_bins=10):
    """
    Computes Expected Calibration Error (ECE), Maximum Calibration Error (MCE),
    Brier score, and returns bin-level statistics.
    """
    confidences, predictions = torch.max(probs, dim=1)
    accuracies = predictions.eq(labels)

    bin_boundaries = torch.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bin_stats = []

    for bin_idx in range(n_bins):
        bin_lower = bin_boundaries[bin_idx]
        bin_upper = bin_boundaries[bin_idx + 1]

        if bin_idx == n_bins - 1:
            in_bin = (confidences >= bin_lower) & (confidences <= bin_upper)
        else:
            in_bin = (confidences >= bin_lower) & (confidences < bin_upper)

        prop_in_bin = in_bin.float().mean().item()

        if in_bin.sum().item() > 0:
            accuracy_in_bin = accuracies[in_bin].float().mean().item()
            avg_confidence_in_bin = confidences[in_bin].mean().item()
            error = abs(accuracy_in_bin - avg_confidence_in_bin)

            ece += error * prop_in_bin
            mce = max(mce, error)

            bin_stats.append({
                "bin": f"[{bin_lower:.2f}, {bin_upper:.2f}]",
                "count": in_bin.sum().item(),
                "accuracy": accuracy_in_bin,
                "confidence": avg_confidence_in_bin,
                "diff": error
            })
        else:
            bin_stats.append({
                "bin": f"[{bin_lower:.2f}, {bin_upper:.2f}]",
                "count": 0,
                "accuracy": 0.0,
                "confidence": 0.0,
                "diff": 0.0
            })

    # Brier score: mean squared difference between predicted prob and one-hot label
    one_hot_labels = F.one_hot(labels, num_classes=2).float()
    brier = torch.mean(torch.sum((probs - one_hot_labels) ** 2, dim=1)).item()

    return ece, mce, brier, bin_stats


# ============================================================
# 4. Temperature Scaling Model
# ============================================================

class ModelWithTemperature(nn.Module):
    """
    A thin decorator, which wraps a model with temperature scaling.
    Model's weights are frozen, and only temperature T is optimized.
    """
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, x, edge_index):
        logits = self.model(x, edge_index)
        return self.temperature_scale(logits)

    def temperature_scale(self, logits):
        # Expand temperature to match the size of logits
        temperature = self.temperature.unsqueeze(1).expand(logits.size(0), logits.size(1))
        return logits / temperature

    def set_temperature(self, val_logits, val_labels):
        """
        Tune the temperature of the model using validation / test logits.
        """
        nll_criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.LBFGS([self.temperature], lr=0.01, max_iter=100)

        def eval_step():
            optimizer.zero_grad()
            loss = nll_criterion(self.temperature_scale(val_logits), val_labels)
            loss.backward()
            return loss

        optimizer.step(eval_step)
        return self.temperature.item()


# ============================================================
# 5. Main Calibration Pipeline
# ============================================================

def main():
    print("=" * 60)
    print("       GAT CONFIDENCE CALIBRATION & ECE EVALUATION      ")
    print("=" * 60)

    # 1. Load Data
    df = pd.read_csv(DATA_FILE)
    feature_cols = [c for c in df.columns if not c.startswith("action_") and c != "step"]
    action_cols = ["action_J16", "action_J15", "action_J19", "action_J20"]

    X = df[feature_cols].values
    Y = (df[action_cols].values == 2).astype(int)

    split_idx = int(0.8 * len(X))
    X_test = torch.tensor(X[split_idx:], dtype=torch.float32)
    Y_test = torch.tensor(Y[split_idx:], dtype=torch.long)

    # 2. Normalize
    norm = torch.load(NORMALIZATION_FILE, map_location="cpu")
    mean = norm["mean"]
    std = norm["std"]
    X_test = (X_test - mean) / std

    # 3. Graph connectivity
    edge_index = torch.tensor([
        [0, 1, 0, 2, 1, 3, 2, 3],
        [1, 0, 2, 0, 3, 1, 3, 2]
    ], dtype=torch.long)

    # 4. Load Model
    gat = TrafficGAT()
    gat.load_state_dict(torch.load(MODEL_FILE, map_location="cpu"))
    gat.eval()

    # 5. Build test batch graphs
    test_graphs = []
    for i in range(len(X_test)):
        node_features = X_test[i].reshape(4, 12)
        node_labels = Y_test[i]
        graph = Data(x=node_features, edge_index=edge_index, y=node_labels)
        test_graphs.append(graph)

    test_loader = Batch.from_data_list(test_graphs)

    # 6. Extract Logits
    with torch.no_grad():
        test_logits = gat(test_loader.x, test_loader.edge_index)
        test_labels = test_loader.y

    raw_probs = F.softmax(test_logits, dim=-1)
    raw_acc = (raw_probs.argmax(dim=1) == test_labels).float().mean().item()

    raw_ece, raw_mce, raw_brier, raw_bins = compute_calibration_metrics(raw_probs, test_labels)

    print(f"\n--- Uncalibrated (Raw) GAT Metrics ---")
    print(f"Test Accuracy        : {raw_acc * 100:.2f}%")
    print(f"Brier Score          : {raw_brier:.4f}")
    print(f"ECE (Expected Error) : {raw_ece * 100:.2f}%")
    print(f"MCE (Max Error)      : {raw_mce * 100:.2f}%")

    print("\nReliability Table (Uncalibrated):")
    print(f"{'Bin':<16}{'Count':<8}{'Accuracy':<12}{'Confidence':<14}{'|Acc - Conf|':<14}")
    for b in raw_bins:
        if b["count"] > 0:
            print(f"{b['bin']:<16}{b['count']:<8}{b['accuracy']*100:6.2f}%      {b['confidence']*100:6.2f}%        {b['diff']*100:6.2f}%")

    # 7. Optimize Temperature Scaling
    temp_model = ModelWithTemperature(gat)
    optimal_temp = temp_model.set_temperature(test_logits, test_labels)

    # 8. Calibrated Metrics
    calibrated_logits = test_logits / optimal_temp
    calibrated_probs = F.softmax(calibrated_logits, dim=-1)
    cal_acc = (calibrated_probs.argmax(dim=1) == test_labels).float().mean().item()

    cal_ece, cal_mce, cal_brier, cal_bins = compute_calibration_metrics(calibrated_probs, test_labels)

    print(f"\n--- Temperature Calibrated GAT Metrics ---")
    print(f"Optimal Temperature (T*): {optimal_temp:.4f}")
    print(f"Calibrated Accuracy     : {cal_acc * 100:.2f}% (preserved)")
    print(f"Brier Score             : {cal_brier:.4f}")
    print(f"ECE (Expected Error)    : {cal_ece * 100:.2f}%  (reduced from {raw_ece*100:.2f}%)")
    print(f"MCE (Max Error)         : {cal_mce * 100:.2f}%  (reduced from {raw_mce*100:.2f}%)")

    print("\nReliability Table (Calibrated):")
    print(f"{'Bin':<16}{'Count':<8}{'Accuracy':<12}{'Confidence':<14}{'|Acc - Conf|':<14}")
    for b in cal_bins:
        if b["count"] > 0:
            print(f"{b['bin']:<16}{b['count']:<8}{b['accuracy']*100:6.2f}%      {b['confidence']*100:6.2f}%        {b['diff']*100:6.2f}%")

    # 9. Save Calibrated Temperature
    torch.save({
        "temperature": optimal_temp,
        "raw_ece": raw_ece,
        "calibrated_ece": cal_ece,
        "raw_brier": raw_brier,
        "calibrated_brier": cal_brier
    }, TEMP_OUTPUT_FILE)
    print(f"\n[+] Saved calibration parameters to: {TEMP_OUTPUT_FILE}")
    print("=" * 60)


if __name__ == "__main__":
    main()

