import os
import math
import traci
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GATConv


# ============================================================
# 1. Paths
# ============================================================

SUMO_BINARY = os.environ.get("SUMO_BINARY", "sumo-gui")

CONFIG_FILE = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "sumo",
    "simulation_test.sumocfg"
)

MODEL_FILE = os.path.join(
    os.path.dirname(__file__),
    "traffic_gat.pth"
)

NORMALIZATION_FILE = os.path.join(
    os.path.dirname(__file__),
    "gat_normalization.pth"
)


# ============================================================
# 2. Junction definitions
# ============================================================

junctions = {
    "J16": {
        "incoming": [
            "N1_J16",
            "W1_J16",
            "J15_J16",
            "J19_J16"
        ],
        "outgoing": [
            "J16_N1",
            "J16_W1",
            "J16_J15",
            "J16_J19"
        ]
    },

    "J15": {
        "incoming": [
            "N2_J15",
            "J16_J15",
            "J20_J15",
            "E1_J15"
        ],
        "outgoing": [
            "J15_N2",
            "J15_J16",
            "J15_J20",
            "J15_E1"
        ]
    },

    "J19": {
        "incoming": [
            "J16_J19",
            "W3_J19",
            "J20_J19",
            "S1_J19"
        ],
        "outgoing": [
            "J19_J16",
            "J19_W3",
            "J19_J20",
            "J19_S1"
        ]
    },

    "J20": {
        "incoming": [
            "J15_J20",
            "J19_J20",
            "S2_J20",
            "E3_J20"
        ],
        "outgoing": [
            "J20_J15",
            "J20_J19",
            "J20_S2",
            "J20_E3"
        ]
    }
}


# ============================================================
# 3. Graph structure
# ============================================================

edge_index = torch.tensor(
    [
        [0, 1, 0, 2, 1, 3, 2, 3],
        [1, 0, 2, 0, 3, 1, 3, 2]
    ],
    dtype=torch.long
)


# ============================================================
# 4. GAT model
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
# 5. Load trained model
# ============================================================

model = TrafficGAT()
model.load_state_dict(
    torch.load(MODEL_FILE, map_location="cpu")
)
model.eval()
signal_state = {}

normalization = torch.load(
    NORMALIZATION_FILE,
    map_location="cpu"
)

mean = normalization["mean"]
std = normalization["std"]

print("GAT model loaded.")


# ============================================================
# 6. Feature extraction
# ============================================================

def get_node_features():

    features = []

    for junction in junctions:

        incoming = junctions[junction]["incoming"]
        outgoing = junctions[junction]["outgoing"]

        node_features = []

        for in_edge, out_edge in zip(
            incoming,
            outgoing
        ):

            queue = traci.edge.getLastStepHaltingNumber(
                in_edge
            )

            waiting = traci.edge.getWaitingTime(
                in_edge
            )

            pressure = (
                queue
                - traci.edge.getLastStepHaltingNumber(
                    out_edge
                )
            )

            node_features.extend([
                queue,
                waiting,
                pressure
            ])

        features.append(node_features)

    return features


# ============================================================
# 7. Apply GAT phase decisions
# ============================================================

def apply_gat_actions(actions):

    for junction, action in zip(junctions.keys(), actions):

        # Initialize controller state on first use
        if junction not in signal_state:
            signal_state[junction] = {
                "current_phase": 0,
                "green_time": 0,
                "yellow_remaining": 0,
                "next_phase": None
            }

        state = signal_state[junction]

        # ----------------------------------------
        # Currently in yellow transition
        # ----------------------------------------
        if state["yellow_remaining"] > 0:

            state["yellow_remaining"] -= 1

            if state["yellow_remaining"] == 0:

                phase = state["next_phase"]

                program = traci.trafficlight.getAllProgramLogics(
                    junction
                )[0]

                traci.trafficlight.setRedYellowGreenState(
                    junction,
                    program.phases[phase].state
                )

                state["current_phase"] = phase
                state["green_time"] = 0
                state["next_phase"] = None

            continue

        # ----------------------------------------
        # Normal green operation
        # ----------------------------------------
        state["green_time"] += 1

        # Minimum green time
        if state["green_time"] < 10:
            continue

        desired_phase = 0 if action == 0 else 2

        # Stay if GAT selected current phase
        if desired_phase == state["current_phase"]:
            continue

        # ----------------------------------------
        # Start yellow transition
        # ----------------------------------------
        program = traci.trafficlight.getAllProgramLogics(
            junction
        )[0]

        if state["current_phase"] == 0:
            yellow_phase = 1
        else:
            yellow_phase = 3

        traci.trafficlight.setRedYellowGreenState(
            junction,
            program.phases[yellow_phase].state
        )

        state["yellow_remaining"] = 3
        state["next_phase"] = desired_phase


# ============================================================
# 8. Start SUMO
# ============================================================

traci.start([
    SUMO_BINARY,
    "-c",
    CONFIG_FILE
])

print("Connected to SUMO!")


# ============================================================
# 9. Run GAT controller with Uncertainty Estimation
# ============================================================

steps = 3600

total_waiting_time = 0.0
total_queue_length = 0
completed_vehicles = 0

# Metrics for uncertainty tracking per junction
junction_keys = list(junctions.keys())
uncertainty_stats = {
    j: {
        "conf_sum": 0.0,
        "entropy_sum": 0.0,
        "norm_entropy_sum": 0.0,
        "low_conf_count": 0,    # Confidence < 0.60
        "phase0_count": 0,
        "phase2_count": 0
    }
    for j in junction_keys
}


for step in range(steps):

    traci.simulationStep()


    # --------------------------------
    # Extract traffic state
    # --------------------------------

    node_features = get_node_features()

    x = torch.tensor(
        node_features,
        dtype=torch.float32
    )

    x = (x - mean.reshape(4, 12)) / std.reshape(4, 12)


    # --------------------------------
    # Predict signal phases & calculate uncertainty
    # --------------------------------

    with torch.no_grad():

        output = model(
            x,
            edge_index
        )

        # Softmax probabilities over class 0 (Phase 0) and class 1 (Phase 2)
        probabilities = F.softmax(output, dim=-1)

        # Predicted action: 0 -> Phase 0, 1 -> Phase 2
        predictions = probabilities.argmax(dim=1)

        # Confidence: maximum class probability
        confidences, _ = probabilities.max(dim=1)

        # Predictive entropy: H(p) = -sum(p * log(p))
        eps = 1e-8
        entropies = -torch.sum(probabilities * torch.log(probabilities + eps), dim=-1)

        # Normalized entropy in [0.0, 1.0] using log(2) as base denominator
        norm_entropies = entropies / math.log(2.0)


    actions = predictions.tolist()

    # Per-junction prediction dictionary (prepared for Trust Supervisor)
    junction_uncertainty = {}
    for idx, junction_id in enumerate(junction_keys):
        pred_act = actions[idx]
        desired_phase = 0 if pred_act == 0 else 2
        conf = confidences[idx].item()
        ent = entropies[idx].item()
        norm_ent = norm_entropies[idx].item()
        p0 = probabilities[idx, 0].item()
        p2 = probabilities[idx, 1].item()

        junction_uncertainty[junction_id] = {
            "action": pred_act,
            "phase": desired_phase,
            "p_phase0": p0,
            "p_phase2": p2,
            "confidence": conf,
            "entropy": ent,
            "norm_entropy": norm_ent
        }

        # Track running metrics
        stats = uncertainty_stats[junction_id]
        stats["conf_sum"] += conf
        stats["entropy_sum"] += ent
        stats["norm_entropy_sum"] += norm_ent
        if conf < 0.60:
            stats["low_conf_count"] += 1
        if desired_phase == 0:
            stats["phase0_count"] += 1
        else:
            stats["phase2_count"] += 1

    # Periodic console monitoring of AI uncertainty (every 100 steps)
    if step % 100 == 0 or step == steps - 1:
        print(f"\n[Step {step:04d}/{steps}] GAT Predictions & Uncertainty:")
        for junction_id, data in junction_uncertainty.items():
            flag = " [!] LOW CONFIDENCE" if data["confidence"] < 0.60 else ""
            print(
                f"  {junction_id}: Phase {data['phase']} | "
                f"P(0)={data['p_phase0']:.3f}, P(2)={data['p_phase2']:.3f} | "
                f"Conf: {data['confidence'] * 100:5.1f}% | "
                f"NormEntropy: {data['norm_entropy']:.3f}{flag}"
            )


    # --------------------------------
    # Apply GAT decisions
    # --------------------------------

    apply_gat_actions(actions)


    # --------------------------------
    # Evaluation metrics
    # --------------------------------

    vehicle_ids = traci.vehicle.getIDList()

    step_waiting = 0
    step_queue = 0

    for vehicle_id in vehicle_ids:

        waiting = traci.vehicle.getWaitingTime(
            vehicle_id
        )

        step_waiting += waiting

        speed = traci.vehicle.getSpeed(
            vehicle_id
        )

        if speed < 0.1:
            step_queue += 1

    total_waiting_time += step_waiting
    total_queue_length += step_queue

    completed_vehicles += (
        traci.simulation.getArrivedNumber()
    )


traci.close()


# ============================================================
# 10. Final results & Uncertainty Summary
# ============================================================

average_waiting_time = (
    total_waiting_time / completed_vehicles
    if completed_vehicles > 0
    else 0
)

average_queue_length = (
    total_queue_length / steps
)


print("\n" + "=" * 55)
print("             GAT CONTROLLER RESULTS               ")
print("=" * 55)

print(
    f"Simulation steps       : {steps}"
)

print(
    f"Average waiting time   : "
    f"{average_waiting_time:.2f} s"
)

print(
    f"Average queue length   : "
    f"{average_queue_length:.2f} vehicles"
)

print(
    f"Completed vehicles     : "
    f"{completed_vehicles}"
)

print("-" * 55)
print("       GAT UNCERTAINTY & CONFIDENCE PROFILE       ")
print("-" * 55)
print(f"{'Junction':<10}{'Avg Conf':<12}{'Avg NormEnt':<14}{'Low Conf (<60%)':<16}")

total_conf = 0.0
total_norm_ent = 0.0
for j_id in junction_keys:
    st = uncertainty_stats[j_id]
    avg_c = (st["conf_sum"] / steps) * 100
    avg_e = st["norm_entropy_sum"] / steps
    low_pct = (st["low_conf_count"] / steps) * 100
    total_conf += avg_c
    total_norm_ent += avg_e
    print(f"{j_id:<10}{avg_c:6.2f}%      {avg_e:6.3f}        {low_pct:5.2f}% ({st['low_conf_count']} steps)")

net_avg_conf = total_conf / len(junction_keys)
net_avg_norm_ent = total_norm_ent / len(junction_keys)
print("-" * 55)
print(f"Network Mean Confidence    : {net_avg_conf:.2f}%")
print(f"Network Mean Norm Entropy  : {net_avg_norm_ent:.3f}")
print("=" * 55)
