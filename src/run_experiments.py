import os
import sys
import math
import json
import time
import traci
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# Ensure src directory is in sys.path regardless of execution working directory
sys.path.insert(0, os.path.dirname(__file__))

from torch_geometric.nn import GATConv
from state_reconstructor import SpatialNeighborReconstructor
from trust_supervisor import TrustSupervisor, ControlMode
from max_pressure_controller import MaxPressureController


# ============================================================
# 1. Environment & Paths
# ============================================================

SUMO_BINARY = os.environ.get("SUMO_BINARY", "sumo")

CONFIG_FILE = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "sumo",
    "simulation_test.sumocfg"
)

MODEL_FILE = os.path.join(os.path.dirname(__file__), "traffic_gat.pth")
NORMALIZATION_FILE = os.path.join(os.path.dirname(__file__), "gat_normalization.pth")
TEMP_FILE = os.path.join(os.path.dirname(__file__), "gat_temperature.pth")
RESULTS_OUTPUT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "experiment_results.json")


# ============================================================
# 2. Junction & Graph Definitions
# ============================================================

junctions = {
    "J16": {
        "incoming": ["N1_J16", "W1_J16", "J15_J16", "J19_J16"],
        "outgoing": ["J16_N1", "J16_W1", "J16_J15", "J16_J19"]
    },
    "J15": {
        "incoming": ["N2_J15", "J16_J15", "J20_J15", "E1_J15"],
        "outgoing": ["J15_N2", "J15_J16", "J15_J20", "J15_E1"]
    },
    "J19": {
        "incoming": ["J16_J19", "W3_J19", "J20_J19", "S1_J19"],
        "outgoing": ["J19_J16", "J19_W3", "J19_J20", "J19_S1"]
    },
    "J20": {
        "incoming": ["J15_J20", "J19_J20", "S2_J20", "E3_J20"],
        "outgoing": ["J20_J15", "J20_J19", "J20_S2", "J20_E3"]
    }
}

edge_index = torch.tensor(
    [
        [0, 1, 0, 2, 1, 3, 2, 3],
        [1, 0, 2, 0, 3, 1, 3, 2]
    ],
    dtype=torch.long
)


# ============================================================
# 3. Model Definition
# ============================================================

class TrafficGAT(nn.Module):
    def __init__(self, in_channels=12, hidden_channels=32):
        super().__init__()
        self.gat1 = GATConv(in_channels, hidden_channels, heads=4, concat=True)
        self.gat2 = GATConv(hidden_channels * 4, hidden_channels, heads=1, concat=False)
        self.classifier = nn.Linear(hidden_channels, 2)

    def forward(self, x, edge_index):
        x = self.gat1(x, edge_index)
        x = F.elu(x)
        x = self.gat2(x, edge_index)
        x = F.elu(x)
        return self.classifier(x)


# ============================================================
# 4. Simulation Engine for Controlled Experiments
# ============================================================

def run_single_experiment(config_name, total_steps=1800):
    """
    Runs a single simulation experiment under controlled failure injections.
    
    Configs:
      - 'E1_UNPROTECTED_GAT': Pure GAT without failure handling
      - 'E2_COMM_TIMEOUT_ONLY': GAT with fixed comm timeout fallback
      - 'E3_UNCERTAINTY_AWARE': GAT with AI uncertainty handling
      - 'E4_SENSOR_RECON_ONLY': GAT with sensor state reconstruction
      - 'E5_COMBINED_SELF_HEALING': Full trust-aware self-healing system
    """
    print(f"\n" + "=" * 65)
    print(f"  RUNNING EXPERIMENT: {config_name} ({total_steps} steps)")
    print("=" * 65)

    # 1. Load model & normalization
    model = TrafficGAT()
    model.load_state_dict(torch.load(MODEL_FILE, map_location="cpu"))
    model.eval()

    norm = torch.load(NORMALIZATION_FILE, map_location="cpu")
    mean = norm["mean"]
    std = norm["std"]

    # Load temperature calibration if available
    temperature = 1.0
    if os.path.exists(TEMP_FILE):
        temp_data = torch.load(TEMP_FILE, map_location="cpu")
        temperature = temp_data.get("temperature", 1.0)

    # 2. Start SUMO instance
    traci.start([SUMO_BINARY, "-c", CONFIG_FILE])

    # 3. Controllers & Supervisors
    reconstructor = SpatialNeighborReconstructor(junctions, edge_index)
    supervisor = TrustSupervisor(junctions)
    mp_oracle = MaxPressureController(junctions)

    # Local signal actuation state
    signal_state = {
        j: {
            "current_phase": 0,
            "green_time": 0,
            "yellow_remaining": 0,
            "next_phase": None
        }
        for j in junctions
    }

    # Tracking metrics
    total_waiting_time = 0.0
    total_queue_length = 0
    completed_vehicles = 0
    handover_count = 0
    recovery_count = 0

    for step in range(total_steps):
        traci.simulationStep()

        # ----------------------------------------------------
        # Define Controlled Failure Injections:
        # Phase 1 (0 - 300s): Normal conditions
        # Phase 2 (300 - 650s): Sensor dropout on J19
        # Phase 3 (750 - 1100s): Communication blackout on J15, J20
        # Phase 4 (1200 - 1550s): Simultaneous sensor + comm + out-of-distribution stress
        # Phase 5 (1550 - 1800s): System recovery
        # ----------------------------------------------------
        sensor_healthy = {j: True for j in junctions}
        comm_connected = {j: True for j in junctions}
        comm_latency_ms = {j: 25.0 for j in junctions}

        # Failure 1: Sensor dropout on J19
        if (300 <= step < 650) or (1200 <= step < 1550):
            sensor_healthy["J19"] = False

        # Failure 2: Communication degradation on J15 & J20
        if (750 <= step < 1100) or (1200 <= step < 1550):
            comm_connected["J15"] = False
            comm_connected["J20"] = False
            comm_latency_ms["J15"] = 850.0
            comm_latency_ms["J20"] = 920.0

        # Failure 3: Simultaneous Wi-Fi outage on J16
        if 1300 <= step < 1500:
            comm_connected["J16"] = False

        # ----------------------------------------------------
        # Feature Extraction
        # ----------------------------------------------------
        raw_features = {}
        for j in junctions:
            node_feats = []
            for in_e, out_e in zip(junctions[j]["incoming"], junctions[j]["outgoing"]):
                q = traci.edge.getLastStepHaltingNumber(in_e)
                w = traci.edge.getWaitingTime(in_e)
                p = q - traci.edge.getLastStepHaltingNumber(out_e)
                node_feats.extend([q, w, p])
            raw_features[j] = node_feats

        # Update reconstructor with healthy observations
        for j in junctions:
            if sensor_healthy[j]:
                reconstructor.update_valid_observation(j, raw_features[j])

        # ----------------------------------------------------
        # Apply Configuration Logic
        # ----------------------------------------------------
        effective_features = []
        recon_uncertainties = {}

        for j in junctions:
            if sensor_healthy[j]:
                effective_features.append(raw_features[j])
                recon_uncertainties[j] = 0.0
            else:
                # Sensor failure!
                if config_name in ("E4_SENSOR_RECON_ONLY", "E5_COMBINED_SELF_HEALING"):
                    # Self-healing graph reconstruction
                    recon_feat, recon_u = reconstructor.reconstruct_node(
                        j, raw_features, sensor_healthy
                    )
                    effective_features.append(recon_feat.tolist())
                    recon_uncertainties[j] = recon_u
                else:
                    # Blind system: sensor failure results in zeros or stale corruption
                    effective_features.append([0.0] * 12)
                    recon_uncertainties[j] = 1.0

        # Normalize features
        x_tensor = torch.tensor(effective_features, dtype=torch.float32)
        x_norm = (x_tensor - mean.reshape(4, 12)) / std.reshape(4, 12)

        # ----------------------------------------------------
        # GAT Forward Pass with Calibrated Softmax
        # ----------------------------------------------------
        with torch.no_grad():
            logits = model(x_norm, edge_index)
            scaled_logits = logits / temperature
            probs = F.softmax(scaled_logits, dim=-1)
            gat_predictions = probs.argmax(dim=1).tolist()
            confidences, _ = probs.max(dim=1)
            eps = 1e-8
            entropies = -torch.sum(probs * torch.log(probs + eps), dim=-1)
            norm_entropies = (entropies / math.log(2.0)).tolist()

        # ----------------------------------------------------
        # Trust Arbitration & Execution per Junction
        # ----------------------------------------------------
        target_phases = {}

        for idx, j in enumerate(junctions.keys()):
            gat_action = gat_predictions[idx]
            gat_phase = 0 if gat_action == 0 else 2
            conf = confidences[idx].item()
            ent = norm_entropies[idx]

            # Compute local Max-Pressure phase fallback using true link pressure
            p0 = mp_oracle.get_phase_pressure(j, 0)
            p2 = mp_oracle.get_phase_pressure(j, 2)
            local_mp_phase = 2 if p2 > p0 else 0

            # Mode decision based on experiment configuration:
            if config_name == "E1_UNPROTECTED_GAT":
                # Blind GAT execution regardless of failures
                target_phases[j] = gat_phase

            elif config_name == "E2_COMM_TIMEOUT_ONLY":
                # Only falls back on communication timeout
                if not comm_connected[j]:
                    target_phases[j] = local_mp_phase
                    handover_count += 1
                else:
                    target_phases[j] = gat_phase

            elif config_name == "E3_UNCERTAINTY_AWARE":
                # Falls back if AI uncertainty is high
                if conf < 0.65 or ent > 0.85:
                    target_phases[j] = local_mp_phase
                    handover_count += 1
                else:
                    target_phases[j] = gat_phase

            elif config_name == "E4_SENSOR_RECON_ONLY":
                # Uses reconstructed sensor state, but no communication/AI trust handling
                target_phases[j] = gat_phase

            elif config_name == "E5_COMBINED_SELF_HEALING":
                # Full Trust Supervisor
                mode, reason, trust = supervisor.evaluate_junction(
                    j,
                    ai_confidence=conf,
                    ai_entropy=ent,
                    comm_latency_ms=comm_latency_ms[j],
                    comm_connected=comm_connected[j],
                    sensor_healthy=sensor_healthy[j],
                    recon_uncertainty=recon_uncertainties[j]
                )

                if mode in (ControlMode.CENTRAL_GAT, ControlMode.SELF_HEAL_GAT):
                    target_phases[j] = gat_phase
                else:
                    target_phases[j] = local_mp_phase

        # ----------------------------------------------------
        # Actuate Traffic Signals with Safety Transitions
        # ----------------------------------------------------
        for j, desired_phase in target_phases.items():
            st = signal_state[j]

            if st["yellow_remaining"] > 0:
                st["yellow_remaining"] -= 1
                if st["yellow_remaining"] == 0:
                    ph = st["next_phase"]
                    program = traci.trafficlight.getAllProgramLogics(j)[0]
                    traci.trafficlight.setRedYellowGreenState(j, program.phases[ph].state)
                    st["current_phase"] = ph
                    st["green_time"] = 0
                    st["next_phase"] = None
                continue

            st["green_time"] += 1
            if st["green_time"] < 10:
                continue

            if desired_phase == st["current_phase"]:
                continue

            # Yellow clearance transition
            yellow_phase = 1 if st["current_phase"] == 0 else 3
            program = traci.trafficlight.getAllProgramLogics(j)[0]
            traci.trafficlight.setRedYellowGreenState(j, program.phases[yellow_phase].state)
            st["yellow_remaining"] = 3
            st["next_phase"] = desired_phase

        # ----------------------------------------------------
        # Metrics Collection
        # ----------------------------------------------------
        vehicle_ids = traci.vehicle.getIDList()
        step_waiting = 0
        step_queue = 0
        for vid in vehicle_ids:
            step_waiting += traci.vehicle.getWaitingTime(vid)
            if traci.vehicle.getSpeed(vid) < 0.1:
                step_queue += 1

        total_waiting_time += step_waiting
        total_queue_length += step_queue
        completed_vehicles += traci.simulation.getArrivedNumber()

    traci.close()

    avg_wait = total_waiting_time / completed_vehicles if completed_vehicles > 0 else 0.0
    avg_queue = total_queue_length / total_steps

    print(f"Results for {config_name}:")
    print(f"  Throughput (Arrived) : {completed_vehicles} vehicles")
    print(f"  Average Waiting Time : {avg_wait:.2f} s")
    print(f"  Average Queue Length : {avg_queue:.2f} vehicles")

    return {
        "config": config_name,
        "completed_vehicles": completed_vehicles,
        "average_waiting_time": round(avg_wait, 2),
        "average_queue_length": round(avg_queue, 2),
        "steps": total_steps
    }


def main():
    experiments = [
        "E1_UNPROTECTED_GAT",
        "E2_COMM_TIMEOUT_ONLY",
        "E3_UNCERTAINTY_AWARE",
        "E4_SENSOR_RECON_ONLY",
        "E5_COMBINED_SELF_HEALING"
    ]

    all_results = {}
    total_steps = 1800  # 30 minutes of simulated traffic under controlled perturbations

    for exp_name in experiments:
        res = run_single_experiment(exp_name, total_steps=total_steps)
        all_results[exp_name] = res

    # Save to JSON
    os.makedirs(os.path.dirname(RESULTS_OUTPUT), exist_ok=True)
    with open(RESULTS_OUTPUT, "w") as f:
        json.dump(all_results, f, indent=4)

    print("\n" + "=" * 65)
    print("           BENCHMARK EXPERIMENTS COMPLETED            ")
    print("=" * 65)
    print(f"{'Configuration':<28}{'Wait Time (s)':<16}{'Queue Length':<16}{'Throughput':<12}")
    for exp_name, data in all_results.items():
        print(f"{exp_name:<28}{data['average_waiting_time']:<16}{data['average_queue_length']:<16}{data['completed_vehicles']:<12}")
    print(f"\n[+] Saved experimental benchmark to: {RESULTS_OUTPUT}")
    print("=" * 65)


if __name__ == "__main__":
    main()

