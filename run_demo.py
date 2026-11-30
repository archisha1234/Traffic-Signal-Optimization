"""
Live Interactive Demonstration Script:
Trust-Aware Self-Healing Graph Neural Traffic Control System.

Demonstrates all 4 core scenarios in SUMO-GUI with real-time console telemetry
and physical/simulated ESP32 LED synchronization:
  Phase 1 (0-20s): Nominal Centralized GAT Control (High Confidence, Smooth Flow)
  Phase 2 (20-40s): Sensor Failure on J19 -> Neighbor-Assisted Graph Reconstruction (Self-Healing)
  Phase 3 (40-60s): Wireless Network Outage -> Edge Fallback & ESP32 Watchdog Handover
  Phase 4 (60-80s): AI Prediction Uncertainty Spike -> Trust Supervisor Revocation
  Phase 5 (80s+): Full System Recovery & Hysteresis Return to Central Control
"""

import os
import sys
import time
import math
import traci
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure src is accessible
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from torch_geometric.nn import GATConv
from state_reconstructor import SpatialNeighborReconstructor
from trust_supervisor import TrustSupervisor, ControlMode
from max_pressure_controller import MaxPressureController
from esp32_bridge import ESP32Bridge


# Paths
BASE_DIR = os.path.dirname(__file__)
CONFIG_FILE = os.path.join(BASE_DIR, "sumo", "simulation_test.sumocfg")
MODEL_FILE = os.path.join(BASE_DIR, "src", "traffic_gat.pth")
NORM_FILE = os.path.join(BASE_DIR, "src", "gat_normalization.pth")
TEMP_FILE = os.path.join(BASE_DIR, "src", "gat_temperature.pth")


# Junction configuration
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


def print_banner(text, border_char="="):
    width = 75
    print("\n" + border_char * width)
    print(f"  {text}".center(width))
    print(border_char * width)


def main():
    print_banner("TRUST-AWARE SELF-HEALING TRAFFIC CONTROL LIVE DEMO")
    print("Initializing components:")
    print("  • Loading PyTorch GAT Model & Temperature Calibration...")
    
    model = TrafficGAT()
    model.load_state_dict(torch.load(MODEL_FILE, map_location="cpu"))
    model.eval()

    norm = torch.load(NORM_FILE, map_location="cpu")
    mean = norm["mean"]
    std = norm["std"]

    temperature = 1.1640
    if os.path.exists(TEMP_FILE):
        temp_data = torch.load(TEMP_FILE, map_location="cpu")
        temperature = temp_data.get("temperature", 1.1640)

    print(f"  • Optimal Learned Calibration Temperature: T* = {temperature:.4f}")
    
    # Initialize ESP32 bridge (UDP)
    esp32 = ESP32Bridge()
    esp32.start()

    # Launch SUMO GUI
    sumo_bin = os.environ.get("SUMO_BINARY", "sumo-gui")
    print(f"  • Connecting to SUMO graphical environment ({sumo_bin})...")
    traci.start([sumo_bin, "-c", CONFIG_FILE, "--start"])
    try:
        # Automatically center and frame all 4 intersections (J16, J15, J19, J20) in view
        traci.gui.setOffset("View #0", 100.0, 75.0)
        traci.gui.setZoom("View #0", 140.0)
    except Exception:
        pass
    print("[+] All systems live. Starting interactive demonstration sequence!\n")

    reconstructor = SpatialNeighborReconstructor(junctions, edge_index)
    supervisor = TrustSupervisor(junctions)
    mp_oracle = MaxPressureController(junctions)

    signal_state = {
        j: {
            "current_phase": 0,
            "green_time": 0,
            "yellow_remaining": 0,
            "next_phase": None
        }
        for j in junctions
    }

    demo_steps = 220  # ~2 minutes live demo, giving ample time for interaction
    
    current_phase_banner = None

    for step in range(demo_steps):
        # Determine demonstration failure phases
        if step < 40:
            phase_name = "PHASE 1: NOMINAL GAT CONTROL (High AI Trust, Wi-Fi OK, Sensors Healthy)"
            sensor_healthy = {j: True for j in junctions}
            comm_connected = {j: True for j in junctions}
            comm_latency = 20.0
            force_uncertainty = False
        elif 40 <= step < 80:
            phase_name = "PHASE 2: SENSOR DROPOUT ON J19 -> NEIGHBOR-ASSISTED SELF-HEALING"
            sensor_healthy = {j: True for j in junctions}
            sensor_healthy["J19"] = False  # Sensor failure!
            comm_connected = {j: True for j in junctions}
            comm_latency = 25.0
            force_uncertainty = False
        elif 80 <= step < 135:
            phase_name = "PHASE 3: WI-FI OUTAGE -> ESP32 WATCHDOG & LOCAL EDGE MAX-PRESSURE"
            sensor_healthy = {j: True for j in junctions}
            comm_connected = {j: False for j in junctions}  # Comm blackout!
            comm_latency = 1200.0
            force_uncertainty = False
        elif 135 <= step < 175:
            phase_name = "PHASE 4: OUT-OF-DISTRIBUTION SURGE -> AI PREDICTION UNCERTAINTY"
            sensor_healthy = {j: True for j in junctions}
            comm_connected = {j: True for j in junctions}
            comm_latency = 30.0
            force_uncertainty = True  # Model confusion
        else:
            phase_name = "PHASE 5: SYSTEM NORMALIZATION -> HYSTERESIS DWELL & SMOOTH RECOVERY"
            sensor_healthy = {j: True for j in junctions}
            comm_connected = {j: True for j in junctions}
            comm_latency = 20.0
            force_uncertainty = False

        if phase_name != current_phase_banner:
            print_banner(phase_name, border_char="-")
            current_phase_banner = phase_name
            if 80 <= step < 135:
                print("  [!] CENTRAL LINK CUT: Heartbeat watchdog will trip on ESP32 in 1.0s.")
                print("  [>>> INTERACTIVE HAND TEST: Place your hand within 25cm of the Ultrasonic/IR sensor! <<<]\n")

        traci.simulationStep()

        # Instant frame-accurate hardware synchronization with SUMO graphical display
        tl_state = traci.trafficlight.getRedYellowGreenState("J19")
        if tl_state[0] in ('g', 'G'):
            sumo_hw_phase = 0
            hw_color = "GREEN LED (GPIO 27)"
        elif tl_state[0] in ('y', 'Y'):
            sumo_hw_phase = 1
            hw_color = "YELLOW LED (GPIO 26)"
        else:
            sumo_hw_phase = 2
            hw_color = "RED LED (GPIO 25)"

        if comm_connected["J19"]:
            esp32.send_command(phase=sumo_hw_phase, trust_score=0.95)

        # 1. Feature Extraction
        raw_features = {}
        for j in junctions:
            feats = []
            for in_e, out_e in zip(junctions[j]["incoming"], junctions[j]["outgoing"]):
                q = traci.edge.getLastStepHaltingNumber(in_e)
                w = traci.edge.getWaitingTime(in_e)
                p = q - traci.edge.getLastStepHaltingNumber(out_e)
                feats.extend([q, w, p])
            raw_features[j] = feats
            if sensor_healthy[j]:
                reconstructor.update_valid_observation(j, feats)

        # 2. Self-Healing Reconstruction
        effective_features = []
        recon_uncertainties = {}
        for j in junctions:
            if sensor_healthy[j]:
                effective_features.append(raw_features[j])
                recon_uncertainties[j] = 0.0
            else:
                recon_f, recon_u = reconstructor.reconstruct_node(j, raw_features, sensor_healthy)
                effective_features.append(recon_f.tolist())
                recon_uncertainties[j] = recon_u

        # 3. GAT Forward Pass
        x_norm = (torch.tensor(effective_features, dtype=torch.float32) - mean.reshape(4, 12)) / std.reshape(4, 12)
        with torch.no_grad():
            logits = model(x_norm, edge_index)
            if force_uncertainty:
                logits = torch.zeros_like(logits)  # Inject maximum ambiguity (50-50 guess)
            probs = F.softmax(logits / temperature, dim=-1)
            gat_predictions = probs.argmax(dim=1).tolist()
            confidences, _ = probs.max(dim=1)
            eps = 1e-8
            entropies = -torch.sum(probs * torch.log(probs + eps), dim=-1)
            norm_entropies = (entropies / math.log(2.0)).tolist()

        # 4. Supervisor Mode Arbitration
        target_phases = {}
        trust_scores = {}
        for idx, j in enumerate(junctions.keys()):
            gat_phase = 0 if gat_predictions[idx] == 0 else 2
            conf = confidences[idx].item()
            ent = norm_entropies[idx]

            # True Local Max-Pressure fallback
            p0 = mp_oracle.get_phase_pressure(j, 0)
            p2 = mp_oracle.get_phase_pressure(j, 2)
            local_mp_phase = 2 if p2 > p0 else 0

            mode, reason, trust = supervisor.evaluate_junction(
                j,
                ai_confidence=conf,
                ai_entropy=ent,
                comm_latency_ms=comm_latency,
                comm_connected=comm_connected[j],
                sensor_healthy=sensor_healthy[j],
                recon_uncertainty=recon_uncertainties[j]
            )
            trust_scores[j] = trust

            if mode in (ControlMode.CENTRAL_GAT, ControlMode.SELF_HEAL_GAT):
                target_phases[j] = gat_phase
            else:
                target_phases[j] = local_mp_phase

            # In Phase 3: Synchronize SUMO J19 directly with the physical hand detection on ESP32!
            if 80 <= step < 135 and j == "J19":
                d = esp32.last_telemetry.get("distance_cm", 999.0)
                if 1.5 < d < 22.0:
                    target_phases[j] = 0  # Force Green in SUMO!
                else:
                    target_phases[j] = 2  # Hold Red in SUMO!

        # 5. Actuate Signals with Safety Clearance in SUMO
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
            if st["green_time"] < 10 or desired_phase == st["current_phase"]:
                continue

            # Yellow clearance transition (3 simulation steps)
            yellow_phase = 1 if st["current_phase"] == 0 else 3
            program = traci.trafficlight.getAllProgramLogics(j)[0]
            traci.trafficlight.setRedYellowGreenState(j, program.phases[yellow_phase].state)
            st["yellow_remaining"] = 3
            st["next_phase"] = desired_phase

        # In Phase 3: Give immediate real-time feedback when hand is detected over sensor
        if 80 <= step < 135 and step % 2 == 0:
            d = esp32.last_telemetry.get("distance_cm", 999.0)
            if 1.5 < d < 22.0:
                print(f"  >>> [LIVE HAND TEST TRIGGERED] Obstacle at {d:.1f} cm -> ESP32 & SUMO J19 FORCED GREEN! <<<")

        # Print telemetry every 5 steps
        if step % 5 == 0:
            for j in ("J16", "J19"):
                mode_tag = f"[{supervisor.current_mode[j]}]"
                hardware_tag = ""
                if j == "J19":
                    if 80 <= step < 135:
                        hw_p = esp32.last_telemetry.get("phase", 2)
                        hw_c = "GREEN LED (GPIO 27)" if hw_p == 0 else ("YELLOW LED (GPIO 26)" if hw_p == 1 else "RED LED (GPIO 25)")
                        hardware_tag = f" -> Hardware (Edge): {hw_c}"
                    else:
                        hardware_tag = f" -> Hardware: {hw_color}"
                print(f"  Step {step:03d} | {j} {mode_tag:<18} | Phase: {signal_state[j]['current_phase']} | Conf: {confidences[list(junctions.keys()).index(j)].item()*100:5.1f}% | Trust: {trust_scores[j]:.2f}{hardware_tag}")

        # Smooth real-time visualization pace
        time.sleep(0.06)

    traci.close()
    esp32.stop()
    print_banner("LIVE DEMONSTRATION COMPLETE")
    print("All four cyber-physical failure scenarios executed successfully.")
    print("Check 'data/benchmark_comparison.png' for cumulative quantitative evaluation.")


if __name__ == "__main__":
    main()

