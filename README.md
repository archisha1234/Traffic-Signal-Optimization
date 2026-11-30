# Trust-Aware Self-Healing Graph Neural Traffic Control

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyG-PyTorch--Geometric-orange.svg)](https://pyg.org/)
[![SUMO](https://img.shields.io/badge/Simulation-SUMO%201.20+-green.svg)](https://eclipse.dev/sumo/)
[![Hardware](https://img.shields.io/badge/Hardware-ESP32%20HIL-red.svg)](https://www.espressif.com/)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-brightgreen)](https://archisha1234.github.io/Traffic-Signal-Optimization/)
[![License](https://img.shields.io/badge/License-MIT--Permissive-brightgreen.svg)](LICENSE)

An intelligent, safety-critical traffic signal control system combining **Graph Attention Networks (GAT)**, **Temperature-Calibrated Uncertainty Quantification**, **K-Hop Topological State Reconstruction**, and an **ESP32 Edge Hardware Watchdog** for zero-crash, fail-safe operation during sensor outages, adversarial attacks, and communication blackouts.

> **Live Interactive Simulation & Dashboard**: [https://archisha1234.github.io/Traffic-Signal-Optimization/](https://archisha1234.github.io/Traffic-Signal-Optimization/)

---

## System Architecture

```
                          +------------------------------------------+
                          |   Microscopic Traffic Simulator (SUMO)   |
                          |      4 Intersections (J18, J19, J20, J21)|
                          +--------------------+---------------------+
                                               |
                                     Real-time | State (TraCI)
                                               v
                          +------------------------------------------+
                          |       Multi-Intersection Road Graph      |
                          |       Features: [q_in, q_out, v, wait]   |
                          +--------------------+---------------------+
                                               |
                     +-------------------------+-------------------------+
                     |                                                   |
                     v                                                   v
      +------------------------------+                  +--------------------------------+
      |  2-Layer GAT Policy Network  |                  | 3-Tier Dynamic Trust Engine    |
      |   (Multi-Head Graph Attention|                  |  - Temperature-Scaled Entropy  |
      |    Phase Distribution P(a))  |                  |  - Telemetry Plausibility Guard|
      +--------------+---------------+                  |  - Actuation Divergence Metric |
                     |                                  +---------------+----------------+
                     | Logits & Probabilities                           |
                     +-------------------------+------------------------+
                                               |
                                               v
                              +---------------------------------+
                              |     Trust Supervisor Logic      |
                              |   Calculates Trust Score T_i    |
                              +----------------+----------------+
                                               |
                 +-----------------------------+-----------------------------+
                 | (T_i >= 0.70)               | (0.35 <= T_i < 0.70)        | (T_i < 0.35 or Comm Loss)
                 v                             v                             v
      +---------------------+       +-----------------------+     +----------------------+
      | Centralized GAT     |       | Self-Healing Engine   |     | Edge Fallback Node   |
      | Optimal Phase Action|       | Topological Graph K-  |     | Micro-Controller     |
      | Dispatched          |       | Hop Reconstruction    |     | Local Max-Pressure   |
      +----------+----------+       +-----------+-----------+     +----------+-----------+
                 |                              |                            |
                 +------------------------------+----------------------------+
                                                |
                                                v
                              +---------------------------------+
                              |     Hardware-in-the-Loop        |
                              |   ESP32 Embedded Node (J19)     |
                              |   Traffic Signal LED Actuation  |
                              |   Ultrasonic & IR Edge Sensors  |
                              +---------------------------------+
```

---

## Core Features & Innovations

### 1. Temperature-Calibrated Graph Attention (GAT)
- Evaluates spatial dependencies and upstream/downstream lane interactions across multi-hop road networks.
- Temperature scaling calibrated on empirical validation sets ensures predictive probabilities faithfully reflect true policy uncertainty.

### 2. Three-Tier Dynamic Trust Supervisor
- **Epistemic Uncertainty**: Normalized Shannon entropy over GAT action distribution.
- **Telemetry Validation**: Detects stuck sensors, out-of-bounds speed, negative occupancy, or synthetic dropouts.
- **Actuation Drift**: Monitors deviation between commanded phases and ground-truth corridor movement.

Composite trust score calculation:

$$
T_i = w_e (1 - \hat{H}_i) + w_s S_i + w_d (1 - D_i)
$$

### 3. Topological Self-Healing Reconstruction
- During partial sensor impairment (0.35 ≤ T_i < 0.70), corrupt node states are re-estimated via spatial neighborhood aggregation:

$$
\hat{x}_i = \sum_{j \in \mathcal{N}_i} \alpha_{ij} W_r x_j
$$

- Prevents cascading gridlocks without abandoning network-wide coordination.

### 4. Edge Watchdog & Autonomous Max-Pressure Fallback
- When communication latency exceeds 1.0s or trust drops below critical threshold (T_i < 0.35), the ESP32 node enters isolated fail-safe operation.
- Computes local decentralized Max-Pressure using onboard sensors (HC-SR04 ultrasonic distance and IR optical barrier), completely immune to central server failure.

---

## Hardware-in-the-Loop Setup

The physical prototype links intersection **J19** to an **ESP32 microcontroller** executing custom C++ firmware. Actuation commands (`'G'`, `'Y'`, `'R'`) achieve sub-millisecond execution over USB-UART with fail-safe wireless UDP telemetry backup.

### Pinout Mapping

| Component | ESP32 GPIO | Description / Operating Parameters |
|:---|:---:|:---|
| **Red LED** | `GPIO 25` | North-South Stop Phase (220Ω resistor) |
| **Yellow LED** | `GPIO 26` | Clearance Phase (220Ω resistor, 3s dwell) |
| **Green LED** | `GPIO 27` | North-South Flow Phase (220Ω resistor) |
| **HC-SR04 TRIG** | `GPIO 33` | 10µs ultrasonic trigger pulse |
| **HC-SR04 ECHO** | `GPIO 32` | Echo input via 5V → 3.3V voltage divider |
| **IR Barrier Sensor**| `GPIO 35` | Vehicle detection optical barrier |

> **Hardware Tip**: The HC-SR04 ECHO pin outputs 5V logic. Use a 1kΩ / 2kΩ resistive divider to step it down to 3.3V for safe ESP32 input.

---

## Repository Structure

```
Traffic Signal Optimization/
├── data/
│   └── experiment_results.json       # Quantitative performance metrics across ablation models
├── esp32_firmware/
│   └── esp32_traffic_node/
│       ├── esp32_traffic_node.ino    # ESP32 firmware (Max-Pressure & UART watchdog)
│       └── secrets.h.example         # Wi-Fi & network credentials template
├── src/
│   ├── calibrate_gat.py              # Temperature scaling calibration routine
│   ├── esp32_bridge.py               # Ultra-low latency dual USB/UDP bridge
│   ├── gat_normalization.pth        # Saved feature normalization statistics
│   ├── gat_temperature.pth          # Saved learned temperature parameter
│   ├── max_pressure_controller.py    # Decentralized Max-Pressure implementation
│   ├── max_pressure_dataset.csv      # Simulation dataset for training & calibration
│   ├── run_experiments.py           # Multi-seed benchmark evaluator (E1 to E5)
│   ├── run_gat.py                   # Standalone GAT simulation & uncertainty profile
│   ├── run_max_pressure.py          # Standalone Max-Pressure simulation & data generation
│   ├── state_reconstructor.py        # K-hop spatial state reconstruction engine
│   ├── traffic_gat.pth               # Trained 2-layer Graph Attention Network
│   ├── train_gat.py                  # PyG GAT model training pipeline
│   └── trust_supervisor.py           # Multi-tier dynamic trust engine
├── sumo/
│   ├── edges.edg.xml                 # Road edges and geometry definition
│   ├── nodes.nod.xml                 # Intersection node coordinates
│   ├── routes.rou.xml                # Synthetic urban vehicle demand profile
│   ├── simulation.sumocfg            # SUMO simulation orchestrator config
│   ├── traffic.net.xml               # Compiled multi-junction road network
│   └── viewsettings.xml              # Camera viewport configuration
├── index.html                        # Web simulation dashboard (GitHub Pages)
├── run_demo.py                       # Main 5-phase interactive demonstration
├── run_demo.bat                      # Windows one-click demo launcher
├── test_esp32_connection.py          # Serial/UDP diagnostic utility
├── test_led_hardware.py              # Cycle test for physical traffic LEDs
├── .env.example                      # Environment variables template
├── requirements.txt                  # Python dependencies
├── LICENSE                           # Permissive research license
└── README.md                         # Documentation
```

---

## Quick Start

### 1. Prerequisites

- **Python 3.10+** (Tested on Python 3.12 64-bit)
- **Eclipse SUMO** (v1.20.0 or later). Install and set environment variable:
  ```powershell
  # Windows PowerShell
  [System.Environment]::SetEnvironmentVariable("SUMO_HOME", "C:\Program Files (x86)\Eclipse\Sumo", "User")
  ```
- **Arduino IDE** (if deploying firmware to ESP32 board) with ESP32 board support package installed.

### 2. Environment Setup

```bash
# Clone the repository
git clone https://github.com/archisha1234/Traffic-Signal-Optimization.git
cd "Traffic-Signal-Optimization"

# Create and activate a virtual environment
python -m venv traffic_env
# Windows:
traffic_env\Scripts\activate
# Linux/macOS:
source traffic_env/bin/activate

# Install dependencies
pip install -r requirements.txt

# Configure environment settings
cp .env.example .env
# Edit .env to set your serial COM port (e.g., COM3) or Wi-Fi parameters
```

### 3. Flash ESP32 Firmware (Optional for Hardware HIL)

1. Connect the ESP32 board to your computer via USB.
2. (Optional) For Wi-Fi telemetry, copy `esp32_firmware/esp32_traffic_node/secrets.h.example` to `secrets.h` and enter your Wi-Fi credentials.
3. Open `esp32_firmware/esp32_traffic_node/esp32_traffic_node.ino` in Arduino IDE.
4. Select board: `Tools -> Board -> esp32 -> ESP32 Dev Module`.
5. Select port (e.g., `COM3`).
6. Click **Upload**.
7. Verify hardware:
   ```bash
   python test_led_hardware.py
   ```

---

## Running the Live 5-Phase Demonstration

Run the integrated simulation and hardware demonstration:

```bash
python run_demo.py
# Or double-click run_demo.bat on Windows
```

### The 5 Demonstration Phases:

1. **Phase 1: Baseline GAT Operation (0 – 30s)**
   - All 4 intersections operate under centralized GAT control with calibrated temperature scaling.
   - Trust scores remain high (T ≈ 0.95 – 0.99).
   - Physical LEDs mirror SUMO junction J19 state with zero latency.

2. **Phase 2: Sensor Blackout & Self-Healing (30 – 60s)**
   - Injects adversarial sensor noise and missing telemetry at intersection J19.
   - Trust score drops into intermediate zone (0.35 ≤ T < 0.70).
   - Graph state reconstruction algorithm predicts missing features from 1-hop and 2-hop neighbors (J18, J20), preventing queue buildup.

3. **Phase 3: Communication Failure & Autonomous Edge Hand Test (60 – 90s)**
   - Simulates complete telemetry and central communication link severance at J19.
   - Watchdog timer expires (> 1.0s), triggering local autonomous Max-Pressure control on ESP32.
   - **Interactive Live Hand Test**: Place your hand in front of the HC-SR04 ultrasonic sensor (< 22 cm) to physically trigger queue accumulation. The ESP32 immediately actuates the Green LED and mirrors green wave clearance inside SUMO.

4. **Phase 4: Multi-Corridor Congestion Surge (90 – 120s)**
   - Network-wide vehicle influx tests GAT queue balance and throughput under saturation conditions.

5. **Phase 5: Recovery & Normalcy Restoration (120 – 150s)**
   - Communication and sensors reconnected; trust score recovers to > 0.90.
   - Central GAT gracefully resumes network coordination.

---

## Empirical Evaluation & Ablation Results

The framework was evaluated under stress-test conditions with injected adversarial sensor noise, link dropouts, and communication timeouts across an 1,800-step microscopic SUMO simulation (`data/experiment_results.json`):

| Configuration | Description | Avg Waiting Time (s) | Avg Queue (veh) | Completed Trips (1800s) | Fail-Safe Behavior |
|:---|:---|:---:|:---:|:---:|:---|
| **E1: Unprotected GAT** | Baseline GAT without safety supervisor | 162.55 | 20.31 | 1,545 | Trusts corrupt inputs; queues build up |
| **E2: Comm Timeout Only** | Static watchdog timer fallback | 181.23 | 23.18 | 1,575 | Reactive fallback after packet loss |
| **E3: Uncertainty-Aware** | Temperature-calibrated entropy switching | 148.90 | 20.56 | 1,549 | Preemptive fallback on high entropy |
| **E4: Sensor Recon Only** | Topological K-hop neighbor reconstruction | 153.19 | 20.59 | 1,550 | Reconstructs corrupt node features |
| **E5: Proposed Self-Healing** | Full Trust Supervisor + Reconstruction + Fallback | **146.80** | **21.41** | **1,573** | **Optimal delay (-9.7% vs E1, -19.0% vs E2)** |

### Key Experimental Insights:
- **Preemptive Safety Switching**: E3 and E5 preemptively switch control before gridlocks form, reducing average vehicle delay by **15.75s** (-9.7%) compared to the unprotected baseline (E1).
- **Graceful Fault Tolerance**: Under severe link severed conditions, the distributed ESP32 Max-Pressure edge controller stabilizes queue growth, allowing 1,573 vehicles to safely traverse the network without deadlock.

---

## License

This project is licensed under a permissive research license — see the [LICENSE](LICENSE) file for details.
