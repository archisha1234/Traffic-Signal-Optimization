import traci
import os
import csv

from max_pressure_controller import MaxPressureController


SUMO_BINARY = "sumo-gui"

CONFIG_FILE = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "sumo",
    "simulation.sumocfg"
)

DATA_FILE = os.path.join(
    os.path.dirname(__file__),
    "max_pressure_dataset.csv"
)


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


traci.start([
    SUMO_BINARY,
    "-c", CONFIG_FILE
])

print("Connected to SUMO!")

controller = MaxPressureController(
    junctions,
    min_green=10,
    yellow_time=3
)


# Dataset columns
feature_columns = []

for junction in junctions:
    for approach in range(4):
        feature_columns.extend([
            f"{junction}_queue_{approach}",
            f"{junction}_waiting_{approach}",
            f"{junction}_pressure_{approach}"
        ])

feature_columns.extend([
    "action_J16",
    "action_J15",
    "action_J19",
    "action_J20"
])


with open(DATA_FILE, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow(
        ["step"] + feature_columns
    )

    total_waiting_time = 0.0
    total_queue_length = 0
    completed_vehicles = 0

    steps = 3600

    for step in range(steps):

        traci.simulationStep()

        row = [step]

        # --------------------------------
        # Extract node features
        # --------------------------------

        for junction in junctions:

            incoming = junctions[junction]["incoming"]
            outgoing = junctions[junction]["outgoing"]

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

                row.extend([
                    queue,
                    waiting,
                    pressure
                ])


        # --------------------------------
        # Determine Max-Pressure actions
        # --------------------------------

        actions = {}

        for junction in junctions:

            pressure_0 = controller.get_phase_pressure(
                junction,
                0
            )

            pressure_2 = controller.get_phase_pressure(
                junction,
                2
            )

            if pressure_2 > pressure_0:
                actions[junction] = 2
            else:
                actions[junction] = 0


        row.extend([
            actions["J16"],
            actions["J15"],
            actions["J19"],
            actions["J20"]
        ])


        writer.writerow(row)


        # --------------------------------
        # Update controller
        # --------------------------------

        controller.update()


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


average_waiting_time = (
    total_waiting_time / completed_vehicles
    if completed_vehicles > 0
    else 0
)

average_queue_length = (
    total_queue_length / steps
)


print("\n" + "=" * 45)
print("MAX-PRESSURE BASELINE RESULTS")
print("=" * 45)

print(f"Simulation steps       : {steps}")
print(f"Average waiting time   : {average_waiting_time:.2f} s")
print(f"Average queue length   : {average_queue_length:.2f} vehicles")
print(f"Completed vehicles     : {completed_vehicles}")
print(f"Dataset saved to       : {DATA_FILE}")
print("=" * 45)