import traci


class MaxPressureController:

    def __init__(self, junctions, min_green=10, yellow_time=3):

        self.junctions = junctions
        self.min_green = min_green
        self.yellow_time = yellow_time

        self.current_phase = {
            tls: 0 for tls in junctions
        }

        self.green_time = {
            tls: 0 for tls in junctions
        }

        self.yellow_remaining = {
            tls: 0 for tls in junctions
        }

        self.next_phase = {
            tls: None for tls in junctions
        }

        # Use SUMO's actual signal phases.
        self.green_phases = {
            tls: [0, 2] for tls in junctions
        }

        # Read the actual SUMO phase states and precompute static controlled edges.
        self.phase_states = {}
        self.phase_edges = {tls: {0: [], 2: []} for tls in junctions}

        for tls in junctions:

            program = traci.trafficlight.getAllProgramLogics(tls)[0]

            self.phase_states[tls] = {
                0: program.phases[0].state,
                2: program.phases[2].state
            }

            controlled_links = traci.trafficlight.getControlledLinks(tls)
            for phase in (0, 2):
                p_state = self.phase_states[tls][phase]
                for signal_index, links in enumerate(controlled_links):
                    if p_state[signal_index] not in ("G", "g"):
                        continue
                    for link in links:
                        if len(link) >= 2:
                            in_edge = traci.lane.getEdgeID(link[0])
                            out_edge = traci.lane.getEdgeID(link[1])
                            self.phase_edges[tls][phase].append((in_edge, out_edge))

            # Start from SUMO's phase 0.
            traci.trafficlight.setRedYellowGreenState(
                tls,
                self.phase_states[tls][0]
            )

    def get_phase_pressure(self, tls, phase):

        """
        Calculate total pressure of all movements that
        receive green during the selected phase using precomputed edge topology.
        """
        pressure = 0.0
        for in_edge, out_edge in self.phase_edges[tls][phase]:
            in_q = traci.edge.getLastStepHaltingNumber(in_edge)
            out_q = traci.edge.getLastStepHaltingNumber(out_edge)
            pressure += (in_q - out_q)

        return pressure

    def update(self):

        for tls in self.junctions:

            # Currently changing phase.
            if self.yellow_remaining[tls] > 0:

                self.yellow_remaining[tls] -= 1

                if self.yellow_remaining[tls] == 0:

                    phase = self.next_phase[tls]

                    traci.trafficlight.setRedYellowGreenState(
                        tls,
                        self.phase_states[tls][phase]
                    )

                    self.current_phase[tls] = phase
                    self.green_time[tls] = 0
                    self.next_phase[tls] = None

                continue

            self.green_time[tls] += 1

            # Enforce minimum green time.
            if self.green_time[tls] < self.min_green:
                continue

            # Calculate pressure for the two possible green phases.
            pressure_0 = self.get_phase_pressure(tls, 0)
            pressure_2 = self.get_phase_pressure(tls, 2)

            if pressure_2 > pressure_0:
                desired_phase = 2
            else:
                desired_phase = 0

            # Stay in current phase if it is still preferred.
            if desired_phase == self.current_phase[tls]:
                continue

            current = self.current_phase[tls]

            # Apply SUMO's actual yellow state.
            if current == 0 and desired_phase == 2:
                yellow_phase = 1
            else:
                yellow_phase = 3

            program = traci.trafficlight.getAllProgramLogics(tls)[0]
            yellow_state = program.phases[yellow_phase].state

            traci.trafficlight.setRedYellowGreenState(
                tls,
                yellow_state
            )

            self.yellow_remaining[tls] = self.yellow_time
            self.next_phase[tls] = desired_phase

        return
