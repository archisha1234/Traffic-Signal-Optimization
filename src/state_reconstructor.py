import torch
import numpy as np


class SpatialNeighborReconstructor:
    """
    Neighbor-Assisted Traffic-State Reconstructor for self-healing graph neural traffic control.
    When an intersection's local sensors fail or produce stale/corrupted readings,
    this module estimates the missing 12-dimensional node feature vector using:
    1. Direct physical conservation from adjacent upstream junctions (boundary edge coupling).
    2. Spatial graph neighborhood aggregation from operational neighboring nodes.
    3. Exponential temporal decay from the last validated observation.
    
    It also outputs a reconstruction uncertainty score (normalized in [0, 1]).
    """

    def __init__(self, junctions, edge_index, alpha=0.7, max_stale_steps=30):
        """
        Args:
            junctions: dict of junction edge configurations
            edge_index: torch tensor of graph connectivity
            alpha: temporal decay weight for historical continuity (0 < alpha < 1)
            max_stale_steps: maximum time steps before reconstruction uncertainty reaches 1.0
        """
        self.junctions = junctions
        self.junction_keys = list(junctions.keys())
        self.num_nodes = len(self.junction_keys)
        self.node_to_idx = {name: idx for idx, name in enumerate(self.junction_keys)}
        self.edge_index = edge_index
        self.alpha = alpha
        self.max_stale_steps = max_stale_steps

        # Map internal connecting edges between junctions
        # e.g., if J16 outgoing has "J16_J15", that corresponds to J15 incoming "J16_J15"
        self.internal_coupling = self._map_internal_edges()

        # Cache of last known valid features and staleness counters per node
        self.last_valid_features = {j: None for j in self.junction_keys}
        self.staleness = {j: 0 for j in self.junction_keys}

    def _map_internal_edges(self):
        """
        Identifies pairs of junctions that share directed roadway edges.
        Returns mapping: (upstream_j, downstream_j) -> (upstream_out_idx, downstream_in_idx)
        """
        coupling = {}
        for u_name, u_data in self.junctions.items():
            for out_idx, out_edge in enumerate(u_data["outgoing"]):
                for v_name, v_data in self.junctions.items():
                    if u_name == v_name:
                        continue
                    for in_idx, in_edge in enumerate(v_data["incoming"]):
                        if out_edge == in_edge:
                            coupling[(u_name, v_name)] = (out_idx, in_idx)
        return coupling

    def update_valid_observation(self, junction_name, feature_vector):
        """Updates the cached valid feature observation when sensors are operating normally."""
        if isinstance(feature_vector, torch.Tensor):
            feature_vector = feature_vector.detach().cpu().numpy()
        self.last_valid_features[junction_name] = np.array(feature_vector, dtype=np.float32)
        self.staleness[junction_name] = 0

    def reconstruct_node(self, failed_junction, observed_network_features, sensor_mask):
        """
        Reconstructs the 12-dimensional feature vector for failed_junction.
        
        Args:
            failed_junction: str, e.g. 'J19'
            observed_network_features: dict {junction_name: feature_list_or_tensor}
            sensor_mask: dict {junction_name: bool} indicating if sensor is healthy (True) or failed (False)
            
        Returns:
            reconstructed_features: np.ndarray (12,)
            uncertainty: float in [0.0, 1.0] (0.0 = highly certain, 1.0 = untrustworthy)
        """
        self.staleness[failed_junction] += 1
        stale_steps = self.staleness[failed_junction]

        # 1. Base estimation: last valid historical observation
        last_valid = self.last_valid_features[failed_junction]
        if last_valid is None:
            # Cold start without any prior history: default zero prior with max uncertainty
            return np.zeros(12, dtype=np.float32), 1.0

        reconstructed = np.copy(last_valid)

        # 2. Physics-based internal coupling from operational upstream neighbors
        # For each operational neighbor u that feeds into failed_junction v:
        coupled_contributions = 0
        total_coupled_edges = 0

        for (u_name, v_name), (u_out_idx, v_in_idx) in self.internal_coupling.items():
            if v_name == failed_junction:
                total_coupled_edges += 1
                if sensor_mask.get(u_name, False):
                    # Upstream neighbor u is operational!
                    u_feats = observed_network_features[u_name]
                    if isinstance(u_feats, torch.Tensor):
                        u_feats = u_feats.detach().cpu().numpy()

                    # u's outgoing edge features: [queue, waiting, pressure] at u_out_idx
                    # In our 12-feature structure: each pair has 3 features [queue, waiting, pressure]
                    u_q = u_feats[u_out_idx * 3]
                    u_wait = u_feats[u_out_idx * 3 + 1]

                    # Estimate inflow arriving at failed junction v's corresponding incoming edge
                    v_feature_offset = v_in_idx * 3
                    # Update queue and waiting estimate with upstream telemetry
                    reconstructed[v_feature_offset] = self.alpha * reconstructed[v_feature_offset] + (1 - self.alpha) * u_q
                    reconstructed[v_feature_offset + 1] = self.alpha * reconstructed[v_feature_offset + 1] + (1 - self.alpha) * u_wait
                    # Recalculate estimated pressure: Q_in - Q_out
                    reconstructed[v_feature_offset + 2] = reconstructed[v_feature_offset] - last_valid[v_feature_offset + 2]

                    coupled_contributions += 1

        # 3. Spatial graph neighborhood aggregation from remaining neighbors
        # Find all topological neighbors
        failed_idx = self.node_to_idx[failed_junction]
        neighbors_idx = []
        for src, dst in zip(self.edge_index[0], self.edge_index[1]):
            if dst.item() == failed_idx:
                neighbors_idx.append(src.item())

        active_neighbors = 0
        neighbor_pressure_sum = 0.0

        for n_idx in neighbors_idx:
            n_name = self.junction_keys[n_idx]
            if sensor_mask.get(n_name, False):
                n_feats = observed_network_features[n_name]
                if isinstance(n_feats, torch.Tensor):
                    n_feats = n_feats.detach().cpu().numpy()
                active_neighbors += 1
                # Sum the pressures across the neighbor's 4 pairs
                neighbor_pressure_sum += np.sum(n_feats[2::3])

        if active_neighbors > 0:
            avg_neighbor_pressure = neighbor_pressure_sum / (active_neighbors * 4.0)
            # Apply slight drift proportional to regional congestion pressure
            reconstructed[2::3] = 0.8 * reconstructed[2::3] + 0.2 * avg_neighbor_pressure

        # 4. Uncertainty Estimation
        # Uncertainty grows with:
        # a) Staleness duration (temporal decay)
        # b) Lack of operational upstream coupled neighbors (spatial observation gap)
        temporal_penalty = min(1.0, stale_steps / float(self.max_stale_steps))
        spatial_penalty = 1.0 - (coupled_contributions / max(1.0, float(total_coupled_edges)))
        
        # Combined reconstruction uncertainty in [0, 1]
        uncertainty = 0.6 * temporal_penalty + 0.4 * spatial_penalty
        uncertainty = float(np.clip(uncertainty, 0.0, 1.0))

        return reconstructed, uncertainty

