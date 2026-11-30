import numpy as np


class ControlMode:
    CENTRAL_GAT = "CENTRAL_GAT"              # Fully operational GAT guidance
    SELF_HEAL_GAT = "SELF_HEAL_GAT"          # Sensor missing, reconstructed via neighbors with high confidence
    LOCAL_FALLBACK = "LOCAL_FALLBACK"        # Fallback to local Max-Pressure logic
    FAILSAFE_HOLD = "FAILSAFE_HOLD"          # Catastrophic multi-failure safe state


class TrustSupervisor:
    """
    Multimodal Trust Supervisor for Urban Traffic Signal Control.
    Evaluates:
      1. AI Model Trust (calibrated confidence, predictive entropy)
      2. Communication Channel Reliability (latency, packet timeouts, heartbeat loss)
      3. Sensor Integrity & State Reconstruction Trust (sensor validity, reconstruction uncertainty)

    Arbitrates signal actuation between Centralized GAT Control and Autonomous Edge Fallback.
    Maintains hysteresis to prevent switching chattering.
    """

    def __init__(
        self,
        junctions,
        min_ai_confidence=0.65,
        max_ai_entropy=0.85,
        max_comm_latency_ms=300.0,
        max_comm_timeout_steps=3,
        max_recon_uncertainty=0.55,
        handover_hysteresis_steps=6
    ):
        self.junctions = list(junctions.keys())
        self.min_ai_confidence = min_ai_confidence
        self.max_ai_entropy = max_ai_entropy
        self.max_comm_latency_ms = max_comm_latency_ms
        self.max_comm_timeout_steps = max_comm_timeout_steps
        self.max_recon_uncertainty = max_recon_uncertainty
        self.handover_hysteresis_steps = handover_hysteresis_steps

        # State tracking per junction
        self.current_mode = {j: ControlMode.CENTRAL_GAT for j in self.junctions}
        self.mode_hold_counter = {j: 0 for j in self.junctions}
        self.comm_timeout_counter = {j: 0 for j in self.junctions}

        # Metrics for research reporting
        self.stats = {
            j: {
                "central_gat_steps": 0,
                "self_heal_steps": 0,
                "fallback_steps": 0,
                "handover_events": 0,
                "recovery_events": 0,
                "ai_rejections": 0,
                "comm_rejections": 0,
                "sensor_rejections": 0
            }
            for j in self.junctions
        }

    def evaluate_junction(
        self,
        junction_id,
        ai_confidence,
        ai_entropy,
        comm_latency_ms,
        comm_connected,
        sensor_healthy,
        recon_uncertainty=None
    ):
        """
        Determines the appropriate control mode and validated phase authority for junction_id.
        
        Returns:
            recommended_mode: ControlMode
            reason: str
            trust_score: float in [0.0, 1.0]
        """
        # 1. Update communication health
        if not comm_connected:
            self.comm_timeout_counter[junction_id] += 1
        else:
            self.comm_timeout_counter[junction_id] = 0

        comm_ok = (
            comm_connected
            and (self.comm_timeout_counter[junction_id] <= self.max_comm_timeout_steps)
            and (comm_latency_ms <= self.max_comm_latency_ms)
        )

        # 2. Update AI prediction trust
        ai_trustworthy = (
            ai_confidence >= self.min_ai_confidence
            and ai_entropy <= self.max_ai_entropy
        )

        # 3. Assess composite trust score in [0.0, 1.0]
        ai_score = np.clip(ai_confidence, 0.0, 1.0)
        comm_score = 1.0 if comm_ok else 0.0
        sensor_score = 1.0 if sensor_healthy else (1.0 - (recon_uncertainty if recon_uncertainty is not None else 1.0))
        composite_trust = 0.5 * ai_score + 0.3 * comm_score + 0.2 * sensor_score

        # 4. Mode Arbitration Logic
        prev_mode = self.current_mode[junction_id]
        new_mode = prev_mode
        reason = "Normal central operation"

        # Check Hysteresis dwell time
        can_switch = self.mode_hold_counter[junction_id] >= self.handover_hysteresis_steps

        if not comm_ok:
            new_mode = ControlMode.LOCAL_FALLBACK
            reason = f"Communication degraded (timeout={self.comm_timeout_counter[junction_id]}, latency={comm_latency_ms:.1f}ms)"
            self.stats[junction_id]["comm_rejections"] += 1

        elif not sensor_healthy:
            if recon_uncertainty is not None and recon_uncertainty <= self.max_recon_uncertainty and ai_trustworthy:
                new_mode = ControlMode.SELF_HEAL_GAT
                reason = f"Self-healing active: neighbor state reconstructed (recon_uncertainty={recon_uncertainty:.2f})"
            else:
                new_mode = ControlMode.LOCAL_FALLBACK
                reason = f"Sensor offline and reconstruction untrusted (recon_uncertainty={recon_uncertainty})"
                self.stats[junction_id]["sensor_rejections"] += 1

        elif not ai_trustworthy:
            new_mode = ControlMode.LOCAL_FALLBACK
            reason = f"AI model uncertain (conf={ai_confidence*100:.1f}%, norm_entropy={ai_entropy:.2f})"
            self.stats[junction_id]["ai_rejections"] += 1

        else:
            new_mode = ControlMode.CENTRAL_GAT
            reason = "High AI confidence and healthy telemetry"

        # Apply hysteresis lock if in fallback
        if prev_mode == ControlMode.LOCAL_FALLBACK and new_mode == ControlMode.CENTRAL_GAT and not can_switch:
            new_mode = ControlMode.LOCAL_FALLBACK
            reason += " (hysteresis lock active)"

        # Mode transition tracking
        if new_mode != prev_mode:
            self.mode_hold_counter[junction_id] = 0
            if new_mode == ControlMode.LOCAL_FALLBACK:
                self.stats[junction_id]["handover_events"] += 1
            elif prev_mode == ControlMode.LOCAL_FALLBACK and new_mode in (ControlMode.CENTRAL_GAT, ControlMode.SELF_HEAL_GAT):
                self.stats[junction_id]["recovery_events"] += 1
        else:
            self.mode_hold_counter[junction_id] += 1

        self.current_mode[junction_id] = new_mode

        # Step counters
        if new_mode == ControlMode.CENTRAL_GAT:
            self.stats[junction_id]["central_gat_steps"] += 1
        elif new_mode == ControlMode.SELF_HEAL_GAT:
            self.stats[junction_id]["self_heal_steps"] += 1
        else:
            self.stats[junction_id]["fallback_steps"] += 1

        return new_mode, reason, composite_trust

    def get_summary_report(self, total_steps):
        """Generates a summary dictionary of trust and supervisory statistics."""
        summary = {}
        for j in self.junctions:
            st = self.stats[j]
            summary[j] = {
                "central_gat_pct": (st["central_gat_steps"] / total_steps) * 100,
                "self_heal_pct": (st["self_heal_steps"] / total_steps) * 100,
                "fallback_pct": (st["fallback_steps"] / total_steps) * 100,
                "handover_events": st["handover_events"],
                "recovery_events": st["recovery_events"],
                "ai_rejections": st["ai_rejections"],
                "comm_rejections": st["comm_rejections"],
                "sensor_rejections": st["sensor_rejections"]
            }
        return summary

