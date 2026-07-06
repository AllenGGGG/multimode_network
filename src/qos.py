"""QoS monitoring and cross-mode switching.

QoS in this project is produced by a system-level simulation model.  The code
does not send real packets, run iperf, or read counters from a real SDN switch.
Instead, each active slice is measured from the current simulated resource
state: access utilization, path utilization, MEC utilization, mobility distance,
reserved VNF capacity, and stochastic jitter.

The model is designed for controlled algorithm comparison.  All schemes see the
same topology and the same QoS equations, so differences in acceptance, SLA
satisfaction, and switching behavior come from allocation, prediction, and
control decisions rather than from uncontrolled external network measurements.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np

from .allocator import ModeAwareSliceAllocator, SliceInstance
from .config import MODE_PROFILES, SIM_CONFIG, SLICE_TEMPLATES, VNF_CATALOG


class QoSController:
    """Collects simulated runtime QoS and triggers reconfiguration when needed."""

    def __init__(
        self,
        allocator: ModeAwareSliceAllocator,
        rng: np.random.Generator,
        use_prediction: bool = True,
        predictive_switching: Optional[bool] = None,
        forced_routes: Optional[List[str]] = None,
        reactive_violation_threshold: Optional[int] = None,
        predictive_violation_threshold: Optional[int] = None,
        predictive_risk_threshold: Optional[float] = None,
    ):
        self.allocator = allocator
        self.rng = rng
        self.use_prediction = use_prediction
        self.predictive_switching = use_prediction if predictive_switching is None else predictive_switching
        self.forced_routes = forced_routes
        self.reactive_violation_threshold = (
            reactive_violation_threshold
            if reactive_violation_threshold is not None
            else SIM_CONFIG["reactive_violation_threshold"]
        )
        self.predictive_violation_threshold = (
            predictive_violation_threshold
            if predictive_violation_threshold is not None
            else SIM_CONFIG["predictive_violation_threshold"]
        )
        self.predictive_risk_threshold = (
            predictive_risk_threshold
            if predictive_risk_threshold is not None
            else SIM_CONFIG["predictive_risk_threshold"]
        )
        self.mode_qos_records: Dict[str, List[Dict[str, float]]] = defaultdict(list)
        self.route_qos_records: Dict[str, List[Dict[str, float]]] = defaultdict(list)
        self.slice_type_qos_records: Dict[str, List[Dict[str, float]]] = defaultdict(list)
        self.switch_attempts = 0
        self.switch_success = 0
        self.switch_status_counts: Dict[str, int] = defaultdict(int)
        self.vnf_scale_out = 0
        self.vnf_scale_in = 0
        self.switch_events: List[Dict[str, object]] = []
        self.step_switch_reason_counts: Dict[str, int] = defaultdict(int)

    def step(self, now: int) -> Dict[str, float]:
        active = self.allocator.active_slices()
        violations = 0
        satisfied = 0
        self.step_switch_reason_counts = defaultdict(int)
        start_scale_out = self.vnf_scale_out
        start_scale_in = self.vnf_scale_in
        mode_metrics: Dict[str, Dict[str, float]] = {}
        route_metrics: Dict[str, Dict[str, float]] = {}
        mode_counts = {mode: 0 for mode in MODE_PROFILES}
        route_counts: Dict[str, int] = defaultdict(int)
        mode_agg = {mode: {"latency": 0.0, "throughput": 0.0, "violation": 0.0, "utilization": 0.0} for mode in MODE_PROFILES}
        route_agg: Dict[str, Dict[str, float]] = defaultdict(lambda: {"latency": 0.0, "violation": 0.0, "utilization": 0.0})
        prediction_observations: List[Dict[str, float]] = []

        for inst in active:
            metrics = self._measure(inst)

            # ── Capture ALL pre-migration state here. ──────────────────────────
            # _try_migrate() may update inst.mode, inst.route_mode, inst.endpoint_id
            # and inst.path_links in-place. Any statistics, predictions, or reward
            # signals that belong to the current measurement step must be derived
            # from this snapshot, not from inst fields read after migration.
            pre_mode = inst.mode
            pre_route = inst.route_mode
            pre_action_key = inst.agent_action_key
            pre_features = inst.agent_features
            pre_utilization = self._mode_utilization(inst)   # uses pre-migration endpoint/path
            # ───────────────────────────────────────────────────────────────────

            inst.current_latency = metrics["latency"]
            inst.current_throughput = metrics["throughput"]
            inst.current_reliability = metrics["reliability"]
            inst.history.append({"time": now, **metrics})

            template = SLICE_TEMPLATES[inst.request.slice_type]
            throughput_target = max(
                template["min_bandwidth"] * 0.95,
                min(metrics["offered_load"] * 0.90, template["min_bandwidth"] * 1.10),
            )
            violated = (
                metrics["latency"] > template["max_latency"]
                or metrics["throughput"] < throughput_target
                or metrics["reliability"] < template["min_reliability"]
            )

            if violated:
                inst.violations += 1
                inst.consecutive_violations += 1
                violations += 1
                risk = self._risk(inst)
                if self.predictive_switching:
                    should_migrate = (
                        risk > self.predictive_risk_threshold
                        or inst.consecutive_violations >= self.predictive_violation_threshold
                    )
                else:
                    should_migrate = inst.consecutive_violations >= self.reactive_violation_threshold
                if should_migrate:
                    self._try_migrate(inst, now, "qos_violation")
            else:
                inst.consecutive_violations = 0
                risk = self._risk(inst)
                if self.predictive_switching and risk > self.predictive_risk_threshold:
                    self._try_migrate(inst, now, "predicted_risk")
                satisfied += 1

            # VNF prediction uses pre-migration mode; pre_scale_vnf targets the
            # current reserved capacity regardless of which endpoint is now active.
            # Use horizon=1 (next-step) for runtime scaling — not the long-horizon
            # forecast used at admission, which would over-reserve.
            if self.use_prediction:
                predicted_instances = self.allocator.predictor.predict_vnf_reservation(
                    inst.request.slice_type, pre_mode, horizon=1
                )
                scale_result = self.allocator.pre_scale_vnf(inst, predicted_instances)
                if scale_result == "up":
                    self.vnf_scale_out += 1
                elif scale_result == "down":
                    self.vnf_scale_in += 1

            # Reward is attributed to the pre-migration action.
            reward = self._agent_reward(inst, metrics, violated)
            self.allocator.update_agent_explicit(pre_features, pre_action_key, reward)

            # Statistics use pre-migration mode/route and pre-computed utilization.
            mode_counts[pre_mode] += 1
            route_counts[pre_route] += 1
            mode_agg[pre_mode]["latency"] += metrics["latency"]
            mode_agg[pre_mode]["throughput"] += metrics["throughput"]
            mode_agg[pre_mode]["violation"] += 1.0 if violated else 0.0
            mode_agg[pre_mode]["utilization"] += pre_utilization
            route_agg[pre_route]["latency"] += metrics["latency"]
            route_agg[pre_route]["violation"] += 1.0 if violated else 0.0
            route_agg[pre_route]["utilization"] += pre_utilization
            self.mode_qos_records[pre_mode].append(metrics | {"violation": 1.0 if violated else 0.0})
            self.route_qos_records[pre_route].append(metrics | {"violation": 1.0 if violated else 0.0})
            self.slice_type_qos_records[inst.request.slice_type].append(metrics | {"violation": 1.0 if violated else 0.0})
            prediction_observations.append(
                self.allocator.predictor.record_slice(
                    now,
                    inst.request.slice_type,
                    pre_mode,
                    pre_route,
                    metrics["offered_load"],
                    metrics["latency"],
                    metrics["reliability"],
                    violated,
                )
            )

        for mode in MODE_PROFILES:
            n = max(mode_counts[mode], 1)
            mode_metrics[mode] = {k: v / n for k, v in mode_agg[mode].items()}
        for route, values in route_agg.items():
            n = max(route_counts[route], 1)
            route_metrics[route] = {k: v / n for k, v in values.items()}
        util = self.allocator.topology.utilization_summary()
        self.allocator.predictor.update(
            mode_metrics,
            route_metrics,
            avg_link_util=util["avg_link_util"],
            avg_mec_util=util["avg_mec_util"],
            slice_arrival_rate=float(len(active)) / 60.0,
            total_active_vnf=float(sum(inst.reserved_vnf_instances for inst in active)),
            time_index=float(now),
            topo=self.allocator.topology,
        )
        self.allocator.predictor.finalize_step(prediction_observations)

        total = max(len(active), 1)
        return {
            "active_slices": len(active),
            "sla_satisfaction": satisfied / total if active else 1.0,
            "violations": violations,
            "switch_attempts": self.switch_attempts,
            "switch_success": self.switch_success,
            "switch_qos_violation": self.step_switch_reason_counts.get("qos_violation", 0),
            "switch_predicted_risk": self.step_switch_reason_counts.get("predicted_risk", 0),
            "vnf_scale_out": self.vnf_scale_out - start_scale_out,
            "vnf_scale_in": self.vnf_scale_in - start_scale_in,
        }

    def _measure(self, inst: SliceInstance) -> Dict[str, float]:
        """Estimate slice QoS from simulated resource state.

        Model structure:

        1. Congestion combines access endpoint utilization, selected path
           utilization, and MEC compute utilization.  These weights are
           simulation assumptions used to express that radio/access pressure,
           transport pressure, and edge-compute pressure all affect QoS.
        2. Latency starts from the placement base latency, then adds congestion
           inflation, handover overhead, mobility penalty, and random jitter.
        3. Offered traffic is a lognormal fluctuation around reserved bandwidth.
        4. Effective throughput is the minimum of offered load, simulated link
           capacity, and reserved VNF processing capacity.
        5. Reliability starts from the placement reliability and is reduced by
           congestion, VNF shortage, long-distance mobility stress, and noise.

        These equations are a repeatable abstraction for policy evaluation.  To
        turn this into an SDN/Mininet experiment, this method would be replaced
        by measurements from actual traffic generators and switch/link counters.
        """
        template = SLICE_TEMPLATES[inst.request.slice_type]
        mode_profile = MODE_PROFILES[inst.mode]
        endpoint = self.allocator.topology.nodes.get(inst.endpoint_id)
        endpoint_util = endpoint.bandwidth_utilization if endpoint else 0.0
        mec_util = self.allocator.topology.nodes[inst.mec_id].compute_utilization
        path_util = 0.0
        if inst.path_links:
            path_util = float(np.mean([self.allocator.topology.links[lid].utilization for lid in inst.path_links]))
        congestion = 0.45 * endpoint_util + 0.35 * path_util + 0.20 * mec_util

        distance_ratio = self._current_distance_ratio(inst)
        mobility_penalty = max(0.0, distance_ratio - 0.65)
        jitter = self.rng.normal(0.0, template["max_latency"] * 0.025)
        latency = (
            inst.base_latency * (1.0 + 0.28 * congestion)
            + mode_profile["handover_penalty"]
            + mobility_penalty * template["max_latency"] * 0.65
            + jitter
        )
        age = max(len(inst.history), 0)
        amplitude = {
            "highbw": 0.17,
            "lowlatency": 0.10,
            "massive": 0.07,
            "realtime": 0.13,
        }.get(inst.request.slice_type, 0.06)
        period = {
            "highbw": 42.0,
            "lowlatency": 30.0,
            "massive": 70.0,
            "realtime": 34.0,
        }.get(inst.request.slice_type, 40.0)
        target_load_factor = (
            1.05
            + amplitude * np.sin(2.0 * np.pi * age / period + inst.traffic_phase)
            + 0.03 * np.sin(2.0 * np.pi * age / (period * 0.45) + 0.5 * inst.traffic_phase)
        )
        inst.traffic_load_factor = float(
            np.clip(
                0.86 * inst.traffic_load_factor
                + 0.14 * target_load_factor
                + self.rng.normal(0.0, 0.012),
                1.0,
                1.45,
            )
        )
        offered_load = inst.bandwidth * inst.traffic_load_factor
        link_capacity = inst.bandwidth * max(
            0.98,
            1.20 - 0.16 * congestion + self.rng.normal(0.0, 0.014),
        )
        vnf_capacity = self._vnf_capacity(inst.request.slice_type, inst.reserved_vnf_instances)
        throughput = min(offered_load, link_capacity, vnf_capacity)
        vnf_shortage = max(0.0, offered_load - vnf_capacity) / max(offered_load, 1.0)
        latency += vnf_shortage * template["max_latency"] * 0.40
        reliability = min(
            0.9999,
            max(
                0.82,
                inst.reliability
                - 0.006 * congestion
                - 0.055 * vnf_shortage
                - 0.055 * max(0.0, distance_ratio - 0.85)
                + self.rng.normal(0.0, 0.0008),
            ),
        )
        return {
            "latency": float(max(0.1, latency)),
            "throughput": float(max(0.0, throughput)),
            "offered_load": float(max(0.0, offered_load)),
            "vnf_capacity": float(max(0.0, vnf_capacity)),
            "reliability": float(reliability),
        }

    def _current_distance_ratio(self, inst: SliceInstance) -> float:
        profile = MODE_PROFILES[inst.mode]
        topo = self.allocator.topology
        if inst.mode == "uav_direct" and inst.direct_pair:
            src, dst = inst.direct_pair
            if src in topo.nodes and dst in topo.nodes:
                return topo.distance(src, dst) / profile["range"]
            return 2.0
        src_id = inst.request.source_id
        if src_id in topo.nodes and inst.endpoint_id in topo.nodes:
            return topo.distance(src_id, inst.endpoint_id) / profile["range"]
        return 1.5

    def _risk(self, inst: SliceInstance) -> float:
        """Compute a normalized risk score used for predictive reconfiguration."""
        return self.allocator.predictor.predict_sla_risk(
            inst.request.slice_type,
            inst.mode,
            inst.route_mode,
            inst.current_latency,
            inst.current_reliability,
        )

    def _try_migrate(self, inst: SliceInstance, now: int, reason: str) -> None:
        old_mode = inst.mode
        old_route = inst.route_mode
        ok = self.allocator.migrate(inst, now, reason=reason, forced_routes=self.forced_routes)
        status = self.allocator.last_migration_status
        self.switch_status_counts[status] += 1
        if status not in ("disabled", "cooldown"):
            self.switch_attempts += 1
        if ok:
            self.switch_success += 1
            self.step_switch_reason_counts[reason] += 1
            self.switch_events.append(
                {
                    "time": now,
                    "reason": reason,
                    "status": status,
                    "old_mode": old_mode,
                    "new_mode": inst.mode,
                    "old_route": old_route,
                    "new_route": inst.route_mode,
                }
            )

    def _agent_reward(self, inst: SliceInstance, metrics: Dict[str, float], violated: bool) -> float:
        template = SLICE_TEMPLATES[inst.request.slice_type]
        latency_margin = 1.0 - metrics["latency"] / max(template["max_latency"], 1.0)
        throughput_target = max(
            template["min_bandwidth"] * 0.95,
            min(metrics["offered_load"] * 0.90, template["min_bandwidth"] * 1.10),
        )
        throughput_margin = metrics["throughput"] / max(throughput_target, 1.0) - 1.0
        reliability_margin = (metrics["reliability"] - template["min_reliability"]) / max(1.0 - template["min_reliability"], 0.01)
        reward = 0.55 + 0.25 * np.clip(latency_margin, -1.0, 1.0)
        reward += 0.15 * np.clip(throughput_margin, -1.0, 1.0)
        reward += 0.10 * np.clip(reliability_margin, -1.0, 1.0)
        reward -= 0.70 if violated else 0.0
        reward -= 0.03 * inst.switches
        return float(np.clip(reward, -1.0, 1.0))

    def _vnf_capacity(self, slice_type: str, instances: float) -> float:
        """Translate reserved VNF units into service-chain throughput capacity."""
        chain = SLICE_TEMPLATES[slice_type]["vnf_chain"]
        bottleneck = min(VNF_CATALOG[vnf].get("throughput_capacity", 1.0) for vnf in chain)
        return max(1.0, float(instances) * bottleneck)

    def _mode_utilization(self, inst: SliceInstance) -> float:
        endpoint = self.allocator.topology.nodes.get(inst.endpoint_id)
        endpoint_util = endpoint.bandwidth_utilization if endpoint else 0.0
        path_util = 0.0
        if inst.path_links:
            path_util = float(np.mean([self.allocator.topology.links[lid].utilization for lid in inst.path_links]))
        return min(1.0, 0.5 * endpoint_util + 0.5 * path_util)

    def qos_summary_by_mode(self) -> Dict[str, Dict[str, float]]:
        summary = {}
        for mode, records in self.mode_qos_records.items():
            if not records:
                continue
            latencies = np.array([r["latency"] for r in records], dtype=float)
            throughputs = np.array([r["throughput"] for r in records], dtype=float)
            reliabilities = np.array([r["reliability"] for r in records], dtype=float)
            violations = np.array([r["violation"] for r in records], dtype=float)
            summary[mode] = {
                "latency": float(np.mean(latencies)),
                "latency_std": float(np.std(latencies)),
                "throughput": float(np.mean(throughputs)),
                "throughput_std": float(np.std(throughputs)),
                "reliability": float(np.mean(reliabilities)),
                "reliability_std": float(np.std(reliabilities)),
                "violation_rate": float(np.mean(violations)),
                "violation_std": float(np.std(violations)),
            }
        return summary

    def qos_summary_by_route(self) -> Dict[str, Dict[str, float]]:
        summary = {}
        for route, records in self.route_qos_records.items():
            if not records:
                continue
            latencies = np.array([r["latency"] for r in records], dtype=float)
            throughputs = np.array([r["throughput"] for r in records], dtype=float)
            reliabilities = np.array([r["reliability"] for r in records], dtype=float)
            violations = np.array([r["violation"] for r in records], dtype=float)
            summary[route] = {
                "latency": float(np.mean(latencies)),
                "latency_std": float(np.std(latencies)),
                "throughput": float(np.mean(throughputs)),
                "throughput_std": float(np.std(throughputs)),
                "reliability": float(np.mean(reliabilities)),
                "reliability_std": float(np.std(reliabilities)),
                "violation_rate": float(np.mean(violations)),
                "violation_std": float(np.std(violations)),
            }
        return summary

    def qos_summary_by_slice_type(self) -> Dict[str, Dict[str, float]]:
        summary = {}
        for stype, records in self.slice_type_qos_records.items():
            if not records:
                continue
            template = SLICE_TEMPLATES[stype]
            latencies = np.array([r["latency"] for r in records], dtype=float)
            throughputs = np.array([r["throughput"] for r in records], dtype=float)
            reliabilities = np.array([r["reliability"] for r in records], dtype=float)
            violations = np.array([r["violation"] for r in records], dtype=float)
            summary[stype] = {
                "latency": float(np.mean(latencies)),
                "latency_std": float(np.std(latencies)),
                "latency_sla": float(template["max_latency"]),
                "throughput": float(np.mean(throughputs)),
                "throughput_std": float(np.std(throughputs)),
                "throughput_sla": float(template["min_bandwidth"]),
                "reliability": float(np.mean(reliabilities)),
                "reliability_sla": float(template["min_reliability"]),
                "violation_rate": float(np.mean(violations)),
                "count": len(records),
            }
        return summary

    def switching_diagnostics(self) -> Dict[str, object]:
        return {
            "attempts": self.switch_attempts,
            "success": self.switch_success,
            "status_counts": dict(self.switch_status_counts),
            "vnf_scale_out": self.vnf_scale_out,
            "vnf_scale_in": self.vnf_scale_in,
            "events": list(self.switch_events),
        }
