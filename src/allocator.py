"""Mode-aware network slicing allocator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .agent import BasePlacementAgent, build_agent
from .config import AGENT_CONFIG, MODE_PROFILES, ROUTE_PROFILES, SIM_CONFIG, SLICE_TEMPLATES, VNF_CATALOG
from .predictor import ModeStatePredictor
from .topology import LowAltitudeTopology, ModalEndpoint


@dataclass
class SliceRequest:
    request_id: str
    slice_type: str
    source_id: str
    scenario: str
    arrival_time: int
    duration: int


@dataclass
class SliceInstance:
    slice_id: str
    request: SliceRequest
    mode: str
    route_mode: str
    endpoint_id: str
    egress_id: str
    mec_id: str
    path_nodes: List[str]
    path_links: List[str]
    direct_pair: Optional[Tuple[str, str]]
    bandwidth: float
    compute: float
    base_latency: float
    reliability: float
    base_vnf_units: float
    vnf_instances: int
    reserved_vnf_instances: float
    agent_features: Tuple[float, ...]
    agent_action_key: str
    created_at: int
    expires_at: int
    current_latency: float = 0.0
    current_throughput: float = 0.0
    current_reliability: float = 0.0
    violations: int = 0
    consecutive_violations: int = 0
    switches: int = 0
    cooldown_until: int = 0
    traffic_load_factor: float = 1.04
    traffic_phase: float = 0.0
    history: List[Dict[str, float]] = field(default_factory=list)


@dataclass
class CandidatePlacement:
    score: float
    mode: str
    route_mode: str
    endpoint: ModalEndpoint
    mec_id: str
    path_nodes: List[str]
    path_links: List[str]
    latency: float
    reliability: float
    bandwidth: float
    compute: float
    base_vnf_units: float
    vnf_instances: int
    reserved_vnf_instances: float
    agent_features: Tuple[float, ...]
    agent_action_key: str


class ModeAwareSliceAllocator:
    """Jointly selects communication mode, endpoint, MEC and admission."""

    def __init__(
        self,
        topology: LowAltitudeTopology,
        predictor: Optional[ModeStatePredictor] = None,
        allow_switching: bool = True,
        agent: Optional[BasePlacementAgent] = None,
        agent_enabled: Optional[bool] = None,
        agent_kind: str = "q_learning",
        agent_seed: int = 42,
        placement_policy: str = "agent",
    ):
        self.topology = topology
        self.predictor = predictor or ModeStatePredictor()
        if agent_enabled is None:
            agent_enabled = AGENT_CONFIG["enabled"]
        self.agent = agent or build_agent(
            kind=agent_kind,
            feature_dim=AGENT_CONFIG["feature_dim"],
            lr=AGENT_CONFIG["learning_rate"],
            epsilon=AGENT_CONFIG["epsilon"],
            seed=agent_seed,
            enabled=agent_enabled,
        )
        self.allow_switching = allow_switching
        self.placement_policy = placement_policy
        self.slices: Dict[str, SliceInstance] = {}
        self.slice_counter = 0
        self.last_migration_status = "not_attempted"
        self.stats = {
            "accepted": 0,
            "rejected": 0,
            "blocked": 0,
            "mode_selection": {mode: 0 for mode in MODE_PROFILES},
            "route_selection": {route: 0 for route in ROUTE_PROFILES},
            "slice_type_mode": {},
            "slice_type_route": {},
            "switches": {},
            "vnf_scale_out": 0,
            "vnf_scale_in": 0,
            "vnf_pre_reserved": 0,
            "vnf_extra_reserved": 0.0,
        }

    def admit(self, request: SliceRequest, now: int, forced_modes: Optional[List[str]] = None, forced_routes: Optional[List[str]] = None) -> Optional[SliceInstance]:
        candidate = self.best_candidate(request, exclude_slice=None, forced_modes=forced_modes, forced_routes=forced_routes)
        if candidate is None:
            self.stats["blocked"] += 1
            return None

        # Priority-aware admission gate during MEC congestion.
        mec_nodes = [n for n in self.topology.nodes.values() if n.node_type == "mec"]
        total_cap = sum(n.capacity.get("compute", 0.0) for n in mec_nodes)
        total_used = sum(n.load.get("compute", 0.0) for n in mec_nodes)
        mec_ratio = total_used / max(total_cap, 1.0)
        req_priority = SLICE_TEMPLATES[request.slice_type].get("priority", 3)
        if mec_ratio > SIM_CONFIG["mec_load_threshold"] and req_priority > 1:
            min_util = min(n.compute_utilization for n in mec_nodes)
            if min_util > SIM_CONFIG["priority_block_min_util"]:
                self.stats["blocked"] += 1
                self.stats["priority_blocked"] = self.stats.get("priority_blocked", 0) + 1
                return None

        self.slice_counter += 1
        slice_id = f"slice_{request.slice_type}_{self.slice_counter}"
        phase_seed = sum(ord(ch) for ch in request.request_id) % 628
        instance = SliceInstance(
            slice_id=slice_id,
            request=request,
            mode=candidate.mode,
            route_mode=candidate.route_mode,
            endpoint_id=candidate.endpoint.endpoint_id,
            egress_id=candidate.endpoint.egress_id,
            mec_id=candidate.mec_id,
            path_nodes=candidate.path_nodes,
            path_links=candidate.path_links,
            direct_pair=candidate.endpoint.direct_pair,
            bandwidth=candidate.bandwidth,
            compute=candidate.compute,
            base_latency=candidate.latency,
            reliability=candidate.reliability,
            base_vnf_units=candidate.base_vnf_units,
            vnf_instances=candidate.vnf_instances,
            reserved_vnf_instances=candidate.reserved_vnf_instances,
            agent_features=candidate.agent_features,
            agent_action_key=candidate.agent_action_key,
            created_at=now,
            expires_at=now + request.duration,
            traffic_load_factor=1.02 + 0.04 * ((phase_seed % 100) / 100.0),
            traffic_phase=phase_seed / 100.0,
        )
        self.topology.reserve(candidate.endpoint, candidate.path_links, candidate.mec_id, candidate.bandwidth, candidate.compute)
        self.slices[slice_id] = instance
        if candidate.reserved_vnf_instances > candidate.base_vnf_units + 0.03:
            self.stats["vnf_pre_reserved"] += 1
            self.stats["vnf_extra_reserved"] += candidate.reserved_vnf_instances - candidate.base_vnf_units
        self.stats["accepted"] += 1
        self.stats["mode_selection"][candidate.mode] += 1
        self.stats["route_selection"][candidate.route_mode] += 1
        key = f"{request.slice_type}:{candidate.mode}"
        self.stats["slice_type_mode"][key] = self.stats["slice_type_mode"].get(key, 0) + 1
        route_key = f"{request.slice_type}:{candidate.route_mode}"
        self.stats["slice_type_route"][route_key] = self.stats["slice_type_route"].get(route_key, 0) + 1
        return instance

    def best_candidate(
        self,
        request: SliceRequest,
        exclude_slice: Optional[SliceInstance] = None,
        forced_modes: Optional[List[str]] = None,
        forced_routes: Optional[List[str]] = None,
    ) -> Optional[CandidatePlacement]:
        template = SLICE_TEMPLATES[request.slice_type]
        modes = list(forced_modes or template["candidate_modes"])
        routes = list(forced_routes or template["candidate_routes"])
        best: Optional[CandidatePlacement] = None
        candidates: List[CandidatePlacement] = []
        for mode in modes:
            endpoints = self.topology.candidate_endpoints(request.source_id, mode, top_k=5)
            for endpoint in endpoints:
                for mec_id in self._candidate_mecs():
                    for route_mode in routes:
                        candidate = self._evaluate(request, mode, route_mode, endpoint, mec_id, exclude_slice)
                        if candidate:
                            candidates.append(candidate)
                            if best is None or candidate.score > best.score:
                                best = candidate
        if self.placement_policy == "first_feasible":
            return candidates[0] if candidates else None
        if forced_modes is not None:
            return best
        return self.agent.select(candidates)

    def _evaluate(
        self,
        request: SliceRequest,
        mode: str,
        route_mode: str,
        endpoint: ModalEndpoint,
        mec_id: str,
        exclude_slice: Optional[SliceInstance],
    ) -> Optional[CandidatePlacement]:
        template = SLICE_TEMPLATES[request.slice_type]
        bandwidth = template["min_bandwidth"]
        vnf_compute, vnf_latency = self._vnf_cost(template["vnf_chain"])
        base_vnf_units = self._vnf_capacity_units(template["vnf_chain"], bandwidth)
        vnf_instances = max(1, int(np.ceil(base_vnf_units)))
        source = self.topology.nodes[request.source_id]
        mec = self.topology.nodes[mec_id]

        predicted_instances = self.predictor.predict_vnf_reservation(request.slice_type, mode)
        reserved_vnf_instances = max(base_vnf_units, predicted_instances)
        # template["compute"] is a fixed per-slice floor (e.g. control-plane overhead);
        # vnf_compute scales with the number of VNF instances reserved.
        compute = template["compute"] + vnf_compute * reserved_vnf_instances

        if route_mode == "identity" and source.node_type != "uav":
            return None

        available_compute = mec.available_compute
        if exclude_slice and exclude_slice.mec_id == mec_id:
            available_compute += exclude_slice.compute
        if available_compute < compute:
            return None

        path_src = endpoint.egress_id
        path = self.topology.shortest_path(
            path_src,
            mec_id,
            bandwidth,
            latency_budget=template["max_latency"] * 2.0,
            route_mode=route_mode,
        )
        if path is None:
            return None
        path_nodes, path_links, path_latency, path_reliability = path
        total_latency = endpoint.access_latency + path_latency + vnf_latency
        total_reliability = endpoint.reliability * path_reliability
        if endpoint.access_bandwidth < bandwidth:
            return None

        latency_margin = (template["max_latency"] - total_latency) / max(template["max_latency"], 1.0)
        reliability_margin = (total_reliability - template["min_reliability"]) / max(1.0 - template["min_reliability"], 0.01)
        if latency_margin < -0.30 or reliability_margin < -0.10:
            return None

        preferred = template["preferred_modes"].index(mode) if mode in template["preferred_modes"] else len(template["preferred_modes"])
        preferred_bonus = 0.35 / (preferred + 1)
        route_preferred = template["preferred_routes"].index(route_mode) if route_mode in template["preferred_routes"] else len(template["preferred_routes"])
        route_bonus = 0.18 / (route_preferred + 1)
        pressure_penalty = self.predictor.predict_pressure(mode) * 0.15
        vnf_pressure = self.predictor.predict_vnf_pressure(request.slice_type, mode) * 0.05
        mec_util_penalty = mec.compute_utilization * 0.25
        mode_specific_bonus = 0.0
        if request.slice_type in ("lowlatency", "realtime") and mode == "uav_direct":
            mode_specific_bonus += 0.30
        if request.slice_type == "massive" and mode == "ground":
            mode_specific_bonus += 0.15
        source_altitude = self.topology.nodes[request.source_id].position[2]
        if mode == "aerial_relay" and source_altitude > 150.0:
            mode_specific_bonus += 0.35
        if mode == "aerial_relay" and request.scenario in ("inspection", "monitoring"):
            mode_specific_bonus += 0.20
        route_specific_bonus = 0.0
        if route_mode == "identity" and mode == "uav_direct" and request.slice_type in ("realtime", "lowlatency"):
            route_specific_bonus += 0.28
        if route_mode == "geographic" and source.node_type == "uav":
            route_specific_bonus += min(source_altitude / 300.0, 1.0) * 0.12
        if route_mode == "ip" and mode == "ground":
            route_specific_bonus += 0.08

        score = (
            0.45 * latency_margin
            + 0.25 * reliability_margin
            + 0.20 * min(endpoint.access_bandwidth / max(bandwidth, 1.0), 3.0)
            + preferred_bonus
            + route_bonus
            + mode_specific_bonus
            + route_specific_bonus
            - pressure_penalty
            - vnf_pressure
            - mec_util_penalty
        )
        features = (
            1.0,
            float(np.clip(latency_margin, -1.0, 1.0)),
            float(np.clip(reliability_margin, -1.0, 1.0)),
            float(np.clip(endpoint.access_bandwidth / max(bandwidth, 1.0) / 3.0, 0.0, 1.0)),
            float(1.0 - self.predictor.predict_pressure(mode)),
            float(1.0 - self.predictor.predict_vnf_pressure(request.slice_type, mode)),
            float(1.0 - mec.compute_utilization),
            float(1.0 / (preferred + 1)),
            float(1.0 / (route_preferred + 1)),
            float((3.0 - template.get("priority", 3)) / 2.0),
        )
        action_key = f"{request.slice_type}:{mode}:{route_mode}"
        return CandidatePlacement(
            score,
            mode,
            route_mode,
            endpoint,
            mec_id,
            path_nodes,
            path_links,
            total_latency,
            total_reliability,
            bandwidth,
            compute,
            base_vnf_units,
            vnf_instances,
            reserved_vnf_instances,
            features,
            action_key,
        )

    def _candidate_mecs(self) -> List[str]:
        mecs = [nid for nid, node in self.topology.nodes.items() if node.node_type == "mec"]
        mecs.sort(key=lambda nid: self.topology.nodes[nid].compute_utilization)
        return mecs

    def _vnf_cost(self, chain: List[str]) -> Tuple[float, float]:
        compute = 0.0
        latency = 0.0
        for vnf in chain:
            spec = VNF_CATALOG[vnf]
            compute += spec["compute"]
            latency += spec["latency"]
        return compute, latency

    def _vnf_instances(self, chain: List[str], bandwidth: float) -> int:
        return max(1, int(np.ceil(self._vnf_capacity_units(chain, bandwidth))))

    def _vnf_capacity_units(self, chain: List[str], bandwidth: float) -> float:
        capacities = [VNF_CATALOG[vnf].get("throughput_capacity", bandwidth) for vnf in chain]
        bottleneck = max(min(capacities), 1.0)
        return max(1.0, bandwidth / bottleneck)

    def release(self, slice_id: str) -> None:
        instance = self.slices.pop(slice_id, None)
        if not instance:
            return
        self.topology.release(instance.endpoint_id, instance.direct_pair, instance.path_links, instance.mec_id, instance.bandwidth, instance.compute)

    def expire(self, now: int) -> List[str]:
        expired = [sid for sid, inst in self.slices.items() if inst.expires_at <= now]
        for sid in expired:
            self.release(sid)
        return expired

    def migrate(self, instance: SliceInstance, now: int, reason: str, forced_routes: Optional[List[str]] = None) -> bool:
        if not self.allow_switching:
            self.last_migration_status = "disabled"
            return False
        if now < instance.cooldown_until:
            self.last_migration_status = "cooldown"
            return False
        old_mode = instance.mode
        request = instance.request
        candidate = self.best_candidate(request, exclude_slice=instance, forced_routes=forced_routes)
        if candidate is None:
            self.last_migration_status = "no_candidate"
            return False
        if (
            candidate.mode == old_mode
            and candidate.route_mode == instance.route_mode
            and candidate.endpoint.endpoint_id == instance.endpoint_id
            and candidate.mec_id == instance.mec_id
        ):
            self.last_migration_status = "same_candidate"
            return False

        self.topology.release(instance.endpoint_id, instance.direct_pair, instance.path_links, instance.mec_id, instance.bandwidth, instance.compute)
        self.topology.reserve(candidate.endpoint, candidate.path_links, candidate.mec_id, candidate.bandwidth, candidate.compute)

        instance.mode = candidate.mode
        instance.route_mode = candidate.route_mode
        instance.endpoint_id = candidate.endpoint.endpoint_id
        instance.egress_id = candidate.endpoint.egress_id
        instance.mec_id = candidate.mec_id
        instance.path_nodes = candidate.path_nodes
        instance.path_links = candidate.path_links
        instance.direct_pair = candidate.endpoint.direct_pair
        instance.bandwidth = candidate.bandwidth
        instance.compute = candidate.compute
        instance.base_latency = candidate.latency
        instance.reliability = candidate.reliability
        instance.base_vnf_units = candidate.base_vnf_units
        instance.vnf_instances = candidate.vnf_instances
        instance.reserved_vnf_instances = candidate.reserved_vnf_instances
        instance.agent_features = candidate.agent_features
        instance.agent_action_key = candidate.agent_action_key
        instance.switches += 1
        instance.cooldown_until = now + SIM_CONFIG["switch_cooldown"]

        if old_mode != candidate.mode:
            key = f"{old_mode}->{candidate.mode}"
            self.stats["switches"][key] = self.stats["switches"].get(key, 0) + 1
        self.last_migration_status = "success"
        return True

    def update_agent(self, instance: SliceInstance, reward: float) -> None:
        self.agent.update(instance.agent_features, instance.agent_action_key, reward)

    def update_agent_explicit(self, features: tuple, action_key: str, reward: float) -> None:
        """Update agent using explicitly provided features and action key.

        Used when the instance may have been migrated since the QoS measurement,
        so we attribute the reward to the action that was actually in effect.
        """
        self.agent.update(features, action_key, reward)

    def pre_scale_vnf(self, instance: SliceInstance, predicted_instances: float):
        """Elastically adjust reserved VNF capacity.

        Returns "up" on scale-out, "down" on scale-in, False when no change.
        """
        target = max(float(instance.base_vnf_units), float(predicted_instances))
        vnf_compute_per_unit, _ = self._vnf_cost(SLICE_TEMPLATES[instance.request.slice_type]["vnf_chain"])
        mec = self.topology.nodes[instance.mec_id]

        if target > instance.reserved_vnf_instances + 0.10:
            # Scale up
            extra_compute = vnf_compute_per_unit * (target - instance.reserved_vnf_instances)
            if mec.available_compute < extra_compute:
                return False
            mec.load["compute"] += extra_compute
            instance.compute += extra_compute
            instance.reserved_vnf_instances = target
            self.stats["vnf_scale_out"] += 1
            return "up"

        if target < instance.reserved_vnf_instances - 0.08:
            # Scale down — release excess compute back to MEC
            released_compute = vnf_compute_per_unit * (instance.reserved_vnf_instances - target)
            mec.load["compute"] = max(0.0, mec.load["compute"] - released_compute)
            instance.compute = max(0.0, instance.compute - released_compute)
            instance.reserved_vnf_instances = target
            self.stats["vnf_scale_in"] += 1
            return "down"

        return False

    def agent_snapshot(self) -> Dict[str, object]:
        return self.agent.snapshot()

    def active_slices(self) -> List[SliceInstance]:
        return list(self.slices.values())

    def mode_counts(self) -> Dict[str, int]:
        counts = {mode: 0 for mode in MODE_PROFILES}
        for inst in self.slices.values():
            counts[inst.mode] += 1
        return counts

    def route_counts(self) -> Dict[str, int]:
        counts = {route: 0 for route in ROUTE_PROFILES}
        for inst in self.slices.values():
            counts[inst.route_mode] += 1
        return counts
