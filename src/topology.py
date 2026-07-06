"""Topology and modal-link model for low-altitude networks.

This module builds an abstract low-altitude network for repeatable experiments.
It is not a packet-level wireless simulator and does not install real SDN flow
rules.  Nodes, links, bandwidth, latency, reliability, and compute capacity are
Python objects that represent the resource state seen by the slice allocator.

Wireless/access behavior is approximated by distance-aware access endpoints:
source-to-GBS, source-to-relay, or UAV-to-UAV direct candidates are filtered by
coverage range, then assigned access latency and reliability from the configured
mode profile.  Core/backhaul links are graph edges with fixed capacity and base
latency.  This level of modeling is enough to compare allocation, prediction,
and QoS-control policies under the same simulated conditions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import math
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from .config import MODE_PROFILES, RESOURCE_CONFIG, ROUTE_PROFILES, TOPO_CONFIG


@dataclass
class Node:
    """Abstract network node with allocatable bandwidth/compute resources."""
    node_id: str
    node_type: str
    position: np.ndarray
    capacity: Dict[str, float]
    load: Dict[str, float] = field(default_factory=lambda: {"bandwidth": 0.0, "compute": 0.0})
    metadata: Dict[str, float] = field(default_factory=dict)

    @property
    def available_bandwidth(self) -> float:
        return max(self.capacity.get("bandwidth", 0.0) - self.load.get("bandwidth", 0.0), 0.0)

    @property
    def available_compute(self) -> float:
        return max(self.capacity.get("compute", 0.0) - self.load.get("compute", 0.0), 0.0)

    @property
    def bandwidth_utilization(self) -> float:
        cap = max(self.capacity.get("bandwidth", 0.0), 1.0)
        return min(self.load.get("bandwidth", 0.0) / cap, 1.0)

    @property
    def compute_utilization(self) -> float:
        cap = max(self.capacity.get("compute", 0.0), 1.0)
        return min(self.load.get("compute", 0.0) / cap, 1.0)


@dataclass
class Link:
    """Abstract bidirectional graph edge used for route search and bandwidth use."""
    link_id: str
    src: str
    dst: str
    bandwidth: float
    latency: float
    loss_rate: float = 0.002
    used_bandwidth: float = 0.0

    @property
    def available_bandwidth(self) -> float:
        return max(self.bandwidth - self.used_bandwidth, 0.0)

    @property
    def utilization(self) -> float:
        return self.used_bandwidth / max(self.bandwidth, 1.0)


@dataclass
class ModalEndpoint:
    """Candidate access endpoint produced by one communication mode.

    endpoint_id is the access node that consumes access bandwidth.  egress_id is
    the node from which core routing to MEC starts.  For UAV direct mode, traffic
    first reaches a neighbor UAV and then leaves through that neighbor's nearest
    infrastructure node.
    """
    mode: str
    endpoint_id: str
    egress_id: str
    access_latency: float
    access_bandwidth: float
    reliability: float
    distance: float
    direct_pair: Optional[Tuple[str, str]] = None


class LowAltitudeTopology:
    """Static infrastructure plus dynamic UAV and direct-link candidates."""

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.nodes: Dict[str, Node] = {}
        self.links: Dict[str, Link] = {}
        self.adjacency: Dict[str, List[Tuple[str, str]]] = {}
        self.direct_usage: Dict[Tuple[str, str], float] = {}
        self._link_counter = 0
        self._build()

    def _build(self) -> None:
        cfg = TOPO_CONFIG
        area_x, area_y, area_z = cfg["area_size"]

        for i, pos in enumerate(self._grid_positions(cfg["num_gbs"], area_x, area_y, 0.0)):
            self._add_node(f"gbs_{i}", "gbs", pos, {"bandwidth": RESOURCE_CONFIG["gbs_node_bw"], "compute": 0.0})

        for i in range(cfg["num_relays"]):
            pos = np.array([
                self.rng.uniform(250.0, area_x - 250.0),
                self.rng.uniform(250.0, area_y - 250.0),
                self.rng.uniform(120.0, area_z),
            ])
            self._add_node(f"relay_{i}", "relay", pos, {"bandwidth": RESOURCE_CONFIG["relay_node_bw"], "compute": 0.0})

        for i in range(cfg["num_mec"]):
            gbs = self.nodes[f"gbs_{i % cfg['num_gbs']}"]
            pos = gbs.position + np.array([20.0, 20.0, 0.0])
            self._add_node(
                f"mec_{i}",
                "mec",
                pos,
                {
                    "bandwidth": RESOURCE_CONFIG["core_link_bw"],
                    "compute": RESOURCE_CONFIG["mec_compute"],
                    "storage": 80.0,
                },
            )

        for i, pos in enumerate(self._grid_positions(cfg["num_switches"], area_x, area_y, 0.0)):
            self._add_node(f"sw_{i}", "switch", pos, {"bandwidth": RESOURCE_CONFIG["core_link_bw"], "compute": 0.0})

        for i in range(cfg["num_uavs"]):
            pos = np.array([
                self.rng.uniform(80.0, area_x - 80.0),
                self.rng.uniform(80.0, area_y - 80.0),
                self.rng.uniform(70.0, 220.0),
            ])
            velocity = np.array([
                self.rng.uniform(-12.0, 12.0),
                self.rng.uniform(-12.0, 12.0),
                self.rng.uniform(-1.5, 1.5),
            ])
            node = self._add_node(f"uav_{i}", "uav", pos, {"bandwidth": 150.0, "compute": 8.0})
            node.metadata["vx"] = float(velocity[0])
            node.metadata["vy"] = float(velocity[1])
            node.metadata["vz"] = float(velocity[2])

        for i in range(cfg["num_ground_users"]):
            pos = np.array([self.rng.uniform(0.0, area_x), self.rng.uniform(0.0, area_y), 0.0])
            self._add_node(f"gu_{i}", "ground_user", pos, {"bandwidth": 20.0, "compute": 0.0})

        self._connect_infrastructure()

    def _add_node(self, node_id: str, node_type: str, position: Iterable[float], capacity: Dict[str, float]) -> Node:
        node = Node(node_id, node_type, np.asarray(position, dtype=float), dict(capacity))
        self.nodes[node_id] = node
        self.adjacency.setdefault(node_id, [])
        return node

    def _add_link(self, src: str, dst: str, bandwidth: float, latency: float, loss_rate: float = 0.002) -> None:
        link_id = f"link_{self._link_counter}"
        self._link_counter += 1
        self.links[link_id] = Link(link_id, src, dst, bandwidth, latency, loss_rate)
        self.adjacency.setdefault(src, []).append((dst, link_id))
        self.adjacency.setdefault(dst, []).append((src, link_id))

    def _connect_infrastructure(self) -> None:
        switches = [nid for nid, n in self.nodes.items() if n.node_type == "switch"]
        for i, src in enumerate(switches):
            for dst in switches[i + 1 :]:
                d = self.distance(src, dst)
                self._add_link(src, dst, RESOURCE_CONFIG["core_link_bw"], 0.4 + d / 280000.0, 0.001)

        for node_id, node in list(self.nodes.items()):
            if node.node_type == "gbs":
                sw = self.nearest_node(node_id, "switch")
                self._add_link(node_id, sw, RESOURCE_CONFIG["gbs_link_bw"], 0.7 + self.distance(node_id, sw) / 250000.0, 0.002)

        for node_id, node in list(self.nodes.items()):
            if node.node_type == "relay":
                for gbs in self.nearest_nodes(node_id, "gbs", 2):
                    self._add_link(node_id, gbs, RESOURCE_CONFIG["relay_backhaul_bw"], 1.2 + self.distance(node_id, gbs) / 190000.0, 0.008)

        for node_id, node in list(self.nodes.items()):
            if node.node_type == "mec":
                gbs = self.nearest_node(node_id, "gbs")
                sw = self.nearest_node(node_id, "switch")
                self._add_link(node_id, gbs, RESOURCE_CONFIG["core_link_bw"], 0.2, 0.001)
                self._add_link(node_id, sw, RESOURCE_CONFIG["core_link_bw"], 0.4 + self.distance(node_id, sw) / 250000.0, 0.001)

    def _grid_positions(self, count: int, area_x: float, area_y: float, z: float) -> List[np.ndarray]:
        cols = int(math.ceil(math.sqrt(count)))
        rows = int(math.ceil(count / cols))
        positions = []
        for i in range(count):
            r, c = divmod(i, cols)
            positions.append(np.array([(c + 1) * area_x / (cols + 1), (r + 1) * area_y / (rows + 1), z]))
        return positions

    def distance(self, src: str, dst: str) -> float:
        return float(np.linalg.norm(self.nodes[src].position - self.nodes[dst].position))

    def nearest_node(self, node_id: str, node_type: str) -> str:
        return self.nearest_nodes(node_id, node_type, 1)[0]

    def nearest_nodes(self, node_id: str, node_type: str, k: int) -> List[str]:
        candidates = [nid for nid, n in self.nodes.items() if n.node_type == node_type and nid != node_id]
        candidates.sort(key=lambda nid: self.distance(node_id, nid))
        return candidates[:k]

    def update_uavs(self, dt: float = 1.0) -> None:
        """Update UAV positions using a bounded random-walk mobility model.

        The motion model is deliberately lightweight: it creates changing
        distances and therefore changing access quality, without claiming to be
        a full flight-dynamics model.
        """
        area_x, area_y, _ = TOPO_CONFIG["area_size"]
        for node in self.nodes.values():
            if node.node_type != "uav":
                continue
            velocity = np.array([node.metadata.get("vx", 0.0), node.metadata.get("vy", 0.0), node.metadata.get("vz", 0.0)])
            velocity += self.rng.normal(0.0, [1.3, 1.3, 0.25])
            speed = float(np.linalg.norm(velocity[:2]))
            if speed > 24.0:
                velocity[:2] *= 24.0 / speed
            node.position += velocity * dt
            if node.position[0] < 50 or node.position[0] > area_x - 50:
                velocity[0] *= -1
            if node.position[1] < 50 or node.position[1] > area_y - 50:
                velocity[1] *= -1
            node.position[0] = np.clip(node.position[0], 50.0, area_x - 50.0)
            node.position[1] = np.clip(node.position[1], 50.0, area_y - 50.0)
            node.position[2] = np.clip(node.position[2], 60.0, 230.0)
            node.metadata["vx"], node.metadata["vy"], node.metadata["vz"] = map(float, velocity)

    def candidate_endpoints(self, source_id: str, mode: str, top_k: int = 4) -> List[ModalEndpoint]:
        """Return feasible access candidates for a communication mode.

        This is where communication-mode quality is modeled.  Candidates outside
        coverage range are discarded.  For remaining candidates, access latency
        grows linearly with distance and reliability decreases with normalized
        distance.  Available bandwidth is capped by both the mode profile and
        the endpoint's current remaining capacity.
        """
        profile = MODE_PROFILES[mode]
        source = self.nodes[source_id]
        endpoints: List[ModalEndpoint] = []

        if mode in ("ground", "aerial_relay"):
            for node_id, node in self.nodes.items():
                if node.node_type != profile["node_type"]:
                    continue
                dist = float(np.linalg.norm(source.position - node.position))
                if dist > profile["range"]:
                    continue
                access_bw = min(profile["access_bw"], node.available_bandwidth)
                if access_bw <= 0:
                    continue
                latency = profile["base_latency"] + profile["distance_latency"] * dist
                reliability = max(0.0, profile["reliability"] - profile["loss_rate"] * dist / profile["range"])
                endpoints.append(ModalEndpoint(mode, node_id, node_id, latency, access_bw, reliability, dist))

        elif mode == "uav_direct":
            if source.node_type != "uav":
                return []
            for node_id, node in self.nodes.items():
                if node.node_type != "uav" or node_id == source_id:
                    continue
                pair = tuple(sorted((source_id, node_id)))
                dist = float(np.linalg.norm(source.position - node.position))
                if dist > profile["range"]:
                    continue
                used = self.direct_usage.get(pair, 0.0)
                access_bw = min(profile["access_bw"], RESOURCE_CONFIG["direct_link_bw"] - used)
                if access_bw <= 0:
                    continue
                egress = self._nearest_infra_for_uav(node_id)
                latency = profile["base_latency"] + profile["distance_latency"] * dist
                reliability = max(0.0, profile["reliability"] - profile["loss_rate"] * dist / profile["range"])
                endpoints.append(ModalEndpoint(mode, node_id, egress, latency, access_bw, reliability, dist, pair))

        endpoints.sort(key=lambda c: (c.distance, -c.access_bandwidth))
        return endpoints[:top_k]

    def _nearest_infra_for_uav(self, uav_id: str) -> str:
        infra = [nid for nid, n in self.nodes.items() if n.node_type in ("gbs", "relay")]
        infra.sort(key=lambda nid: self.distance(uav_id, nid))
        return infra[0]

    def shortest_path(
        self,
        src: str,
        dst: str,
        bandwidth: float,
        latency_budget: float = float("inf"),
        route_mode: str = "ip",
    ) -> Optional[Tuple[List[str], List[str], float, float]]:
        dist = {src: 0.0}
        latency_dist = {src: 0.0}
        prev: Dict[str, Tuple[str, str]] = {}
        heap = [(0.0, src)]
        visited = set()
        while heap:
            cur_dist, node_id = heapq.heappop(heap)
            if node_id in visited:
                continue
            visited.add(node_id)
            if node_id == dst:
                break
            for nxt, link_id in self.adjacency.get(node_id, []):
                if nxt in visited:
                    continue
                link = self.links[link_id]
                if link.available_bandwidth < bandwidth:
                    continue
                next_latency = latency_dist[node_id] + link.latency
                if next_latency > latency_budget:
                    continue
                nd = cur_dist + self._route_edge_cost(node_id, nxt, dst, link, route_mode)
                if nd < dist.get(nxt, float("inf")):
                    dist[nxt] = nd
                    latency_dist[nxt] = next_latency
                    prev[nxt] = (node_id, link_id)
                    heapq.heappush(heap, (nd, nxt))
        if dst not in dist:
            return None
        nodes = [dst]
        links = []
        cur = dst
        while cur != src:
            parent, link_id = prev[cur]
            nodes.append(parent)
            links.append(link_id)
            cur = parent
        nodes.reverse()
        links.reverse()
        reliability = 1.0
        for link_id in links:
            reliability *= max(0.0, 1.0 - self.links[link_id].loss_rate)
        return nodes, links, latency_dist[dst], reliability

    def _route_edge_cost(self, src: str, dst: str, final_dst: str, link: Link, route_mode: str) -> float:
        profile = ROUTE_PROFILES.get(route_mode, ROUTE_PROFILES["ip"])
        cost = profile["latency_weight"] * link.latency
        cost += profile["utilization_weight"] * link.utilization
        if route_mode == "geographic":
            cur_dist = float(np.linalg.norm(self.nodes[src].position - self.nodes[final_dst].position))
            next_dist = float(np.linalg.norm(self.nodes[dst].position - self.nodes[final_dst].position))
            progress_penalty = max(0.0, next_dist - cur_dist) / 1000.0
            cost += profile["mobility_weight"] * progress_penalty
        elif route_mode == "identity":
            relay_bonus = -profile["relay_bonus"] if self.nodes[dst].node_type in ("relay", "mec") else 0.0
            cost += relay_bonus
        return max(cost, 0.0001)

    def reserve(self, endpoint: ModalEndpoint, path_links: Iterable[str], mec_id: str, bandwidth: float, compute: float) -> None:
        self.nodes[endpoint.endpoint_id].load["bandwidth"] += bandwidth
        if endpoint.direct_pair:
            self.direct_usage[endpoint.direct_pair] = self.direct_usage.get(endpoint.direct_pair, 0.0) + bandwidth
        for link_id in path_links:
            self.links[link_id].used_bandwidth += bandwidth
        self.nodes[mec_id].load["compute"] += compute

    def release(self, endpoint_id: str, direct_pair: Optional[Tuple[str, str]], path_links: Iterable[str], mec_id: str, bandwidth: float, compute: float) -> None:
        if endpoint_id in self.nodes:
            self.nodes[endpoint_id].load["bandwidth"] = max(0.0, self.nodes[endpoint_id].load["bandwidth"] - bandwidth)
        if direct_pair:
            self.direct_usage[direct_pair] = max(0.0, self.direct_usage.get(direct_pair, 0.0) - bandwidth)
        for link_id in path_links:
            self.links[link_id].used_bandwidth = max(0.0, self.links[link_id].used_bandwidth - bandwidth)
        if mec_id in self.nodes:
            self.nodes[mec_id].load["compute"] = max(0.0, self.nodes[mec_id].load["compute"] - compute)

    def utilization_summary(self) -> Dict[str, float]:
        links = list(self.links.values())
        mecs = [n for n in self.nodes.values() if n.node_type == "mec"]
        endpoints = [n for n in self.nodes.values() if n.node_type in ("gbs", "relay", "uav")]
        return {
            "avg_link_util": float(np.mean([l.utilization for l in links])) if links else 0.0,
            "avg_mec_util": float(np.mean([m.compute_utilization for m in mecs])) if mecs else 0.0,
            "avg_endpoint_util": float(np.mean([e.bandwidth_utilization for e in endpoints])) if endpoints else 0.0,
        }
