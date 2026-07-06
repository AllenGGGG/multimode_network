"""Configuration for the low-altitude multimodal slicing prototype.

The project uses a system-level Python simulation.  Values in this file are
normalized experiment parameters, not measurements from a real SDN testbed.

Communication SLA values are chosen to match the scale of 3GPP UAS/5G slicing
service classes: high-bandwidth video/inspection, low-latency C2 control,
real-time cooperation, and massive sensing.  MEC compute and VNF costs are
normalized resource units used to model relative edge-computing pressure.  They
are intentionally comparable inside this simulator, but they are not fixed
hardware specifications for a particular server or VNF product.
"""

TOPO_CONFIG = {
    "area_size": (2000.0, 2000.0, 300.0),
    "num_gbs": 6,
    "num_relays": 4,
    "num_mec": 3,
    "num_switches": 6,
    "num_uavs": 14,
    "num_ground_users": 6,
}

MODE_PROFILES = {
    # Communication-mode profiles model the access side.  The access quality is
    # computed from range, distance latency, nominal reliability, and available
    # endpoint bandwidth in topology.candidate_endpoints().
    "ground": {
        "display": "Ground Cellular",
        "node_type": "gbs",
        "range": 820.0,
        "access_bw": 180.0,
        "base_latency": 3.0,
        "distance_latency": 0.003,
        "loss_rate": 0.004,
        "reliability": 0.998,
        "handover_penalty": 0.5,
    },
    "aerial_relay": {
        "display": "Aerial Relay",
        "node_type": "relay",
        "range": 1250.0,
        "access_bw": 150.0,
        "base_latency": 4.0,
        "distance_latency": 0.0035,
        "loss_rate": 0.012,
        "reliability": 0.996,
        "handover_penalty": 0.8,
    },
    "uav_direct": {
        "display": "UAV Direct",
        "node_type": "uav",
        "range": 620.0,
        "access_bw": 65.0,
        "base_latency": 1.0,
        "distance_latency": 0.002,
        "loss_rate": 0.012,
        "reliability": 0.996,
        "handover_penalty": 0.4,
    },
}

ROUTE_PROFILES = {
    "ip": {
        "display": "IP shortest-path routing",
        "description": "Infrastructure-oriented shortest latency routing.",
        "latency_weight": 1.0,
        "utilization_weight": 0.15,
        "mobility_weight": 0.05,
    },
    "geographic": {
        "display": "Geographic-aware routing",
        "description": "Position-aware route selection for mobile low-altitude nodes.",
        "latency_weight": 0.90,
        "utilization_weight": 0.20,
        "mobility_weight": 0.30,
    },
    "identity": {
        "display": "Identity-aware UAV routing",
        "description": "UAV identity and formation aware routing for cooperative traffic.",
        "latency_weight": 0.75,
        "utilization_weight": 0.25,
        "mobility_weight": 0.20,
        "relay_bonus": 0.05,
    },
}

RESOURCE_CONFIG = {
    # Infrastructure capacities are fixed resource pools in the simulation.
    # Runtime control changes only allocations and reservations; it does not
    # create extra physical bandwidth or compute capacity.
    "core_link_bw": 800.0,
    "gbs_link_bw": 360.0,
    "gbs_node_bw": 300.0,
    "relay_backhaul_bw": 220.0,
    "relay_node_bw": 165.0,
    "mec_compute": 340.0,
    "direct_link_bw": 75.0,
}

BUSINESS_SCENARIOS = {
    "inspection": {
        "name": "Inspection video backhaul",
        "slice_type": "highbw",
        "source_pool": "uav",
        "arrival_weight": 0.20,
        "speed": (8.0, 14.0),
        "duration": (45, 150),
    },
    "delivery": {
        "name": "UAV delivery control",
        "slice_type": "lowlatency",
        "source_pool": "uav",
        "arrival_weight": 0.18,
        "speed": (12.0, 22.0),
        "duration": (35, 130),
    },
    "emergency": {
        "name": "Emergency command",
        "slice_type": "lowlatency",
        "source_pool": "uav",
        "arrival_weight": 0.15,
        "speed": (14.0, 25.0),
        "duration": (25, 100),
    },
    "monitoring": {
        "name": "Area monitoring",
        "slice_type": "highbw",
        "source_pool": "uav",
        "arrival_weight": 0.15,
        "speed": (2.0, 7.0),
        "duration": (80, 220),
    },
    "formation": {
        "name": "Formation coordination",
        "slice_type": "realtime",
        "source_pool": "uav",
        "arrival_weight": 0.17,
        "speed": (12.0, 24.0),
        "duration": (40, 160),
    },
    "sensing": {
        "name": "Massive sensing",
        "slice_type": "massive",
        "source_pool": "mixed",
        "arrival_weight": 0.15,
        "speed": (0.0, 5.0),
        "duration": (120, 300),
    },
}

SLICE_TEMPLATES = {
    # Slice templates map low-altitude services to SLA constraints and VNF
    # service chains.  Each request selects one of these templates; requests do
    # not create arbitrary new VNF chains at runtime.
    "highbw": {
        "name": "High bandwidth",
        "min_bandwidth": 55.0,
        "max_latency": 55.0,
        "min_reliability": 0.955,
        "compute": 10.0,
        "priority": 2,
        "candidate_modes": ["ground", "aerial_relay"],
        "preferred_modes": ["ground", "aerial_relay"],
        "candidate_routes": ["ip", "geographic"],
        "preferred_routes": ["ip", "geographic"],
        "vnf_chain": ["video_encoder", "analytics"],
    },
    "lowlatency": {
        "name": "Low latency reliable",
        "min_bandwidth": 12.0,
        "max_latency": 22.0,
        "min_reliability": 0.960,
        "compute": 5.0,
        "priority": 1,
        "candidate_modes": ["uav_direct", "ground", "aerial_relay"],
        "preferred_modes": ["uav_direct", "ground", "aerial_relay"],
        "candidate_routes": ["identity", "geographic", "ip"],
        "preferred_routes": ["identity", "geographic", "ip"],
        "vnf_chain": ["edge_controller"],
    },
    "massive": {
        "name": "Massive sensing",
        "min_bandwidth": 2.0,
        "max_latency": 110.0,
        "min_reliability": 0.920,
        "compute": 2.0,
        "priority": 3,
        "candidate_modes": ["ground", "aerial_relay"],
        "preferred_modes": ["aerial_relay", "ground"],
        "candidate_routes": ["geographic", "ip"],
        "preferred_routes": ["geographic", "ip"],
        "vnf_chain": ["data_aggregator"],
    },
    "realtime": {
        "name": "Real-time cooperation",
        "min_bandwidth": 18.0,
        "max_latency": 18.0,
        "min_reliability": 0.955,
        "compute": 8.0,
        "priority": 1,
        "candidate_modes": ["uav_direct", "aerial_relay", "ground"],
        "preferred_modes": ["uav_direct", "aerial_relay", "ground"],
        "candidate_routes": ["identity", "geographic", "ip"],
        "preferred_routes": ["identity", "geographic", "ip"],
        "vnf_chain": ["trajectory_sync", "collision_detect"],
    },
}

VNF_CATALOG = {
    # VNF entries describe relative compute cost, per-chain processing latency,
    # and bottleneck throughput capacity.  Runtime prediction changes how much
    # capacity is reserved, not which VNF functions belong to a slice template.
    "video_encoder": {"compute": 4.0, "latency": 2.0, "throughput_capacity": 45.0},
    "analytics": {"compute": 5.0, "latency": 3.0, "throughput_capacity": 42.0},
    "edge_controller": {"compute": 3.0, "latency": 0.5, "throughput_capacity": 28.0},
    "data_aggregator": {"compute": 1.0, "latency": 1.0, "throughput_capacity": 22.0},
    "trajectory_sync": {"compute": 3.0, "latency": 1.0, "throughput_capacity": 26.0},
    "collision_detect": {"compute": 4.0, "latency": 1.5, "throughput_capacity": 24.0},
}

SIM_CONFIG = {
    "duration": 300,
    "request_rate": 0.85,
    "seed": 42,
    "switch_cooldown": 8,
    "prediction_horizon": 8,
    "predictive_risk_threshold": 0.26,
    "predictive_violation_threshold": 2,
    "reactive_violation_threshold": 8,
    "mec_load_threshold": 0.88,
    "priority_block_min_util": 0.85,
}

AGENT_CONFIG = {
    "enabled": True,
    "learning_rate": 0.035,
    "epsilon": 0.015,
    "feature_dim": 10,
}
