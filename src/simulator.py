"""Simulation runner for multimodal low-altitude slicing."""

from __future__ import annotations

from dataclasses import asdict
import json
import os
from typing import Dict, List, Optional

import numpy as np

from .allocator import ModeAwareSliceAllocator, SliceRequest
from .config import BUSINESS_SCENARIOS, MODE_PROFILES, ROUTE_PROFILES, SIM_CONFIG, SLICE_TEMPLATES
from .predictor import ModeStatePredictor
from .qos import QoSController
from .topology import LowAltitudeTopology


class SimulationRunner:
    def __init__(self, seed: int = 42, duration: int = 300, output_dir: str = "results"):
        self.seed = seed
        self.duration = duration
        self.output_dir = output_dir
        self.rng = np.random.default_rng(seed)

    def run_all(self) -> Dict:
        os.makedirs(self.output_dir, exist_ok=True)
        main = self.run_scenario(
            "multimodal_full",
            allow_switching=True,
            forced_modes=None,
            use_prediction=True,
            use_agent=True,
            agent_kind="a2c",
            seed_offset=0,
            predictor_method="lstm_gcn",
        )
        ground = self.run_scenario("ground_only", allow_switching=False, forced_modes=["ground"], use_prediction=False, use_agent=False, agent_kind="heuristic", seed_offset=0)
        aerial_only = self.run_scenario("aerial_relay_only", allow_switching=False, forced_modes=["aerial_relay"], use_prediction=False, use_agent=False, agent_kind="heuristic", seed_offset=0)
        direct_only = self.run_scenario("uav_direct_only", allow_switching=False, forced_modes=["uav_direct"], use_prediction=False, use_agent=False, agent_kind="heuristic", seed_offset=0)
        static_heuristic = self.run_scenario(
            "static_heuristic",
            allow_switching=False,
            forced_modes=None,
            use_prediction=False,
            use_agent=False,
            agent_kind="heuristic",
            seed_offset=0,
            placement_policy="first_feasible",
        )
        reactive_heuristic = self.run_scenario(
            "reactive_heuristic",
            allow_switching=True,
            forced_modes=None,
            use_prediction=False,
            use_agent=False,
            agent_kind="heuristic",
            seed_offset=0,
            reactive_violation_threshold=12,
        )
        predictive_heuristic = self.run_scenario(
            "predictive_heuristic",
            allow_switching=True,
            forced_modes=None,
            use_prediction=True,
            use_agent=False,
            agent_kind="heuristic",
            seed_offset=0,
            placement_policy="first_feasible",
            predictor_method="lstm_gcn",
        )
        ewma_baseline = self.run_scenario(
            "multimodal_ewma",
            allow_switching=True,
            forced_modes=None,
            use_prediction=True,
            use_agent=True,
            agent_kind="a2c",
            seed_offset=0,
            predictor_method="ewma",
            predictive_switching=False,
        )
        no_prediction = self.run_scenario(
            "multimodal_no_prediction",
            allow_switching=True,
            forced_modes=None,
            use_prediction=False,
            use_agent=True,
            agent_kind="a2c",
            seed_offset=0,
            reactive_violation_threshold=20,
        )
        no_routing = self.run_scenario("no_routing_mode", allow_switching=True, forced_modes=None, use_prediction=True, use_agent=True, agent_kind="a2c", seed_offset=0, forced_routes=["ip"], predictor_method="lstm_gcn")

        # Agent baselines use the same simple EWMA predictor so the comparison
        # does not mix agent quality with LSTM+GCN risk prediction.
        random_agent = self.run_scenario("random_agent", allow_switching=True, forced_modes=None, use_prediction=True, use_agent=True, agent_kind="random", seed_offset=0, predictor_method="ewma", predictive_switching=False)
        epsilon_bandit = self.run_scenario("epsilon_bandit", allow_switching=True, forced_modes=None, use_prediction=True, use_agent=True, agent_kind="epsilon_bandit", seed_offset=0, predictor_method="ewma", predictive_switching=False)
        ucb_bandit = self.run_scenario("ucb_bandit", allow_switching=True, forced_modes=None, use_prediction=True, use_agent=True, agent_kind="ucb_bandit", seed_offset=0, predictor_method="ewma", predictive_switching=False)
        contextual_bandit = self.run_scenario("contextual_bandit", allow_switching=True, forced_modes=None, use_prediction=True, use_agent=True, agent_kind="contextual_bandit", seed_offset=0, predictor_method="ewma", predictive_switching=False)
        q_learning = self.run_scenario("q_learning", allow_switching=True, forced_modes=None, use_prediction=True, use_agent=True, agent_kind="q_learning", seed_offset=0, predictor_method="ewma", predictive_switching=False)
        dqn = self.run_scenario("dqn", allow_switching=True, forced_modes=None, use_prediction=True, use_agent=True, agent_kind="dqn", seed_offset=0, predictor_method="ewma", predictive_switching=False)
        a2c_agent_baseline = ewma_baseline
        algorithm_runs = {
            "random_agent": random_agent,
            "epsilon_bandit": epsilon_bandit,
            "ucb_bandit": ucb_bandit,
            "contextual_bandit": contextual_bandit,
            "q_learning": q_learning,
            "dqn": dqn,
            "a2c": a2c_agent_baseline,
        }
        ablation_runs = {
            "ground_only": ground,
            "aerial_relay_only": aerial_only,
            "uav_direct_only": direct_only,
            "static_heuristic": static_heuristic,
            "reactive_heuristic": reactive_heuristic,
            "predictive_heuristic": predictive_heuristic,
            "multimodal_no_prediction": no_prediction,
            "no_routing_mode": no_routing,
            "multimodal_full": main,
        }
        prediction_method_runs = {
            "lstm_gcn": main,
            "ewma": ewma_baseline,
            "no_prediction": no_prediction,
        }
        results = {
            "main": main,
            "ablations": {
                key: value["summary"] for key, value in ablation_runs.items()
            },
            "ablation_runs": ablation_runs,
            "algorithm_baselines": {
                key: value["summary"] for key, value in algorithm_runs.items()
            },
            "algorithm_agents": {
                key: value["agent"] for key, value in algorithm_runs.items()
            },
            "algorithm_runs": algorithm_runs,
            "prediction_methods": {
                key: value["summary"] for key, value in prediction_method_runs.items()
            },
            "prediction_method_runs": prediction_method_runs,
            "config": {
                "duration": self.duration,
                "modes": list(MODE_PROFILES.keys()),
                "routes": list(ROUTE_PROFILES.keys()),
                "slice_types": list(SLICE_TEMPLATES.keys()),
            },
        }
        with open(os.path.join(self.output_dir, "experiment_results.json"), "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        with open(os.path.join(self.output_dir, "method_selection_results.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    key: {
                        "summary": value["summary"],
                        "predictor_status": value.get("predictor_status", {}),
                        "vnf_scale_out": value.get("vnf_scale_out"),
                        "vnf_scale_in": value.get("vnf_scale_in"),
                        "vnf_pre_reserved": value.get("vnf_pre_reserved"),
                        "vnf_extra_reserved": value.get("vnf_extra_reserved"),
                    }
                    for key, value in prediction_method_runs.items()
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
        return results

    def run_scenario(
        self,
        name: str,
        allow_switching: bool,
        forced_modes: Optional[List[str]],
        use_prediction: bool,
        seed_offset: int,
        use_agent: bool = True,
        agent_kind: str = "q_learning",
        forced_routes: Optional[List[str]] = None,
        placement_policy: str = "agent",
        reactive_violation_threshold: Optional[int] = None,
        predictive_violation_threshold: Optional[int] = None,
        predictive_risk_threshold: Optional[float] = None,
        predictor_method: str = "lstm_gcn",
        predictive_switching: Optional[bool] = None,
    ) -> Dict:
        rng = np.random.default_rng(self.seed + seed_offset)
        qos_rng = np.random.default_rng(self.seed + 10000 + seed_offset)
        topo = LowAltitudeTopology(seed=self.seed + seed_offset)
        predictor = ModeStatePredictor(
            enabled=use_prediction,
            topo=topo,
            method=predictor_method,
        )
        allocator = ModeAwareSliceAllocator(
            topo,
            predictor=predictor,
            allow_switching=allow_switching,
            agent_enabled=use_agent,
            agent_kind=agent_kind if use_agent else "heuristic",
            agent_seed=self.seed + seed_offset,
            placement_policy=placement_policy,
        )
        qos = QoSController(
            allocator,
            qos_rng,
            use_prediction=use_prediction,
            predictive_switching=(
                predictive_switching
                if predictive_switching is not None
                else use_prediction
            ),
            forced_routes=forced_routes,
            reactive_violation_threshold=reactive_violation_threshold,
            predictive_violation_threshold=predictive_violation_threshold,
            predictive_risk_threshold=predictive_risk_threshold,
        )

        request_id = 0
        total_requests = 0
        accepted_total = 0
        series = {
            "time": [],
            "active_slices": [],
            "acceptance_rate": [],
            "sla_satisfaction": [],
            "avg_link_util": [],
            "avg_mec_util": [],
            "mode_counts": {mode: [] for mode in MODE_PROFILES},
            "route_counts": {route: [] for route in ROUTE_PROFILES},
            "actual_vnf_instances": [],
            "predicted_vnf_instances": [],
            "prediction_mae": [],
            "prediction_mae_h1": [],
            "prediction_mae_h3": [],
            "prediction_mae_h8": [],
            "avg_sla_risk": [],
            "agent_avg_reward": [],
            "agent_last_reward": [],
            "agent_avg_loss": [],
            "agent_last_loss": [],
            "agent_updates": [],
            "switch_success_cumulative": [],
            "switch_qos_violation_step": [],
            "switch_predicted_risk_step": [],
            "switch_qos_violation_cumulative": [],
            "switch_predicted_risk_cumulative": [],
            "vnf_scale_out_step": [],
            "vnf_scale_in_step": [],
            "vnf_scale_out_cumulative": [],
            "vnf_scale_in_cumulative": [],
            "reserved_vnf_instances": [],
            "base_vnf_instances": [],
        }
        cumulative_qos_switches = 0
        cumulative_predicted_switches = 0

        scenarios = list(BUSINESS_SCENARIOS.keys())
        weights = np.array([BUSINESS_SCENARIOS[s]["arrival_weight"] for s in scenarios], dtype=float)
        weights = weights / weights.sum()

        for now in range(self.duration):
            allocator.expire(now)

            arrivals = rng.poisson(SIM_CONFIG["request_rate"])
            for _ in range(arrivals):
                scenario = str(rng.choice(scenarios, p=weights))
                req = self._make_request(request_id, scenario, now, topo, rng)
                request_id += 1
                total_requests += 1
                inst = allocator.admit(req, now, forced_modes=forced_modes, forced_routes=forced_routes)
                if inst:
                    accepted_total += 1
            topo.update_uavs(dt=1.0)
            qos_metrics = qos.step(now)
            util = topo.utilization_summary()
            mode_counts = allocator.mode_counts()
            route_counts = allocator.route_counts()
            prediction_summary = predictor.last_summary
            agent_summary = allocator.agent_snapshot()
            active_after_qos = allocator.active_slices()
            reserved_vnf = float(sum(inst.reserved_vnf_instances for inst in active_after_qos))
            base_vnf = float(sum(inst.base_vnf_units for inst in active_after_qos))
            cumulative_qos_switches += int(qos_metrics.get("switch_qos_violation", 0))
            cumulative_predicted_switches += int(qos_metrics.get("switch_predicted_risk", 0))

            series["time"].append(now)
            series["active_slices"].append(qos_metrics["active_slices"])
            series["acceptance_rate"].append(accepted_total / max(total_requests, 1))
            series["sla_satisfaction"].append(qos_metrics["sla_satisfaction"])
            series["avg_link_util"].append(util["avg_link_util"])
            series["avg_mec_util"].append(util["avg_mec_util"])
            for mode in MODE_PROFILES:
                series["mode_counts"][mode].append(mode_counts[mode])
            for route in ROUTE_PROFILES:
                series["route_counts"][route].append(route_counts[route])
            series["actual_vnf_instances"].append(prediction_summary["actual_vnf_instances"])
            series["predicted_vnf_instances"].append(prediction_summary["predicted_vnf_instances"])
            series["prediction_mae"].append(prediction_summary["prediction_mae"])
            series["prediction_mae_h1"].append(prediction_summary.get("mae_h1", 0.0))
            series["prediction_mae_h3"].append(prediction_summary.get("mae_h3", 0.0))
            series["prediction_mae_h8"].append(prediction_summary.get("mae_h8", 0.0))
            series["avg_sla_risk"].append(prediction_summary["avg_sla_risk"])
            series["agent_avg_reward"].append(agent_summary.get("avg_reward", 0.0))
            series["agent_last_reward"].append(agent_summary.get("last_reward", 0.0))
            series["agent_avg_loss"].append(agent_summary.get("avg_loss", 0.0))
            series["agent_last_loss"].append(agent_summary.get("last_loss", 0.0))
            series["agent_updates"].append(agent_summary.get("updates", 0))
            series["switch_success_cumulative"].append(qos_metrics["switch_success"])
            series["switch_qos_violation_step"].append(qos_metrics.get("switch_qos_violation", 0))
            series["switch_predicted_risk_step"].append(qos_metrics.get("switch_predicted_risk", 0))
            series["switch_qos_violation_cumulative"].append(cumulative_qos_switches)
            series["switch_predicted_risk_cumulative"].append(cumulative_predicted_switches)
            series["vnf_scale_out_step"].append(qos_metrics.get("vnf_scale_out", 0))
            series["vnf_scale_in_step"].append(qos_metrics.get("vnf_scale_in", 0))
            series["vnf_scale_out_cumulative"].append(allocator.stats["vnf_scale_out"])
            series["vnf_scale_in_cumulative"].append(allocator.stats["vnf_scale_in"])
            series["reserved_vnf_instances"].append(reserved_vnf)
            series["base_vnf_instances"].append(base_vnf)

        summary = self._summary(name, allocator, qos, total_requests, accepted_total, series)
        return {
            "summary": summary,
            "series": series,
            "mode_selection": allocator.stats["mode_selection"],
            "route_selection": allocator.stats["route_selection"],
            "slice_type_mode": allocator.stats["slice_type_mode"],
            "slice_type_route": allocator.stats["slice_type_route"],
            "switches": allocator.stats["switches"],
            "mode_qos": qos.qos_summary_by_mode(),
            "route_qos": qos.qos_summary_by_route(),
            "slice_type_qos": qos.qos_summary_by_slice_type(),
            "switch_diagnostics": qos.switching_diagnostics(),
            "agent": allocator.agent_snapshot(),
            "admission_stats": {
                "accepted": allocator.stats.get("accepted", 0),
                "blocked": allocator.stats.get("blocked", 0),
                "priority_blocked": allocator.stats.get("priority_blocked", 0),
                "predictive_relaxed": allocator.stats.get("predictive_relaxed", 0),
                "rejected": allocator.stats.get("rejected", 0),
            },
            "vnf_scale_out": allocator.stats["vnf_scale_out"],
            "vnf_scale_in": allocator.stats["vnf_scale_in"],
            "vnf_pre_reserved": allocator.stats["vnf_pre_reserved"],
            "vnf_extra_reserved": allocator.stats["vnf_extra_reserved"],
            "prediction_records": predictor.prediction_records(),
            "predictor_status": predictor.predictor_status(),
            "topology": self._topology_snapshot(topo),
            "scenario_config": {
                "prediction_enabled": use_prediction,
                "agent_enabled": use_agent,
                "agent_kind": allocator.agent_snapshot().get("algorithm", agent_kind),
                "switching_enabled": allow_switching,
                "forced_modes": forced_modes,
                "forced_routes": forced_routes,
                "placement_policy": placement_policy,
                "reactive_violation_threshold": qos.reactive_violation_threshold,
                "predictive_violation_threshold": qos.predictive_violation_threshold,
                "predictive_risk_threshold": qos.predictive_risk_threshold,
                "predictive_switching": qos.predictive_switching,
                "predictor_method": predictor_method,
            },
        }

    def _make_request(self, request_id: int, scenario: str, now: int, topo: LowAltitudeTopology, rng: np.random.Generator) -> SliceRequest:
        spec = BUSINESS_SCENARIOS[scenario]
        slice_type = spec["slice_type"]
        source = self._choose_source_uav(scenario, topo, rng)
        duration = int(rng.integers(spec["duration"][0], spec["duration"][1] + 1))
        return SliceRequest(
            request_id=f"req_{request_id}",
            slice_type=slice_type,
            source_id=source,
            scenario=scenario,
            arrival_time=now,
            duration=duration,
        )

    def _choose_source_uav(self, scenario: str, topo: LowAltitudeTopology, rng: np.random.Generator) -> str:
        source_pool = BUSINESS_SCENARIOS[scenario].get("source_pool", "uav")
        if source_pool == "ground_user":
            ground_users = [nid for nid, node in topo.nodes.items() if node.node_type == "ground_user"]
            return str(rng.choice(ground_users))
        if source_pool == "mixed" and rng.random() < 0.35:
            ground_users = [nid for nid, node in topo.nodes.items() if node.node_type == "ground_user"]
            return str(rng.choice(ground_users))
        uavs = [nid for nid, node in topo.nodes.items() if node.node_type == "uav"]
        if scenario in ("inspection", "monitoring"):
            uavs.sort(key=lambda nid: topo.nodes[nid].position[2], reverse=True)
            return str(rng.choice(uavs[: max(3, len(uavs) // 3)]))
        if scenario in ("formation", "emergency", "delivery"):
            neighbor_score = []
            for nid in uavs:
                count = 0
                for other in uavs:
                    if nid != other and topo.distance(nid, other) <= 520.0:
                        count += 1
                neighbor_score.append((count, nid))
            neighbor_score.sort(reverse=True)
            return str(rng.choice([nid for _, nid in neighbor_score[: max(4, len(neighbor_score) // 2)]]))
        return str(rng.choice(uavs))

    def _summary(
        self,
        name: str,
        allocator: ModeAwareSliceAllocator,
        qos: QoSController,
        total_requests: int,
        accepted_total: int,
        series: Dict,
    ) -> Dict:
        final_sla = float(np.mean(series["sla_satisfaction"][-30:])) if series["sla_satisfaction"] else 1.0
        acceptance = accepted_total / max(total_requests, 1)
        switch_success_rate = qos.switch_success / max(qos.switch_attempts, 1)
        prediction_enabled = allocator.predictor.enabled
        prediction_mae = float(np.mean(series["prediction_mae"])) if prediction_enabled and series["prediction_mae"] else None
        return {
            "name": name,
            "total_requests": total_requests,
            "accepted_requests": accepted_total,
            "acceptance_rate": acceptance,
            "avg_sla_satisfaction": float(np.mean(series["sla_satisfaction"])) if series["sla_satisfaction"] else 1.0,
            "final_sla_satisfaction": final_sla,
            "avg_active_slices": float(np.mean(series["active_slices"])) if series["active_slices"] else 0.0,
            "avg_link_util": float(np.mean(series["avg_link_util"])) if series["avg_link_util"] else 0.0,
            "avg_mec_util": float(np.mean(series["avg_mec_util"])) if series["avg_mec_util"] else 0.0,
            "switch_attempts": qos.switch_attempts,
            "switch_success": qos.switch_success,
            "switch_success_rate": switch_success_rate,
            "cross_mode_switches": int(sum(allocator.stats["switches"].values())),
            "effective_acceptance": acceptance * final_sla,
            "prediction_mae": prediction_mae,
            "avg_predicted_vnf_instances": float(np.mean(series["predicted_vnf_instances"])) if prediction_enabled and series["predicted_vnf_instances"] else None,
            "avg_actual_vnf_instances": float(np.mean(series["actual_vnf_instances"])) if series["actual_vnf_instances"] else 0.0,
        }

    def _topology_snapshot(self, topo: LowAltitudeTopology) -> Dict:
        # For the topology figure, show all currently feasible short-range
        # UAV direct candidates under the configured communication range.
        uavs = [nid for nid, node in topo.nodes.items() if node.node_type == "uav"]
        direct_range = MODE_PROFILES["uav_direct"]["range"]
        direct_edges = []
        for i, src in enumerate(uavs):
            for dst in uavs[i + 1:]:
                if topo.distance(src, dst) <= direct_range:
                    direct_edges.append([src, dst])
        return {
            "nodes": {
                nid: {
                    "type": node.node_type,
                    "position": node.position.tolist(),
                }
                for nid, node in topo.nodes.items()
            },
            "links": [
                {"src": link.src, "dst": link.dst, "type": "infra"}
                for link in topo.links.values()
            ],
            "direct_edges": direct_edges,
        }
