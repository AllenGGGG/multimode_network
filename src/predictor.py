"""VNF capacity and SLA-risk predictor for multimodal low-altitude slicing.

The main predictor is a direct LSTM+GCN forecaster. Its supervised target is
the next observed VNF demand for each (slice_type, communication_mode) pair,
measured in the same unit as required_capacity().

An adaptive EWMA predictor is retained only as the cold-start/fallback baseline.
The reported MAE is always computed against the raw demand forecast, while
admission and runtime scaling use a separate reservation forecast that adds an
online residual margin.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Deque, Dict, Iterable, List, Optional, Tuple

import numpy as np

from .config import MODE_PROFILES, ROUTE_PROFILES, SLICE_TEMPLATES, VNF_CATALOG

_direct_lstm_gcn_available = False
try:
    from .direct_lstm_gcn_predictor import (
        MODE_ORDER as _DIRECT_MODE_ORDER,
        SEQ_FEATURE_DIM as _DIRECT_SEQ_FEATURE_DIM,
        TARGET_ORDER as _DIRECT_TARGET_ORDER,
        OnlineDirectLSTMGCNPredictor,
    )
    _direct_lstm_gcn_available = True
except Exception:
    _DIRECT_MODE_ORDER = tuple(MODE_PROFILES.keys())
    _DIRECT_TARGET_ORDER = tuple(
        (st, mode) for st in SLICE_TEMPLATES for mode in MODE_PROFILES
    )
    _DIRECT_SEQ_FEATURE_DIM = 31


_GRAPH_NODE_TYPES = ("gbs", "relay", "mec")
_GRAPH_NODE_TYPE_IDX = {name: i for i, name in enumerate(_GRAPH_NODE_TYPES)}


def _build_graph_features(topo) -> Tuple[np.ndarray, np.ndarray]:
    """Return node features and adjacency for the direct LSTM+GCN predictor."""
    node_ids = sorted(topo.nodes)
    idx = {node_id: i for i, node_id in enumerate(node_ids)}
    features = np.zeros((len(node_ids), 5), dtype=np.float32)
    for i, node_id in enumerate(node_ids):
        node = topo.nodes[node_id]
        type_idx = _GRAPH_NODE_TYPE_IDX.get(node.node_type)
        if type_idx is not None:
            features[i, type_idx] = 1.0
        features[i, 3] = float(node.bandwidth_utilization)
        features[i, 4] = float(node.compute_utilization)

    adj = np.zeros((len(node_ids), len(node_ids)), dtype=np.float32)
    for link in topo.links.values():
        src = idx.get(link.src)
        dst = idx.get(link.dst)
        if src is not None and dst is not None:
            adj[src, dst] = 1.0
            adj[dst, src] = 1.0
    return features, adj


def _build_direct_seq_feature(
    mode_metrics: Dict[str, Dict[str, float]],
    avg_link_util: float,
    avg_mec_util: float,
    slice_arrival_rate: float,
    total_active_vnf: float,
    target_signal: Iterable[float],
    time_index: float,
) -> np.ndarray:
    """Build the fixed-length time feature used by the direct LSTM+GCN."""
    values: List[float] = [
        float(np.clip(avg_link_util, 0.0, 1.0)),
        float(np.clip(avg_mec_util, 0.0, 1.0)),
        float(np.clip(slice_arrival_rate / 2.0, 0.0, 1.0)),
        float(np.clip(total_active_vnf / 140.0, 0.0, 1.0)),
    ]
    for mode in _DIRECT_MODE_ORDER:
        metrics = mode_metrics.get(mode, {})
        values.extend(
            [
                float(np.clip(metrics.get("latency", 0.0) / 80.0, 0.0, 1.0)),
                float(np.clip(metrics.get("violation", 0.0), 0.0, 1.0)),
                float(np.clip(metrics.get("utilization", 0.0), 0.0, 1.0)),
            ]
        )
    values.extend(float(np.clip(v, 0.0, 1.5)) for v in target_signal)
    # Periods matched to simulation duration (300 steps): short/mid/long cycles
    for period in (30.0, 42.0, 70.0):
        phase = 2.0 * np.pi * float(time_index) / period
        values.extend([float(np.sin(phase)), float(np.cos(phase))])
    arr = np.asarray(values, dtype=np.float32)
    if arr.size != _DIRECT_SEQ_FEATURE_DIM:
        raise ValueError(
            f"direct LSTM+GCN feature size mismatch: {arr.size} != {_DIRECT_SEQ_FEATURE_DIM}"
        )
    return arr


class _AdaptiveDemandState:
    """Per-(slice_type, mode) online VNF-demand state."""

    def __init__(self, alpha: float = 0.05, window: int = 30):
        self.alpha = alpha
        self.level: Optional[float] = None
        self.observations: Deque[float] = deque(maxlen=window)
        self.residuals: Deque[float] = deque(maxlen=window)

    def forecast(self, baseline: float, horizon: int = 1) -> float:
        if self.level is None:
            return baseline
        return max(baseline, self.level + self._trend() * max(horizon - 1, 0))

    def reservation(self, baseline: float, horizon: int = 1) -> float:
        demand = self.forecast(baseline, horizon=horizon)
        margin = self._residual_margin(demand, baseline, horizon)
        return max(baseline, demand + margin)

    def update(self, actual: float, forecast: float) -> None:
        self.residuals.append(float(actual - forecast))
        self.observations.append(float(actual))
        if self.level is None:
            self.level = float(actual)
            return
        self.level = self.alpha * float(actual) + (1.0 - self.alpha) * self.level

    def _trend(self) -> float:
        vals = list(self.observations)
        if len(vals) < 6:
            return 0.0
        x = np.arange(len(vals), dtype=float)
        slope = float(np.polyfit(x, np.asarray(vals, dtype=float), 1)[0])
        ref = max(float(np.mean(vals)), 1.0)
        return float(np.clip(slope, -0.015 * ref, 0.020 * ref))

    def _residual_margin(self, demand: float, baseline: float, horizon: int) -> float:
        positive = [max(0.0, r) for r in self.residuals]
        if len(positive) < 5:
            # Cold-start reserve: enough to absorb moderate traffic bursts, but
            # still much cheaper than blindly over-provisioning every slice.
            return max(0.16 * baseline, 0.10)

        q85 = float(np.quantile(positive, 0.85))
        vals = np.asarray(list(self.observations), dtype=float)
        cv = float(np.std(vals) / max(np.mean(vals), 1e-6)) if len(vals) >= 3 else 0.0
        uncertainty = 0.04 * demand + 0.06 * min(cv, 0.6) * demand
        horizon_margin = 0.012 * max(min(horizon, 8) - 1, 0) * demand
        floor = max(0.10 * baseline, 0.06)
        return max(floor, q85 + uncertainty + horizon_margin)


class _AdaptiveVNFPredictor:
    """Direct VNF-unit forecaster with residual-quantile reservation."""

    def __init__(self, alpha: float = 0.05, window: int = 30):
        self._states: Dict[Tuple[str, str], _AdaptiveDemandState] = defaultdict(
            lambda: _AdaptiveDemandState(alpha=alpha, window=window)
        )

    def forecast(self, slice_type: str, mode: str, baseline: float, horizon: int = 1) -> float:
        return self._states[(slice_type, mode)].forecast(baseline, horizon=horizon)

    def reservation(self, slice_type: str, mode: str, baseline: float, horizon: int = 1) -> float:
        return self._states[(slice_type, mode)].reservation(baseline, horizon=horizon)

    def update(self, slice_type: str, mode: str, actual: float, forecast: float) -> None:
        self._states[(slice_type, mode)].update(actual, forecast)


class _LightweightPressure:
    """Sliding-window pressure tracker for SLA risk and placement scoring."""

    def __init__(self, window: int = 30):
        self.mode_history: Dict[str, deque] = {
            mode: deque(maxlen=window) for mode in MODE_PROFILES
        }
        self.route_history: Dict[str, deque] = {
            route: deque(maxlen=window) for route in ROUTE_PROFILES
        }

    def update(self, mode_metrics: Dict, route_metrics: Dict) -> None:
        for mode in MODE_PROFILES:
            values = mode_metrics.get(mode, {})
            self.mode_history[mode].append(
                {
                    "latency": values.get("latency", 0.0),
                    "violation": values.get("violation", 0.0),
                    "utilization": values.get("utilization", 0.0),
                }
            )
        for route in ROUTE_PROFILES:
            values = route_metrics.get(route, {})
            self.route_history[route].append(
                {
                    "latency": values.get("latency", 0.0),
                    "violation": values.get("violation", 0.0),
                    "utilization": values.get("utilization", 0.0),
                }
            )

    def mode_pressure(self, mode: str) -> float:
        hist = list(self.mode_history.get(mode, []))
        if not hist:
            return 0.0
        weights = self._weights(len(hist))
        scores = np.array(
            [
                0.45 * h["violation"]
                + 0.35 * h["utilization"]
                + 0.20 * min(h["latency"] / 80.0, 1.0)
                for h in hist
            ],
            dtype=float,
        )
        trend = self._util_trend(hist, clip=1.0)
        return float(np.clip(float(np.dot(weights, scores)) + 0.25 * trend, 0.0, 1.0))

    def route_pressure(self, route: str) -> float:
        hist = list(self.route_history.get(route, []))
        if not hist:
            return 0.0
        weights = self._weights(len(hist))
        scores = np.array(
            [
                0.40 * h["violation"]
                + 0.35 * h["utilization"]
                + 0.25 * min(h["latency"] / 80.0, 1.0)
                for h in hist
            ],
            dtype=float,
        )
        trend = self._util_trend(hist, clip=1.0)
        return float(np.clip(float(np.dot(weights, scores)) + 0.20 * trend, 0.0, 1.0))

    @staticmethod
    def _weights(n: int) -> np.ndarray:
        weights = np.arange(1, n + 1, dtype=float)
        return weights / weights.sum()

    @staticmethod
    def _util_trend(hist: List[Dict[str, float]], clip: float) -> float:
        if len(hist) < 4:
            return 0.0
        vals = np.array([h["utilization"] for h in hist], dtype=float)
        return float(np.clip(np.polyfit(np.arange(len(vals)), vals, 1)[0], -clip, clip))


class ModeStatePredictor:
    """VNF-demand and SLA-risk predictor."""

    def __init__(
        self,
        window: int = 30,
        enabled: bool = True,
        topo=None,
        method: str = "lstm_gcn",
    ):
        self.window = window
        self.enabled = enabled
        self.method = method
        self._pressure = _LightweightPressure(window)
        self._vnf = _AdaptiveVNFPredictor(alpha=0.05, window=window)
        self._direct = None
        self._node_features: Optional[np.ndarray] = None
        self._direct_bias: Dict[Tuple[str, str], float] = defaultdict(float)
        self._direct_target_signal: Dict[Tuple[str, str], float] = defaultdict(float)
        self._pending_direct_targets: Dict[Tuple[str, str], List[float]] = defaultdict(list)
        self._direct_err_history: Dict[Tuple[str, str], deque] = defaultdict(
            lambda: deque(maxlen=window)
        )
        self._fallback_err_history: Dict[Tuple[str, str], deque] = defaultdict(
            lambda: deque(maxlen=window)
        )
        self._direct_selected: Dict[Tuple[str, str], int] = defaultdict(int)
        self._forecast_count: Dict[Tuple[str, str], int] = defaultdict(int)
        self._err_history: Dict[Tuple[str, str], deque] = defaultdict(
            lambda: deque(maxlen=window)
        )
        self.records: List[Dict] = []
        self.last_summary: Dict = self._empty_summary()
        if enabled and method == "lstm_gcn" and _direct_lstm_gcn_available and topo is not None:
            self.attach_topo(topo)

    def attach_topo(self, topo) -> None:
        if self._direct is not None or not _direct_lstm_gcn_available:
            return
        node_features, adj = _build_graph_features(topo)
        baselines = [
            self._baseline_capacity(slice_type)
            for slice_type, _mode in _DIRECT_TARGET_ORDER
        ]
        self._direct = OnlineDirectLSTMGCNPredictor(
            num_nodes=node_features.shape[0],
            baseline_by_target=baselines,
            seed=42,
        )
        self._direct.set_adj(adj)
        self._node_features = node_features

    def update(
        self,
        mode_metrics: Dict[str, Dict[str, float]],
        route_metrics: Optional[Dict[str, Dict[str, float]]] = None,
        *,
        avg_link_util: float = 0.0,
        avg_mec_util: float = 0.0,
        slice_arrival_rate: float = 0.0,
        total_active_vnf: float = 0.0,
        time_index: float = 0.0,
        topo=None,
    ) -> None:
        self._pressure.update(mode_metrics, route_metrics or {})
        if not self.enabled or self.method != "lstm_gcn":
            self._pending_direct_targets.clear()
            return
        if self._direct is None and topo is not None:
            self.attach_topo(topo)
        if self._direct is None:
            self._pending_direct_targets.clear()
            return

        if topo is not None:
            node_features, adj = _build_graph_features(topo)
            self._node_features = node_features
            # adj is static (infra links don't change); only set once
            if self._direct.adj is None:
                self._direct.set_adj(adj)

        if self._node_features is None:
            self._pending_direct_targets.clear()
            return

        target_values = {
            key: float(np.mean(values))
            for key, values in self._pending_direct_targets.items()
            if values
        }
        seq_feature = _build_direct_seq_feature(
            mode_metrics,
            avg_link_util,
            avg_mec_util,
            slice_arrival_rate,
            total_active_vnf,
            self._direct_signal_vector(target_values),
            time_index,
        )
        self._direct.observe_step(seq_feature, self._node_features, target_values)
        self._update_direct_signal(target_values)
        self._pending_direct_targets.clear()

    def record_slice(
        self,
        now: int,
        slice_type: str,
        mode: str,
        route_mode: str,
        traffic_demand: float,
        latency: float,
        reliability: float,
        violated: bool,
    ) -> Dict:
        actual = self.required_capacity(slice_type, traffic_demand)
        predicted, fallback_pred, direct_pred, used_direct = self._forecast_vnf_instances(
            slice_type, mode
        )
        reserved = self.predict_vnf_reservation(slice_type, mode)
        risk = self.predict_sla_risk(slice_type, mode, route_mode, latency, reliability)
        multi = self.predict_vnf_multi_horizon(slice_type, mode, horizons=[1, 3, 8])

        err = abs(predicted - actual)
        self._err_history[(slice_type, mode)].append(err)
        if self.enabled:
            key = (slice_type, mode)
            self._fallback_err_history[key].append(abs(fallback_pred - actual))
            if direct_pred is not None:
                self._direct_err_history[key].append(abs(direct_pred - actual))
            self._forecast_count[key] += 1
            if used_direct:
                self._direct_selected[key] += 1
            self._vnf.update(slice_type, mode, actual, predicted)
            if self.method == "lstm_gcn":
                self._pending_direct_targets[(slice_type, mode)].append(actual)
                self._update_direct_bias(slice_type, mode, actual)

        item = {
            "time": float(now),
            "slice_type": slice_type,
            "mode": mode,
            "route_mode": route_mode,
            "throughput": float(traffic_demand),
            "traffic_demand": float(traffic_demand),
            "actual_vnf_instances": float(actual),
            "predicted_vnf_instances": float(predicted),
            "fallback_vnf_instances": float(fallback_pred),
            "direct_lstm_gcn_instances": (
                float(direct_pred) if direct_pred is not None else None
            ),
            "used_direct_lstm_gcn": 1.0 if used_direct else 0.0,
            "reserved_vnf_forecast": float(reserved),
            "prediction_error": float(err),
            "sla_risk": float(risk),
            "violated": 1.0 if violated else 0.0,
            "predicted_h1": float(multi[1]),
            "predicted_h3": float(multi[3]),
            "predicted_h8": float(multi[8]),
        }
        self.records.append(item)
        return item

    def finalize_step(self, observations: Iterable[Dict]) -> None:
        obs = list(observations)
        if not obs:
            self.last_summary = self._empty_summary()
            return
        self.last_summary = {
            "actual_vnf_instances": float(
                np.sum([o["actual_vnf_instances"] for o in obs])
            ),
            "predicted_vnf_instances": float(
                np.sum([o["predicted_vnf_instances"] for o in obs])
            ),
            "reserved_vnf_forecast": float(
                np.sum([o["reserved_vnf_forecast"] for o in obs])
            ),
            "prediction_mae": float(np.mean([o["prediction_error"] for o in obs])),
            "avg_sla_risk": float(np.mean([o["sla_risk"] for o in obs])),
            "mae_h1": float(
                np.mean(
                    [
                        abs(o["predicted_h1"] - o["actual_vnf_instances"])
                        for o in obs
                    ]
                )
            ),
            "mae_h3": float(
                np.mean(
                    [
                        abs(o["predicted_h3"] - o["actual_vnf_instances"])
                        for o in obs
                    ]
                )
            ),
            "mae_h8": float(
                np.mean(
                    [
                        abs(o["predicted_h8"] - o["actual_vnf_instances"])
                        for o in obs
                    ]
                )
            ),
        }

    def predict_pressure(self, mode: str) -> float:
        if not self.enabled:
            return 0.0
        return self._pressure.mode_pressure(mode)

    def predict_vnf_pressure(self, slice_type: str, mode: str) -> float:
        if not self.enabled:
            return 0.0
        hist = list(self._err_history.get((slice_type, mode), []))
        if not hist:
            return 0.0
        weights = np.arange(1, len(hist) + 1, dtype=float)
        weights /= weights.sum()
        return float(np.clip(np.dot(weights, [min(e / 2.0, 1.0) for e in hist]), 0.0, 1.0))

    def predict_vnf_instances(self, slice_type: str, mode: str) -> float:
        predicted, _fallback, _direct, _used_direct = self._forecast_vnf_instances(
            slice_type, mode
        )
        return predicted

    def predict_vnf_reservation(
        self, slice_type: str, mode: str, horizon: int = 1
    ) -> float:
        baseline = self._baseline_capacity(slice_type)
        if not self.enabled:
            return baseline
        fallback_forecast = self._vnf.forecast(slice_type, mode, baseline, horizon=horizon)
        fallback_reserve = self._vnf.reservation(slice_type, mode, baseline, horizon=horizon)
        predicted, _fallback, direct, used_direct = self._forecast_vnf_instances(
            slice_type, mode
        )
        if direct is None or horizon != 1 or not used_direct:
            return fallback_reserve
        residual_margin = max(0.0, fallback_reserve - fallback_forecast)
        lstm_reserve = predicted + residual_margin
        max_extra = max(0.05 * fallback_reserve, 0.04)
        return max(fallback_reserve, min(lstm_reserve, fallback_reserve + max_extra))

    def predict_vnf_multi_horizon(
        self,
        slice_type: str,
        mode: str,
        horizons: Optional[List[int]] = None,
    ) -> Dict[int, float]:
        horizons = horizons or [1, 3, 8]
        baseline = self._baseline_capacity(slice_type)
        if not self.enabled:
            return {h: baseline for h in horizons}
        values = {
            h: self._vnf.forecast(slice_type, mode, baseline, horizon=h)
            for h in horizons
        }
        predicted, _fallback, direct, used_direct = self._forecast_vnf_instances(
            slice_type, mode
        )
        if direct is not None and used_direct and 1 in values:
            values[1] = max(baseline, predicted)
        return values

    def predict_sla_risk(
        self,
        slice_type: str,
        mode: str,
        route_mode: str,
        latency: float,
        reliability: float,
    ) -> float:
        if not self.enabled:
            return 0.0
        template = SLICE_TEMPLATES[slice_type]
        mode_pressure = self.predict_pressure(mode)
        route_pressure = self._pressure.route_pressure(route_mode)
        latency_ratio = latency / max(template["max_latency"], 1.0)
        rel_gap = max(0.0, template["min_reliability"] - reliability) * 50.0
        return float(
            np.clip(
                0.36 * mode_pressure
                + 0.20 * route_pressure
                + 0.34 * latency_ratio
                + 0.10 * rel_gap,
                0.0,
                1.0,
            )
        )

    def required_instances(self, slice_type: str, throughput: float) -> int:
        return int(np.ceil(self.required_capacity(slice_type, throughput)))

    def required_capacity(self, slice_type: str, throughput: float) -> float:
        chain = SLICE_TEMPLATES[slice_type]["vnf_chain"]
        capacities = [
            VNF_CATALOG[vnf].get("throughput_capacity", throughput)
            for vnf in chain
        ]
        bottleneck = max(min(capacities), 1.0)
        return max(1.0, max(throughput, 0.0) / bottleneck)

    def all_pressures(self) -> Dict[str, float]:
        return {mode: self.predict_pressure(mode) for mode in MODE_PROFILES}

    def prediction_records(self) -> List[Dict]:
        return list(self.records)

    def predictor_status(self) -> Dict[str, object]:
        status = {
            "method": self.method,
            "direct_lstm_gcn_available": _direct_lstm_gcn_available,
            "direct_lstm_gcn_active": self._direct is not None,
        }
        if self._direct is not None:
            total_forecasts = sum(self._forecast_count.values())
            selected = sum(self._direct_selected.values())
            status.update(
                {
                    "direct_lstm_gcn_ready": self._direct.ready(),
                    "direct_lstm_gcn_updates": self._direct.train_updates,
                    "direct_lstm_gcn_last_loss": self._direct.last_train_loss,
                    "direct_lstm_gcn_selected_ratio": (
                        selected / total_forecasts if total_forecasts else 0.0
                    ),
                }
            )
        return status

    def _baseline_capacity(self, slice_type: str) -> float:
        template = SLICE_TEMPLATES[slice_type]
        return self.required_capacity(slice_type, template["min_bandwidth"])

    def _direct_signal_vector(
        self, target_values: Dict[Tuple[str, str], float]
    ) -> List[float]:
        values: List[float] = []
        for key in _DIRECT_TARGET_ORDER:
            slice_type, _mode = key
            baseline = max(self._baseline_capacity(slice_type), 1e-6)
            if key in target_values:
                signal = max(0.0, target_values[key] / baseline - 1.0)
            else:
                signal = 0.97 * self._direct_target_signal[key]
            values.append(float(signal))
        return values

    def _update_direct_signal(self, target_values: Dict[Tuple[str, str], float]) -> None:
        for key in _DIRECT_TARGET_ORDER:
            self._direct_target_signal[key] *= 0.97
        for key, value in target_values.items():
            slice_type, _mode = key
            baseline = max(self._baseline_capacity(slice_type), 1e-6)
            signal = max(0.0, value / baseline - 1.0)
            self._direct_target_signal[key] = (
                0.65 * self._direct_target_signal[key] + 0.35 * signal
            )

    def _direct_forecast(self, slice_type: str, mode: str) -> Optional[float]:
        if (
            self.method != "lstm_gcn"
            or self._direct is None
            or self._node_features is None
            or not self._direct.ready()
        ):
            return None
        raw = self._direct.predict(slice_type, mode, self._node_features)
        if raw is None:
            return None
        baseline = self._baseline_capacity(slice_type)
        return max(baseline, raw + self._direct_bias[(slice_type, mode)])

    def _forecast_vnf_instances(
        self, slice_type: str, mode: str
    ) -> Tuple[float, float, Optional[float], bool]:
        baseline = self._baseline_capacity(slice_type)
        if not self.enabled:
            return baseline, baseline, None, False
        fallback = self._vnf.forecast(slice_type, mode, baseline, horizon=1)
        direct = self._direct_forecast(slice_type, mode)
        used_direct = direct is not None and self._use_direct_forecast(slice_type, mode)
        if used_direct and direct is not None:
            correction = direct - fallback
            if correction >= 0.0:
                predicted = min(fallback * 1.05, fallback + 0.40 * correction)
            else:
                predicted = max(baseline, fallback + 0.20 * correction)
        else:
            predicted = fallback
        return max(baseline, predicted), max(baseline, fallback), direct, used_direct

    def _use_direct_forecast(self, slice_type: str, mode: str) -> bool:
        key = (slice_type, mode)
        direct_hist = list(self._direct_err_history.get(key, []))
        fallback_hist = list(self._fallback_err_history.get(key, []))
        if len(direct_hist) < 10 or len(fallback_hist) < 10:
            return False
        direct_mae = float(np.mean(direct_hist[-12:]))
        fallback_mae = float(np.mean(fallback_hist[-12:]))
        return direct_mae <= fallback_mae * 0.98 + 1e-6

    def _update_direct_bias(self, slice_type: str, mode: str, actual: float) -> None:
        if (
            self._direct is None
            or self._node_features is None
            or not self._direct.ready()
        ):
            return
        raw = self._direct.predict(slice_type, mode, self._node_features)
        if raw is None:
            return
        key = (slice_type, mode)
        residual = float(actual - raw)
        self._direct_bias[key] = 0.85 * self._direct_bias[key] + 0.15 * residual

    @staticmethod
    def _empty_summary() -> Dict[str, float]:
        return {
            "actual_vnf_instances": 0.0,
            "predicted_vnf_instances": 0.0,
            "reserved_vnf_forecast": 0.0,
            "prediction_mae": 0.0,
            "avg_sla_risk": 0.0,
            "mae_h1": 0.0,
            "mae_h3": 0.0,
            "mae_h8": 0.0,
        }
