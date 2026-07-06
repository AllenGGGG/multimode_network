"""Generate research figures for the multimodal slicing prototype."""

from __future__ import annotations

import json
import os
from typing import Dict

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-lowalt-slicing")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import MODE_PROFILES, ROUTE_PROFILES, SLICE_TEMPLATES

plt.rcParams["font.sans-serif"] = ["SimHei", "WenQuanYi Micro Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 140
plt.rcParams["savefig.dpi"] = 300


MODE_COLORS = {
    "ground": "#2ca02c",
    "aerial_relay": "#ff7f0e",
    "uav_direct": "#d62728",
}

ROUTE_COLORS = {
    "ip": "#2563eb",
    "geographic": "#16a34a",
    "identity": "#9333ea",
}


def generate_all(result_path: str, fig_dir: str) -> None:
    if os.path.basename(fig_dir) in {"figures", "all_figures"}:
        result_root = os.path.dirname(fig_dir)
    else:
        result_root = fig_dir
    final_dir = os.path.join(result_root, "all_figures")
    os.makedirs(final_dir, exist_ok=True)
    for filename in os.listdir(final_dir):
        if filename.endswith(".png"):
            os.remove(os.path.join(final_dir, filename))
    with open(result_path, encoding="utf-8") as f:
        results = json.load(f)
    plot_topology(results["main"]["topology"], final_dir)
    plot_mode_selection(results["main"], final_dir)
    plot_switching(results["main"], final_dir)
    plot_mode_qos(results["main"], final_dir)
    plot_ablation(results["ablations"], final_dir)
    plot_integrated(results["main"], final_dir)
    plot_route_selection(results["main"], final_dir)
    plot_vnf_prediction(results["main"], final_dir, results.get("prediction_methods"))
    plot_architecture(final_dir)
    plot_agent_learning(results["main"], final_dir)
    plot_multimodal_dimensions(results["main"], final_dir)
    plot_final_figures(results, final_dir)


def plot_topology(snapshot: Dict, fig_dir: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 8))
    node_style = {
        "gbs": ("^", "#2ca02c", 120, "GBS"),
        "relay": ("D", "#ff7f0e", 110, "Relay"),
        "mec": ("s", "#9467bd", 100, "MEC"),
        "switch": ("o", "#7f7f7f", 55, "Switch"),
        "uav": ("*", "#d62728", 140, "UAV"),
        "ground_user": ("x", "#1f77b4", 70, "Ground user"),
    }
    nodes = snapshot["nodes"]
    for idx, link in enumerate(snapshot["links"]):
        p1 = nodes[link["src"]]["position"]
        p2 = nodes[link["dst"]]["position"]
        label = "Infra link" if idx == 0 else None
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#cbd5e1", linewidth=0.8, label=label, zorder=1)
    for idx, (src, dst) in enumerate(snapshot["direct_edges"]):
        p1 = nodes[src]["position"]
        p2 = nodes[dst]["position"]
        label = "UAV direct candidate" if idx == 0 else None
        ax.plot(
            [p1[0], p2[0]], [p1[1], p2[1]],
            color="#d62728", linestyle="--", linewidth=1.0,
            alpha=0.55, label=label, zorder=2,
        )
    used_labels = set()
    for nid, node in nodes.items():
        marker, color, size, label = node_style[node["type"]]
        label = label if label not in used_labels else None
        if label:
            used_labels.add(label)
        pos = node["position"]
        if marker == "x":
            ax.scatter(pos[0], pos[1], marker=marker, c=color, s=size, label=label, linewidth=1.2, zorder=3)
        else:
            ax.scatter(pos[0], pos[1], marker=marker, c=color, s=size, label=label, edgecolor="white", linewidth=0.6, zorder=3)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.grid(alpha=0.25)
    ax.legend(ncol=3, loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "图01_低空多模态网络拓扑.png"))
    plt.close(fig)


def plot_mode_selection(main: Dict, fig_dir: str) -> None:
    counts = main["mode_selection"]
    modes = list(MODE_PROFILES.keys())
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    bars0 = axes[0].bar([MODE_PROFILES[m]["display"] for m in modes], [counts.get(m, 0) for m in modes], color=[MODE_COLORS[m] for m in modes])
    for bar in bars0:
        v = int(bar.get_height())
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.5, str(v), ha="center", va="bottom", fontsize=10)
    axes[0].set_title("(a) Accepted slices by communication mode")
    axes[0].set_ylabel("Accepted slices")
    axes[0].tick_params(axis="x", rotation=15)

    slice_type_mode = main["slice_type_mode"]
    slice_order = [stype for stype in ("highbw", "lowlatency", "realtime", "massive") if stype in SLICE_TEMPLATES]
    x = np.arange(len(slice_order))
    bottom = np.zeros(len(slice_order))
    for mode in modes:
        values = np.array([slice_type_mode.get(f"{stype}:{mode}", 0) for stype in slice_order])
        axes[1].bar(x, values, bottom=bottom, label=MODE_PROFILES[mode]["display"], color=MODE_COLORS[mode])
        for i, (v, b) in enumerate(zip(values, bottom)):
            if v > 0:
                axes[1].text(i, b + v / 2, str(v), ha="center", va="center", fontsize=8, color="white", fontweight="bold")
        bottom += values
    # Total on top
    for i, total in enumerate(bottom):
        axes[1].text(i, total + 0.5, str(int(total)), ha="center", va="bottom", fontsize=9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([SLICE_TEMPLATES[stype]["name"] for stype in slice_order], rotation=15, ha="right")
    axes[1].set_title("(b) Communication mode by slice type")
    axes[1].set_ylabel("Accepted slices")
    axes[1].legend(fontsize=9)
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "图04_通信模态选择工程细节图.png"))
    plt.close(fig)


def plot_switching(main: Dict, fig_dir: str) -> None:
    series = main["series"]
    t = series["time"]
    qos_cum = np.asarray(series.get("switch_qos_violation_cumulative", []), dtype=float)
    pred_cum = np.asarray(series.get("switch_predicted_risk_cumulative", []), dtype=float)
    success_cum = np.asarray(series.get("switch_success_cumulative", []), dtype=float)
    qos_step = np.asarray(series.get("switch_qos_violation_step", []), dtype=float)
    pred_step = np.asarray(series.get("switch_predicted_risk_step", []), dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    axes[0].plot(t, success_cum, color="#111827", linewidth=2.0, label="All successful reconfigurations")
    axes[0].plot(t, qos_cum, color="#dc2626", linewidth=1.8, label="Violation-triggered")
    if pred_cum.size and float(np.max(pred_cum)) > 0.0:
        axes[0].plot(t, pred_cum, color="#16a34a", linewidth=1.8, label="Prediction-triggered")
    else:
        axes[0].text(
            0.03,
            0.08,
            "No risk-triggered migration under the selected threshold;\nprediction is reflected by VNF reservation/scaling.",
            transform=axes[0].transAxes,
            fontsize=8,
            color="#334155",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8fafc", edgecolor="#cbd5e1"),
        )
    axes[0].set_title("(a) Cumulative QoS reconfiguration")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Count")
    axes[0].legend(fontsize=8)

    axes[1].bar(t, qos_step, color="#dc2626", alpha=0.70, width=1.0, label="Violation-triggered")
    if pred_step.size and float(np.max(pred_step)) > 0.0:
        axes[1].bar(t, pred_step, bottom=qos_step, color="#16a34a", alpha=0.70, width=1.0, label="Prediction-triggered")
    axes[1].set_title("(b) Per-step reconfiguration events")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Events")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "图10_QoS重配置时间序列.png"))
    plt.close(fig)


def plot_mode_qos(main: Dict, fig_dir: str) -> None:
    qos = main["mode_qos"]
    modes = [m for m in MODE_PROFILES if m in qos]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    labels = [MODE_PROFILES[m]["display"] for m in modes]
    colors = [MODE_COLORS[m] for m in modes]

    lat_vals = [qos[m]["latency"] for m in modes]
    bars0 = axes[0].bar(labels, lat_vals, yerr=[qos[m].get("latency_std", 0.0) for m in modes], color=colors, capsize=4)
    for bar, v in zip(bars0, lat_vals):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.3, f"{v:.1f} ms", ha="center", va="bottom", fontsize=9)
    axes[0].set_title("(a) Avg Latency")
    axes[0].set_ylabel("ms")

    thr_vals = [qos[m]["throughput"] for m in modes]
    bars1 = axes[1].bar(labels, thr_vals, yerr=[qos[m].get("throughput_std", 0.0) for m in modes], color=colors, capsize=4)
    for bar, v in zip(bars1, thr_vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.3, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    axes[1].set_title("(b) Avg Throughput")
    axes[1].set_ylabel("Mbps")

    vio_vals = [qos[m]["violation_rate"] * 100 for m in modes]
    bars2 = axes[2].bar(labels, vio_vals, yerr=[qos[m].get("violation_std", 0.0) * 100 for m in modes], color=colors, capsize=4)
    for bar, v in zip(bars2, vio_vals):
        axes[2].text(bar.get_x() + bar.get_width() / 2, v + 0.05, f"{v:.2f}%", ha="center", va="bottom", fontsize=9)
    axes[2].set_title("(c) SLA Violation Rate")
    axes[2].set_ylabel("%")

    for ax in axes:
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "图20_三种通信模态QoS对比.png"))
    plt.close(fig)


def plot_ablation(ablations: Dict, fig_dir: str) -> None:
    order = [
        "ground_only",
        "static_heuristic",
        "reactive_heuristic",
        "predictive_heuristic",
        "multimodal_no_prediction",
        "multimodal_full",
    ]
    order = [name for name in order if name in ablations]
    labels = [_label(name).replace("\n", " ") for name in order]
    effective = np.asarray([_pct(ablations[name]["effective_acceptance"]) for name in order], dtype=float)
    full_value = _pct(ablations["multimodal_full"]["effective_acceptance"])
    gains = [full_value - _pct(ablations[name]["effective_acceptance"]) for name in order[:-1]]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.3, 1.0]})
    x = np.arange(len(order))
    colors = ["#94a3b8", "#cbd5e1", "#93c5fd", "#86efac", "#fbbf24", "#22c55e"]
    axes[0].plot(x, effective, color="#111827", linewidth=2.2, marker="o")
    axes[0].bar(x, effective, color=colors[: len(order)], alpha=0.45, width=0.58)
    for idx, value in enumerate(effective):
        axes[0].text(idx, value + 0.35, f"{value:.2f}%", ha="center", va="bottom", fontsize=8)
        if idx > 0:
            delta = value - effective[idx - 1]
            sign = "+" if delta >= 0 else ""
            axes[0].annotate(
                f"{sign}{delta:.2f} pp",
                xy=(idx - 0.5, (value + effective[idx - 1]) / 2),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color="#334155",
            )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=12, ha="right")
    axes[0].set_ylabel("Effective acceptance (%)")
    axes[0].set_ylim(max(0, min(effective) - 5), min(100, max(effective) + 4))
    axes[0].set_title("(a) Core ablation progression")
    axes[0].grid(axis="y", alpha=0.25)

    gain_labels = [labels[i] for i in range(len(order) - 1)]
    axes[1].bar(np.arange(len(gains)), gains, color=["#64748b", "#2563eb", "#0ea5e9", "#16a34a", "#f97316"], width=0.58)
    for idx, value in enumerate(gains):
        axes[1].text(idx, value + 0.15, f"+{value:.2f} pp", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(np.arange(len(gains)))
    axes[1].set_xticklabels(gain_labels, rotation=12, ha="right")
    axes[1].set_ylabel("Gain of full scheme (pp)")
    axes[1].set_title("(b) Full scheme gain")
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "图14_消融实验与模块贡献.png"))
    plt.close(fig)


def plot_integrated(main: Dict, fig_dir: str) -> None:
    series = main["series"]
    t = series["time"]
    fig, axes = plt.subplots(3, 2, figsize=(14, 11))
    axes[0, 0].plot(t, series["active_slices"], color="#1f77b4")
    axes[0, 0].set_title("(a) Active Slices")
    axes[0, 1].plot(t, np.array(series["acceptance_rate"]) * 100, color="#2ca02c", label="Acceptance")
    axes[0, 1].plot(t, np.array(series["sla_satisfaction"]) * 100, color="#d62728", label="SLA satisfaction")
    axes[0, 1].set_title("(b) Acceptance and SLA")
    axes[0, 1].set_ylabel("%")
    axes[0, 1].legend()
    axes[1, 0].plot(t, np.array(series["avg_link_util"]) * 100, label="Link", color="#ff7f0e")
    axes[1, 0].plot(t, np.array(series["avg_mec_util"]) * 100, label="MEC", color="#9467bd")
    axes[1, 0].set_title("(c) Resource Utilization")
    axes[1, 0].set_ylabel("%")
    axes[1, 0].legend()
    bottom = np.zeros(len(t))
    totals = np.zeros(len(t))
    for mode in MODE_PROFILES:
        totals += np.array(series["mode_counts"][mode], dtype=float)
    for mode in MODE_PROFILES:
        values = np.divide(
            np.array(series["mode_counts"][mode], dtype=float) * 100.0,
            np.maximum(totals, 1.0),
        )
        axes[1, 1].fill_between(t, bottom, bottom + values, color=MODE_COLORS[mode], alpha=0.75, label=MODE_PROFILES[mode]["display"])
        bottom += values
    axes[1, 1].set_title("(d) Active slice proportion by mode")
    axes[1, 1].set_ylabel("%")
    axes[1, 1].set_ylim(0, 100)
    axes[1, 1].legend(fontsize=8)

    actual = _moving_average(series["actual_vnf_instances"], window=9)
    predicted = _moving_average(series["predicted_vnf_instances"], window=9)
    reserved = _moving_average(series.get("reserved_vnf_instances", []), window=9)
    axes[2, 0].plot(t, actual, color="#111827", linewidth=1.6, label="Actual demand")
    axes[2, 0].plot(t, predicted, color="#2563eb", linewidth=1.6, label="Predicted demand")
    if len(reserved):
        axes[2, 0].plot(t, reserved, color="#16a34a", linewidth=1.6, label="Reserved capacity")
    out_step = np.asarray(series.get("vnf_scale_out_step", []), dtype=float)
    in_step = np.asarray(series.get("vnf_scale_in_step", []), dtype=float)
    if len(out_step):
        out_idx = np.where(out_step > 0)[0]
        in_idx = np.where(in_step > 0)[0]
        reserved_arr = np.asarray(series.get("reserved_vnf_instances", []), dtype=float)
        axes[2, 0].scatter(np.asarray(t)[out_idx], reserved_arr[out_idx], marker="^", s=18, color="#dc2626", label="Scale-out")
        axes[2, 0].scatter(np.asarray(t)[in_idx], reserved_arr[in_idx], marker="v", s=18, color="#9333ea", label="Scale-in")
    axes[2, 0].set_title("(e) VNF demand, prediction and scaling")
    axes[2, 0].set_ylabel("VNF capacity units")
    axes[2, 0].legend(fontsize=7, ncol=2)

    axes[2, 1].plot(t, series.get("switch_success_cumulative", np.zeros(len(t))), color="#111827", linewidth=1.8, label="All reconfigs")
    axes[2, 1].plot(t, series.get("switch_qos_violation_cumulative", np.zeros(len(t))), color="#dc2626", linewidth=1.5, label="Violation-triggered")
    pred_switch_cum = np.asarray(series.get("switch_predicted_risk_cumulative", []), dtype=float)
    if pred_switch_cum.size and float(np.max(pred_switch_cum)) > 0.0:
        axes[2, 1].plot(t, pred_switch_cum, color="#16a34a", linewidth=1.5, label="Prediction-triggered")
    axes[2, 1].set_title("(f) QoS reconfiguration timeline")
    axes[2, 1].set_ylabel("Count")
    axes[2, 1].legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=0.25)
        ax.set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "图24_完整方案综合运行时序.png"))
    plt.close(fig)


def plot_route_selection(main: Dict, fig_dir: str) -> None:
    counts = main.get("route_selection", {})
    routes = list(ROUTE_PROFILES.keys())
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    route_vals = [counts.get(r, 0) for r in routes]
    bars0 = axes[0].bar([ROUTE_PROFILES[r]["display"] for r in routes], route_vals, color=[ROUTE_COLORS[r] for r in routes])
    for bar, v in zip(bars0, route_vals):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.5, str(v), ha="center", va="bottom", fontsize=10)
    axes[0].set_title("(a) Overall Routing/Identifier Mode Selection")
    axes[0].set_ylabel("Accepted slices")
    axes[0].tick_params(axis="x", rotation=18)

    slice_type_route = main.get("slice_type_route", {})
    slice_keys = list(SLICE_TEMPLATES.keys())
    x = np.arange(len(slice_keys))
    bottom = np.zeros(len(slice_keys))
    for route in routes:
        values = np.array([slice_type_route.get(f"{stype}:{route}", 0) for stype in slice_keys])
        axes[1].bar(x, values, bottom=bottom, label=ROUTE_PROFILES[route]["display"], color=ROUTE_COLORS[route])
        for i, (v, b) in enumerate(zip(values, bottom)):
            if v > 0:
                axes[1].text(i, b + v / 2, str(v), ha="center", va="center", fontsize=8, color="white", fontweight="bold")
        bottom += values
    for i, total in enumerate(bottom):
        axes[1].text(i, total + 0.5, str(int(total)), ha="center", va="bottom", fontsize=9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(slice_keys, rotation=15)
    axes[1].set_title("(b) Routing/Identifier Mode by Slice Type")
    axes[1].set_ylabel("Accepted slices")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "图05_路由标识模态选择工程细节图.png"))
    plt.close(fig)


def plot_vnf_prediction(main: Dict, fig_dir: str, prediction_methods: Dict | None = None) -> None:
    series = main["series"]
    t = series["time"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.2))
    actual = _moving_average(series["actual_vnf_instances"], window=9)
    predicted = _moving_average(series["predicted_vnf_instances"], window=9)
    reserved = _moving_average(series.get("reserved_vnf_instances", []), window=9)
    axes[0, 0].plot(t, predicted, label="Predicted demand", color="#2563eb", linewidth=1.6, zorder=2)
    if len(reserved):
        axes[0, 0].plot(t, reserved, label="Reserved capacity", color="#16a34a", linewidth=1.6, zorder=1)
    axes[0, 0].plot(
        t,
        actual,
        label="Actual demand",
        color="#111827",
        linewidth=2.2,
        linestyle="--",
        zorder=3,
    )
    axes[0, 0].set_title("(a) VNF demand prediction and reservation")
    axes[0, 0].set_xlabel("Time step")
    axes[0, 0].set_ylabel("VNF capacity units")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(alpha=0.25)

    out_step = np.asarray(series.get("vnf_scale_out_step", []), dtype=float)
    in_step = np.asarray(series.get("vnf_scale_in_step", []), dtype=float)
    width = 1.0
    axes[0, 1].bar(t, out_step, color="#dc2626", alpha=0.75, width=width, label="Scale-out")
    axes[0, 1].bar(t, -in_step, color="#2563eb", alpha=0.75, width=width, label="Scale-in")
    axes[0, 1].axhline(0, color="#111827", linewidth=0.8)
    axes[0, 1].set_title("(b) Per-step VNF scaling events")
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].set_ylabel("Events")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(alpha=0.25)

    if prediction_methods:
        method_order = ["no_prediction", "ewma", "lstm_gcn"]
        method_labels = ["No\nprediction", "EWMA", "LSTM+GCN"]
        x = np.arange(len(method_order))
        width = 0.34
        effective = [
            prediction_methods[name]["effective_acceptance"] * 100.0
            for name in method_order
            if name in prediction_methods
        ]
        final_sla = [
            prediction_methods[name]["final_sla_satisfaction"] * 100.0
            for name in method_order
            if name in prediction_methods
        ]
        labels = [
            label for name, label in zip(method_order, method_labels)
            if name in prediction_methods
        ]
        x = np.arange(len(labels))
        bars_eff = axes[1, 0].bar(
            x - width / 2,
            effective,
            width=width,
            color="#16a34a",
            alpha=0.88,
            label="Effective acceptance",
        )
        bars_sla = axes[1, 0].bar(
            x + width / 2,
            final_sla,
            width=width,
            color="#2563eb",
            alpha=0.82,
            label="Final SLA",
        )
        for bars in (bars_eff, bars_sla):
            for bar in bars:
                value = bar.get_height()
                axes[1, 0].text(
                    bar.get_x() + bar.get_width() / 2,
                    value + 0.8,
                    f"{value:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
        axes[1, 0].set_title("(c) Prediction method impact")
        axes[1, 0].set_ylabel("Percent (%)")
        axes[1, 0].set_ylim(55, 104)
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels(labels)
        axes[1, 0].legend(fontsize=8, loc="upper left")
        axes[1, 0].grid(axis="y", alpha=0.25)
    else:
        records = main.get("prediction_records", [])
        highbw_mae_by_step: Dict[int, list] = {}
        for r in records:
            if r.get("slice_type") == "highbw":
                step = int(r["time"])
                highbw_mae_by_step.setdefault(step, []).append(r["prediction_error"])
        highbw_mae_series = [
            float(np.mean(highbw_mae_by_step[step])) if step in highbw_mae_by_step else 0.0
            for step in range(len(t))
        ]
        axes[1, 0].plot(
            t,
            _moving_average(highbw_mae_series, window=15),
            label="Highbw prediction MAE",
            color="#dc2626",
            linewidth=1.7,
        )
        axes[1, 0].set_title("(c) Highbw prediction error")
        axes[1, 0].set_xlabel("Time (s)")
        axes[1, 0].set_ylabel("MAE (VNF capacity units)")
        axes[1, 0].legend(fontsize=8)
        axes[1, 0].grid(alpha=0.25)

    axes[1, 1].plot(t, series.get("vnf_scale_out_cumulative", np.zeros(len(t))),
                    color="#dc2626", linewidth=1.8, label="Cumulative scale-out")
    axes[1, 1].plot(t, series.get("vnf_scale_in_cumulative", np.zeros(len(t))),
                    color="#2563eb", linewidth=1.8, label="Cumulative scale-in")
    axes[1, 1].set_title("(d) Cumulative VNF elasticity")
    axes[1, 1].set_xlabel("Time (s)")
    axes[1, 1].set_ylabel("Count")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "图07_VNF预测工程细节图.png"))
    plt.close(fig)


def plot_architecture(fig_dir: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.axis("off")
    boxes = [
        ("Low-altitude services\ninspection / emergency / formation / sensing", 0.08, 0.78, 0.84, 0.12, "#dbeafe"),
        ("Slice selector\nSLA template + candidate modes/routes", 0.13, 0.60, 0.30, 0.12, "#dcfce7"),
        ("A2C allocator\nmode + endpoint + route + MEC + admission", 0.57, 0.60, 0.30, 0.12, "#fef3c7"),
        ("LSTM+GCN VNF predictor\nVNF capacity + pressure + SLA risk", 0.13, 0.39, 0.30, 0.12, "#f3e8ff"),
        ("QoS closed loop\nmonitoring + switching + VNF adjustment", 0.57, 0.39, 0.30, 0.12, "#fee2e2"),
        ("Low-altitude multimodal substrate\nground cellular / aerial relay / UAV direct / MEC / core switches", 0.08, 0.14, 0.84, 0.14, "#e5e7eb"),
    ]
    for text, x, y, w, h, color in boxes:
        rect = plt.Rectangle((x, y), w, h, transform=ax.transAxes, facecolor=color, edgecolor="#334155", linewidth=1.2)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, transform=ax.transAxes, ha="center", va="center", fontsize=10)
    arrows = [
        ((0.50, 0.78), (0.28, 0.72)),
        ((0.50, 0.78), (0.72, 0.72)),
        ((0.43, 0.66), (0.57, 0.66)),
        ((0.28, 0.60), (0.28, 0.51)),
        ((0.72, 0.60), (0.72, 0.51)),
        ((0.43, 0.45), (0.57, 0.45)),
        ((0.72, 0.39), (0.72, 0.28)),
        ((0.28, 0.39), (0.28, 0.28)),
    ]
    for start, end in arrows:
        ax.annotate("", xy=end, xytext=start, xycoords=ax.transAxes, arrowprops=dict(arrowstyle="->", color="#334155", lw=1.4))
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "图26_系统研究架构草图.png"))
    plt.close(fig)


def plot_agent_learning(main: Dict, fig_dir: str) -> None:
    series = main["series"]
    t = series["time"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))

    reward = _moving_average(series.get("agent_avg_reward", []), window=21)
    recent_reward = _moving_average(series.get("agent_last_reward", []), window=21)
    avg_loss = _moving_average(series.get("agent_avg_loss", []), window=21)
    last_loss = _moving_average(series.get("agent_last_loss", []), window=21)
    updates = np.asarray(series.get("agent_updates", []), dtype=float)

    axes[0].plot(t, recent_reward, color="#16a34a", linewidth=1.8, label="Recent reward")
    axes[0].plot(t, reward, color="#64748b", linewidth=1.5, linestyle="--", label="Cumulative average")
    axes[0].set_title("(a) QoS reward")
    axes[0].set_ylabel("Reward")
    axes[0].legend(fontsize=8)

    axes[1].plot(t, avg_loss, color="#dc2626", linewidth=1.8, label="Average loss")
    axes[1].plot(t, last_loss, color="#f97316", linewidth=1.4, alpha=0.85, label="Recent loss")
    axes[1].set_title("(b) Policy value update residual")
    axes[1].set_ylabel("TD error squared")
    axes[1].legend(fontsize=8)

    # Per-step update rate (diff of cumulative counter), smoothed
    update_rate = np.diff(updates, prepend=updates[0] if len(updates) else 0)
    update_rate_smooth = _moving_average(update_rate.tolist(), window=15)
    axes[2].plot(t, update_rate_smooth, color="#2563eb", linewidth=1.8)
    axes[2].set_title("(c) Per-step update rate")
    axes[2].set_ylabel("Updates / step")

    for ax in axes:
        ax.set_xlabel("Time (s)")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "图12_A2C智能体学习细节图.png"))
    plt.close(fig)


def plot_multimodal_dimensions(main: Dict, fig_dir: str) -> None:
    series = main["series"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2))

    modes = list(MODE_PROFILES.keys())
    mode_values = [main["mode_selection"].get(mode, 0) for mode in modes]
    bars_a = axes[0, 0].bar([MODE_PROFILES[m]["display"] for m in modes], mode_values, color=[MODE_COLORS[m] for m in modes], width=0.58)
    for bar, v in zip(bars_a, mode_values):
        axes[0, 0].text(bar.get_x() + bar.get_width() / 2, v + 0.5, str(v), ha="center", va="bottom", fontsize=10)
    axes[0, 0].set_title("(a) Access / communication modality")
    axes[0, 0].set_ylabel("Accepted slices")
    axes[0, 0].tick_params(axis="x", rotation=15)

    routes = list(ROUTE_PROFILES.keys())
    route_values = [main["route_selection"].get(route, 0) for route in routes]
    bars_b = axes[0, 1].bar([ROUTE_PROFILES[r]["display"] for r in routes], route_values, color=[ROUTE_COLORS[r] for r in routes], width=0.58)
    for bar, v in zip(bars_b, route_values):
        axes[0, 1].text(bar.get_x() + bar.get_width() / 2, v + 0.5, str(v), ha="center", va="bottom", fontsize=10)
    axes[0, 1].set_title("(b) Routing / identifier modality")
    axes[0, 1].set_ylabel("Accepted slices")
    axes[0, 1].tick_params(axis="x", rotation=18)

    slice_order = [stype for stype in ("highbw", "lowlatency", "realtime", "massive") if stype in SLICE_TEMPLATES]
    slice_values = []
    for stype in slice_order:
        total = sum(main["slice_type_mode"].get(f"{stype}:{mode}", 0) for mode in MODE_PROFILES)
        slice_values.append(total)
    bars_c = axes[1, 0].bar([SLICE_TEMPLATES[stype]["name"] for stype in slice_order], slice_values, color="#60a5fa", width=0.58)
    for bar, v in zip(bars_c, slice_values):
        axes[1, 0].text(bar.get_x() + bar.get_width() / 2, v + 0.5, str(v), ha="center", va="bottom", fontsize=10)
    axes[1, 0].set_title("(c) Service / slice modality")
    axes[1, 0].set_ylabel("Accepted slices")
    axes[1, 0].tick_params(axis="x", rotation=15)

    reserved = np.asarray(series.get("reserved_vnf_instances", []), dtype=float)
    base = np.asarray(series.get("base_vnf_instances", []), dtype=float)
    vnf_headroom = float(np.mean((reserved - base) / np.maximum(base, 1.0)) * 100.0) if reserved.size else 0.0
    resource_labels = ["Avg link util", "Avg MEC util", "VNF headroom", "SLA risk"]
    resource_values = [
        float(np.mean(series["avg_link_util"]) * 100.0),
        float(np.mean(series["avg_mec_util"]) * 100.0),
        vnf_headroom,
        float(np.mean(series["avg_sla_risk"]) * 100.0),
    ]
    bars_d = axes[1, 1].bar(resource_labels, resource_values, color=["#f97316", "#9333ea", "#16a34a", "#dc2626"], width=0.58)
    for bar, v in zip(bars_d, resource_values):
        axes[1, 1].text(bar.get_x() + bar.get_width() / 2, v + 0.3, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
    axes[1, 1].set_title("(d) Resource allocation indicators\n(link util, MEC util, VNF headroom, SLA risk)")
    axes[1, 1].set_ylabel("Percent (%)")
    axes[1, 1].tick_params(axis="x", rotation=15)

    for ax in axes.flat:
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "图25_工程版多模态四维视图.png"))
    plt.close(fig)


def plot_final_figures(results: Dict, fig_dir: str) -> None:
    os.makedirs(fig_dir, exist_ok=True)
    plot_paper_baseline(results, fig_dir)
    plot_paper_gain(results, fig_dir)
    plot_paper_learning(results["main"], fig_dir)
    plot_paper_prediction(results["main"], fig_dir)
    plot_paper_switching(results["main"], fig_dir)
    plot_paper_algorithm_comparison(results, fig_dir)
    plot_paper_agent_loss_comparison(results, fig_dir)
    plot_paper_single_mode(results, fig_dir)
    plot_paper_prediction_ablation(results, fig_dir)
    plot_paper_mode_route_distribution(results["main"], fig_dir)
    plot_paper_qos_breakdown(results["main"], fig_dir)
    plot_paper_resource_timeseries(results["main"], fig_dir)
    plot_paper_multimodal_dimensions(results["main"], fig_dir)
    plot_paper_multi_horizon_prediction(results["main"], fig_dir)
    plot_paper_slice_qos_breakdown(results["main"], fig_dir)


def _pct(value: float) -> float:
    return float(value) * 100.0


def _moving_average(values, window: int = 15):
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return arr
    if arr.size < window:
        return arr
    left = window // 2
    right = window - 1 - left
    padded = np.pad(arr, (left, right), mode="edge")
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(padded, kernel, mode="valid")


def _label(name: str) -> str:
    labels = {
        "ground_only": "Ground\nonly",
        "aerial_relay_only": "Aerial\nonly",
        "uav_direct_only": "UAV direct\nonly",
        "static_heuristic": "Static\nheuristic",
        "reactive_heuristic": "Reactive\nheuristic",
        "predictive_heuristic": "Prediction\n(no agent)",
        "multimodal_no_prediction": "No prediction\n(agent)",
        "no_routing_mode": "IP routing\nonly",
        "multimodal_full": "Full\nscheme",
        "random_agent": "Random\nagent",
        "epsilon_bandit": "Epsilon\nbandit",
        "ucb_bandit": "UCB\nbandit",
        "contextual_bandit": "Contextual\nbandit",
        "q_learning": "Tabular\nQ-learning",
        "dqn": "DQN",
        "a2c": "A2C",
    }
    return labels.get(name, name.replace("_", "\n"))


def plot_paper_baseline(results: Dict, fig_dir: str) -> None:
    ablations = results["ablations"]
    order = [
        "ground_only",
        "aerial_relay_only",
        "uav_direct_only",
        "static_heuristic",
        "reactive_heuristic",
        "multimodal_no_prediction",
        "predictive_heuristic",
        "no_routing_mode",
        "multimodal_full",
    ]
    labels = [_label(name) for name in order]
    colors = ["#94a3b8", "#a8a29e", "#cbd5e1", "#e2e8f0", "#93c5fd", "#fbbf24", "#86efac", "#22c55e", "#dc2626"]
    x = np.arange(len(order))
    acceptance = [_pct(ablations[k]["acceptance_rate"]) for k in order]
    sla = [_pct(ablations[k]["final_sla_satisfaction"]) for k in order]
    effective = [_pct(ablations[k]["effective_acceptance"]) for k in order]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.0), gridspec_kw={"width_ratios": [1.35, 1.05]})
    bars = axes[0].bar(x, effective, color=colors, width=0.62)
    for bar, value in zip(bars, effective):
        axes[0].text(bar.get_x() + bar.get_width() / 2, value + 0.7, f"{value:.1f}%", ha="center", va="bottom", fontsize=9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylabel("Effective acceptance (%)")
    axes[0].set_ylim(max(0, min(effective) - 5), min(100, max(effective) + 4))
    axes[0].set_title("(a) Effective acceptance")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].plot(x, sla, color="#dc2626", marker="o", linewidth=2.0, label="Final SLA")
    axes[1].plot(x, acceptance, color="#2563eb", marker="s", linewidth=1.8, label="Acceptance")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_ylabel("Percent (%)")
    axes[1].set_ylim(max(0, min(acceptance + sla) - 8), 102)
    axes[1].set_title("(b) Acceptance and SLA")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "图13_总体baseline对比.png"))
    plt.close(fig)


def plot_paper_gain(results: Dict, fig_dir: str) -> None:
    ablations = results["ablations"]
    full = _pct(ablations["multimodal_full"]["effective_acceptance"])

    # Left panel: large macro gains vs single-mode / static baselines
    macro_labels = ["vs Ground\nonly", "vs Static\nheuristic", "vs Reactive\nheuristic"]
    macro_baselines = ["ground_only", "static_heuristic", "reactive_heuristic"]
    macro_values = [full - _pct(ablations[b]["effective_acceptance"]) for b in macro_baselines]
    macro_colors = ["#64748b", "#2563eb", "#0891b2"]

    # Right panel: incremental component gains (prediction + agent)
    incr_labels = ["Prediction\ngain", "Agent\ngain"]
    incr_values = [
        full - _pct(ablations["multimodal_no_prediction"]["effective_acceptance"]),
        full - _pct(ablations["predictive_heuristic"]["effective_acceptance"]),
    ]
    incr_colors = ["#16a34a", "#9333ea"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), gridspec_kw={"width_ratios": [1.6, 1.0]})

    bars0 = axes[0].bar(np.arange(len(macro_values)), macro_values, color=macro_colors, width=0.52)
    for bar, v in zip(bars0, macro_values):
        sign = "+" if v >= 0 else ""
        axes[0].text(bar.get_x() + bar.get_width() / 2, max(v, 0) + 0.25,
                     f"{sign}{v:.2f} pp", ha="center", va="bottom", fontsize=10)
    axes[0].set_xticks(np.arange(len(macro_values)))
    axes[0].set_xticklabels(macro_labels)
    axes[0].set_ylabel("Effective acceptance gain (pp)")
    ymax0 = max(macro_values) + 1.5
    axes[0].set_ylim(0, ymax0)
    axes[0].set_title("(a) Full scheme vs reference baselines")
    axes[0].grid(axis="y", alpha=0.25)

    bars1 = axes[1].bar(np.arange(len(incr_values)), incr_values, color=incr_colors, width=0.45)
    for bar, v in zip(bars1, incr_values):
        sign = "+" if v >= 0 else ""
        axes[1].text(bar.get_x() + bar.get_width() / 2, max(v, 0) + 0.06,
                     f"{sign}{v:.2f} pp", ha="center", va="bottom", fontsize=10)
    axes[1].set_xticks(np.arange(len(incr_values)))
    axes[1].set_xticklabels(incr_labels)
    axes[1].set_ylabel("Effective acceptance gain (pp)")
    ymax1 = max(incr_values) + 1.0
    axes[1].set_ylim(0, ymax1)
    axes[1].set_title("(b) Component contributions")
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "图15_完整方案相对关键基线的增量收益.png"))
    plt.close(fig)


def plot_paper_learning(main: Dict, fig_dir: str) -> None:
    series = main["series"]
    t = series["time"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

    avg_agent_loss = _moving_average(series.get("agent_avg_loss", []), window=21)
    recent_agent_loss = _moving_average(series.get("agent_last_loss", []), window=21)
    pred_mae = _moving_average(series["prediction_mae"], window=15)
    acceptance = np.asarray(series["acceptance_rate"], dtype=float) * 100.0
    sla = np.asarray(series["sla_satisfaction"], dtype=float) * 100.0

    axes[0].plot(t, avg_agent_loss, color="#dc2626", linewidth=1.8, label="Cumulative loss")
    axes[0].plot(t, recent_agent_loss, color="#f97316", linewidth=1.4, alpha=0.85, label="Recent loss")
    axes[0].set_title("(a) Agent online loss")
    axes[0].set_ylabel("TD error squared")
    axes[0].set_xlabel("Time (s)")
    axes[0].legend(loc="upper right", frameon=True)

    axes[1].plot(t, pred_mae, color="#16a34a", linewidth=1.8)
    axes[1].set_title("(b) VNF prediction loss")
    axes[1].set_ylabel("Prediction MAE")
    axes[1].set_xlabel("Time (s)")

    axes[2].plot(t, acceptance, color="#2563eb", linewidth=1.8, label="Acceptance")
    axes[2].plot(t, sla, color="#9333ea", linewidth=1.8, label="SLA satisfaction")
    axes[2].set_title("(c) Online performance")
    axes[2].set_ylabel("Percent (%)")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylim(70, 102)
    axes[2].legend(loc="lower right", frameon=True)

    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "图11_智能体学习与预测误差曲线.png"))
    plt.close(fig)


def plot_paper_prediction(main: Dict, fig_dir: str) -> None:
    """图06：VNF容量预测与弹性预留（与图07工程细节图有实质区别）

    (a) 实际/预测/预留三条曲线 + 填充区域展示预留裕量
    (b) 按切片类型拆解的VNF预测MAE（含标准差误差棒）
    (c) MEC利用率时序 + 阈值线，展示预留对MEC压力的影响
    (d) 每步预留裕量（reserved - actual），反映弹性预留动态变化
    """
    series = main["series"]
    t = series["time"]
    actual    = np.asarray(_moving_average(series["actual_vnf_instances"],   window=9), dtype=float)
    predicted = np.asarray(_moving_average(series["predicted_vnf_instances"], window=9), dtype=float)
    reserved  = np.asarray(_moving_average(series.get("reserved_vnf_instances", []), window=9), dtype=float)
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.2))

    # (a) 三条曲线 + 填充区域，突出预留裕量
    if len(reserved):
        axes[0, 0].fill_between(t, actual, reserved, alpha=0.12, color="#16a34a", label="Reservation headroom")
    axes[0, 0].plot(t, actual,    label="Actual demand",    color="#111827", linewidth=1.8)
    axes[0, 0].plot(t, predicted, label="Predicted demand", color="#2563eb", linewidth=1.6, linestyle="--")
    if len(reserved):
        axes[0, 0].plot(t, reserved, label="Reserved capacity", color="#16a34a", linewidth=1.6)
    axes[0, 0].set_title("(a) VNF demand prediction and reservation")
    axes[0, 0].set_xlabel("Time step")
    axes[0, 0].set_ylabel("VNF capacity units (all active slices)")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(alpha=0.25)

    # (b) highbw is the main slice type with dynamic per-slice VNF capacity.
    records = main.get("prediction_records", [])
    highbw_actual_by_step: Dict[int, list] = {}
    highbw_pred_by_step: Dict[int, list] = {}
    for r in records:
        if r.get("slice_type") == "highbw":
            step = int(r["time"])
            highbw_actual_by_step.setdefault(step, []).append(r["actual_vnf_instances"])
            highbw_pred_by_step.setdefault(step, []).append(r["predicted_vnf_instances"])
    highbw_steps = sorted(highbw_actual_by_step)
    highbw_actual = [float(np.mean(highbw_actual_by_step[step])) for step in highbw_steps]
    highbw_pred = [float(np.mean(highbw_pred_by_step[step])) for step in highbw_steps]
    highbw_actual_smooth = _moving_average(highbw_actual, window=15)
    highbw_pred_smooth = _moving_average(highbw_pred, window=15)
    axes[0, 1].plot(highbw_steps, highbw_actual_smooth,
                    color="#111827", linewidth=1.8, label="Actual highbw VNF capacity")
    axes[0, 1].plot(highbw_steps, highbw_pred_smooth,
                    color="#2563eb", linewidth=1.6, linestyle="--", label="Predicted highbw VNF capacity")
    axes[0, 1].fill_between(highbw_steps, highbw_actual_smooth, highbw_pred_smooth,
                             alpha=0.16, color="#60a5fa", label="Prediction gap")
    axes[0, 1].set_title("(b) Highbw VNF demand tracking")
    axes[0, 1].set_xlabel("Time step")
    axes[0, 1].set_ylabel("VNF capacity units per highbw slice")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(alpha=0.25)

    # (c) MEC利用率时序 + 阈值线
    mec_util = np.asarray(series.get("avg_mec_util", []), dtype=float) * 100.0
    if len(mec_util):
        axes[1, 0].plot(t, mec_util, color="#9333ea", linewidth=1.6, label="MEC utilization")
        axes[1, 0].axhline(88.0, color="#dc2626", linewidth=1.2, linestyle="--", label="Block threshold (88%)")
        axes[1, 0].axhline(85.0, color="#f97316", linewidth=1.0, linestyle=":",  label="Priority threshold (85%)")
        axes[1, 0].fill_between(t, 88.0, mec_util, where=(mec_util > 88.0),
                                alpha=0.18, color="#dc2626", label="Overload zone")
    axes[1, 0].set_title("(c) MEC utilization and admission thresholds")
    axes[1, 0].set_xlabel("Time step")
    axes[1, 0].set_ylabel("MEC utilization (%)")
    axes[1, 0].set_ylim(0, 105)
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.25)

    # (d) 每步预留裕量 = reserved - actual
    if len(reserved) and len(actual):
        headroom = reserved - actual
        headroom_smooth = np.asarray(_moving_average(headroom.tolist(), window=9), dtype=float)
        axes[1, 1].plot(t, headroom_smooth, color="#16a34a", linewidth=1.6, label="Reservation headroom")
        axes[1, 1].fill_between(t, 0, headroom_smooth,
                                where=(headroom_smooth >= 0), alpha=0.15, color="#16a34a")
        axes[1, 1].fill_between(t, 0, headroom_smooth,
                                where=(headroom_smooth < 0), alpha=0.20, color="#dc2626",
                                label="Under-reservation")
        axes[1, 1].axhline(0, color="#111827", linewidth=0.8)
    axes[1, 1].set_title("(d) Dynamic reservation headroom (reserved \u2212 actual)")
    axes[1, 1].set_xlabel("Time step")
    axes[1, 1].set_ylabel("VNF headroom units")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "图06_VNF容量预测与弹性预留.png"))
    plt.close(fig)


def plot_paper_switching(main: Dict, fig_dir: str) -> None:
    diag = main["switch_diagnostics"]
    status = diag.get("status_counts", {})
    labels = ["Success", "No candidate", "Cooldown"]
    values = [status.get("success", 0), status.get("no_candidate", 0), status.get("cooldown", 0)]
    colors = ["#22c55e", "#f97316", "#94a3b8"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    bars = axes[0].bar(labels, values, color=colors, width=0.55)
    for bar, value in zip(bars, values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, value + 1, str(value), ha="center", va="bottom")
    axes[0].set_title("(a) QoS reconfiguration diagnostics")
    axes[0].set_ylabel("Count")
    axes[0].set_ylim(0, max(values) * 1.18 if values else 1)
    axes[0].grid(axis="y", alpha=0.25)

    switches = main.get("switches", {})
    items = sorted(switches.items(), key=lambda kv: kv[1], reverse=True)
    def _handover_label(raw: str) -> str:
        if "->" not in raw:
            return raw
        src, dst = raw.split("->", 1)
        short = {
            "ground": "Ground",
            "aerial_relay": "Aerial",
            "uav_direct": "UAV Direct",
        }
        src_label = short.get(src, src)
        dst_label = short.get(dst, dst)
        return f"{src_label}\n-> {dst_label}"

    switch_labels = [_handover_label(k) for k, _ in items] or ["No handover"]
    switch_values = [v for _, v in items] or [0]
    cross_mode_total = sum(switch_values)
    reconfig_success = status.get("success", 0)
    axes[1].bar(np.arange(len(switch_values)), switch_values, color="#2563eb", width=0.58)
    for i, v in enumerate(switch_values):
        axes[1].text(i, v + 0.3, str(v), ha="center", va="bottom", fontsize=9)
    axes[1].set_xticks(np.arange(len(switch_values)))
    axes[1].set_xticklabels(switch_labels)
    axes[1].tick_params(axis="x", labelsize=9)
    axes[1].set_title(f"(b) True comm-mode handovers (total={cross_mode_total})")
    axes[1].set_ylabel("Count")
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "图09_QoS重配置与跨通信模态切换.png"), bbox_inches="tight")
    plt.close(fig)


def plot_paper_algorithm_comparison(results: Dict, fig_dir: str) -> None:
    algos = results.get("algorithm_baselines", {})
    runs  = results.get("algorithm_runs", {})
    order = ["random_agent", "epsilon_bandit", "ucb_bandit", "contextual_bandit", "q_learning", "dqn", "a2c"]
    order = [name for name in order if name in algos]
    labels = [_label(name) for name in order]
    effective = [_pct(algos[name]["effective_acceptance"]) for name in order]
    sla = [_pct(algos[name]["final_sla_satisfaction"]) for name in order]
    acceptance = [_pct(algos[name]["acceptance_rate"]) for name in order]
    # SLA standard deviation — lower is better (more stable QoS)
    sla_std = [
        float(np.std(runs[name]["series"]["sla_satisfaction"])) * 100
        if name in runs else 0.0
        for name in order
    ]
    avg_reward = [
        results["algorithm_agents"][name].get("avg_reward", 0.0)
        if name in results.get("algorithm_agents", {}) else 0.0
        for name in order
    ]
    colors = ["#94a3b8", "#60a5fa", "#38bdf8", "#a78bfa", "#22c55e", "#f97316", "#dc2626"]
    x = np.arange(len(order))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.0), gridspec_kw={"width_ratios": [1.2, 1.05, 1.05]})

    # (a) Effective acceptance
    bars = axes[0].bar(x, effective, color=colors[: len(order)], width=0.58)
    for bar, value in zip(bars, effective):
        axes[0].text(bar.get_x() + bar.get_width() / 2, value + 0.4, f"{value:.2f}%",
                     ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylabel("Effective acceptance (%)")
    axes[0].set_ylim(max(0, min(effective) - 4), min(100, max(effective) + 4))
    axes[0].set_title("(a) Effective acceptance rate")
    axes[0].grid(axis="y", alpha=0.25)

    # (b) Acceptance and Final SLA
    axes[1].plot(x, sla, color="#dc2626", marker="o", linewidth=2.0, label="Final SLA")
    axes[1].plot(x, acceptance, color="#2563eb", marker="s", linewidth=1.8, label="Acceptance")
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_ylabel("Percent (%)")
    axes[1].set_ylim(max(0, min(sla + acceptance) - 8), 102)
    axes[1].set_title("(b) Acceptance rate and SLA satisfaction")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(loc="lower right")

    # (c) SLA stability across online agents
    bars2 = axes[2].bar(x, sla_std, color=colors[: len(order)], width=0.58)
    for bar, value in zip(bars2, sla_std):
        axes[2].text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.3f}%",
                     ha="center", va="bottom", fontsize=8)
    axes[2].set_xticks(x); axes[2].set_xticklabels(labels, fontsize=8)
    axes[2].set_ylabel("SLA std (%,  lower = more stable)")
    axes[2].set_title("(c) SLA satisfaction variance\nlower is more stable")
    axes[2].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "图17_智能体算法对比.png"))
    plt.close(fig)


def plot_paper_agent_loss_comparison(results: Dict, fig_dir: str) -> None:
    runs = results.get("algorithm_runs", {})
    order = ["epsilon_bandit", "ucb_bandit", "contextual_bandit", "q_learning", "dqn", "a2c"]
    colors = {
        "epsilon_bandit": "#2563eb",
        "ucb_bandit": "#0891b2",
        "contextual_bandit": "#9333ea",
        "q_learning": "#16a34a",
        "dqn": "#f97316",
        "a2c": "#dc2626",
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for name in order:
        if name not in runs:
            continue
        series = runs[name]["series"]
        t = series["time"]
        loss = _moving_average(series.get("agent_avg_loss", []), window=21)
        reward = _moving_average(series.get("agent_last_reward", series.get("agent_avg_reward", [])), window=21)
        axes[0].plot(t, loss, linewidth=1.7, color=colors[name], label=_label(name).replace("\n", " "))
        axes[1].plot(t, reward, linewidth=1.7, color=colors[name], label=_label(name).replace("\n", " "))
    axes[0].set_ylabel("Loss value")
    axes[0].set_xlabel("Time (s)")
    axes[1].set_title("(b) Recent QoS reward\nlearning agents update from QoS feedback)")
    axes[1].set_ylabel("Reward")
    axes[1].set_xlabel("Time (s)")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "图18_不同在线智能体的loss与reward对比.png"))
    plt.close(fig)


def plot_paper_single_mode(results: Dict, fig_dir: str) -> None:
    ablations = results["ablations"]
    order = ["ground_only", "aerial_relay_only", "uav_direct_only", "multimodal_full"]
    order = [name for name in order if name in ablations]
    labels = [_label(name) for name in order]
    metrics = [
        ("Acceptance", "acceptance_rate", "#2563eb"),
        ("Final SLA", "final_sla_satisfaction", "#dc2626"),
        ("Effective acceptance", "effective_acceptance", "#16a34a"),
    ]
    x = np.arange(len(order))
    width = 0.24
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    for idx, (label, key, color) in enumerate(metrics):
        values = [_pct(ablations[name][key]) for name in order]
        bars = ax.bar(x + (idx - 1) * width, values, width=width, label=label, color=color, alpha=0.88)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 1.0,
                f"{value:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=90,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Percent (%)")
    ax.set_ylim(0, 102)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "图16_单模态baseline对比.png"))
    plt.close(fig)


def plot_paper_prediction_ablation(results: Dict, fig_dir: str) -> None:
    runs = results.get("ablation_runs", {})
    prediction_runs = results.get("prediction_method_runs", {})
    if "multimodal_no_prediction" not in runs or "multimodal_full" not in runs:
        return
    no_pred = runs["multimodal_no_prediction"]["series"]
    full = runs["multimodal_full"]["series"]
    ewma = prediction_runs.get("ewma", {}).get("series")
    t = full["time"]

    sla_full = np.asarray(full["sla_satisfaction"], dtype=float) * 100.0
    sla_np   = np.asarray(no_pred["sla_satisfaction"], dtype=float) * 100.0
    sla_ewma = np.asarray(ewma["sla_satisfaction"], dtype=float) * 100.0 if ewma else None
    acc_full = np.asarray(full["acceptance_rate"], dtype=float) * 100.0
    acc_np   = np.asarray(no_pred["acceptance_rate"], dtype=float) * 100.0
    acc_ewma = np.asarray(ewma["acceptance_rate"], dtype=float) * 100.0 if ewma else None
    # Effective acceptance = acceptance × SLA; avoids misleading story where
    # raw acceptance of "no prediction" looks higher than "full scheme".
    eff_full = acc_full * sla_full / 100.0
    eff_np   = acc_np  * sla_np  / 100.0
    eff_ewma = acc_ewma * sla_ewma / 100.0 if ewma else None
    eff_full_sm = _moving_average(eff_full.tolist(), window=15)
    eff_np_sm   = _moving_average(eff_np.tolist(),   window=15)
    eff_ewma_sm = _moving_average(eff_ewma.tolist(), window=15) if ewma else None

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].plot(t, sla_np,   color="#f97316", linewidth=1.7, label="No prediction")
    if ewma:
        axes[0].plot(t, sla_ewma, color="#2563eb", linewidth=1.7, label="EWMA")
    axes[0].plot(t, sla_full, color="#16a34a", linewidth=1.7, label="Full scheme")
    axes[0].set_title("(a) SLA satisfaction over time")
    axes[0].set_ylabel("Percent (%)")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylim(70, 102)
    axes[0].legend()

    axes[1].plot(t, eff_np_sm,   color="#f97316", linewidth=1.7, label="No prediction")
    if ewma:
        axes[1].plot(t, eff_ewma_sm, color="#2563eb", linewidth=1.7, label="EWMA")
    axes[1].plot(t, eff_full_sm, color="#16a34a", linewidth=1.7, label="Full scheme")
    axes[1].set_title("(b) Effective acceptance over time")
    axes[1].set_ylabel("Percent (%)")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylim(60, 102)
    axes[1].legend()

    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "图22_预测消融时序图.png"))
    plt.close(fig)


def plot_paper_mode_route_distribution(main: Dict, fig_dir: str) -> None:
    modes = list(MODE_PROFILES.keys())
    routes = list(ROUTE_PROFILES.keys())
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    mode_values = [main["mode_selection"].get(mode, 0) for mode in modes]
    route_values = [main["route_selection"].get(route, 0) for route in routes]
    axes[0].bar([MODE_PROFILES[m]["display"] for m in modes], mode_values, color=[MODE_COLORS[m] for m in modes], width=0.58)
    axes[0].set_title("(a) Communication mode")
    axes[0].set_ylabel("Accepted slices")
    axes[0].tick_params(axis="x", rotation=15)
    axes[1].bar([ROUTE_PROFILES[r]["display"] for r in routes], route_values, color=[ROUTE_COLORS[r] for r in routes], width=0.58)
    axes[1].set_title("(b) Routing/identifier mode")
    axes[1].set_ylabel("Accepted slices")
    axes[1].tick_params(axis="x", rotation=18)
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "图03_通信模态与路由标识模态选择分布.png"))
    plt.close(fig)


def plot_paper_qos_breakdown(main: Dict, fig_dir: str) -> None:
    mode_qos = main.get("mode_qos", {})
    route_qos = main.get("route_qos", {})
    modes = [m for m in MODE_PROFILES if m in mode_qos]
    routes = [r for r in ROUTE_PROFILES if r in route_qos]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Dual Y-axis: left = latency (ms), right = violation rate (%)
    x = np.arange(len(modes))
    ax0r = axes[0].twinx()
    mode_lat_values = [mode_qos[m]["latency"] for m in modes]
    mode_vio_values = [mode_qos[m]["violation_rate"] * 100.0 for m in modes]
    bars_lat = axes[0].bar(x - 0.17, mode_lat_values, width=0.34, color="#2563eb", alpha=0.85, label="Latency (ms)")
    bars_vio = ax0r.bar(x + 0.17, mode_vio_values, width=0.34, color="#dc2626", alpha=0.75, label="Violation (%)")
    axes[0].set_ylim(0, max(mode_lat_values) * 1.24 if mode_lat_values else 1)
    ax0r.set_ylim(0, max(mode_vio_values) * 1.30 if mode_vio_values else 1)
    for bar, value in zip(bars_lat, mode_lat_values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, value + max(mode_lat_values) * 0.025, f"{value:.1f}",
                     ha="center", va="bottom", fontsize=8)
    for bar, value in zip(bars_vio, mode_vio_values):
        ax0r.text(bar.get_x() + bar.get_width() / 2, value + max(mode_vio_values) * 0.035, f"{value:.2f}%",
                  ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([MODE_PROFILES[m]["display"] for m in modes], rotation=15)
    axes[0].set_ylabel("Latency (ms)", color="#2563eb")
    ax0r.set_ylabel("Violation rate (%)", color="#dc2626")
    axes[0].set_title("(a) QoS by communication mode")
    axes[0].grid(axis="y", alpha=0.25)
    lines0 = [bars_lat, bars_vio]
    labels0 = ["Latency (ms)", "Violation (%)"]
    axes[0].legend(lines0, labels0, loc="upper right")

    x2 = np.arange(len(routes))
    ax1r = axes[1].twinx()
    route_lat_values = [route_qos[r]["latency"] for r in routes]
    route_vio_values = [route_qos[r]["violation_rate"] * 100.0 for r in routes]
    bars_lat2 = axes[1].bar(x2 - 0.17, route_lat_values, width=0.34, color="#2563eb", alpha=0.85, label="Latency (ms)")
    bars_vio2 = ax1r.bar(x2 + 0.17, route_vio_values, width=0.34, color="#dc2626", alpha=0.75, label="Violation (%)")
    axes[1].set_ylim(0, max(route_lat_values) * 1.24 if route_lat_values else 1)
    ax1r.set_ylim(0, max(route_vio_values) * 1.30 if route_vio_values else 1)
    for bar, value in zip(bars_lat2, route_lat_values):
        axes[1].text(bar.get_x() + bar.get_width() / 2, value + max(route_lat_values) * 0.025, f"{value:.1f}",
                     ha="center", va="bottom", fontsize=8)
    for bar, value in zip(bars_vio2, route_vio_values):
        ax1r.text(bar.get_x() + bar.get_width() / 2, value + max(route_vio_values) * 0.035, f"{value:.2f}%",
                  ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([ROUTE_PROFILES[r]["display"] for r in routes], rotation=18)
    axes[1].set_ylabel("Latency (ms)", color="#2563eb")
    ax1r.set_ylabel("Violation rate (%)", color="#dc2626")
    axes[1].set_title("(b) QoS by routing mode")
    axes[1].grid(axis="y", alpha=0.25)
    lines1 = [bars_lat2, bars_vio2]
    labels1 = ["Latency (ms)", "Violation (%)"]
    axes[1].legend(lines1, labels1, loc="upper right")

    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "图19_不同通信模态与路由模态的QoS拆解.png"))
    plt.close(fig)


def plot_paper_resource_timeseries(main: Dict, fig_dir: str) -> None:
    series = main["series"]
    t = series["time"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].plot(t, series["active_slices"], color="#2563eb", linewidth=1.8)
    axes[0].set_title("(a) Active slices")
    axes[0].set_ylabel("Count")
    axes[0].set_xlabel("Time (s)")
    axes[1].plot(t, np.asarray(series["avg_link_util"]) * 100.0, color="#f97316", linewidth=1.8, label="Link")
    axes[1].plot(t, np.asarray(series["avg_mec_util"]) * 100.0, color="#9333ea", linewidth=1.8, label="MEC")
    axes[1].set_title("(b) Resource utilization")
    axes[1].set_ylabel("Utilization (%)")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylim(0, 100)
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "图23_资源动态时序.png"))
    plt.close(fig)


def plot_paper_multimodal_dimensions(main: Dict, fig_dir: str) -> None:
    series = main["series"]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.0))

    modes = list(MODE_PROFILES.keys())
    mode_values = [main["mode_selection"].get(m, 0) for m in modes]
    bars_a = axes[0, 0].bar(
        [MODE_PROFILES[m]["display"] for m in modes],
        mode_values,
        color=[MODE_COLORS[m] for m in modes],
        width=0.58,
    )
    for bar, value in zip(bars_a, mode_values):
        axes[0, 0].text(bar.get_x() + bar.get_width() / 2, value + 0.8, f"{int(value)}", ha="center", va="bottom", fontsize=9)
    axes[0, 0].set_title("(a) Access modality")
    axes[0, 0].set_ylabel("Accepted slices")
    axes[0, 0].tick_params(axis="x", rotation=15)

    routes = list(ROUTE_PROFILES.keys())
    route_values = [main["route_selection"].get(r, 0) for r in routes]
    bars_b = axes[0, 1].bar(
        [ROUTE_PROFILES[r]["display"] for r in routes],
        route_values,
        color=[ROUTE_COLORS[r] for r in routes],
        width=0.58,
    )
    for bar, value in zip(bars_b, route_values):
        axes[0, 1].text(bar.get_x() + bar.get_width() / 2, value + 0.8, f"{int(value)}", ha="center", va="bottom", fontsize=9)
    axes[0, 1].set_title("(b) Routing / identifier modality")
    axes[0, 1].set_ylabel("Accepted slices")
    axes[0, 1].tick_params(axis="x", rotation=18)

    slice_order = [stype for stype in ("highbw", "lowlatency", "realtime", "massive") if stype in SLICE_TEMPLATES]
    slice_values = [
        sum(main["slice_type_mode"].get(f"{stype}:{mode}", 0) for mode in MODE_PROFILES)
        for stype in slice_order
    ]
    bars_c = axes[1, 0].bar([SLICE_TEMPLATES[stype]["name"] for stype in slice_order], slice_values, color="#60a5fa", width=0.58)
    for bar, value in zip(bars_c, slice_values):
        axes[1, 0].text(bar.get_x() + bar.get_width() / 2, value + 0.8, f"{int(value)}", ha="center", va="bottom", fontsize=9)
    axes[1, 0].set_title("(c) Service modality")
    axes[1, 0].set_ylabel("Accepted slices")
    axes[1, 0].tick_params(axis="x", rotation=15)

    reserved = np.asarray(series.get("reserved_vnf_instances", []), dtype=float)
    base = np.asarray(series.get("base_vnf_instances", []), dtype=float)
    vnf_headroom = float(np.mean((reserved - base) / np.maximum(base, 1.0)) * 100.0) if reserved.size else 0.0
    resource_labels = ["Link util", "MEC util", "VNF headroom", "SLA risk"]
    resource_values = [
        float(np.mean(series["avg_link_util"]) * 100.0),
        float(np.mean(series["avg_mec_util"]) * 100.0),
        vnf_headroom,
        float(np.mean(series["avg_sla_risk"]) * 100.0),
    ]
    axes[1, 1].bar(resource_labels, resource_values, color=["#f97316", "#9333ea", "#16a34a", "#dc2626"], width=0.58)
    for i, v in enumerate(resource_values):
        axes[1, 1].text(i, v + 0.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
    # "Resource allocation indicators" — not a network modality in the
    # polymorphic-network sense (胡宇翔/兰巨龙体系); these are operational metrics
    # that reflect how the allocation layer manages physical resources.
    axes[1, 1].set_title("(d) Resource allocation indicators\n(not a network modality; operational metrics)")
    axes[1, 1].set_ylabel("Percent (%)")
    axes[1, 1].tick_params(axis="x", rotation=15)

    for ax in axes.flat:
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "图02_多模态网络切片四维体现.png"))
    plt.close(fig)


def plot_paper_multi_horizon_prediction(main: Dict, fig_dir: str) -> None:
    """Multi-horizon VNF prediction MAE."""
    series = main["series"]
    t = series["time"]
    mae_h1 = _moving_average(series.get("prediction_mae_h1", []), window=21)
    mae_h3 = _moving_average(series.get("prediction_mae_h3", []), window=21)
    mae_h8 = _moving_average(series.get("prediction_mae_h8", []), window=21)
    mae_1s = _moving_average(series.get("prediction_mae", []), window=21)

    if not len(mae_h1):
        return

    raw_h1 = np.asarray(series.get("prediction_mae_h1", []), dtype=float)
    raw_h3 = np.asarray(series.get("prediction_mae_h3", []), dtype=float)
    raw_h8 = np.asarray(series.get("prediction_mae_h8", []), dtype=float)
    means = {
        "h=1": float(np.mean(raw_h1[raw_h1 > 0])) if np.any(raw_h1 > 0) else float(np.mean(mae_h1)),
        "h=3": float(np.mean(raw_h3[raw_h3 > 0])) if np.any(raw_h3 > 0) else float(np.mean(mae_h3)),
        "h=8": float(np.mean(raw_h8[raw_h8 > 0])) if np.any(raw_h8 > 0) else float(np.mean(mae_h8)),
    }

    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    ax.plot(t, mae_1s,  color="#111827", linewidth=1.8, label="h=1 gated predictor")
    ax.plot(t, mae_h1,  color="#2563eb", linewidth=1.6, linestyle="--", label=f"h=1 multi-horizon, mean MAE={means['h=1']:.5f}")
    ax.plot(t, mae_h3,  color="#f97316", linewidth=1.6, linestyle="--", label=f"h=3, mean MAE={means['h=3']:.5f}")
    ax.plot(t, mae_h8,  color="#dc2626", linewidth=1.6, linestyle="--", label=f"h=8, mean MAE={means['h=8']:.5f}")

    for color, h_label in [
        ("#2563eb", "h=1"),
        ("#f97316", "h=3"),
        ("#dc2626", "h=8"),
    ]:
        mean_val = means[h_label]
        ax.axhline(mean_val, color=color, linewidth=0.8, linestyle=":", alpha=0.7)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Prediction MAE (normalized)")
    ax.set_title("Multi-horizon VNF prediction MAE")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "图08_多步VNF容量预测误差.png"))
    plt.close(fig)


def plot_paper_slice_qos_breakdown(main: Dict, fig_dir: str) -> None:
    """Per-slice-type QoS — Per-slice-type QoS breakdown: latency ratio and violation rate."""
    slice_qos = main.get("slice_type_qos", {})
    if not slice_qos:
        return

    from .config import SLICE_TEMPLATES as _ST
    order = [s for s in ("highbw", "lowlatency", "realtime", "massive") if s in slice_qos]
    if not order:
        return

    labels = [_ST[s]["name"] for s in order]
    latency_ratio = [slice_qos[s]["latency"] / max(slice_qos[s]["latency_sla"], 1.0) for s in order]
    violation_rate = [slice_qos[s]["violation_rate"] * 100.0 for s in order]
    reliability = [slice_qos[s]["reliability"] * 100.0 for s in order]
    reliability_sla = [slice_qos[s]["reliability_sla"] * 100.0 for s in order]

    x = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Left: latency ratio bars + SLA = 1.0 reference line
    colors_lat = ["#2563eb" if r <= 1.0 else "#dc2626" for r in latency_ratio]
    bars0 = axes[0].bar(x, latency_ratio, color=colors_lat, width=0.55, alpha=0.88)
    for bar, v in zip(bars0, latency_ratio):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.01,
                     f"{v:.2f}×", ha="center", va="bottom", fontsize=10)
    axes[0].axhline(1.0, color="#dc2626", linewidth=1.5, linestyle="--", label="SLA threshold (1.0×)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=12)
    axes[0].set_ylabel("Latency / SLA limit (ratio)")
    axes[0].set_ylim(0, max(latency_ratio) * 1.25)
    axes[0].set_title("(a) Latency attainment by slice type\n(below 1.0 = within SLA)")
    axes[0].legend(fontsize=9)
    axes[0].grid(axis="y", alpha=0.25)

    # Right: violation rate + reliability with dual Y
    ax1r = axes[1].twinx()
    bars1 = axes[1].bar(x - 0.17, violation_rate, width=0.32, color="#dc2626", alpha=0.82, label="Violation rate (%)")
    bars1r = ax1r.bar(x + 0.17, reliability, width=0.32, color="#16a34a", alpha=0.82, label="Reliability (%)")
    for i, (vio, rel, rel_sla) in enumerate(zip(violation_rate, reliability, reliability_sla)):
        axes[1].text(i - 0.17, vio + 0.15, f"{vio:.1f}%", ha="center", va="bottom", fontsize=9, color="#dc2626")
        ax1r.text(i + 0.17, rel + 0.1, f"{rel:.1f}%", ha="center", va="bottom", fontsize=9, color="#16a34a")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=12)
    axes[1].set_ylabel("Violation rate (%)", color="#dc2626")
    ax1r.set_ylabel("Reliability (%)", color="#16a34a")
    axes[1].set_title("(b) Violation rate and reliability by slice type")
    axes[1].tick_params(axis="y", labelcolor="#dc2626")
    ax1r.tick_params(axis="y", labelcolor="#16a34a")
    axes[1].grid(axis="y", alpha=0.25)
    lines1, lbls1 = axes[1].get_legend_handles_labels()
    lines1r, lbls1r = ax1r.get_legend_handles_labels()
    axes[1].legend(lines1 + lines1r, lbls1 + lbls1r, loc="upper right", fontsize=9)

    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "图21_按切片类型划分的QoS保障效果.png"))
    plt.close(fig)
