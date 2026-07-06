#!/usr/bin/env python3
"""Run the low-altitude multimodal network slicing experiment."""

from __future__ import annotations

import argparse
import os

from src.simulator import SimulationRunner
from src.visualize import generate_all


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="results")
    args = parser.parse_args()

    runner = SimulationRunner(seed=args.seed, duration=args.duration, output_dir=args.output)
    results = runner.run_all()
    fig_dir = os.path.join(args.output, "all_figures")
    generate_all(os.path.join(args.output, "experiment_results.json"), fig_dir)

    summary = results["main"]["summary"]
    print("Multimodal low-altitude slicing experiment complete")
    print(f"Results: {os.path.abspath(args.output)}")
    print(f"Acceptance rate: {summary['acceptance_rate'] * 100:.2f}%")
    print(f"Final SLA satisfaction: {summary['final_sla_satisfaction'] * 100:.2f}%")
    print(f"Effective acceptance: {summary['effective_acceptance'] * 100:.2f}%")
    print(f"Agent algorithm: {results['main']['agent'].get('algorithm', 'unknown')}")
    print(f"QoS reconfigurations: {summary['switch_success']} / {summary['switch_attempts']}")
    print(f"Cross-mode handovers: {summary['cross_mode_switches']}")


if __name__ == "__main__":
    main()
